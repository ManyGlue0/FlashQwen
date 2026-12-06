//! `flashqwen selftest`: the forward-pass kernels against straightforward CPU code on random inputs (no model
//! needed). Each check prints the worst relative error.

use anyhow::Result;
use flashqwen_cuda::{Arg, Gpu, as_bytes};

pub struct Outcome {
    pub ok: bool,
    pub lines: Vec<String>,
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-20) as f64;
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs())) / scale
}

fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigm(x)
}

fn rope_cpu(t: &mut [f32], pos: usize, n_rot: usize, base: f32) {
    let half = n_rot / 2;
    let src = t.to_vec();
    for i in 0..half {
        // the angle as ggml (and the kernel) computes it in float
        let th = (pos as f32 * base.powf(-2.0 / n_rot as f32).powf(i as f32)) as f64;
        let (s, c) = th.sin_cos();
        t[i] = (src[i] as f64 * c - src[i + half] as f64 * s) as f32;
        t[i + half] = (src[i] as f64 * s + src[i + half] as f64 * c) as f32;
    }
}

pub fn run(gpu: &Gpu) -> Result<Outcome> {
    let mut o = Outcome { ok: true, lines: Vec::new() };
    let mut check = |name: &str, e: f64, tol: f64| {
        let pass = e <= tol;
        o.ok &= pass;
        o.lines.push(format!("{name:<34} {e:>9.2e}  {}", if pass { "ok" } else { "FAIL" }));
    };
    let mut r = Rng(12345);
    let up = |v: &[f32]| gpu.upload_f32(v);

    // ---- dilated causal conv
    {
        let (c, k, dil) = (96usize, 4usize, 3usize);
        let hist = (k - 1) * dil;
        let (inp, state, w) = (r.vec(c), r.vec(hist * c), r.vec(c * k));
        let (bi, bs, bw, bo) = (up(&inp)?, up(&state)?, up(&w)?, gpu.alloc(c * 4)?);
        gpu.launch("fq_conv", (1, 1), 256, &[(&bi).into(), (&bs).into(), (&bw).into(), (&bo).into(), Arg::I32(c as i32), Arg::I32(k as i32), Arg::I32(dil as i32)])?;
        let (got, gst) = (gpu.read_f32(bo.ptr, c)?, gpu.read_f32(bs.ptr, hist * c)?);
        let mut want = vec![0f32; c];
        let mut wst = state.clone();
        for ch in 0..c {
            let mut acc = w[ch * k + k - 1] * inp[ch];
            for kk in 0..k - 1 {
                acc += w[ch * k + kk] * state[(hist - (k - 1 - kk) * dil) * c + ch];
            }
            want[ch] = silu(acc);
            for j in 0..hist - 1 {
                wst[j * c + ch] = state[(j + 1) * c + ch];
            }
            wst[(hist - 1) * c + ch] = inp[ch];
        }
        check("conv (k 4, dilation 3) output", rel(&got, &want), 1e-5);
        check("conv state shift", rel(&gst, &wst), 0.0);
    }

    // ---- Gated DeltaNet head update
    {
        let (nk, nv, dh) = (2usize, 4usize, 128usize);
        let conv = r.vec((2 * nk + nv) * dh);
        let ba = r.vec(2 * nv);
        let z = r.vec(nv * dh);
        let dt = r.vec(nv);
        let a: Vec<f32> = r.vec(nv).iter().map(|x| -(x.abs() + 0.1)).collect();
        let nw = r.vec(dh);
        let s0: Vec<f32> = r.vec(nv * dh * dh).iter().map(|x| x * 0.1).collect();
        let eps = 1e-6f32;
        let bufs = [up(&conv)?, up(&ba)?, up(&z)?, up(&dt)?, up(&a)?, up(&nw)?, up(&s0)?, gpu.alloc(nv * dh * 4)?, gpu.alloc(nv * dh * 4)?, gpu.alloc(nv * dh)?, gpu.alloc(nv * dh / 8)?];
        let b = |i: usize| Arg::from(&bufs[i]);
        gpu.launch("fq_deltanet", (nv as u32, 4), 128, &[b(0), b(1), b(3), b(4), b(6), b(8), Arg::I32(nk as i32), Arg::I32(nv as i32), Arg::F32(eps)])?;
        gpu.launch("fq_dn_out_q8", (nv as u32, 1), 128, &[b(8), b(2), b(5), b(7), b(9), b(10), Arg::F32(eps)])?;
        let got = gpu.read_f32(bufs[7].ptr, nv * dh)?;
        let gs = gpu.read_f32(bufs[6].ptr, nv * dh * dh)?;
        let mut want = vec![0f32; nv * dh];
        let mut ws = s0.clone();
        for h in 0..nv {
            let kh = h % nk;
            let l2 = |v: &[f32]| {
                let n = v.iter().map(|x| x * x).sum::<f32>();
                v.iter().map(|x| x / (n + eps).sqrt()).collect::<Vec<f32>>()
            };
            let q: Vec<f32> = l2(&conv[kh * dh..(kh + 1) * dh]).iter().map(|x| x / (dh as f32).sqrt()).collect();
            let k = l2(&conv[(nk + kh) * dh..(nk + kh + 1) * dh]);
            let v = &conv[(2 * nk + h) * dh..(2 * nk + h + 1) * dh];
            let beta = sigm(ba[h]);
            let x = ba[nv + h] + dt[h];
            let g = (if x > 20.0 { x } else { x.exp().ln_1p() }) * a[h];
            let decay = g.exp();
            let s = &mut ws[h * dh * dh..(h + 1) * dh * dh];
            s.iter_mut().for_each(|e| *e *= decay);
            let mut o = vec![0f32; dh];
            for j in 0..dh {
                let kv: f32 = (0..dh).map(|i| s[i * dh + j] * k[i]).sum();
                let delta = (v[j] - kv) * beta;
                for i in 0..dh {
                    s[i * dh + j] += k[i] * delta;
                }
                o[j] = (0..dh).map(|i| s[i * dh + j] * q[i]).sum();
            }
            let ms = o.iter().map(|x| x * x).sum::<f32>() / dh as f32;
            for j in 0..dh {
                want[h * dh + j] = o[j] / (ms + eps).sqrt() * nw[j] * sigm(z[h * dh + j]);
            }
        }
        check("deltanet output", rel(&got, &want), 1e-4);
        check("deltanet state", rel(&gs, &ws), 1e-5);
    }

    // ---- attention prep (norms + RoPE) and attention, dense and over a cell list
    {
        let (nh, nkv, hd, n_rot, base, pos) = (4usize, 2usize, 256usize, 64usize, 1e7f32, 1234usize);
        let t = pos + 1;
        let (qg, kin, vin, qn, kn) = (r.vec(nh * 2 * hd), r.vec(nkv * hd), r.vec(nkv * hd), r.vec(hd), r.vec(hd));
        let kc0 = r.vec(t * nkv * hd);
        let vc0 = r.vec(t * nkv * hd);
        let (bqg, bk, bv, bqn, bkn, bq, bkc, bvc) = (up(&qg)?, up(&kin)?, up(&vin)?, up(&qn)?, up(&kn)?, gpu.alloc(nh * hd * 4)?, up(&kc0)?, up(&vc0)?);
        let eps = 1e-6f32;
        let bpos = gpu.upload(as_bytes(&[pos as i32]))?;
        let bfreq = up(&crate::model::rope_freqs(base, n_rot))?;
        gpu.launch3(
            "fq_attn_prep",
            ((nh + nkv) as u32, 1, 1),
            hd as u32,
            (hd * 4) as u32,
            &[
                (&bqg).into(), (&bk).into(), (&bv).into(), (&bqn).into(), (&bkn).into(), (&bq).into(), (&bkc).into(), (&bvc).into(),
                (&bpos).into(), Arg::I32(nh as i32), Arg::I32(nkv as i32), Arg::I32(hd as i32), Arg::I32(n_rot as i32), (&bfreq).into(), Arg::F32(eps),
            ],
        )?;
        let normed = |x: &[f32], w: &[f32]| {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            x.iter().zip(w).map(|(v, w)| v / (ms + eps).sqrt() * w).collect::<Vec<f32>>()
        };
        let mut wq = Vec::new();
        for h in 0..nh {
            let mut t = normed(&qg[h * 2 * hd..h * 2 * hd + hd], &qn);
            rope_cpu(&mut t, pos, n_rot, base);
            wq.extend(t);
        }
        let mut kc = kc0.clone();
        let mut vc = vc0.clone();
        for h in 0..nkv {
            let mut t = normed(&kin[h * hd..(h + 1) * hd], &kn);
            rope_cpu(&mut t, pos, n_rot, base);
            kc[(pos * nkv + h) * hd..(pos * nkv + h + 1) * hd].copy_from_slice(&t);
            vc[(pos * nkv + h) * hd..(pos * nkv + h + 1) * hd].copy_from_slice(&vin[h * hd..(h + 1) * hd]);
        }
        check("attn prep: q norm + rope", rel(&gpu.read_f32(bq.ptr, nh * hd)?, &wq), 1e-5);
        check("attn prep: k cache write", rel(&gpu.read_f32(bkc.ptr, t * nkv * hd)?, &kc), 1e-5);

        let attn_cpu = |cells: &[usize]| {
            let mut out = vec![0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let sc: Vec<f32> = cells
                    .iter()
                    .map(|&c| (0..hd).map(|i| wq[h * hd + i] * kc[(c * nkv + kvh) * hd + i]).sum::<f32>() / (hd as f32).sqrt())
                    .collect();
                let m = sc.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                let p: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let s: f32 = p.iter().sum();
                for i in 0..hd {
                    let acc: f32 = cells.iter().zip(&p).map(|(&c, &pp)| pp * vc[(c * nkv + kvh) * hd + i]).sum();
                    out[h * hd + i] = acc / s * sigm(qg[h * 2 * hd + hd + i]);
                }
            }
            out
        };
        let (bsc, bo) = (gpu.alloc(nh * t * 4)?, gpu.alloc(nh * hd * 4)?);
        let tail = [Arg::I32(nh as i32), Arg::I32(nkv as i32), Arg::I32(hd as i32), Arg::F32(1.0 / (hd as f32).sqrt())];
        let head = |cells: u64, n: u64| [(&bq).into(), (&bkc).into(), (&bvc).into(), (&bqg).into(), Arg::Ptr(cells), Arg::Ptr(n), (&bsc).into(), (&bo).into(), Arg::I32(t as i32)];
        gpu.launch("fq_attn", (nh as u32, 1), 256, &[&head(0, 0)[..], &tail[..]].concat())?;
        let all: Vec<usize> = (0..t).collect();
        check("attention, dense", rel(&gpu.read_f32(bo.ptr, nh * hd)?, &attn_cpu(&all)), 1e-4);
        let sel: Vec<usize> = (0..t).filter(|c| c % 3 != 1).collect();
        let sel_i: Vec<i32> = sel.iter().map(|&c| c as i32).collect();
        let (bcells, bn) = (gpu.upload(as_bytes(&sel_i))?, gpu.upload(as_bytes(&[sel.len() as i32]))?);
        gpu.launch("fq_attn", (nh as u32, 1), 256, &[&head(bcells.ptr, bn.ptr)[..], &tail[..]].concat())?;
        check("attention, cell list", rel(&gpu.read_f32(bo.ptr, nh * hd)?, &attn_cpu(&sel)), 1e-4);
        // split over the cells (fq_attn_split + fq_attn_combine), with more chunks than some have cells
        let ns = 48usize;
        let (bp, bml) = (gpu.alloc(nh * ns * hd * 4)?, gpu.alloc(nh * ns * 2 * 4)?);
        for (name, cl, want) in [("split attention, dense", (0u64, 0u64), attn_cpu(&all)), ("split attention, cell list", (bcells.ptr, bn.ptr), attn_cpu(&sel))] {
            let split = format!("fq_attn_split_{}", nh / nkv);
            let sa = [(&bq).into(), (&bkc).into(), (&bvc).into(), Arg::Ptr(cl.0), Arg::Ptr(cl.1), (&bp).into(), (&bml).into(), Arg::I32(t as i32), Arg::I32(nkv as i32), Arg::F32(1.0 / (hd as f32).sqrt()), Arg::I32(0)];
            gpu.launch(&split, (nkv as u32, ns as u32), 256, &sa)?;
            gpu.launch("fq_attn_combine", (nh as u32, 1), hd as u32, &[(&bp).into(), (&bml).into(), (&bqg).into(), (&bo).into(), Arg::I32(nh as i32), Arg::I32(nkv as i32), Arg::I32(ns as i32), Arg::I32(hd as i32), Arg::Ptr(cl.0), Arg::Ptr(cl.1), Arg::I32(t as i32), Arg::I32(0)])?;
            check(name, rel(&gpu.read_f32(bo.ptr, nh * hd)?, &want), 1e-4);
        }
        // a few cells only: most chunks empty
        let few: Vec<i32> = vec![3, 900, 17];
        let (bfew, bnf) = (gpu.upload(as_bytes(&few))?, gpu.upload(as_bytes(&[few.len() as i32]))?);
        gpu.launch(&format!("fq_attn_split_{}", nh / nkv), (nkv as u32, ns as u32), 256, &[(&bq).into(), (&bkc).into(), (&bvc).into(), (&bfew).into(), (&bnf).into(), (&bp).into(), (&bml).into(), Arg::I32(t as i32), Arg::I32(nkv as i32), Arg::F32(1.0 / (hd as f32).sqrt()), Arg::I32(0)])?;
        gpu.launch("fq_attn_combine", (nh as u32, 1), hd as u32, &[(&bp).into(), (&bml).into(), (&bqg).into(), (&bo).into(), Arg::I32(nh as i32), Arg::I32(nkv as i32), Arg::I32(ns as i32), Arg::I32(hd as i32), (&bfew).into(), (&bnf).into(), Arg::I32(t as i32), Arg::I32(0)])?;
        check("split attention, 3 cells", rel(&gpu.read_f32(bo.ptr, nh * hd)?, &attn_cpu(&[3, 900, 17])), 1e-4);
    }

    // ---- QSA selection: top blocks by score (with ties) plus the tail
    {
        let (nblk, topb, bs) = (1500usize, 512usize, 4usize);
        let rr = nblk * bs + 2; // token rank: two tail cells
        // quantized scores make ties, a fifth of them zero (rectified)
        let score: Vec<f32> = (0..nblk).map(|_| ((r.f() * 40.0).round().max(0.0)) / 8.0).collect();
        let (bsc, bc, bn, bp) = (up(&score)?, gpu.alloc((topb * bs + bs) * 4)?, gpu.alloc(4)?, gpu.upload(as_bytes(&[rr as i32]))?);
        gpu.launch("fq_qsa_select", (1, 1), 1024, &[(&bsc).into(), (&bp).into(), Arg::I32(topb as i32), Arg::I32(bs as i32), (&bc).into(), (&bn).into()])?;
        let n = gpu.read_f32(bn.ptr, 1)?[0].to_bits() as usize;
        let cells: Vec<usize> = gpu.read_f32(bc.ptr, n)?.iter().map(|v| v.to_bits() as usize).collect();
        let mut sorted = score.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let th = sorted[topb - 1];
        let blocks: Vec<usize> = cells.iter().filter(|&&c| c < nblk * bs && c % bs == 0).map(|c| c / bs).collect();
        let ok = n == topb * bs + (rr + 1 - nblk * bs)
            && blocks.len() == topb
            && blocks.iter().all(|&b| score[b] >= th)
            && score.iter().enumerate().filter(|(_, s)| **s > th).all(|(b, _)| blocks.contains(&b))
            && (nblk * bs..=rr).all(|c| cells.contains(&c));
        check("QSA top-512 block selection", if ok { 0.0 } else { 1.0 }, 0.0);
    }

    // ---- MoE routing
    {
        let (ne, nu) = (256usize, 8usize);
        let logits: Vec<f32> = r.vec(ne).iter().map(|x| x * 4.0).collect();
        let (bl, bi, bw) = (up(&logits)?, gpu.alloc(nu * 4)?, gpu.alloc(nu * 4)?);
        gpu.launch("fq_moe_route", (1, 1), ne as u32, &[(&bl).into(), (&bi).into(), (&bw).into(), Arg::I32(ne as i32), Arg::I32(nu as i32)])?;
        let ids: Vec<usize> = gpu.read_f32(bi.ptr, nu)?.iter().map(|v| v.to_bits() as usize).collect();
        let w = gpu.read_f32(bw.ptr, nu)?;
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        let top = &order[..nu];
        let den: f32 = top.iter().map(|&e| logits[e].exp()).sum();
        let ww: Vec<f32> = top.iter().map(|&e| logits[e].exp() / den).collect();
        let same = ids == top;
        check("MoE route: top-8 ids", if same { 0.0 } else { 1.0 }, 0.0);
        check("MoE route: renormalized weights", rel(&w, &ww), 1e-5);
    }

    // ---- greedy argmax over a vocabulary-sized vector (with a tie at the maximum: the lower index wins)
    {
        let n = 248_320usize;
        let mut x: Vec<f32> = r.vec(n);
        x[200_001] = 9.0;
        x[150_007] = 9.0;
        let (bx, bv, bi, bo) = (up(&x)?, gpu.alloc(128 * 4)?, gpu.alloc(128 * 4)?, gpu.alloc(4)?);
        gpu.launch("fq_argmax_part", (128, 1), 256, &[(&bx).into(), Arg::I32(n as i32), (&bv).into(), (&bi).into()])?;
        gpu.launch("fq_argmax_final", (1, 1), 128, &[(&bv).into(), (&bi).into(), Arg::I32(128), (&bo).into(), Arg::Ptr(0), Arg::Ptr(0)])?;
        let got = gpu.read::<i32>(bo.ptr, 1)?[0];
        check("argmax (ties to the lower index)", if got == 150_007 { 0.0 } else { 1.0 }, 0.0);
    }

    // ---- batched matmuls (prefill) against the decode matvec, token by token: every format with a batched kernel,
    // a partial row tile and partial token tiles; dense with each tile width, then grouped by expert (MoE)
    {
        let (n, k, t) = (200usize, 512usize, 137usize);
        let x = r.vec(t * k);
        let bx = up(&x)?;
        let q = crate::ops::Q8::new(gpu, t * k)?;
        q.quantize(gpu, bx.ptr, t * k)?;
        let (by, bref, bws) = (gpu.alloc(t * n * 4)?, gpu.alloc(t * n * 4)?, gpu.alloc(16 * t * n * 4)?);
        let mut worst = (0f64, 0u32);
        for fmt in [2u32, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 42, flashqwen_core::codecs::Q8_0] {
            let rb = flashqwen_core::codecs::row_bytes(fmt, k);
            let (_wb, w) = crate::ops::upload_matrix(gpu, fmt, k, &lcg_bytes(4 * n * rb, 77 + fmt as u64))?;
            let m = crate::ops::Mat { n, ..w };
            for i in 0..t {
                crate::ops::matvec_q8(gpu, &m, q.xq.at(i * k), q.xd.at(i * k / 32 * 4), bref.at(i * n * 4), false)?;
            }
            let want = gpu.read_f32(bref.ptr, t * n)?;
            for bn in [8usize, 16, 32, 64, 128] {
                gpu.launch(
                    &format!("fq_mm_q_{}_{bn}", w.fmt),
                    (n.div_ceil(128) as u32, t.div_ceil(bn) as u32),
                    256,
                    &[Arg::Ptr(w.ptr), Arg::I32(n as i32), Arg::I32(k as i32), (&q.xq).into(), (&q.xd).into(), (&by).into(), Arg::I32(n as i32), Arg::I32(t as i32), Arg::Ptr(0), Arg::I32(1), Arg::Ptr(0), Arg::Ptr(0), Arg::I32(k as i32), Arg::I64(0)],
                )?;
                let e = rel(&gpu.read_f32(by.ptr, t * n)?, &want);
                if e > worst.0 {
                    worst = (e, fmt);
                }
            }
            // split K (two slices of 256 values)
            crate::ops::mm_q(gpu, &m, n, q.xq.ptr, q.xd.ptr, by.ptr, n, t, None, Some(&bws))?;
            let e = rel(&gpu.read_f32(by.ptr, t * n)?, &want);
            if e > worst.0 {
                worst = (e, fmt);
            }
            // grouped: 4 experts of n rows stacked; token i's slot j (entry 2 i + j) uses expert (3 i + j) % 4
            if fmt == 23 || fmt == 12 {
                let ids: Vec<i32> = (0..2 * t).map(|e| ((3 * (e / 2) + e % 2) % 4) as i32).collect();
                let bids = gpu.upload(as_bytes(&ids))?;
                let (bent, btiles, bnt) = (gpu.alloc(2 * t * 4)?, gpu.alloc(64 * 16)?, gpu.alloc(4)?);
                gpu.launch("fq_moe_group", (1, 1), 1024, &[(&bids).into(), Arg::I32(2 * t as i32), Arg::I32(4), Arg::I32(16), (&bent).into(), (&btiles).into(), (&bnt).into()])?;
                let bg = gpu.alloc(2 * t * n * 4)?;
                gpu.launch(
                    &format!("fq_mm_q_{}_16", w.fmt),
                    (n.div_ceil(128) as u32, 64),
                    256,
                    &[Arg::Ptr(w.ptr), Arg::I32(n as i32), Arg::I32(k as i32), (&q.xq).into(), (&q.xd).into(), (&bg).into(), Arg::I32(n as i32), Arg::I32(t as i32), (&bent).into(), Arg::I32(2), (&btiles).into(), (&bnt).into(), Arg::I32(k as i32), Arg::I64(0)],
                )?;
                let got = gpu.read_f32(bg.ptr, 2 * t * n)?;
                let mut want = vec![0f32; 2 * t * n];
                let bw = gpu.alloc(n * 4)?;
                for e in 0..2 * t {
                    let me = m.rows(ids[e] as usize * n, n);
                    crate::ops::matvec_q8(gpu, &me, q.xq.at(e / 2 * k), q.xd.at(e / 2 * k / 32 * 4), bw.ptr, false)?;
                    want[e * n..(e + 1) * n].copy_from_slice(&gpu.read_f32(bw.ptr, n)?);
                }
                check(&format!("batched matmul, grouped (format {fmt})"), rel(&got, &want), 1e-5);
            }
        }
        check(&format!("batched matmul vs matvec (worst: {})", worst.1), worst.0, 1e-5);

        // float weights: BF16 against the CPU
        let (nf, kf) = (70usize, 96usize);
        let wf: Vec<f32> = r.vec(nf * kf);
        let wb: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let bw = gpu.upload(as_bytes(&wb))?;
        let w = crate::ops::Mat { ptr: bw.ptr, fmt: 30, n: nf, k: kf };
        let yb = gpu.alloc(t * nf * 4)?;
        crate::ops::mm_f(gpu, &w, bx.ptr, k, yb.ptr, nf, t, None)?;
        let got = gpu.read_f32(yb.ptr, t * nf)?;
        let want: Vec<f32> = (0..t * nf).map(|i| (0..kf).map(|j| f32::from_bits((wb[(i % nf) * kf + j] as u32) << 16) * x[(i / nf) * k + j]).sum()).collect();
        check("batched matmul, BF16 weights", rel(&got, &want), 1e-5);
        crate::ops::mm_f(gpu, &w, bx.ptr, k, yb.ptr, nf, t, Some(&bws))?;
        check("batched matmul, BF16 weights, split K", rel(&gpu.read_f32(yb.ptr, t * nf)?, &want), 1e-5);
        // F32 weights (the router), K a multiple of 32: the tensor-core kernel on sm_80 on
        let bw32 = gpu.upload_f32(&wf)?;
        let w = crate::ops::Mat { ptr: bw32.ptr, fmt: 0, n: nf, k: kf };
        crate::ops::mm_f(gpu, &w, bx.ptr, k, yb.ptr, nf, t, Some(&bws))?;
        let want: Vec<f32> = (0..t * nf).map(|i| (0..kf).map(|j| wf[(i % nf) * kf + j] * x[(i / nf) * k + j]).sum()).collect();
        check("batched matmul, F32 weights", rel(&gpu.read_f32(yb.ptr, t * nf)?, &want), 1e-5);
    }
    Ok(o)
}

/// Random block bytes with small finite f16 scales (every 16-bit word's high byte keeps its exponent low).
fn lcg_bytes(n: usize, mut s: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        v.extend_from_slice(&(s >> 16).to_le_bytes()[..6]);
    }
    v.truncate(n);
    for b in v.iter_mut().skip(1).step_by(2) {
        *b &= 0x3b;
    }
    v
}
