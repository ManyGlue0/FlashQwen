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

/// f32 rounded to the nearest f16 (ties to even; no overflow handling: the values are quant scales)
fn f16r(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 {
        return x;
    }
    let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    let ulp = 2f32.powi(if e < -14 { -24 } else { e - 10 });
    ((a / ulp).round_ties_even() * ulp).copysign(x)
}

fn h2f(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

/// One stored KV cache row decoded (the layout of kernels/kv.cuh).
fn kv_decode(fmt: crate::kv::KvType, r: &[u8]) -> Vec<f32> {
    use crate::kv::KvType;
    let u16at = |o: usize| u16::from_le_bytes([r[o], r[o + 1]]);
    if fmt == KvType::F16 {
        return (0..256).map(|c| h2f(u16at(2 * c))).collect();
    }
    let sc_off = match fmt {
        KvType::Q8 => 256,
        KvType::Q6 => 192,
        _ => 128,
    };
    (0..256)
        .map(|c| {
            let s = h2f(u16at(sc_off + 2 * (c / 32)));
            let nib = ((r[c / 2] >> (4 * (c & 1))) & 15) as i32;
            let q = match fmt {
                KvType::Q8 => r[c] as i8 as i32,
                KvType::Q6 => (nib | ((((r[128 + c / 4] >> (2 * (c & 3))) & 3) as i32) << 4)) - 32,
                _ => nib - 8,
            };
            q as f32 * s
        })
        .collect()
}

/// A KV cache row (256 values) through its format and back, as kernels/kv.cuh stores it.
fn kv_roundtrip(fmt: crate::kv::KvType, x: &[f32]) -> Vec<f32> {
    use crate::kv::KvType;
    if fmt == KvType::F16 {
        return x.iter().map(|&v| f16r(v)).collect();
    }
    let mut out = Vec::with_capacity(x.len());
    for grp in x.chunks(32) {
        let amax = grp.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (s, lo, hi, off) = match fmt {
            KvType::Q8 => (f16r(amax / 127.0), -127.0, 127.0, 0.0),
            KvType::Q6 => (f16r(amax / 31.0), -31.0, 31.0, 0.0),
            _ => {
                let ext = *grp.iter().find(|v| v.abs() == amax).unwrap();
                (f16r(ext / -8.0), 0.0, 15.0, 8.0)
            }
        };
        for &v in grp {
            let q: f32 = if s == 0.0 { off } else { ((v / s).round_ties_even() + off).clamp(lo, hi) };
            out.push((q - off) * s);
        }
    }
    out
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

    // ---- GPU sampler against the CPU sampler's distribution
    {
        use crate::model::Sampling;
        use crate::model::generate::distribution;
        let n = 20000usize;
        let logits: Vec<f32> = (0..n).map(|_| r.f() * 12.0).collect();
        // the window's tokens: the best few logits, so the penalties change the outcome
        let mut top: Vec<u32> = (0..n as u32).collect();
        top.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let hist: Vec<u32> = vec![top[0], top[0], top[1], top[3], 7, 7, 7];
        let cases = [
            ("greedy with penalties", Sampling { repeat_penalty: 1.3, presence_penalty: 0.5, frequency_penalty: 0.4, last_n: 64, ..Sampling::greedy() }),
            ("top-k 40, T 0.8, penalties", Sampling { temperature: 0.8, top_k: 40, top_p: 1.0, repeat_penalty: 1.2, presence_penalty: 0.3, frequency_penalty: 0.2, last_n: 64, ban: top[2] as i32, ..Sampling::greedy() }),
            ("top-p 0.9, min-p 0.05, T 1.2", Sampling { temperature: 1.2, top_p: 0.9, min_p: 0.05, ..Sampling::greedy() }),
            ("top-k 20, top-p 0.95, T 1", Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Sampling::greedy() }),
        ];
        let pairs = |s: &Sampling| -> Vec<i32> {
            let mut c: std::collections::BTreeMap<u32, i32> = std::collections::BTreeMap::new();
            if s.last_n > 0 {
                for &t in &hist {
                    *c.entry(t).or_default() += 1;
                }
            }
            c.into_iter().flat_map(|(t, k)| [t as i32, k]).collect()
        };
        let draws = 3000;
        for (name, sm) in cases {
            let want = distribution(&mut logits.clone(), &sm, &hist, None);
            let pen = pairs(&sm);
            let (bp, bo) = (gpu.upload(as_bytes(&pen))?, gpu.alloc(4)?);
            let mut freq: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let n_draw = if want.len() == 1 { 20 } else { draws };
            for d in 0..n_draw {
                let bl = up(&logits)?;
                gpu.launch("fq_sample", (1, 1), 1024, &[
                    (&bl).into(), Arg::I32(n as i32), Arg::F32(sm.temperature), Arg::F32(sm.top_p), Arg::F32(sm.min_p), Arg::I32(sm.top_k),
                    Arg::I64(99), Arg::I64(d as i64), (&bp).into(), Arg::I32((pen.len() / 2) as i32), Arg::F32(sm.repeat_penalty),
                    Arg::F32(sm.presence_penalty), Arg::F32(sm.frequency_penalty), Arg::I32(sm.ban), (&bo).into(), Arg::Ptr(0),
                ])?;
                *freq.entry(gpu.read::<i32>(bo.ptr, 1)?[0] as u32).or_default() += 1;
            }
            // largest gap between the drawn frequency and the probability, over every token either side has
            let mut err = 0f64;
            for &(t, p) in &want {
                err = err.max((freq.get(&t).copied().unwrap_or(0) as f64 / n_draw as f64 - p).abs());
            }
            for (&t, &c) in &freq {
                if !want.iter().any(|&(w, _)| w == t) {
                    err = err.max(c as f64 / n_draw as f64);
                }
            }
            check(&format!("sampler: {name}"), err, 0.035);
        }
        // speculative sampling (fq_sample_rows): a draft taken with its probability, else a draw without it, must
        // leave the distribution as it is; rows share the logits (ld 0) and differ in the seed counter
        let rows = 20000usize;
        for (name, sm) in &cases[2..] {
            let want = distribution(&mut logits.clone(), sm, &hist, None);
            let bl = up(&logits)?;
            for (dn, draft) in [("likely", want[0].0), ("unlikely", want[want.len() / 2].0), ("outside", top[n / 2])] {
                let pd = want.iter().find(|w| w.0 == draft).map_or(0.0, |w| w.1);
                let (bd, bz) = (gpu.upload(as_bytes(&vec![draft as i32; rows]))?, gpu.upload(as_bytes(&vec![0i32; rows]))?);
                let (bo, ba) = (gpu.alloc(rows * 4)?, gpu.alloc(rows * 4)?);
                gpu.launch("fq_sample_rows", (rows as u32, 1), 1024, &[
                    (&bl).into(), Arg::I32(n as i32), Arg::I64(0), Arg::F32(sm.temperature), Arg::F32(sm.top_p), Arg::F32(sm.min_p), Arg::I32(sm.top_k),
                    Arg::I64(7), Arg::I64(1000), (&bz).into(), Arg::I32(0), (&bz).into(), Arg::F32(1.0), Arg::F32(0.0), Arg::F32(0.0), Arg::I32(-1),
                    (&bd).into(), (&bo).into(), (&ba).into(),
                ])?;
                let (toks, acc) = (gpu.read::<i32>(bo.ptr, rows)?, gpu.read::<i32>(ba.ptr, rows)?);
                let mut freq: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
                for &t in &toks {
                    *freq.entry(t as u32).or_default() += 1;
                }
                let mut err = 0f64;
                for &(t, p) in &want {
                    err = err.max((freq.get(&t).copied().unwrap_or(0) as f64 / rows as f64 - p).abs());
                }
                for (&t, &c) in &freq {
                    if !want.iter().any(|&(w, _)| w == t) {
                        err = err.max(c as f64 / rows as f64);
                    }
                }
                let taken = acc.iter().filter(|&&a| a == 1).count() as f64 / rows as f64;
                let consistent = toks.iter().zip(&acc).all(|(&t, &a)| (a == 1) == (t as u32 == draft));
                check(&format!("spec sampler: {name}, {dn}"), err.max((taken - pd).abs()) + if consistent { 0.0 } else { 1.0 }, 0.02);
            }
        }
    }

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

    // ---- attention prep (norms + RoPE, the KV cache write in every format) and attention: split over the cells
    // (dense, a cell list, three cells), the single-token prep, and the tensor-core prefill kernel
    {
        use crate::kv::KvType;
        let (nh, nkv, hd, n_rot, base, t) = (16usize, 2usize, 256usize, 64usize, 1e7f32, 200usize);
        let g = nh / nkv;
        let eps = 1e-6f32;
        let scale = 1.0 / (hd as f32).sqrt();
        // tokens 0..t through the batched prep, token t through the single-token prep
        let (qg, kin, vin, qn, kn) = (r.vec((t + 1) * nh * 2 * hd), r.vec((t + 1) * nkv * hd), r.vec((t + 1) * nkv * hd), r.vec(hd), r.vec(hd));
        let (bqg, bk, bv, bqn, bkn) = (up(&qg)?, up(&kin)?, up(&vin)?, up(&qn)?, up(&kn)?);
        let bq = gpu.alloc((t + 1) * nh * hd * 4)?;
        let bfreq = up(&crate::model::rope_freqs(base, n_rot, [0; 4])?)?;
        let normed = |x: &[f32], w: &[f32]| {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            x.iter().zip(w).map(|(v, w)| v / (ms + eps).sqrt() * w).collect::<Vec<f32>>()
        };
        // CPU q (roped), k (roped) and v per token
        let mut wq = vec![0f32; (t + 1) * nh * hd];
        let mut wk = vec![0f32; (t + 1) * nkv * hd];
        for y in 0..=t {
            for h in 0..nh {
                let o = (y * nh + h) * 2 * hd;
                let mut x = normed(&qg[o..o + hd], &qn);
                rope_cpu(&mut x, y, n_rot, base);
                wq[(y * nh + h) * hd..(y * nh + h + 1) * hd].copy_from_slice(&x);
            }
            for h in 0..nkv {
                let o = (y * nkv + h) * hd;
                let mut x = normed(&kin[o..o + hd], &kn);
                rope_cpu(&mut x, y, n_rot, base);
                wk[o..o + hd].copy_from_slice(&x);
            }
        }
        // softmax attention of token y's heads over `cells` of the (dequantized) caches, gated
        let attn_cpu = |y: usize, cells: &[usize], kc: &[f32], vc: &[f32]| {
            let mut out = vec![0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / g;
                let q = &wq[(y * nh + h) * hd..(y * nh + h + 1) * hd];
                let sc: Vec<f32> = cells.iter().map(|&c| (0..hd).map(|i| q[i] * kc[(c * nkv + kvh) * hd + i]).sum::<f32>() * scale).collect();
                let m = sc.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                let p: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let s: f32 = p.iter().sum();
                for i in 0..hd {
                    let acc: f32 = cells.iter().zip(&p).map(|(&c, &pp)| pp * vc[(c * nkv + kvh) * hd + i]).sum();
                    out[h * hd + i] = acc / s * sigm(qg[(y * nh + h) * 2 * hd + hd + i]);
                }
            }
            out
        };
        let ns = 48usize;
        let (bp, bml, bo) = (gpu.alloc(t * nh * 8.max(ns) * hd * 4)?, gpu.alloc(t * nh * 8.max(ns) * 2 * 4)?, gpu.alloc(t * nh * hd * 4)?);
        let pos0 = gpu.upload(as_bytes(&[0i32]))?;
        let pos_t = gpu.upload(as_bytes(&[t as i32]))?;
        for (kt, vt) in [(KvType::F16, KvType::F16), (KvType::Q8, KvType::Q8), (KvType::Q6, KvType::Q6), (KvType::Q4, KvType::Q4), (KvType::Q8, KvType::Q4)] {
            let name = crate::kv::pair_name(kt, vt);
            let (bkc, bvc) = (gpu.alloc((t + 1) * nkv * kt.row_bytes())?, gpu.alloc((t + 1) * nkv * vt.row_bytes())?);
            let (kf, vf) = (Arg::I32(kt.id()), Arg::I32(vt.id()));
            let tail = [Arg::I32(nh as i32), Arg::I32(nkv as i32), Arg::I32(hd as i32), Arg::I32(n_rot as i32), (&bfreq).into(), Arg::F32(eps), Arg::I32(0)];
            let a = [(&bqg).into(), (&bk).into(), (&bv).into(), (&bqn).into(), (&bkn).into(), (&bq).into(), (&bkc).into(), (&bvc).into(), kf, vf, (&pos0).into()];
            gpu.launch3("fq_attn_prep_b", ((nh + nkv) as u32, t as u32, 1), hd as u32, (hd * 4) as u32, &[&a[..], &tail[..]].concat())?;
            let a = [
                Arg::Ptr(bqg.at(t * nh * 2 * hd * 4)),
                Arg::Ptr(bk.at(t * nkv * hd * 4)),
                Arg::Ptr(bv.at(t * nkv * hd * 4)),
                (&bqn).into(),
                (&bkn).into(),
                Arg::Ptr(bq.at(t * nh * hd * 4)),
                (&bkc).into(),
                (&bvc).into(),
                kf,
                vf,
                (&pos_t).into(),
            ];
            gpu.launch3("fq_attn_prep", ((nh + nkv) as u32, 1, 1), hd as u32, (hd * 4) as u32, &[&a[..], &tail[..]].concat())?;
            // the caches as stored, decoded on the CPU: V (the inputs as given) exactly as the CPU quantizes it, K
            // (roped on the GPU, ~1e-6 from the CPU's rope, so a value may round to the neighbouring level) within
            // half a step of the CPU's keys
            let raw = |b: &flashqwen_cuda::DevBuf, f: KvType| -> Result<Vec<f32>> {
                let bytes: Vec<u8> = gpu.read(b.ptr, (t + 1) * nkv * f.row_bytes())?;
                Ok(bytes.chunks(f.row_bytes()).flat_map(|row| kv_decode(f, row)).collect())
            };
            let (kc, vc) = (raw(&bkc, kt)?, raw(&bvc, vt)?);
            let vwant: Vec<f32> = vin.chunks(hd).flat_map(|row| kv_roundtrip(vt, row)).collect();
            check(&format!("kv cache write, V {}", vt.name()), rel(&vc, &vwant), 1e-7);
            let half_step = match kt {
                KvType::F16 => 1e-3,
                KvType::Q8 => 0.51 / 127.0,
                KvType::Q6 => 0.51 / 31.0,
                KvType::Q4 => 0.13,
            };
            check(&format!("kv cache write, K {}", kt.name()), rel(&kc, &wk), half_step);
            if kt == KvType::F16 {
                check("attn prep: q norm + rope", rel(&gpu.read_f32(bq.ptr, (t + 1) * nh * hd)?, &wq), 1e-5);
            }
            // split attention of the last token (written by the single-token prep) over all its cells, a cell
            // list, and three cells (most chunks empty)
            let all: Vec<usize> = (0..=t).collect();
            let sel: Vec<usize> = (0..=t).filter(|c| c % 3 != 1).collect();
            let few = vec![3usize, 150, 17];
            for (what, cl) in [("dense", None), ("cell list", Some(&sel)), ("3 cells", Some(&few))] {
                let ci: Vec<i32> = cl.map(|c| c.iter().map(|&x| x as i32).collect()).unwrap_or_default();
                let (bcells, bn) = (gpu.upload(as_bytes(&if ci.is_empty() { vec![0i32] } else { ci.clone() }))?, gpu.upload(as_bytes(&[ci.len() as i32]))?);
                let (cp, np) = if cl.is_some() { (bcells.ptr, bn.ptr) } else { (0, 0) };
                let q_t = Arg::Ptr(bq.at(t * nh * hd * 4));
                let sa = [q_t, (&bkc).into(), (&bvc).into(), kf, vf, Arg::Ptr(cp), Arg::Ptr(np), (&bp).into(), (&bml).into(), Arg::I32((t + 1) as i32), Arg::I32(nkv as i32), Arg::F32(scale), Arg::I32(0)];
                gpu.launch(&format!("fq_attn_split_{g}"), (nkv as u32, ns as u32), 256, &sa)?;
                let ca = [
                    (&bp).into(),
                    (&bml).into(),
                    Arg::Ptr(bqg.at(t * nh * 2 * hd * 4)),
                    (&bo).into(),
                    Arg::I32(nh as i32),
                    Arg::I32(nkv as i32),
                    Arg::I32(ns as i32),
                    Arg::I32(hd as i32),
                    Arg::Ptr(cp),
                    Arg::Ptr(np),
                    Arg::I32((t + 1) as i32),
                    Arg::I32(0),
                ];
                gpu.launch("fq_attn_combine", (nh as u32, 1), hd as u32, &ca)?;
                let want = attn_cpu(t, cl.map(|c| &c[..]).unwrap_or(&all), &kc, &vc);
                check(&format!("attention {name}, {what}"), rel(&gpu.read_f32(bo.ptr, nh * hd)?, &want), 1e-4);
            }
            // the tensor-core prefill kernel: tokens 0..t, each over its causal prefix (f16 operands); sm_80 on (the
            // engine takes the cell-list path before)
            if gpu.info.compute_capability.0 < 8 {
                continue;
            }
            let (nsp, ch) = (8usize, 128usize);
            let pa = [(&bq).into(), (&bkc).into(), (&bvc).into(), kf, vf, (&pos0).into(), (&bp).into(), (&bml).into(), Arg::I32(t as i32), Arg::I32(nkv as i32), Arg::I32(nsp as i32), Arg::I32(ch as i32), Arg::F32(scale)];
            gpu.launch3(&format!("fq_attn_pf_{g}"), (t.div_ceil(64 / g) as u32, nkv as u32, t.div_ceil(ch) as u32), 128, 0, &pa)?;
            gpu.launch("fq_attn_pf_combine", (nh as u32, t as u32), hd as u32, &[(&bp).into(), (&bml).into(), (&bqg).into(), (&bo).into(), (&pos0).into(), Arg::I32(nh as i32), Arg::I32(nsp as i32), Arg::I32(ch as i32), Arg::I32(hd as i32)])?;
            let got = gpu.read_f32(bo.ptr, t * nh * hd)?;
            let want: Vec<f32> = (0..t).flat_map(|y| attn_cpu(y, &(0..=y).collect::<Vec<_>>(), &kc, &vc)).collect();
            check(&format!("prefill attention {name} (f16 MMA)"), rel(&got, &want), 5e-3);
        }
    }

    // ---- QSA selection: top blocks by score (ties in block order) plus the tail, cells in block order
    for (nblk, topb, bs, coarse) in [(1500usize, 512usize, 4usize, true), (40000, 2048, 4, false)] {
        let rr = nblk * bs + 2; // token rank: two tail cells
        // coarse: quantized scores make ties, a fifth of them zero (rectified)
        let score: Vec<f32> = (0..nblk).map(|_| if coarse { ((r.f() * 40.0).round().max(0.0)) / 8.0 } else { (r.f() * 3.0).max(0.0) }).collect();
        let (bsc, bc, bn, bp) = (up(&score)?, gpu.alloc((topb * bs + bs) * 4)?, gpu.alloc(4)?, gpu.upload(as_bytes(&[rr as i32]))?);
        gpu.launch("fq_qsa_select", (1, 1), 1024, &[(&bsc).into(), (&bp).into(), Arg::I32(topb as i32), Arg::I32(bs as i32), (&bc).into(), (&bn).into(), Arg::I32(0)])?;
        let n = gpu.read::<i32>(bn.ptr, 1)?[0] as usize;
        let cells: Vec<usize> = gpu.read::<i32>(bc.ptr, n)?.iter().map(|&v| v as usize).collect();
        let mut sorted = score.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let th = sorted[topb - 1];
        let mut eq_left = topb - score.iter().filter(|&&s| s > th).count();
        let mut want = Vec::new();
        for (b, &s) in score.iter().enumerate() {
            if s > th || (s == th && eq_left > 0) {
                eq_left -= (s == th) as usize;
                want.extend(b * bs..(b + 1) * bs);
            }
        }
        want.extend(nblk * bs..=rr);
        check(&format!("QSA top-{topb} of {nblk} block selection"), if cells == want { 0.0 } else { 1.0 }, 0.0);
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
