//! Batched prefill: the prompt goes through the model in chunks of up to FLASHQWEN_UBATCH tokens (default 1024).
//! Every projection is a matmul over the chunk (kernels/mm.cu: each weight read once per tile of tokens, int8
//! tensor-core MMAs), the MoE groups the chunk's (token, slot) pairs by expert, and the sequential parts run as scans
//! over the chunk (kernels/batch.cu: the causal convs, the DeltaNet recurrence) or per token in one launch (QSA
//! selection, attention over each token's cells). The recurrent states, KV cache and indexer keys end exactly where
//! the token-by-token step would leave them, so decoding continues from there.

use anyhow::{Result, bail, ensure};
use flashqwen_core::{Config, codecs};
use flashqwen_cuda::{Arg, DevBuf, Gpu};

use super::{AMAX_BLOCKS, Engine, GateUp, Hc, LayerState, Mixer, PleW, f32buf};
use crate::ops::{self, Groups, Mat, Q8};

/// Entries per expert tile of the MoE matmuls for `t` tokens: about the average per expert, so most experts take one
/// tile (their weights read once) without tiles of mostly padding.
fn moe_bn(t: usize, c: &Config) -> usize {
    let avg = t * c.n_expert_used / c.n_expert.max(1);
    if avg <= 6 {
        8
    } else if avg <= 12 {
        16
    } else if avg <= 28 {
        32
    } else {
        64
    }
}
/// Chunks per KV head of the split attention (per token).
const ATTN_NS: usize = 8;

/// Device scratch for a chunk of up to `cap` tokens (row t of each buffer is token t).
pub(super) struct Batch {
    cap: usize,
    tok: DevBuf,
    /// position of the chunk's first token (the kernels add the token's row), and on the host
    pos: DevBuf,
    pos0: std::cell::Cell<usize>,
    x: DevBuf,
    h: DevBuf,
    li: DevBuf,
    /// per token and stream 1 / rms of the mix's norm
    inv: DevBuf,
    inject: DevBuf,
    gate: DevBuf,
    y: DevBuf,
    q8: Q8,
    qkvz: DevBuf,
    ba: DevBuf,
    conv: DevBuf,
    dno: DevBuf,
    qg: DevBuf,
    kin: DevBuf,
    vin: DevBuf,
    qrot: DevBuf,
    att: DevBuf,
    part: DevBuf,
    ml: DevBuf,
    qi: DevBuf,
    kr: DevBuf,
    iscore: DevBuf,
    ld_score: usize,
    cells: DevBuf,
    ld_cells: usize,
    n_cells: DevBuf,
    router: DevBuf,
    ids: DevBuf,
    wts: DevBuf,
    ent: DevBuf,
    tiles: DevBuf,
    n_tiles: DevBuf,
    eg: DevBuf,
    ed: DevBuf,
    e: DevBuf,
    key: DevBuf,
    keyn: DevBuf,
    qn: DevBuf,
    pgate: DevBuf,
    val: DevBuf,
    gv: DevBuf,
    u: DevBuf,
    pconv: DevBuf,
    /// split-K partial sums of the skinny matmuls
    ws: DevBuf,
    /// logits of every token of a chunk (validation), allocated on first use
    logits: Option<DevBuf>,
}

impl Batch {
    fn new(gpu: &Gpu, c: &Config, max_ctx: usize, qkvz_n: usize, cap: usize) -> Result<Self> {
        let (d, hcd, eu, ff) = (c.n_embd, c.hc_dim(), c.n_expert_used, c.n_ff_exp);
        let b = |n: usize| f32buf(gpu, cap * n);
        let ld_score = max_ctx.div_ceil(c.idx_block);
        let ld_cells = c.idx_top_k + c.idx_block;
        // tiles of the narrowest width (the most of them)
        let max_tiles = (cap * eu).div_ceil(8) + c.n_expert.min(cap * eu);
        Ok(Self {
            cap,
            tok: gpu.alloc(cap * 4)?,
            pos: gpu.alloc(4)?,
            pos0: std::cell::Cell::new(0),
            x: b(d)?,
            h: b(hcd)?,
            li: b(c.hc_rank + c.hc)?,
            inv: b(c.hc)?,
            inject: b(c.hc)?,
            gate: b(hcd)?,
            y: b(d)?,
            q8: Q8::new(gpu, cap * hcd.max((eu + 1) * ff).max(c.n_head * c.head_dim).max(c.ssm_value_dim()))?,
            qkvz: b(qkvz_n)?,
            ba: b(2 * c.ssm_v_heads)?,
            conv: b(c.ssm_conv_dim())?,
            dno: b(c.ssm_value_dim())?,
            qg: b(2 * c.n_head * c.head_dim)?,
            kin: b(c.n_head_kv * c.head_dim)?,
            vin: b(c.n_head_kv * c.head_dim)?,
            qrot: b(c.n_head * c.head_dim)?,
            att: b(c.n_head * c.head_dim)?,
            part: b(c.n_head * ATTN_NS * c.head_dim)?,
            ml: b(c.n_head * ATTN_NS * 2)?,
            qi: b(c.idx_n_head * c.idx_head_dim)?,
            kr: b(c.idx_head_dim)?,
            iscore: b(ld_score)?,
            ld_score,
            cells: gpu.alloc(cap * ld_cells * 4)?,
            ld_cells,
            n_cells: gpu.alloc(cap * 4)?,
            router: b(c.n_expert + 1)?,
            ids: gpu.alloc(cap * eu * 4)?,
            wts: b(eu)?,
            ent: gpu.alloc(cap * eu * 4)?,
            tiles: gpu.alloc(max_tiles * 16)?,
            n_tiles: gpu.alloc(4)?,
            eg: b((eu + 1) * 2 * ff)?,
            ed: b((eu + 1) * d)?,
            e: b(d)?,
            key: b(hcd)?,
            keyn: b(hcd)?,
            qn: b(hcd)?,
            pgate: b(c.hc)?,
            val: b(d)?,
            gv: b(hcd)?,
            u: b(hcd)?,
            pconv: b(hcd)?,
            ws: b(hcd)?,
            logits: None,
        })
    }
}

/// The combine still to apply to the streams h before their next use: none, with y the block output in b.y, or
/// with y the unsummed MoE output (b.ed, b.wts, the shared gate in b.router).
#[derive(Clone, Copy, PartialEq)]
enum Pend {
    None,
    Y,
    Moe,
}

/// What a chunk leaves at the end: nothing (more chunks follow), the greedy next token after its last token (the
/// logits in sc.logits, the token in sc.next), or the logits of all its tokens.
#[derive(Clone, Copy, PartialEq)]
enum Out {
    None,
    Last,
    All,
}

fn grid(n: usize) -> (u32, u32) {
    (n.div_ceil(256) as u32, 1)
}

impl Engine {
    /// Tokens per prefill chunk: FLASHQWEN_UBATCH (default 1024; less when the scratch does not fit).
    pub(crate) fn ubatch() -> usize {
        std::env::var("FLASHQWEN_UBATCH").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(1024)
    }

    /// Whether the batched path covers this model's shapes and formats (otherwise prefill steps token by token).
    pub fn batch_ok(&self) -> bool {
        let c = &self.cfg;
        let q_ok = |m: &Mat| !codecs::is_float(m.fmt) && m.k % 128 == 0;
        let g = c.n_head / c.n_head_kv.max(1);
        let attn = c.head_dim == 256 && [1, 2, 4, 8].contains(&g);
        let gu = |g: &GateUp| match g {
            GateUp::Stacked(m) => q_ok(m),
            GateUp::Split(a, b) => q_ok(a) && q_ok(b),
        };
        let layers = self.layers.iter().all(|l| {
            let mix = match &l.mixer {
                Mixer::Delta { out, .. } => !codecs::is_float(out.fmt),
                Mixer::Attn { .. } => attn,
            };
            mix && gu(&l.moe.gate_up) && gu(&l.moe.sh_gate_up) && q_ok(&l.moe.down) && q_ok(&l.moe.sh_down)
        });
        let hc_q = |h: &Hc| q_ok(&h.down) && q_ok(&h.up);
        let hcs = hc_q(&self.hc_out) && self.layers.iter().all(|l| hc_q(&l.hc_attn) && hc_q(&l.hc_ffn));
        // the fused mix: at most 8 streams of up to 2048 values (a multiple of 256), rank a multiple of 32 up to 1024
        let mix = c.hc <= 8 && c.n_embd % 256 == 0 && c.n_embd <= 2048 && c.hc_rank % 32 == 0 && c.hc_rank <= 1024 && c.hc_rank >= c.hc;
        layers && hcs && mix && c.n_expert <= 1024 && !ops::f32_act()
    }

    /// Run the prompt `toks` at the next positions; returns the greedy next token (as `step_greedy` after the last).
    pub fn prefill(&mut self, toks: &[u32]) -> Result<u32> {
        if !self.batch_ok() {
            let mut next = 0;
            for &t in toks {
                next = self.step_greedy(t)?;
            }
            return Ok(next);
        }
        self.prefill_chunks(toks, false)?;
        Ok(self.gpu.read::<i32>(self.sc.next.ptr, 1)?[0] as u32)
    }

    /// Run `toks` at the next positions through the batched path; returns the logits of every token ([n][vocab]).
    pub fn prefill_logits(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        ensure!(self.batch_ok(), "this model's shapes or formats have no batched path");
        self.prefill_chunks(toks, true)
    }

    fn prefill_chunks(&mut self, toks: &[u32], all: bool) -> Result<Vec<f32>> {
        ensure!(!toks.is_empty(), "empty prompt");
        ensure!(self.tokens.len() + toks.len() <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        ensure!(toks.iter().all(|&t| (t as usize) < self.cfg.n_vocab), "token out of range");
        self.staged = None;
        // all logits: chunks of at most 64 tokens bound the logits buffer
        let mut cap = if all { Self::ubatch().min(64) } else { Self::ubatch() }.min(toks.len().max(1));
        if self.batch.as_ref().is_none_or(|b| b.cap < cap) {
            self.batch = None;
            let qkvz_n = self.layers.iter().find_map(|l| if let Mixer::Delta { qkvz, .. } = &l.mixer { Some(qkvz.n) } else { None }).unwrap_or(0);
            // halve the chunk while its scratch does not fit in the free memory
            loop {
                match Batch::new(&self.gpu, &self.cfg, self.max_ctx, qkvz_n, cap) {
                    Ok(b) => break self.batch = Some(b),
                    Err(e) if cap > 16 => {
                        eprintln!("prefill: no room for {cap}-token chunks ({e:#}), trying {}", cap / 2);
                        cap /= 2;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let cap = cap.min(self.batch.as_ref().unwrap().cap);
        let mut logits = Vec::new();
        let n = toks.len();
        for (i, chunk) in toks.chunks(cap).enumerate() {
            let pos0 = self.tokens.len();
            self.tokens.extend_from_slice(chunk);
            let last = (i + 1) * cap >= n;
            let out = if all { Out::All } else if last { Out::Last } else { Out::None };
            self.forward_batch(pos0, chunk, out, &mut logits)?;
        }
        Ok(logits)
    }

    /// One chunk: tokens `toks` at positions pos0.. (already in self.tokens).
    fn forward_batch(&mut self, pos0: usize, toks: &[u32], out: Out, logits: &mut Vec<f32>) -> Result<()> {
        let t = toks.len();
        if out == Out::All && self.batch.as_ref().unwrap().logits.is_none() {
            let cap = self.batch.as_ref().unwrap().cap;
            let buf = f32buf(&self.gpu, cap * self.cfg.n_vocab)?;
            self.batch.as_mut().unwrap().logits = Some(buf);
        }
        let b = self.batch.as_ref().unwrap();
        let c = &self.cfg;
        let (d, hcd) = (c.n_embd, c.hc_dim());
        let ids: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        self.gpu.write(b.tok.ptr, flashqwen_cuda::as_bytes(&ids))?;
        self.gpu.write(b.pos.ptr, &(pos0 as i32).to_le_bytes())?;
        b.pos0.set(pos0);
        ops::gather_rows(&self.gpu, &self.embd, b.tok.ptr, t, b.x.ptr)?;
        self.launch("fq_hc_init_b", grid(t * hcd), 256, &[(&b.x).into(), (&b.h).into(), Arg::I32(d as i32), Arg::I32(c.hc as i32), Arg::I32((t * hcd) as i32)])?;
        let split = self.split_layer();
        let mut pend = Pend::None;
        for l in 0..split {
            pend = self.layer_b(b, l, t, pend)?;
        }
        // the engram rows, gathered on the CPU while the GPU runs the layers before
        if c.ple.is_some() && split < c.n_layer {
            let mut e = Vec::with_capacity(t * d);
            for p in pos0..pos0 + t {
                e.extend(self.engram_rows(p)?);
            }
            self.gpu.write(b.e.ptr, flashqwen_cuda::as_bytes(&e))?;
        }
        for l in split..c.n_layer {
            pend = self.layer_b(b, l, t, pend)?;
        }
        let s = &self.sc;
        match out {
            Out::None => {}
            Out::Last => {
                // the last token's streams only (the others are not needed past the chunk)
                self.hc_mix_b(b, &self.hc_out, t, t - 1, 1, pend)?;
                self.mv(&self.output, b.x.ptr, s.logits.ptr)?;
                self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.logits).into(), Arg::I32(c.n_vocab as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
                self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), (&s.next).into(), Arg::Ptr(0), Arg::Ptr(0)])?;
            }
            Out::All => {
                self.hc_mix_b(b, &self.hc_out, t, 0, t, pend)?;
                let lg = b.logits.as_ref().unwrap();
                ops::mm_q(&self.gpu, &self.output, c.n_vocab, b.q8.xq.ptr, b.q8.xd.ptr, lg.ptr, c.n_vocab, t, None, Some(&b.ws))?;
                logits.extend(self.gpu.read_f32(lg.ptr, t * c.n_vocab)?);
            }
        }
        Ok(())
    }

    /// Layer l of the chunk after the pending combine `pend`; returns the one pending after it (the MoE's, unsummed).
    fn layer_b(&self, b: &Batch, l: usize, t: usize, mut pend: Pend) -> Result<Pend> {
        let layer = &self.layers[l];
        if let Some(w) = &layer.ple {
            self.gpu.set_tag("ple/");
            self.combine_b(b, t, pend)?;
            pend = Pend::None;
            self.ple_b(b, w, t)?;
        }
        self.gpu.set_tag("hc/");
        self.hc_mix_b(b, &layer.hc_attn, t, 0, t, pend)?;
        if self.cfg.is_recurrent[l] {
            self.gpu.set_tag("delta/");
            self.deltanet_b(b, l, t)?;
        } else {
            self.gpu.set_tag("attn/");
            self.attention_b(b, l, t)?;
        }
        self.gpu.set_tag("hc/");
        self.hc_mix_b(b, &layer.hc_ffn, t, 0, t, Pend::Y)?;
        self.gpu.set_tag("moe/");
        self.moe_b(b, l, t)?;
        self.gpu.set_tag("");
        Ok(Pend::Moe)
    }

    /// Apply the pending combine to every token's streams (h += y * 2 sigmoid(inject), y summed first for the MoE).
    fn combine_b(&self, b: &Batch, t: usize, pend: Pend) -> Result<()> {
        let c = &self.cfg;
        if pend == Pend::Moe {
            let (d, eu) = (c.n_embd, c.n_expert_used);
            let n = t * d;
            self.launch(
                "fq_moe_sum_b",
                grid(n),
                256,
                &[
                    (&b.ed).into(),
                    (&b.wts).into(),
                    Arg::Ptr(b.ed.at(t * eu * d * 4)),
                    (&b.router).into(),
                    Arg::I32((c.n_expert + 1) as i32),
                    Arg::I32(c.n_expert as i32),
                    (&b.y).into(),
                    Arg::I32(d as i32),
                    Arg::I32(eu as i32),
                    Arg::I32(n as i32),
                ],
            )?;
        }
        if pend == Pend::None {
            return Ok(());
        }
        let n = t * c.hc_dim();
        self.launch("fq_hc_post_b", grid(n), 256, &[(&b.h).into(), (&b.y).into(), (&b.inject).into(), Arg::I32(c.n_embd as i32), Arg::I32(c.hc as i32), Arg::I32(n as i32)])
    }

    /// Several matrices reading the same x: quantized once (`x` f32 rows of k values; with `quantized` its q8_1
    /// form is already in the scratch).
    fn mm_shared_b(&self, b: &Batch, x: u64, k: usize, t: usize, outs: &[(&Mat, u64, usize)]) -> Result<()> {
        self.mm_shared_q(b, x, k, t, outs, false)
    }

    fn mm_shared_q(&self, b: &Batch, x: u64, k: usize, t: usize, outs: &[(&Mat, u64, usize)], quantized: bool) -> Result<()> {
        if !quantized && outs.iter().any(|(w, ..)| !codecs::is_float(w.fmt)) {
            b.q8.quantize(&self.gpu, x, t * k)?;
        }
        for &(w, y, ldy) in outs {
            if codecs::is_float(w.fmt) {
                ops::mm_f(&self.gpu, w, x, k, y, ldy, t, Some(&b.ws))?;
            } else {
                ops::mm_q(&self.gpu, w, w.n, b.q8.xq.ptr, b.q8.xd.ptr, y, ldy, t, None, Some(&b.ws))?;
            }
        }
        Ok(())
    }

    fn rms_b(&self, x: u64, w: u64, y: u64, groups: usize, wg: usize) -> Result<()> {
        let c = &self.cfg;
        self.launch("fq_rms_b", (groups as u32, 1), 256, &[Arg::Ptr(x), Arg::Ptr(w), Arg::Ptr(y), Arg::I32(c.n_embd as i32), Arg::I32(wg as i32), Arg::F32(c.rms_eps)])
    }

    /// The hyper-connection mix of the `n` tokens from row `r0` of a chunk of `t` (their streams in b.h) after the
    /// pending combine: block inputs into b.x rows 0.. (f32, and q8_1 in the scratch), inject weights into b.inject.
    fn hc_mix_b(&self, b: &Batch, hc: &Hc, t: usize, r0: usize, n: usize, pend: Pend) -> Result<()> {
        let c = &self.cfg;
        let (d, hcn, r, nr, eu) = (c.n_embd, c.hc, c.hc_rank, hc.down.n, c.n_expert_used);
        let f = |buf: &DevBuf, per: usize| buf.at(r0 * per * 4);
        let (y, ed) = match pend {
            Pend::None => (0, 0),
            Pend::Y => (f(&b.y, d), 0),
            Pend::Moe => (0, f(&b.ed, eu * d)),
        };
        let lr = c.n_expert + 1;
        self.launch(
            "fq_hc_norm_b",
            (n as u32, 1),
            256,
            &[
                Arg::Ptr(f(&b.h, hcn * d)),
                Arg::Ptr(y),
                Arg::Ptr(f(&b.inject, hcn)),
                Arg::Ptr(ed),
                Arg::Ptr(f(&b.wts, eu)),
                Arg::Ptr(b.ed.at((t * eu + r0) * d * 4)),
                Arg::Ptr(f(&b.router, lr)),
                Arg::I32(lr as i32),
                Arg::I32(c.n_expert as i32),
                Arg::I32(eu as i32),
                Arg::Ptr(hc.norm),
                (&b.q8.xq).into(),
                (&b.q8.xd).into(),
                (&b.inv).into(),
                Arg::I32(d as i32),
                Arg::I32(hcn as i32),
                Arg::F32(c.rms_eps),
            ],
        )?;
        let (xq, xd) = (b.q8.xq.ptr, b.q8.xd.ptr);
        ops::mm_q(&self.gpu, &hc.down, nr, xq, xd, b.li.ptr, nr, n, None, Some(&b.ws))?;
        let inj = if hc.has_inject { b.inject.ptr } else { 0 };
        self.launch("fq_hc_lo_q_b", (n as u32, 1), r as u32, &[(&b.li).into(), Arg::I32(nr as i32), Arg::I32(r as i32), Arg::I32(hcn as i32), Arg::Ptr(xq), Arg::Ptr(xd), Arg::Ptr(inj)])?;
        ops::mm_q(&self.gpu, &hc.up, hc.up.n, xq, xd, b.gate.ptr, hc.up.n, n, None, Some(&b.ws))?;
        self.launch(
            "fq_hc_pre_q_b",
            ((d / 256) as u32, n as u32),
            256,
            &[Arg::Ptr(f(&b.h, hcn * d)), (&b.inv).into(), Arg::Ptr(hc.norm), (&b.gate).into(), (&b.x).into(), Arg::Ptr(xq), Arg::Ptr(xd), Arg::I32(d as i32), Arg::I32(hcn as i32)],
        )
    }

    fn ple_b(&self, b: &Batch, w: &PleW, t: usize) -> Result<()> {
        let c = &self.cfg;
        let p = c.ple.as_ref().unwrap();
        let (d, hcn, hcd) = (c.n_embd, c.hc, c.hc_dim());
        self.mm_shared_b(b, b.e.ptr, d, t, &[(&w.key, b.key.ptr, w.key.n), (&w.value, b.val.ptr, w.value.n)])?;
        self.rms_b(b.key.ptr, w.norm_key, b.keyn.ptr, t * hcn, hcn)?;
        self.rms_b(b.h.ptr, w.norm_query, b.qn.ptr, t * hcn, hcn)?;
        self.launch("fq_ple_gate", ((t * hcn) as u32, 1), 256, &[(&b.keyn).into(), (&b.qn).into(), (&b.pgate).into(), Arg::I32(d as i32)])?;
        let n = t * hcd;
        self.launch("fq_ple_gv_b", grid(n), 256, &[(&b.val).into(), (&b.pgate).into(), (&b.gv).into(), Arg::I32(d as i32), Arg::I32(hcn as i32), Arg::I32(n as i32)])?;
        self.rms_b(b.gv.ptr, w.norm_conv, b.u.ptr, t * hcn, hcn)?;
        let st = self.ple_state.as_ref().unwrap();
        self.conv_b(b.u.ptr, hcd, st.ptr, w.conv, b.pconv.ptr, hcd, p.conv_kernel, p.ngram, t)?;
        self.launch("fq_add2", grid(n), 256, &[(&b.h).into(), (&b.gv).into(), (&b.pconv).into(), Arg::I32(n as i32)])
    }

    /// The causal conv (kernel k, dilation dil) of `t` tokens over the first `c` values of the rows of `x` (rows ld_in
    /// apart) into y [t][c], then the state moved on.
    #[allow(clippy::too_many_arguments)]
    fn conv_b(&self, x: u64, ld_in: usize, state: u64, w: u64, y: u64, c: usize, k: usize, dil: usize, t: usize) -> Result<()> {
        let (ci, ki, di) = (Arg::I32(c as i32), Arg::I32(k as i32), Arg::I32(dil as i32));
        self.launch("fq_conv_b", (c.div_ceil(256) as u32, t as u32), 256, &[Arg::Ptr(x), Arg::I32(ld_in as i32), Arg::Ptr(state), Arg::Ptr(w), Arg::Ptr(y), ci, ci, ki, di])?;
        self.launch("fq_conv_state", grid(c), 256, &[Arg::Ptr(x), Arg::I32(ld_in as i32), Arg::Ptr(state), ci, ki, di, Arg::I32(t as i32)])
    }

    fn deltanet_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Delta { qkvz, ba, conv, dt_bias, ssm_a, norm, out } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Delta { conv: cst, s: sst } = &self.states[l] else { unreachable!() };
        let (cd, nk, nv) = (c.ssm_conv_dim(), c.ssm_k_heads, c.ssm_v_heads);
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(qkvz, b.qkvz.ptr, qkvz.n), (ba, b.ba.ptr, ba.n)], true)?;
        self.conv_b(b.qkvz.ptr, qkvz.n, cst.ptr, *conv, b.conv.ptr, cd, c.ssm_conv, 1, t)?;
        self.launch("fq_l2norm_qk_b", ((2 * nk) as u32, t as u32), 128, &[(&b.conv).into(), Arg::I32(cd as i32), Arg::I32(nk as i32), Arg::F32(c.rms_eps)])?;
        self.launch(
            "fq_deltanet_seq",
            (nv as u32, 4),
            128,
            &[
                (&b.conv).into(),
                Arg::I32(cd as i32),
                (&b.ba).into(),
                Arg::I32(ba.n as i32),
                Arg::Ptr(*dt_bias),
                Arg::Ptr(*ssm_a),
                sst.into(),
                (&b.dno).into(),
                Arg::I32(nk as i32),
                Arg::I32(nv as i32),
                Arg::I32(t as i32),
            ],
        )?;
        self.launch(
            "fq_dn_out_q8_b",
            (nv as u32, t as u32),
            128,
            &[(&b.dno).into(), Arg::Ptr(b.qkvz.at(cd * 4)), Arg::I32(qkvz.n as i32), Arg::Ptr(*norm), (&b.q8.xq).into(), (&b.q8.xd).into(), Arg::F32(c.rms_eps)],
        )?;
        ops::mm_q(&self.gpu, out, out.n, b.q8.xq.ptr, b.q8.xd.ptr, b.y.ptr, c.n_embd, t, None, Some(&b.ws))
    }

    fn attention_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Attn { q, k, v, q_norm, k_norm, out, idx_k, idx_k_norm, .. } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Attn { k: kc, v: vc, kraw, kpool } = &self.states[l] else { unreachable!() };
        let (hdi, bs, hd) = (c.idx_head_dim, c.idx_block, c.head_dim);
        // (the indexer queries only where cells are selected, select_b)
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(q, b.qg.ptr, q.n), (k, b.kin.ptr, k.n), (v, b.vin.ptr, v.n), (idx_k, b.kr.ptr, idx_k.n)], true)?;
        let pos = Arg::Ptr(b.pos.ptr);
        let rope = [Arg::I32(c.n_rot as i32), Arg::Ptr(self.rope_freq.ptr), Arg::F32(c.rms_eps)];
        // pool the indexer key blocks the chunk completes, then keep its last keys in the ring
        let a = [(&b.kr).into(), kraw.into(), Arg::Ptr(*idx_k_norm), kpool.into(), pos, Arg::I32(t as i32), Arg::I32(bs as i32), Arg::I32(hdi as i32)];
        self.gpu.launch3("fq_idx_pool_b", ((t / bs + 1) as u32, 1, 1), hdi as u32, (hdi * 4) as u32, &[&a[..], &rope[..]].concat())?;
        self.launch("fq_idx_store_b", (t as u32, 1), hdi as u32, &[(&b.kr).into(), kraw.into(), pos, Arg::I32(t as i32), Arg::I32(bs as i32), Arg::I32(hdi as i32)])?;
        let (kf, vf) = (Arg::I32(self.kv.0.id()), Arg::I32(self.kv.1.id()));
        // Every token below the indexer's top-k attends to its whole prefix (fq_qsa_select): then no selection and
        // the tensor-core kernel (sm_80 on)
        let g = c.n_head / c.n_head_kv;
        let cells = b.pos0.get() + t;
        let dense = cells / bs <= c.idx_top_k / bs
            && self.gpu.info.compute_capability.0 >= 8
            && hd == 256
            && [1, 2, 4, 8].contains(&g)
            && std::env::var_os("FLASHQWEN_NO_FATTN").is_none();
        if !dense {
            self.select_b(b, l, t)?;
        }
        self.gpu.launch3(
            "fq_attn_prep_b",
            ((c.n_head + c.n_head_kv) as u32, t as u32, 1),
            hd as u32,
            (hd * 4) as u32,
            &[
                (&b.qg).into(),
                (&b.kin).into(),
                (&b.vin).into(),
                Arg::Ptr(*q_norm),
                Arg::Ptr(*k_norm),
                (&b.qrot).into(),
                kc.into(),
                vc.into(),
                kf,
                vf,
                pos,
                Arg::I32(c.n_head as i32),
                Arg::I32(c.n_head_kv as i32),
                Arg::I32(hd as i32),
                Arg::I32(c.n_rot as i32),
                Arg::Ptr(self.rope_freq.ptr),
                Arg::F32(c.rms_eps),
            ],
        )?;
        let scale = 1.0 / (hd as f32).sqrt();
        if dense {
            // cell chunks: at most ATTN_NS (the partials' room), at least 128 cells
            let ch = cells.div_ceil(ATTN_NS).next_multiple_of(16).max(128);
            let rows = 64 / g;
            self.gpu.launch3(
                &format!("fq_attn_pf_{g}"),
                (t.div_ceil(rows) as u32, c.n_head_kv as u32, cells.div_ceil(ch) as u32),
                128,
                0,
                &[
                    (&b.qrot).into(),
                    kc.into(),
                    vc.into(),
                    kf,
                    vf,
                    pos,
                    (&b.part).into(),
                    (&b.ml).into(),
                    Arg::I32(t as i32),
                    Arg::I32(c.n_head_kv as i32),
                    Arg::I32(ATTN_NS as i32),
                    Arg::I32(ch as i32),
                    Arg::F32(scale),
                ],
            )?;
            self.launch(
                "fq_attn_pf_combine",
                (c.n_head as u32, t as u32),
                hd as u32,
                &[(&b.part).into(), (&b.ml).into(), (&b.qg).into(), (&b.att).into(), pos, Arg::I32(c.n_head as i32), Arg::I32(ATTN_NS as i32), Arg::I32(ch as i32), Arg::I32(hd as i32)],
            )?;
            return self.mm_shared_b(b, b.att.ptr, out.k, t, &[(out, b.y.ptr, c.n_embd)]);
        }
        if hd != 256 || ![1, 2, 4, 8].contains(&g) {
            bail!("batched attention: head size {hd} with {g} query heads per KV head");
        }
        self.gpu.launch3(
            &format!("fq_attn_split_{g}"),
            (c.n_head_kv as u32, ATTN_NS as u32, t as u32),
            256,
            0,
            &[
                (&b.qrot).into(),
                kc.into(),
                vc.into(),
                kf,
                vf,
                (&b.cells).into(),
                (&b.n_cells).into(),
                (&b.part).into(),
                (&b.ml).into(),
                Arg::I32(0),
                Arg::I32(c.n_head_kv as i32),
                Arg::F32(scale),
                Arg::I32(b.ld_cells as i32),
            ],
        )?;
        self.launch(
            "fq_attn_combine",
            (c.n_head as u32, t as u32),
            hd as u32,
            &[
                (&b.part).into(),
                (&b.ml).into(),
                (&b.qg).into(),
                (&b.att).into(),
                Arg::I32(c.n_head as i32),
                Arg::I32(c.n_head_kv as i32),
                Arg::I32(ATTN_NS as i32),
                Arg::I32(hd as i32),
                (&b.cells).into(),
                (&b.n_cells).into(),
                Arg::I32(0),
                Arg::I32(b.ld_cells as i32),
            ],
        )?;
        self.mm_shared_b(b, b.att.ptr, out.k, t, &[(out, b.y.ptr, c.n_embd)])
    }

    /// The QSA cell selection of the chunk's tokens (indexer queries, block scores, top-k) into b.cells / b.n_cells.
    fn select_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Attn { idx_q, idx_q_norm, .. } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Attn { kpool, .. } = &self.states[l] else { unreachable!() };
        let (hdi, bs) = (c.idx_head_dim, c.idx_block);
        let pos = Arg::Ptr(b.pos.ptr);
        let rope = [Arg::I32(c.n_rot as i32), Arg::Ptr(self.rope_freq.ptr), Arg::F32(c.rms_eps)];
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(idx_q, b.qi.ptr, idx_q.n)], true)?;
        let a = [(&b.qi).into(), Arg::Ptr(*idx_q_norm), (&b.qi).into(), Arg::I32(hdi as i32), pos];
        self.gpu.launch3("fq_norm_rope_b", (c.idx_n_head as u32, t as u32, 1), hdi as u32, (hdi * 4) as u32, &[&a[..], &rope[..]].concat())?;
        self.launch(
            "fq_idx_score_b",
            ((self.max_ctx / bs).div_ceil(8).max(1) as u32, t as u32),
            256,
            &[
                (&b.qi).into(),
                kpool.into(),
                (&b.iscore).into(),
                pos,
                Arg::I32(bs as i32),
                Arg::I32(c.idx_n_head as i32),
                Arg::I32(hdi as i32),
                Arg::F32(1.0 / (hdi as f32).sqrt()),
                Arg::I32(b.ld_score as i32),
            ],
        )?;
        self.launch(
            "fq_qsa_select_b",
            (t as u32, 1),
            1024,
            &[(&b.iscore).into(), Arg::I32(b.ld_score as i32), pos, Arg::I32((c.idx_top_k / bs) as i32), Arg::I32(bs as i32), (&b.cells).into(), Arg::I32(b.ld_cells as i32), (&b.n_cells).into()],
        )
    }

    fn moe_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let m = &self.layers[l].moe;
        let (d, ff, eu) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let r = &m.router;
        ops::mm_f(&self.gpu, r, b.x.ptr, d, b.router.ptr, r.n, t, Some(&b.ws))?;
        self.launch("fq_moe_route_b", (t as u32, 1), 32, &[(&b.router).into(), Arg::I32(r.n as i32), (&b.ids).into(), (&b.wts).into(), Arg::I32(c.n_expert as i32), Arg::I32(eu as i32)])?;
        let bn = moe_bn(t, c);
        self.launch(
            "fq_moe_group",
            (1, 1),
            1024,
            &[(&b.ids).into(), Arg::I32((t * eu) as i32), Arg::I32(c.n_expert as i32), Arg::I32(bn as i32), (&b.ent).into(), (&b.tiles).into(), (&b.n_tiles).into()],
        )?;
        let grp = Groups { ent: b.ent.ptr, tiles: b.tiles.ptr, n_tiles: b.n_tiles.ptr, max_tiles: (t * eu).div_ceil(bn) + c.n_expert.min(t * eu), bn };
        // x in q8_1 from the mix
        let (xq, xd) = (b.q8.xq.ptr, b.q8.xd.ptr);
        // gate | up: routed entry e (token e / eu, slot e % eu) into eg row e, the shared expert of token i into row
        // t eu + i
        let sh = b.eg.at(t * eu * 2 * ff * 4);
        match &m.gate_up {
            GateUp::Stacked(w) => ops::mm_q(&self.gpu, w, 2 * ff, xq, xd, b.eg.ptr, 2 * ff, t, Some((&grp, eu)), None)?,
            GateUp::Split(g, u) => {
                ops::mm_q(&self.gpu, g, ff, xq, xd, b.eg.ptr, 2 * ff, t, Some((&grp, eu)), None)?;
                ops::mm_q(&self.gpu, u, ff, xq, xd, b.eg.at(ff * 4), 2 * ff, t, Some((&grp, eu)), None)?;
            }
        }
        match &m.sh_gate_up {
            GateUp::Stacked(w) => ops::mm_q(&self.gpu, w, 2 * ff, xq, xd, sh, 2 * ff, t, None, Some(&b.ws))?,
            GateUp::Split(g, u) => {
                ops::mm_q(&self.gpu, g, ff, xq, xd, sh, 2 * ff, t, None, Some(&b.ws))?;
                ops::mm_q(&self.gpu, u, ff, xq, xd, sh + (ff * 4) as u64, 2 * ff, t, None, Some(&b.ws))?;
            }
        }
        let rows = t * eu + t;
        self.launch("fq_swiglu_q8", grid(rows * ff), 256, &[(&b.eg).into(), (&b.q8.xq).into(), (&b.q8.xd).into(), Arg::I32(rows as i32), Arg::I32(ff as i32)])?;
        ops::mm_q(&self.gpu, &m.down, d, xq, xd, b.ed.ptr, d, t, Some((&grp, 1)), None)?;
        let sd = b.ed.at(t * eu * d * 4);
        // the sum over the slots and the shared expert is left to the next mix (Pend::Moe)
        ops::mm_q(&self.gpu, &m.sh_down, d, xq + (t * eu * ff) as u64, xd + (t * eu * ff / 32 * 4) as u64, sd, d, t, None, Some(&b.ws))
    }
}
