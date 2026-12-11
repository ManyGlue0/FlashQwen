//! Batched prefill: the prompt goes through the model in chunks of up to FLASHQWEN_UBATCH tokens (default 1024).
//! Every projection is a matmul over the chunk (kernels/mm.cu: each weight read once per tile of tokens, int8
//! tensor-core MMAs), the MoE groups the chunk's (token, slot) pairs by expert, and the sequential parts run as scans
//! over the chunk (kernels/batch.cu: the causal convs, the DeltaNet recurrence) or per token in one launch (QSA
//! selection, attention over each token's cells). The recurrent states, KV cache and indexer keys end exactly where
//! the token-by-token step would leave them, so decoding continues from there.

use anyhow::{Result, bail, ensure};
use flashqwen_core::{Config, codecs};
use flashqwen_cuda::cudarc::driver::CudaGraph;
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
    pub(super) tok: DevBuf,
    /// position of the chunk's first token (the kernels add the token's row), and on the host
    pub(super) pos: DevBuf,
    pub(crate) pos0: std::cell::Cell<usize>,
    x: DevBuf,
    h: DevBuf,
    li: DevBuf,
    /// per token and stream 1 / rms of the mix's norm
    inv: DevBuf,
    inject: DevBuf,
    gate: DevBuf,
    y: DevBuf,
    pub(super) q8: Q8,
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
    pub(super) ids: DevBuf,
    wts: DevBuf,
    ent: DevBuf,
    tiles: DevBuf,
    n_tiles: DevBuf,
    pub(super) eg: DevBuf,
    pub(super) ed: DevBuf,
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
    pub(super) ws: DevBuf,
    /// logits of every token of a chunk (validation), allocated on first use
    logits: Option<DevBuf>,
    /// the MTP head's input rows ([cap][HC][2 D]; one float without the head)
    xin: DevBuf,
    /// a speculative verify pass: logits of its tokens (allocated on first use) and the greedy token after each
    pub(super) vlogits: Option<DevBuf>,
    /// speculative sampling (verify_sampled), i32: drafts, penalty pair counts, tokens, accepted (VERIFY_MAX each),
    /// then each row's penalty pairs (2 MAX_PENALIZED)
    vsamp: Option<DevBuf>,
    pub(super) vnext: DevBuf,
    /// a short pass (speculative decoding): attention always through the cell selection, whose launches do not
    /// depend on the position, so the pass can be a CUDA graph
    pub(crate) short: std::cell::Cell<bool>,
    /// a verify pass: the recurrent state after each token also goes to the rollback slots
    slotting: std::cell::Cell<bool>,
    /// a pass of parallel streams: row i is the next token of stream / position par.rt[i] (par.rs)
    pub(crate) par: std::cell::Cell<bool>,
    /// the CUDA graphs of the short passes by (kind, tokens): the part before the engram and the rest
    pub(super) graphs: std::cell::RefCell<std::collections::HashMap<(Kind, usize), (CudaGraph, Option<CudaGraph>)>>,
    /// the region the mixers' and the engram's buffers share (views above)
    _mix: DevBuf,
}

/// The recurrent state after each of the first `ns` tokens of a verify pass, so a speculative rollback is a copy:
/// per trunk layer the DeltaNet state and conv slots, or the indexer key ring slots; the engram conv's.
pub(super) struct Slots {
    ns: usize,
    layer: Vec<(DevBuf, Option<DevBuf>)>,
    ple: Option<DevBuf>,
}

/// The short passes captured as graphs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kind {
    Verify,
    Rerun,
    MtpRows,
    MtpStep,
    /// the drafts of a speculative pass after the head's rows, chained on the GPU (Engine::draft_chain)
    Draft,
    /// a rollback's copies (by the tokens kept)
    Keep,
    /// a decode step of parallel streams (par.rs), by rows
    Par,
}

/// Most tokens of a speculative verify pass (the next token and up to 7 drafts).
pub(super) const VERIFY_MAX: usize = 8;

/// The rows of a prompt chunk whose indexer block scores are held at once: a slice of 128 rows takes 128 floats per
/// 4 positions of context (a 1,024-token chunk at once took 1 KB per position, 256 MiB at 256K).
pub(crate) const SCORE_ROWS: usize = 128;
const _: () = assert!(SCORE_ROWS >= VERIFY_MAX);

impl Batch {
    fn new(gpu: &Gpu, c: &Config, max_ctx: usize, qkvz_n: usize, cap: usize, mtp: bool) -> Result<Self> {
        let (d, hcd, eu, ff) = (c.n_embd, c.hc_dim(), c.n_expert_used, c.n_ff_exp);
        let b = |n: usize| f32buf(gpu, cap * n);
        let ld_score = max_ctx.div_ceil(c.idx_block);
        let ld_cells = c.idx_top_k + c.idx_block;
        // tiles of the narrowest width (the most of them)
        let max_tiles = (cap * eu).div_ceil(8) + c.n_expert.min(cap * eu);
        // Buffers that are never live at once share one region: a layer's DeltaNet mixer, its attention mixer
        // (with the cell selection) and the engram; each lasts one call of layer_b's (deltanet_b, attention_b,
        // ple_b), and what passes between them is in x, y, h and the pending combine. Sizes in 4-byte values per row.
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let groups: [&[usize]; 3] = [
            &[qkvz_n, 2 * c.ssm_v_heads, c.ssm_conv_dim(), c.ssm_value_dim()],
            &[2 * nh * hd, nkv * hd, nkv * hd, nh * hd, nh * hd, nh * ATTN_NS * hd, nh * ATTN_NS * 2, c.idx_n_head * c.idx_head_dim, c.idx_head_dim, ld_cells, 1],
            &[hcd, hcd, hcd, c.hc, d, hcd, hcd, hcd],
        ];
        let layout = |sizes: &[usize]| -> (Vec<(usize, usize)>, usize) {
            let mut off = 0;
            let v = sizes.iter().map(|&n| { let r = (off, cap * n * 4); off += (cap * n * 4).next_multiple_of(256); r }).collect();
            (v, off)
        };
        let lays: Vec<_> = groups.iter().map(|g| layout(g)).collect();
        let mix = gpu.alloc(lays.iter().map(|l| l.1).max().unwrap())?;
        let v = |g: usize, i: usize| { let (o, n) = lays[g].0[i]; mix.view(o, n) };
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
            q8: Q8::new(gpu, cap * hcd.max((eu + 1) * ff).max(c.n_head * c.head_dim).max(c.ssm_value_dim()).max(if mtp { 2 * hcd } else { 0 }))?,
            qkvz: v(0, 0),
            ba: v(0, 1),
            conv: v(0, 2),
            dno: v(0, 3),
            qg: v(1, 0),
            kin: v(1, 1),
            vin: v(1, 2),
            qrot: v(1, 3),
            att: v(1, 4),
            part: v(1, 5),
            ml: v(1, 6),
            qi: v(1, 7),
            kr: v(1, 8),
            // the block scores of SCORE_ROWS rows (parallel streams and short passes take at most VERIFY_MAX)
            iscore: f32buf(gpu, cap.min(SCORE_ROWS) * ld_score)?,
            ld_score,
            cells: v(1, 9),
            ld_cells,
            n_cells: v(1, 10),
            router: b(c.n_expert + 1)?,
            ids: gpu.alloc(cap * eu * 4)?,
            wts: b(eu)?,
            ent: gpu.alloc(cap * eu * 4)?,
            tiles: gpu.alloc(max_tiles * 16)?,
            n_tiles: gpu.alloc(4)?,
            eg: b((eu + 1) * 2 * ff)?,
            ed: b((eu + 1) * d)?,
            e: b(d)?,
            key: v(2, 0),
            keyn: v(2, 1),
            qn: v(2, 2),
            pgate: v(2, 3),
            val: v(2, 4),
            gv: v(2, 5),
            u: v(2, 6),
            pconv: v(2, 7),
            ws: b(hcd)?,
            logits: None,
            xin: if mtp { b(2 * hcd)? } else { f32buf(gpu, 1)? },
            vlogits: None,
            vsamp: None,
            vnext: gpu.alloc(VERIFY_MAX * 4)?,
            short: std::cell::Cell::new(false),
            slotting: std::cell::Cell::new(false),
            par: std::cell::Cell::new(false),
            graphs: Default::default(),
            _mix: mix,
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
    /// a speculative verify pass: every token's logits and greedy next token (b.vlogits, b.vnext)
    Verify,
}

fn grid(n: usize) -> (u32, u32) {
    (n.div_ceil(256) as u32, 1)
}

impl Engine {
    /// Tokens per prefill chunk: FLASHQWEN_UBATCH, else 1024 (512 when the load chose smaller chunks to keep the
    /// model on the GPU; less when the scratch does not fit).
    pub(crate) fn ubatch() -> usize {
        Self::ubatch_env().unwrap_or_else(|| match super::SMALL_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) {
            true => 512,
            false => 1024,
        })
    }

    pub(super) fn ubatch_env() -> Option<usize> {
        std::env::var("FLASHQWEN_UBATCH").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0)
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
            ensure!(self.inject.borrow().is_empty(), "images need the batched prefill, which this model's shapes or formats do not have");
            let mut next = 0;
            for &t in toks {
                next = self.step_greedy(t)?;
            }
            return Ok(next);
        }
        self.prefill_chunks(toks, false)?;
        Ok(self.read_next()?)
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
        let cap = if all { Self::ubatch().min(64) } else { Self::ubatch() }.min(toks.len().max(1));
        let cap = self.ensure_batch(cap)?;
        let mut logits = Vec::new();
        let n = toks.len();
        let mtp = self.mtp.is_some() && !all;
        for (i, chunk) in toks.chunks(cap).enumerate() {
            let pos0 = self.tokens.len();
            self.tokens.extend_from_slice(chunk);
            let last = (i + 1) * cap >= n;
            let out = if all { Out::All } else if last { Out::Last } else { Out::None };
            self.offload_more(!last && n - (i + 1) * cap > crate::cpu_moe::cpu_rows());
            self.forward_batch(pos0, chunk, out, &mut logits, mtp)?;
            if mtp {
                // the head's rows of the chunk (same tokens and positions; residuals one row back, the previous
                // chunk's last first), then the chunk's last residual waits for the next token
                self.mtp_b(chunk.len(), false)?;
                let (hin, hb) = (self.mtp_h.as_ref().unwrap(), self.cfg.hc_dim() * 4);
                self.gpu.copy(hin.ptr, hin.at(chunk.len() * hb), hb)?;
            }
        }
        Ok(logits)
    }

    /// Allocate the chunk scratch for `cap` tokens when the current one is smaller (halving while it does not
    /// fit); returns the chunk size it takes.
    pub(super) fn ensure_batch(&mut self, cap: usize) -> Result<usize> {
        let mut cap = cap;
        let mtp = self.mtp.is_some();
        if self.batch.as_ref().is_none_or(|b| b.cap < cap) {
            self.batch = None;
            let qkvz_n = self.layers.iter().find_map(|l| if let Mixer::Delta { qkvz, .. } = &l.mixer { Some(qkvz.n) } else { None }).unwrap_or(0);
            // halve the chunk while its scratch does not fit in the free memory
            loop {
                match Batch::new(&self.gpu, &self.cfg, self.max_ctx, qkvz_n, cap, mtp) {
                    Ok(b) => break self.batch = Some(b),
                    Err(e) if cap > 16 => {
                        eprintln!("prefill: no room for {cap}-token chunks ({e:#}), trying {}", cap / 2);
                        cap /= 2;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(cap.min(self.batch.as_ref().unwrap().cap))
    }

    /// One chunk: tokens `toks` at positions pos0.. (already in self.tokens). `keep_h` (with the MTP head loaded):
    /// every token's final residual to mtp_h, from row 1 (a prompt chunk; row 0 holds the residual before it) or
    /// from row 0 (a verify pass).
    fn forward_batch(&mut self, pos0: usize, toks: &[u32], out: Out, logits: &mut Vec<f32>, keep_h: bool) -> Result<()> {
        self.forward_batch_k(pos0, toks, out, logits, keep_h, None)
    }

    /// forward_batch; `kind`: a short pass, through its CUDA graphs (captured on first use) unless running eagerly.
    fn forward_batch_k(&mut self, pos0: usize, toks: &[u32], out: Out, logits: &mut Vec<f32>, keep_h: bool, kind: Option<Kind>) -> Result<()> {
        let t = toks.len();
        if out == Out::Verify && self.batch.as_ref().unwrap().vlogits.is_none() {
            let buf = f32buf(&self.gpu, VERIFY_MAX * self.cfg.n_vocab)?;
            self.batch.as_mut().unwrap().vlogits = Some(buf);
        }
        if out == Out::All && self.batch.as_ref().unwrap().logits.is_none() {
            let cap = self.batch.as_ref().unwrap().cap;
            let buf = f32buf(&self.gpu, cap * self.cfg.n_vocab)?;
            self.batch.as_mut().unwrap().logits = Some(buf);
        }
        let b = self.batch.as_ref().unwrap();
        let ids: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        self.gpu.write(b.tok.ptr, flashqwen_cuda::as_bytes(&ids))?;
        self.gpu.write(b.pos.ptr, &(pos0 as i32).to_le_bytes())?;
        b.pos0.set(pos0);
        b.short.set(kind.is_some());
        let r = self.forward_batch_run(pos0, t, out, keep_h, kind);
        b.short.set(false);
        r?;
        if out == Out::All {
            let lg = b.logits.as_ref().unwrap();
            logits.extend(self.gpu.read_f32(lg.ptr, t * self.cfg.n_vocab)?);
        }
        Ok(())
    }

    /// Whether short passes run as CUDA graphs (not when tracing, profiling or eager).
    fn pass_graphs(&self) -> bool {
        !(self.eager || self.trace.is_some() || self.gpu.profiling())
    }

    fn forward_batch_run(&self, pos0: usize, t: usize, out: Out, keep_h: bool, kind: Option<Kind>) -> Result<()> {
        let b = self.batch.as_ref().unwrap();
        let split = self.split_layer();
        let engram = |eng: &Engine| -> Result<()> {
            // the engram rows, gathered on the CPU while the GPU runs the layers before
            if eng.cfg.ple.is_some() && split < eng.cfg.n_layer {
                let te = std::time::Instant::now();
                let mut e = Vec::with_capacity(t * eng.cfg.n_embd);
                if b.par.get() {
                    // each row after its own stream's tokens
                    for &(s, p) in eng.par.rows.borrow().iter() {
                        e.extend(super::engram_rows(&eng.cfg, &eng.model, eng.engram.as_ref(), eng.stream_tokens(s), p)?);
                    }
                } else {
                    for p in pos0..pos0 + t {
                        e.extend(eng.engram_rows(p)?);
                    }
                }
                if kind.is_some() {
                    eng.engram_ms.set(eng.engram_ms.get() + te.elapsed().as_secs_f64() * 1e3);
                }
                eng.gpu.write(b.e.ptr, flashqwen_cuda::as_bytes(&e))?;
            }
            Ok(())
        };
        match kind.filter(|_| self.pass_graphs()) {
            None => {
                let pend = self.batch_head(t)?;
                engram(self)?;
                self.batch_tail(t, pend, out, keep_h)
            }
            Some(k) => {
                self.capture_split(k, t, out, keep_h)?;
                let g = b.graphs.borrow();
                let (head, tail) = &g[&(k, t)];
                head.launch()?;
                engram(self)?;
                tail.as_ref().unwrap().launch()?;
                Ok(())
            }
        }
    }

    /// The graphs of a short pass of kind `k`, `t` tokens: the part before the engram and the rest (captured on
    /// first use).
    fn capture_split(&self, k: Kind, t: usize, out: Out, keep_h: bool) -> Result<()> {
        let b = self.batch.as_ref().unwrap();
        if !b.graphs.borrow().contains_key(&(k, t)) {
            let pend = std::cell::Cell::new(Pend::None);
            let head = self.capture_graph(&|| self.batch_head(t).map(|p| pend.set(p)))?;
            let tail = self.capture_graph(&|| self.batch_tail(t, pend.get(), out, keep_h))?;
            b.graphs.borrow_mut().insert((k, t), (head, Some(tail)));
        }
        Ok(())
    }

    /// Whether a verify pass can be queued in two parts around the CPU's engram rows (verify_head / verify_tail):
    /// through graphs.
    pub(super) fn verify_split_ok(&self) -> bool {
        self.pass_graphs()
    }

    /// Queue the first part of the greedy verify pass of `t` tokens at pos0 whose tokens are in b.tok already
    /// (written by the drafts' graph): rollback slots and batch as for verify_greedy.
    pub(super) fn verify_head(&mut self, pos0: usize, t: usize) -> Result<()> {
        ensure!(t <= VERIFY_MAX && pos0 + t <= self.max_ctx, "verify pass too long");
        self.ensure_batch(t)?;
        self.ensure_slots(t.saturating_sub(1).max(1))?;
        self.staged = None;
        if self.batch.as_ref().unwrap().vlogits.is_none() {
            let buf = f32buf(&self.gpu, VERIFY_MAX * self.cfg.n_vocab)?;
            self.batch.as_mut().unwrap().vlogits = Some(buf);
        }
        let b = self.batch.as_ref().unwrap();
        self.gpu.write(b.pos.ptr, &(pos0 as i32).to_le_bytes())?;
        b.pos0.set(pos0);
        b.short.set(true);
        b.slotting.set(true);
        let r = self.capture_split(Kind::Verify, t, Out::Verify, true).and_then(|_| Ok(b.graphs.borrow()[&(Kind::Verify, t)].0.launch()?));
        b.short.set(false);
        b.slotting.set(false);
        r
    }

    /// The rest of the verify pass after verify_head, once its tokens `toks` are known here (they go to
    /// self.tokens): the engram rows, then the layers after them. Returns the greedy token after each.
    pub(super) fn verify_tail(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        self.verify_tail_launch(toks)?;
        let b = self.batch.as_ref().unwrap();
        Ok(self.gpu.read::<i32>(b.vnext.ptr, toks.len())?.into_iter().map(|v| v as u32).collect())
    }

    /// verify_tail without waiting for the pass.
    pub(super) fn verify_tail_launch(&mut self, toks: &[u32]) -> Result<()> {
        let t = toks.len();
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(toks);
        let b = self.batch.as_ref().unwrap();
        if self.cfg.ple.is_some() && self.split_layer() < self.cfg.n_layer {
            let te = std::time::Instant::now();
            let mut e = Vec::with_capacity(t * self.cfg.n_embd);
            for p in pos0..pos0 + t {
                e.extend(self.engram_rows(p)?);
            }
            self.engram_ms.set(self.engram_ms.get() + te.elapsed().as_secs_f64() * 1e3);
            self.gpu.write(b.e.ptr, flashqwen_cuda::as_bytes(&e))?;
        }
        b.graphs.borrow()[&(Kind::Verify, t)].1.as_ref().unwrap().launch()?;
        Ok(())
    }

    /// The chunk's embedding and layers before the engram's (tokens and position already in b.tok / b.pos).
    fn batch_head(&self, t: usize) -> Result<Pend> {
        let b = self.batch.as_ref().unwrap();
        let c = &self.cfg;
        let (d, hcd) = (c.n_embd, c.hc_dim());
        ops::gather_rows(&self.gpu, &self.embd, b.tok.ptr, t, b.x.ptr)?;
        self.inject_rows(b.x.ptr, t)?;
        self.launch("fq_hc_init_b", grid(t * hcd), 256, &[(&b.x).into(), (&b.h).into(), Arg::I32(d as i32), Arg::I32(c.hc as i32), Arg::I32((t * hcd) as i32)])?;
        let mut pend = Pend::None;
        for l in 0..self.split_layer() {
            pend = self.layer_b(b, l, t, pend)?;
        }
        Ok(pend)
    }

    /// The rest of the chunk (the engram rows in b.e) and its outputs.
    fn batch_tail(&self, t: usize, mut pend: Pend, out: Out, keep_h: bool) -> Result<()> {
        let b = self.batch.as_ref().unwrap();
        let c = &self.cfg;
        let (d, hcd) = (c.n_embd, c.hc_dim());
        for l in self.split_layer()..c.n_layer {
            pend = self.layer_b(b, l, t, pend)?;
        }
        let s = &self.sc;
        let keep = keep_h && self.mtp.is_some();
        match out {
            Out::None => {
                if keep {
                    // (for the pending combine of every token's streams)
                    self.hc_mix_b(b, &self.hc_out, t, 0, t, pend)?;
                }
            }
            Out::Last => {
                // the last token's streams only (the others are not needed past the chunk) unless they are kept
                let x = if keep {
                    self.hc_mix_b(b, &self.hc_out, t, 0, t, pend)?;
                    b.x.at((t - 1) * d * 4)
                } else {
                    self.hc_mix_b(b, &self.hc_out, t, t - 1, 1, pend)?;
                    b.x.ptr
                };
                self.mv(&self.output, x, s.logits.ptr)?;
                self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.logits).into(), Arg::I32(c.n_vocab as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
                self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), (&s.next).into(), Arg::Ptr(0), Arg::Ptr(0)])?;
            }
            Out::All => {
                self.hc_mix_b(b, &self.hc_out, t, 0, t, pend)?;
                let lg = b.logits.as_ref().unwrap();
                ops::mm_q(&self.gpu, &self.output, c.n_vocab, b.q8.xq.ptr, b.q8.xd.ptr, lg.ptr, c.n_vocab, t, None, Some(&b.ws))?;
            }
            Out::Verify => {
                self.hc_mix_b(b, &self.hc_out, t, 0, t, pend)?;
                let lg = b.vlogits.as_ref().unwrap();
                ops::mm_q(&self.gpu, &self.output, c.n_vocab, b.q8.xq.ptr, b.q8.xd.ptr, lg.ptr, c.n_vocab, t, None, Some(&b.ws))?;
                for i in 0..t {
                    let row = Arg::Ptr(lg.at(i * c.n_vocab * 4));
                    self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[row, Arg::I32(c.n_vocab as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
                    self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), Arg::Ptr(b.vnext.at(i * 4)), Arg::Ptr(0), Arg::Ptr(0)])?;
                }
            }
        }
        if keep {
            let row0 = if out == Out::Verify { 0 } else { 1 };
            let hb = hcd * 4;
            self.gpu.copy(self.mtp_h.as_ref().unwrap().at(row0 * hb), b.h.ptr, t * hb)?;
        }
        Ok(())
    }

    /// The MTP head over `t` rows: the tokens in b.tok at positions from b.pos, row i with the residual in mtp_h
    /// row i (the trunk's for the position before). With `last` the draft after the last row: logits in
    /// sc.dlogits, token in sc.dnext, and that row's head residual in sc.h (for chained draft steps).
    pub(super) fn mtp_b(&self, t: usize, last: bool) -> Result<()> {
        self.mtp_b_chain(t, last, false)
    }

    /// mtp_b; with `chain` the draft also goes to sc.tok, the input of a chained draft step.
    pub(super) fn mtp_b_chain(&self, t: usize, last: bool, chain: bool) -> Result<()> {
        let m = self.mtp.as_ref().expect("the MTP head");
        let b = self.batch.as_ref().unwrap();
        let hin = self.mtp_h.as_ref().unwrap();
        let (c, s) = (&self.cfg, &self.sc);
        let (d, hcd) = (c.n_embd, c.hc_dim());
        self.gpu.set_tag("mtp/");
        ops::gather_rows(&self.gpu, &self.embd, b.tok.ptr, t, b.x.ptr)?;
        self.inject_rows(b.x.ptr, t)?;
        self.launch("fq_mtp_in", (t as u32, 1), 1024, &[(&b.x).into(), hin.into(), Arg::Ptr(m.enorm), Arg::Ptr(m.hnorm), (&b.xin).into(), Arg::I32(d as i32), Arg::I32(c.hc as i32), Arg::F32(c.rms_eps)])?;
        b.q8.quantize(&self.gpu, b.xin.ptr, t * 2 * hcd)?;
        ops::mm_q(&self.gpu, &m.eh_proj, d, b.q8.xq.ptr, b.q8.xd.ptr, b.h.ptr, d, t * c.hc, None, Some(&b.ws))?;
        let pend = self.layer_b(b, c.n_layer, t, Pend::None)?;
        if last {
            self.gpu.set_tag("mtp/");
            self.hc_mix_b(b, &m.hc_head, t, t - 1, 1, pend)?;
            self.mv(&self.draft_out(), b.x.ptr, s.dlogits.ptr)?;
            self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.dlogits).into(), Arg::I32(self.draft_out().n as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
            let tok = if chain { s.tok.ptr } else { 0 };
            self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), (&s.dnext).into(), Arg::Ptr(tok), Arg::Ptr(0)])?;
            self.gpu.copy(s.h.ptr, b.h.at((t - 1) * hcd * 4), hcd * 4)?;
        }
        self.gpu.set_tag("");
        Ok(())
    }

    /// Queue the head's rows `toks` at positions q0.. (residuals in mtp_h rows 0..): the draft after the last one
    /// goes to sc.dnext.
    pub(super) fn mtp_rows(&mut self, toks: &[u32], q0: usize, key: usize) -> Result<()> {
        self.ensure_batch(toks.len())?;
        let b = self.batch.as_ref().unwrap();
        let ids: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        self.gpu.write(b.tok.ptr, flashqwen_cuda::as_bytes(&ids))?;
        self.gpu.write(b.pos.ptr, &(q0 as i32).to_le_bytes())?;
        b.pos0.set(q0);
        b.short.set(true);
        let r = self.run_pass(Kind::MtpRows, key, &|| self.mtp_b(toks.len(), true));
        b.short.set(false);
        r
    }

    /// A short pass `f` of `t` tokens as one CUDA graph (captured on first use), or eagerly.
    pub(super) fn run_pass(&self, k: Kind, t: usize, f: &dyn Fn() -> Result<()>) -> Result<()> {
        if !self.pass_graphs() {
            return f();
        }
        let b = self.batch.as_ref().unwrap();
        if !b.graphs.borrow().contains_key(&(k, t)) {
            let g = self.capture_graph(f)?;
            b.graphs.borrow_mut().insert((k, t), (g, None));
        }
        b.graphs.borrow()[&(k, t)].0.launch()?;
        Ok(())
    }

    /// A speculative verify pass: `toks` (the next token and the drafts) at the next positions; returns the greedy
    /// token after each, and keeps every token's final residual in mtp_h rows 0...
    pub(super) fn verify_greedy(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        ensure!(toks.len() <= VERIFY_MAX && self.tokens.len() + toks.len() <= self.max_ctx, "verify pass too long");
        self.ensure_batch(toks.len())?;
        self.ensure_slots(toks.len().saturating_sub(1).max(1))?;
        self.staged = None;
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(toks);
        let te = std::time::Instant::now();
        self.batch.as_ref().unwrap().slotting.set(true);
        let r = self.forward_batch_k(pos0, toks, Out::Verify, &mut Vec::new(), true, Some(Kind::Verify));
        self.batch.as_ref().unwrap().slotting.set(false);
        r?;
        self.enqueue_ms.set(self.enqueue_ms.get() + te.elapsed().as_secs_f64() * 1e3);
        let b = self.batch.as_ref().unwrap();
        Ok(self.gpu.read::<i32>(b.vnext.ptr, toks.len())?.into_iter().map(|v| v as u32).collect())
    }

    /// The verify pass of `toks` (the next token, then its drafts) under the sampling rules `s`: each draft is
    /// taken with its probability under them, the first one not taken is replaced by a draw without it, and after
    /// all of them the next token is drawn. Returns the drafts taken and the token after them.
    pub(super) fn verify_sampled(&mut self, toks: &[u32], s: &super::generate::Sampling) -> Result<(usize, u32)> {
        let t = toks.len();
        ensure!(t <= VERIFY_MAX && self.tokens.len() + t <= self.max_ctx, "verify pass too long");
        self.ensure_batch(t)?;
        self.ensure_slots(t.saturating_sub(1).max(1))?;
        self.staged = None;
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(toks);
        let te = std::time::Instant::now();
        self.batch.as_ref().unwrap().slotting.set(true);
        let r = self.forward_batch_k(pos0, toks, Out::Verify, &mut Vec::new(), true, Some(Kind::Verify));
        self.batch.as_ref().unwrap().slotting.set(false);
        r?;
        self.enqueue_ms.set(self.enqueue_ms.get() + te.elapsed().as_secs_f64() * 1e3);
        self.sample_verified(pos0, toks, s)
    }

    /// The sampling half of verify_sampled, after the verify pass of `toks` at pos0 has been queued.
    pub(super) fn sample_verified(&mut self, pos0: usize, toks: &[u32], s: &super::generate::Sampling) -> Result<(usize, u32)> {
        use super::generate::MAX_PENALIZED;
        let t = toks.len();
        let pld = 2 * MAX_PENALIZED;
        if self.batch.as_ref().unwrap().vsamp.is_none() {
            let buf = self.gpu.alloc((4 * VERIFY_MAX + VERIFY_MAX * pld) * 4)?;
            self.batch.as_mut().unwrap().vsamp = Some(buf);
        }
        let b = self.batch.as_ref().unwrap();
        let vs = b.vsamp.as_ref().unwrap();
        // row i follows the tokens up to toks[i]; its draft is toks[i + 1]
        let mut head: Vec<i32> = (0..VERIFY_MAX).map(|i| if i + 1 < t { toks[i + 1] as i32 } else { -1 }).collect();
        let mut npen = vec![0i32; VERIFY_MAX];
        if s.penalized() {
            let w = (s.last_n as usize).min(MAX_PENALIZED);
            for i in 0..t {
                let end = pos0 + i + 1;
                let mut counts: std::collections::HashMap<u32, i32> = std::collections::HashMap::new();
                for &x in &self.tokens[end.saturating_sub(w)..end] {
                    *counts.entry(x).or_default() += 1;
                }
                let pairs: Vec<i32> = counts.iter().flat_map(|(&x, &c)| [x as i32, c]).collect();
                npen[i] = counts.len() as i32;
                self.gpu.write(vs.at((4 * VERIFY_MAX + i * pld) * 4), flashqwen_cuda::as_bytes(&pairs))?;
            }
        }
        head.extend(&npen);
        self.gpu.write(vs.ptr, flashqwen_cuda::as_bytes(&head))?;
        let lg = b.vlogits.as_ref().unwrap();
        self.gpu.launch(
            "fq_sample_rows",
            (t as u32, 1),
            1024,
            &[
                lg.into(),
                Arg::I32(self.cfg.n_vocab as i32),
                Arg::I64(self.cfg.n_vocab as i64),
                Arg::F32(s.temperature),
                Arg::F32(s.top_p),
                Arg::F32(s.min_p),
                Arg::I32(s.top_k),
                Arg::I64(s.seed as i64),
                Arg::I64((pos0 + 1) as i64),
                Arg::Ptr(vs.at(4 * VERIFY_MAX * 4)),
                Arg::I32(pld as i32),
                Arg::Ptr(vs.at(VERIFY_MAX * 4)),
                Arg::F32(s.repeat_penalty),
                Arg::F32(s.presence_penalty),
                Arg::F32(s.frequency_penalty),
                Arg::I32(s.ban),
                Arg::Ptr(vs.ptr),
                Arg::Ptr(vs.at(2 * VERIFY_MAX * 4)),
                Arg::Ptr(vs.at(3 * VERIFY_MAX * 4)),
            ],
        )?;
        let r = self.gpu.read::<i32>(vs.at(2 * VERIFY_MAX * 4), 2 * VERIFY_MAX)?;
        let (tok, acc) = r.split_at(VERIFY_MAX);
        let k = (0..t - 1).take_while(|&i| acc[i] == 1).count();
        Ok((k, tok[k] as u32))
    }

    /// Run `toks` at the next positions for their state only (after a rollback).
    pub(super) fn rerun(&mut self, toks: &[u32]) -> Result<()> {
        self.ensure_batch(toks.len())?;
        self.staged = None;
        let pos0 = self.tokens.len();
        self.tokens.extend_from_slice(toks);
        self.forward_batch_k(pos0, toks, Out::None, &mut Vec::new(), false, Some(Kind::Rerun))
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
        let few = n * d / 256 < 2 * self.gpu.info.sm_count as usize;
        if few && self.hc_fused(hc) && !std::env::var("FLASHQWEN_NO_HC_T").is_ok_and(|v| v == "1") {
            // a few tokens: the token step's three fused kernels with a token grid dimension (the mix weights
            // stay in L2 across the tokens), then x quantized for the block's projections
            let nb = d / 256;
            self.gpu.launch3(
                "fq_hc_norm_t",
                (hcn as u32, nb as u32, n as u32),
                256,
                0,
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
                    (&b.ws).into(),
                    Arg::I32(d as i32),
                ],
            )?;
            // threads per row whatever the token count: a row's sums then do not depend on the other rows (parallel
            // streams decode alike alone and together)
            let tp = ops::tpr(&self.gpu, nr, hc.down.k, 1).clamp(32, 64);
            let inj = if hc.has_inject { b.inject.ptr } else { 0 };
            self.launch(
                &format!("fq_hc_down_t_{}", hc.down.fmt),
                ((nr * tp).div_ceil(256) as u32, n as u32),
                256,
                &[
                    (&b.q8.xq).into(),
                    (&b.q8.xd).into(),
                    Arg::Ptr(hc.down.ptr),
                    Arg::I32(nr as i32),
                    Arg::I32(d as i32),
                    Arg::I32(r as i32),
                    Arg::I32(hcn as i32),
                    (&b.li).into(),
                    Arg::Ptr(inj),
                    Arg::I32(tp as i32),
                    (&b.ws).into(),
                    Arg::I32(nb as i32),
                    Arg::F32(c.rms_eps),
                ],
            )?;
            let e = 32 / hcn;
            self.launch(
                &format!("fq_hc_mix2_t_{}", hc.up.fmt),
                ((d / e) as u32, n as u32),
                256,
                &[
                    (&b.li).into(),
                    Arg::Ptr(hc.up.ptr),
                    Arg::Ptr(f(&b.h, hcn * d)),
                    Arg::Ptr(hc.norm),
                    (&b.ws).into(),
                    Arg::I32(nb as i32),
                    Arg::F32(c.rms_eps),
                    (&b.gate).into(),
                    (&b.x).into(),
                    Arg::I32(hcn as i32),
                    Arg::I32(d as i32),
                    Arg::I32(r as i32),
                ],
            )?;
            return b.q8.quantize(&self.gpu, b.x.ptr, n * d);
        }
        if few {
            // a few tokens: over the column slabs, in two kernels (the per-token kernel would run n blocks); the
            // slabs' sums of squares go through the split-K scratch, free until the projections
            let nb = (d / 256) as u32;
            self.launch(
                "fq_hc_norm_s1",
                (nb, n as u32),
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
                    (&b.ws).into(),
                    Arg::I32(d as i32),
                    Arg::I32(hcn as i32),
                ],
            )?;
            self.launch(
                "fq_hc_norm_s2",
                (nb, n as u32),
                256,
                &[Arg::Ptr(f(&b.h, hcn * d)), (&b.ws).into(), Arg::Ptr(hc.norm), (&b.q8.xq).into(), (&b.q8.xd).into(), (&b.inv).into(), Arg::I32(d as i32), Arg::I32(hcn as i32), Arg::F32(c.rms_eps)],
            )?;
        } else {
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
        }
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
        if b.par.get() {
            self.conv_par(b.u.ptr, hcd, self.mem_ple().unwrap(), w.conv, b.pconv.ptr, hcd, p.conv_kernel, p.ngram, t)?;
            return self.launch("fq_add2", grid(n), 256, &[(&b.h).into(), (&b.gv).into(), (&b.pconv).into(), Arg::I32(n as i32)]);
        }
        let st = self.ple_state.as_ref().unwrap();
        let (ps, ns) = match self.slots.as_ref().filter(|_| b.slotting.get() && t > 1) {
            Some(sl) => (sl.ple.as_ref().map_or(0, |d| d.ptr), (t - 1).min(sl.ns)),
            None => (0, 0),
        };
        self.conv_b(b.u.ptr, hcd, st.ptr, w.conv, b.pconv.ptr, hcd, p.conv_kernel, p.ngram, t, ps, ns)?;
        self.launch("fq_add2", grid(n), 256, &[(&b.h).into(), (&b.gv).into(), (&b.pconv).into(), Arg::I32(n as i32)])
    }

    /// The causal conv (kernel k, dilation dil) of `t` tokens over the first `c` values of the rows of `x` (rows ld_in
    /// apart) into y [t][c], then the state moved on.
    #[allow(clippy::too_many_arguments)]
    /// The causal conv over the chunk and the state after it; `slots` (with `ns` > 0): also the states after its
    /// first ns tokens.
    #[allow(clippy::too_many_arguments)]
    fn conv_b(&self, x: u64, ld_in: usize, state: u64, w: u64, y: u64, c: usize, k: usize, dil: usize, t: usize, slots: u64, ns: usize) -> Result<()> {
        let (ci, ki, di) = (Arg::I32(c as i32), Arg::I32(k as i32), Arg::I32(dil as i32));
        self.launch("fq_conv_b", (c.div_ceil(256) as u32, t as u32), 256, &[Arg::Ptr(x), Arg::I32(ld_in as i32), Arg::Ptr(state), Arg::Ptr(w), Arg::Ptr(y), ci, ci, ki, di])?;
        if slots != 0 && ns > 0 {
            self.launch("fq_conv_slots", grid(c), 256, &[Arg::Ptr(x), Arg::I32(ld_in as i32), Arg::Ptr(state), Arg::Ptr(slots), ci, ki, di, Arg::I32(ns as i32)])?;
        }
        self.launch("fq_conv_state", grid(c), 256, &[Arg::Ptr(x), Arg::I32(ld_in as i32), Arg::Ptr(state), ci, ki, di, Arg::I32(t as i32)])
    }

    /// conv_b for parallel streams: row i with its stream's state (a slice of `state`, one per stream).
    #[allow(clippy::too_many_arguments)]
    fn conv_par(&self, x: u64, ld_in: usize, state: &DevBuf, w: u64, y: u64, c: usize, k: usize, dil: usize, t: usize) -> Result<()> {
        let stride = state.bytes / 4 / self.n_streams;
        self.launch(
            "fq_conv_par",
            (c.div_ceil(256) as u32, t as u32),
            256,
            &[Arg::Ptr(x), Arg::I32(ld_in as i32), state.into(), Arg::I32(stride as i32), Arg::Ptr(w), Arg::Ptr(y), Arg::I32(c as i32), Arg::I32(c as i32), Arg::I32(k as i32), Arg::I32(dil as i32), Arg::Ptr(self.par.rt.ptr)],
        )
    }

    /// Layer l's rollback slots in a verify pass of t tokens: (state or ring slots, conv slots, how many), or no
    /// slots (0, 0, 0).
    fn layer_slots(&self, b: &Batch, l: usize, t: usize) -> (u64, u64, usize) {
        match self.slots.as_ref().filter(|_| b.slotting.get() && t > 1 && l < self.cfg.n_layer) {
            Some(sl) => {
                let (a, c) = &sl.layer[l];
                (a.ptr, c.as_ref().map_or(0, |c| c.ptr), (t - 1).min(sl.ns))
            }
            None => (0, 0, 0),
        }
    }

    /// Allocate the rollback slots for verify passes of up to ns + 1 tokens.
    pub(super) fn ensure_slots(&mut self, ns: usize) -> Result<()> {
        if self.slots.as_ref().is_some_and(|s| s.ns >= ns) {
            return Ok(());
        }
        self.slots = None;
        let mut layer = Vec::with_capacity(self.cfg.n_layer);
        for st in &self.states[..self.cfg.n_layer] {
            layer.push(match st {
                LayerState::Delta { conv, s } => (self.gpu.alloc(ns * s.bytes)?, Some(self.gpu.alloc(ns * conv.bytes)?)),
                LayerState::Attn { kraw, .. } => (self.gpu.alloc(ns * kraw.bytes)?, None),
            });
        }
        let ple = match &self.ple_state {
            Some(p) => Some(self.gpu.alloc(ns * p.bytes)?),
            None => None,
        };
        self.slots = Some(Slots { ns, layer, ple });
        // the verify graphs hold the old slots' addresses
        if let Some(b) = &self.batch {
            b.graphs.borrow_mut().clear();
        }
        Ok(())
    }

    /// After a verify pass: keep its first m tokens (m >= 1, at most the slots + 1), the state back to after them.
    pub(super) fn keep_verified(&mut self, pos0: usize, m: usize) -> Result<()> {
        let sl = self.slots.as_ref().expect("rollback slots");
        ensure!(m >= 1 && m <= sl.ns, "rollback to {m} tokens with {} slots", sl.ns);
        let k = m - 1;
        let copies = || -> Result<()> {
            for (st, (a, c)) in self.states[..self.cfg.n_layer].iter().zip(&sl.layer) {
                match st {
                    LayerState::Delta { conv, s } => {
                        self.gpu.copy(s.ptr, a.at(k * s.bytes), s.bytes)?;
                        self.gpu.copy(conv.ptr, c.as_ref().unwrap().at(k * conv.bytes), conv.bytes)?;
                    }
                    LayerState::Attn { kraw, .. } => self.gpu.copy(kraw.ptr, a.at(k * kraw.bytes), kraw.bytes)?,
                }
            }
            if let (Some(p), Some(ps)) = (&self.ple_state, &sl.ple) {
                self.gpu.copy(p.ptr, ps.at(k * p.bytes), p.bytes)?;
            }
            Ok(())
        };
        self.run_pass(Kind::Keep, m, &copies)?;
        self.tokens.truncate(pos0 + m);
        self.staged = None;
        Ok(())
    }

    fn deltanet_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Delta { qkvz, ba, conv, dt_bias, ssm_a, norm, out } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Delta { conv: cst, s: sst } = &self.states[l] else { unreachable!() };
        let (cd, nk, nv) = (c.ssm_conv_dim(), c.ssm_k_heads, c.ssm_v_heads);
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(qkvz, b.qkvz.ptr, qkvz.n), (ba, b.ba.ptr, ba.n)], true)?;
        let (ss, cs, ns) = self.layer_slots(b, l, t);
        let par = b.par.get();
        if par {
            let LayerState::Delta { conv: cm, .. } = self.mem_state(l) else { unreachable!() };
            self.conv_par(b.qkvz.ptr, qkvz.n, cm, *conv, b.conv.ptr, cd, c.ssm_conv, 1, t)?;
        } else {
            self.conv_b(b.qkvz.ptr, qkvz.n, cst.ptr, *conv, b.conv.ptr, cd, c.ssm_conv, 1, t, cs, ns)?;
        }
        self.launch("fq_l2norm_qk_b", ((2 * nk) as u32, t as u32), 128, &[(&b.conv).into(), Arg::I32(cd as i32), Arg::I32(nk as i32), Arg::F32(c.rms_eps)])?;
        if par {
            let LayerState::Delta { s: sm, .. } = self.mem_state(l) else { unreachable!() };
            self.gpu.launch3(
                "fq_deltanet_par",
                (nv as u32, 4, t as u32),
                128,
                0,
                &[
                    (&b.conv).into(),
                    Arg::I32(cd as i32),
                    (&b.ba).into(),
                    Arg::I32(ba.n as i32),
                    Arg::Ptr(*dt_bias),
                    Arg::Ptr(*ssm_a),
                    sm.into(),
                    Arg::I64((sm.bytes / 4 / self.n_streams) as i64),
                    (&b.dno).into(),
                    Arg::I32(nk as i32),
                    Arg::I32(nv as i32),
                    Arg::Ptr(self.par.rt.ptr),
                ],
            )?;
        } else {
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
                Arg::Ptr(ss),
                Arg::I32(ns as i32),
            ],
        )?;
        }
        self.launch(
            "fq_dn_out_q8_b",
            (nv as u32, t as u32),
            128,
            &[(&b.dno).into(), Arg::Ptr(b.qkvz.at(cd * 4)), Arg::I32(qkvz.n as i32), Arg::Ptr(*norm), (&b.q8.xq).into(), (&b.q8.xd).into(), Arg::F32(c.rms_eps)],
        )?;
        ops::mm_q(&self.gpu, out, out.n, b.q8.xq.ptr, b.q8.xd.ptr, b.y.ptr, c.n_embd, t, None, Some(&b.ws))
    }

    fn attention_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        if b.par.get() {
            return self.attention_par(b, l, t);
        }
        let c = &self.cfg;
        let Mixer::Attn { q, k, v, q_norm, k_norm, out, idx_k, idx_k_norm, .. } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Attn { k: kc, v: vc, kraw, kpool } = &self.states[l] else { unreachable!() };
        let (hdi, bs, hd) = (c.idx_head_dim, c.idx_block, c.head_dim);
        // (the indexer queries only where cells are selected, select_b)
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(q, b.qg.ptr, q.n), (k, b.kin.ptr, k.n), (v, b.vin.ptr, v.n), (idx_k, b.kr.ptr, idx_k.n)], true)?;
        let pos = Arg::Ptr(b.pos.ptr);
        let rope = [Arg::I32(c.n_rot as i32), Arg::Ptr(self.rope_freq.ptr), Arg::F32(c.rms_eps)];
        // pool the indexer key blocks the chunk completes, then keep its last keys in the ring
        let wrap = Arg::I32(self.wrap(l));
        let a = [(&b.kr).into(), kraw.into(), Arg::Ptr(*idx_k_norm), kpool.into(), pos, Arg::I32(t as i32), Arg::I32(bs as i32), Arg::I32(hdi as i32)];
        self.gpu.launch3("fq_idx_pool_b", ((t / bs + 1) as u32, 1, 1), hdi as u32, (hdi * 4) as u32, &[&a[..], &rope[..], &[wrap]].concat())?;
        let (rs, _, ns) = self.layer_slots(b, l, t);
        if ns > 0 {
            self.launch("fq_ring_slots", (ns as u32, bs as u32), hdi as u32, &[(&b.kr).into(), kraw.into(), Arg::Ptr(rs), pos, Arg::I32(bs as i32), Arg::I32(hdi as i32)])?;
        }
        self.launch("fq_idx_store_b", (t as u32, 1), hdi as u32, &[(&b.kr).into(), kraw.into(), pos, Arg::I32(t as i32), Arg::I32(bs as i32), Arg::I32(hdi as i32)])?;
        let (kf, vf) = (Arg::I32(self.kv.0.id()), Arg::I32(self.kv.1.id()));
        // Every token below the indexer's top-k attends to its whole prefix (fq_qsa_select): then no selection and
        // the tensor-core kernel (sm_80 on)
        let g = c.n_head / c.n_head_kv;
        let cells = b.pos0.get() + t;
        let dense = !b.short.get()
            && cells / bs <= c.idx_top_k / bs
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
                wrap,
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

    /// attention_b for parallel streams (b.par): each row's indexer keys, KV writes and cell selection in its own
    /// stream's slices, the cells numbered in the shared cache (stream max_ctx + cell), so the split attention and
    /// its combine run as for one stream over the whole cache.
    fn attention_par(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Attn { q, k, v, q_norm, k_norm, out, idx_k, idx_k_norm, idx_q, idx_q_norm } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Attn { k: kc, v: vc, kraw, kpool } = self.mem_state(l) else { unreachable!() };
        let (hdi, bs, hd) = (c.idx_head_dim, c.idx_block, c.head_dim);
        let g = c.n_head / c.n_head_kv;
        let rt = Arg::Ptr(self.par.rt.ptr);
        let ctx = Arg::I32(self.max_ctx as i32);
        let rope = self.mem_rope();
        let fstride = Arg::I32((rope.bytes / 4 / self.n_streams) as i32);
        let (nrot, eps) = (Arg::I32(c.n_rot as i32), Arg::F32(c.rms_eps));
        self.mm_shared_q(b, b.x.ptr, c.n_embd, t, &[(q, b.qg.ptr, q.n), (k, b.kin.ptr, k.n), (v, b.vin.ptr, v.n), (idx_k, b.kr.ptr, idx_k.n), (idx_q, b.qi.ptr, idx_q.n)], true)?;
        // the indexer: pool a block the row completes, keep its key in the ring, then select its cells
        self.gpu.launch3(
            "fq_idx_pool_par",
            (t as u32, 1, 1),
            hdi as u32,
            (hdi * 4) as u32,
            &[(&b.kr).into(), kraw.into(), Arg::Ptr(*idx_k_norm), kpool.into(), rt, ctx, Arg::I32(bs as i32), Arg::I32(hdi as i32), nrot, rope.into(), fstride, eps],
        )?;
        self.launch("fq_idx_store_par", (t as u32, 1), hdi as u32, &[(&b.kr).into(), kraw.into(), rt, Arg::I32(bs as i32), Arg::I32(hdi as i32)])?;
        self.gpu.launch3(
            "fq_norm_rope_par",
            (c.idx_n_head as u32, t as u32, 1),
            hdi as u32,
            (hdi * 4) as u32,
            &[(&b.qi).into(), Arg::Ptr(*idx_q_norm), (&b.qi).into(), Arg::I32(hdi as i32), rt, nrot, rope.into(), fstride, eps],
        )?;
        self.launch(
            "fq_idx_score_par",
            ((self.max_ctx / bs).div_ceil(8).max(1) as u32, t as u32),
            256,
            &[
                (&b.qi).into(),
                kpool.into(),
                (&b.iscore).into(),
                rt,
                ctx,
                Arg::I32(bs as i32),
                Arg::I32(c.idx_n_head as i32),
                Arg::I32(hdi as i32),
                Arg::F32(1.0 / (hdi as f32).sqrt()),
                Arg::I32(b.ld_score as i32),
            ],
        )?;
        self.launch(
            "fq_qsa_select_par",
            (t as u32, 1),
            1024,
            &[(&b.iscore).into(), Arg::I32(b.ld_score as i32), rt, ctx, Arg::I32((c.idx_top_k / bs) as i32), Arg::I32(bs as i32), (&b.cells).into(), Arg::I32(b.ld_cells as i32), (&b.n_cells).into()],
        )?;
        let (kf, vf) = (Arg::I32(self.kv.0.id()), Arg::I32(self.kv.1.id()));
        self.gpu.launch3(
            "fq_attn_prep_par",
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
                rt,
                ctx,
                Arg::I32(c.n_head as i32),
                Arg::I32(c.n_head_kv as i32),
                Arg::I32(hd as i32),
                nrot,
                rope.into(),
                fstride,
                eps,
            ],
        )?;
        let scale = 1.0 / (hd as f32).sqrt();
        self.gpu.launch3(
            &format!("fq_attn_split_{g}"),
            (c.n_head_kv as u32, ATTN_NS as u32, t as u32),
            256,
            0,
            &[(&b.qrot).into(), kc.into(), vc.into(), kf, vf, (&b.cells).into(), (&b.n_cells).into(), (&b.part).into(), (&b.ml).into(), Arg::I32(0), Arg::I32(c.n_head_kv as i32), Arg::F32(scale), Arg::I32(b.ld_cells as i32)],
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

    /// A decode step of parallel streams over the rows `toks` (row table in par.rt, rows in par.rows): logits and
    /// greedy tokens of every row in b.vlogits / b.vnext.
    pub(super) fn par_pass(&mut self, toks: &[u32]) -> Result<()> {
        let t = toks.len();
        self.ensure_batch(t)?;
        if self.batch.as_ref().unwrap().vlogits.is_none() {
            let buf = f32buf(&self.gpu, VERIFY_MAX * self.cfg.n_vocab)?;
            self.batch.as_mut().unwrap().vlogits = Some(buf);
        }
        let b = self.batch.as_ref().unwrap();
        let ids: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        self.gpu.write(b.tok.ptr, flashqwen_cuda::as_bytes(&ids))?;
        // (checks) one row of the selected stream through the single-stream short pass instead
        let rows = self.par.rows.borrow().clone();
        if self.par_reference && t == 1 && rows[0].0 == self.stream {
            let pos0 = rows[0].1;
            self.gpu.write(b.pos.ptr, &(pos0 as i32).to_le_bytes())?;
            b.pos0.set(pos0);
            b.short.set(true);
            let r = self.forward_batch_run(pos0, t, Out::Verify, false, Some(Kind::Verify));
            b.short.set(false);
            return r;
        }
        b.short.set(true);
        b.par.set(true);
        let r = self.forward_batch_run(0, t, Out::Verify, false, Some(Kind::Par));
        b.short.set(false);
        b.par.set(false);
        r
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
        // SCORE_ROWS rows at a time: the block scores of a slice, then its selection
        for r0 in (0..t).step_by(SCORE_ROWS) {
            let n = SCORE_ROWS.min(t - r0);
            self.launch(
                "fq_idx_score_b",
                ((self.max_ctx / bs).div_ceil(8).max(1) as u32, n as u32),
                256,
                &[
                    Arg::Ptr(b.qi.ptr + (r0 * c.idx_n_head * hdi * 4) as u64),
                    kpool.into(),
                    (&b.iscore).into(),
                    pos,
                    Arg::I32(bs as i32),
                    Arg::I32(c.idx_n_head as i32),
                    Arg::I32(hdi as i32),
                    Arg::F32(1.0 / (hdi as f32).sqrt()),
                    Arg::I32(b.ld_score as i32),
                    Arg::I32(r0 as i32),
                    Arg::I32(self.wrap(l)),
                ],
            )?;
            self.launch(
                "fq_qsa_select_b",
                (n as u32, 1),
                1024,
                &[
                    (&b.iscore).into(),
                    Arg::I32(b.ld_score as i32),
                    pos,
                    Arg::I32((c.idx_top_k / bs) as i32),
                    Arg::I32(bs as i32),
                    Arg::Ptr(b.cells.ptr + (r0 * b.ld_cells * 4) as u64),
                    Arg::I32(b.ld_cells as i32),
                    Arg::Ptr(b.n_cells.ptr + (r0 * 4) as u64),
                    Arg::I32(r0 as i32),
                    Arg::I32(self.wrap(l)),
                ],
            )?;
        }
        Ok(())
    }

    fn moe_b(&self, b: &Batch, l: usize, t: usize) -> Result<()> {
        let c = &self.cfg;
        let m = &self.layers[l].moe;
        let (d, ff, eu) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let r = &m.router;
        ops::mm_f(&self.gpu, r, b.x.ptr, d, b.router.ptr, r.n, t, Some(&b.ws))?;
        self.launch("fq_moe_route_b", (t as u32, 1), 32, &[(&b.router).into(), Arg::I32(r.n as i32), (&b.ids).into(), (&b.wts).into(), Arg::I32(c.n_expert as i32), Arg::I32(eu as i32)])?;
        // an offloaded layer: the routed experts on the CPU for a few rows, else staged to the GPU for the path below
        if self.on_cpu(l) && self.moe_cpu_b(b, l, t)? {
            return Ok(());
        }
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
        // a short pass: routed and shared gate | up in one launch where the formats allow (ops::mm_q_g2)
        let fused = match (&m.gate_up, &m.sh_gate_up) {
            (GateUp::Stacked(w), GateUp::Stacked(ws)) => ops::mm_q_g2(&self.gpu, w, ws, 2 * ff, xq, xd, b.eg.ptr, 2 * ff, t, (&grp, eu), xq, xd, sh, 2 * ff)?,
            _ => false,
        };
        if !fused {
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
        }
        let rows = t * eu + t;
        self.launch("fq_swiglu_q8", grid(rows * ff), 256, &[(&b.eg).into(), (&b.q8.xq).into(), (&b.q8.xd).into(), Arg::I32(rows as i32), Arg::I32(ff as i32)])?;
        let sd = b.ed.at(t * eu * d * 4);
        let (sxq, sxd) = (xq + (t * eu * ff) as u64, xd + (t * eu * ff / 32 * 4) as u64);
        // routed and shared down in one launch on a short pass (not with the staged experts of an offloaded layer:
        // its copy waits for the routed products only)
        let fused = !self.on_cpu(l) && ops::mm_q_g2(&self.gpu, &m.down, &m.sh_down, d, xq, xd, b.ed.ptr, d, t, (&grp, 1), sxq, sxd, sd, d)?;
        if fused {
            return Ok(());
        }
        ops::mm_q(&self.gpu, &m.down, d, xq, xd, b.ed.ptr, d, t, Some((&grp, 1)), None)?;
        if self.on_cpu(l) {
            // the staging buffer is free once the routed products are done: copy the next offloaded layer's experts
            self.stage_next(l)?;
        }
        // the sum over the slots and the shared expert is left to the next mix (Pend::Moe)
        ops::mm_q(&self.gpu, &m.sh_down, d, sxq, sxd, sd, d, t, None, Some(&b.ws))
    }
}
