//! The Qwen4 model on the GPU and its decode step (docs/MODEL.md): one token at a time, f32 activations, the
//! reference kernels of kernels/forward.cu. This is the correctness baseline the faster paths are checked against.
//!
//! Limits of this first version: one sequence, f32 KV cache, no MTP.

use std::cell::RefCell;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use flashqwen_core::{Config, Model, TensorInfo, codecs};
use flashqwen_cuda::{Arg, DevBuf, Gpu};

use crate::kv::{self, KvType};
use crate::ops::{self, Mat, Q8};

pub mod generate;
mod mtp;
mod off;
mod par;
mod prefill;

pub use generate::Sampling;

/// A hyper-connection mix module: grouped norm weight, down (plus inject rows when fused) and up.
struct Hc {
    norm: u64,
    down: Mat,
    up: Mat,
    has_inject: bool,
}

/// Gate and up projections: stacked row-wise per expert at load ([gate rows | up rows] for each expert) when they
/// share a format, so one launch computes both.
enum GateUp {
    Stacked(Mat),
    Split(Mat, Mat),
}

struct Moe {
    /// the router's n_expert rows and the shared expert's gate row, stacked (F32)
    router: Mat,
    gate_up: GateUp,
    down: Mat,
    sh_gate_up: GateUp,
    sh_down: Mat,
}

enum Mixer {
    Delta { qkvz: Mat, ba: Mat, conv: u64, dt_bias: u64, ssm_a: u64, norm: u64, out: Mat },
    Attn { q: Mat, k: Mat, v: Mat, q_norm: u64, k_norm: u64, out: Mat, idx_k: Mat, idx_q: Mat, idx_k_norm: u64, idx_q_norm: u64 },
}

struct PleW {
    key: Mat,
    value: Mat,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv: u64,
}

/// The MTP head: the embedding / residual input projection, its norms and the output mix (the block itself is
/// layers[n_layer]).
struct Mtp {
    eh_proj: Mat,
    enorm: u64,
    hnorm: u64,
    hc_head: Hc,
}

/// Speculative decoding counts since load (or the last `take`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    pub passes: u64,
    pub drafted: u64,
    pub accepted: u64,
}

impl SpecStats {
    /// The counts so far, cleared.
    pub fn take(&mut self) -> SpecStats {
        std::mem::take(self)
    }
}

/// Draft tokens per speculative step (FLASHQWEN_DRAFT_N, 0 to 4; 0 leaves the MTP head unloaded).
pub fn draft_n() -> usize {
    if DRAFTS_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    std::env::var("FLASHQWEN_DRAFT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(4)
}

/// FLASHQWEN_DRAFT_WINDOW (--draft-window): the MTP head's cache holds only the last N positions (a ring), so it
/// takes a fixed share of the VRAM instead of one per context position. 0: the whole context.
pub fn draft_window() -> usize {
    std::env::var("FLASHQWEN_DRAFT_WINDOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// Whether the MTP head is loaded with a windowed cache.
fn windowed(cfg: &Config) -> bool {
    draft_n() > 0 && cfg.n_layer_mtp > 0 && draft_window() > 0
}

/// Set when the load turns speculative decoding off to make room (whatever FLASHQWEN_DRAFT_N says).
static DRAFTS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set when the load chose 512-token prefill chunks to make room (half the chunk scratch).
static SMALL_CHUNKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The context `--ctx auto` plans the offload for: when the model and this much context do not fit, MoE layers
/// move to the CPU until they do (and the context then takes the rest).
const MIN_AUTO_CTX: usize = 32768;

/// Parallel streams (FLASHQWEN_PARALLEL, 1 to par::MAX_STREAMS; default 1): the context is divided between them.
pub fn n_streams_env() -> usize {
    std::env::var("FLASHQWEN_PARALLEL").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, par::MAX_STREAMS)
}

struct Layer {
    hc_attn: Hc,
    hc_ffn: Hc,
    mixer: Mixer,
    moe: Moe,
    ple: Option<PleW>,
}

/// Per-layer recurrent state and KV cache.
enum LayerState {
    Delta { conv: DevBuf, s: DevBuf },
    /// K and V per cell, the indexer's raw key per cell and pooled key per complete block
    Attn { k: DevBuf, v: DevBuf, kraw: DevBuf, kpool: DevBuf },
}

impl LayerState {
    /// Every buffer, for the per-stream views.
    fn map(&self, f: impl Fn(&DevBuf) -> DevBuf) -> LayerState {
        match self {
            LayerState::Delta { conv, s } => LayerState::Delta { conv: f(conv), s: f(s) },
            LayerState::Attn { k, v, kraw, kpool } => LayerState::Attn { k: f(k), v: f(v), kraw: f(kraw), kpool: f(kpool) },
        }
    }
}

/// The per-stream device memory of every stream (N equal slices per buffer, stream s the s-th): the layer states and
/// KV caches, the engram conv state, and the rope table (frequencies, M-RoPE header and image positions).
struct StreamMem {
    states: Vec<LayerState>,
    ple: Option<DevBuf>,
    rope: DevBuf,
}

impl StreamMem {
    /// Stream s's slices (of n).
    fn view(&self, n: usize, s: usize) -> (Vec<LayerState>, Option<DevBuf>, DevBuf) {
        let v = |b: &DevBuf| {
            let per = b.bytes / n;
            b.view(s * per, per)
        };
        (self.states.iter().map(|st| st.map(v)).collect(), self.ple.as_ref().map(v), v(&self.rope))
    }
}

/// What a stream that is not selected keeps on the host (the selected one's are the engine's own fields).
#[derive(Default)]
struct Parked {
    tokens: Vec<u32>,
    imgs: Vec<ImgSpan>,
    snap: Option<generate::Snapshot>,
}

/// Device scratch for one decode step.
struct Scratch {
    h: DevBuf,
    xn: DevBuf,
    li: DevBuf,
    lo: DevBuf,
    inject: DevBuf,
    gate: DevBuf,
    x: DevBuf,
    y: DevBuf,
    q8: Q8,
    // DeltaNet
    qkvz: DevBuf,
    ba: DevBuf,
    conv: DevBuf,
    /// DeltaNet output before its gated norm, and after it
    dno: DevBuf,
    dn: DevBuf,
    // attention
    qg: DevBuf,
    kin: DevBuf,
    vin: DevBuf,
    qrot: DevBuf,
    att: DevBuf,
    /// split attention: chunks per KV head, partial sums [n_head][attn_ns][head dim] and (max, sum) pairs
    attn_ns: usize,
    attn_part: DevBuf,
    attn_ml: DevBuf,
    qi: DevBuf,
    iscore: DevBuf,
    cells: DevBuf,
    n_cells: DevBuf,
    // MoE
    /// router logits, then the shared expert's gate logit
    router: DevBuf,
    ids: DevBuf,
    wts: DevBuf,
    /// block counter of the router kernel (its last block routes)
    done: DevBuf,
    /// host-mapped landing slot of the next token (Engine::read_next)
    next_host: flashqwen_cuda::HostBuf,
    /// host-mapped landing slot of a speculative pass's drafts: [0..n) then a done flag at [15] (fq_spec_toks)
    drafts_host: flashqwen_cuda::HostBuf,
    /// gate | up of each routed slot, then of the shared expert ([n_used + 1][2 ff])
    eg: DevBuf,
    ed: DevBuf,
    // PLE
    e: DevBuf,
    key: DevBuf,
    keyn: DevBuf,
    qn: DevBuf,
    pgate: DevBuf,
    val: DevBuf,
    gv: DevBuf,
    u: DevBuf,
    pconv: DevBuf,
    tok: DevBuf,
    logits: DevBuf,
    /// the position of the token being processed (read by the kernels: the step is position-independent)
    pos: DevBuf,
    /// this cell's raw indexer key
    kr: DevBuf,
    /// per-stream 1 / rms of the fused hyper-connection mix
    /// the fused hc norm's partial sums of squares [hc][n_embd / 256]
    inv: DevBuf,
    /// argmax partials and the greedy next token
    amax_v: DevBuf,
    amax_i: DevBuf,
    next: DevBuf,
    /// the sampler's penalized tokens: (token, count) pairs
    pen: DevBuf,
    /// the MTP head's input rows ([HC][2 D]), draft logits and token (a chain of draft steps: draft i at dnext[i])
    mtp_in: DevBuf,
    dlogits: DevBuf,
    dnext: DevBuf,
}

/// The combine still to apply to h before the next use (h += y * 2 sigmoid(inject)): none, with y in sc.y, or
/// with y the MoE output not yet summed (the fused mix sums it itself).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Pending {
    None,
    Y,
    Moe,
}

/// Blocks of the first argmax pass.
const AMAX_BLOCKS: usize = 128;

/// The engram table, read on the CPU from the mapped file.
struct Engram {
    t: TensorInfo,
    scale: f32,
}

pub struct Engine {
    pub gpu: Gpu,
    pub cfg: Config,
    pub model: Model,
    _weights: Vec<DevBuf>,
    /// the MTP head's cache: a ring of this many cells (--draft-window), 0 the whole context
    mtp_wrap: usize,
    /// the token embeddings in mapped system RAM (`embd` points into it)
    _embd_host: flashqwen_cuda::HostBuf,
    embd: Mat,
    output: Mat,
    hc_out: Hc,
    /// the trunk's n_layer layers, then the MTP head's block when it is loaded
    layers: Vec<Layer>,
    mtp: Option<Mtp>,
    /// with the MTP head: trunk residuals ([HC D] rows) for its rows; row 0 is the last processed token's between
    /// passes
    mtp_h: Option<DevBuf>,
    /// the head's indexer key ring, kept across chained draft steps
    mtp_ring: Option<DevBuf>,
    /// the state before a speculative verify pass, for the rollback
    vsnap: Option<generate::Snapshot>,
    /// the recurrent state after each token of a verify pass (prefill.rs)
    slots: Option<prefill::Slots>,
    /// speculative decoding counts: verify passes, drafted tokens, accepted drafts
    pub spec: SpecStats,
    /// (timing) host time spent queuing verify passes
    pub enqueue_ms: std::cell::Cell<f64>,
    /// MTP drafts per pass (FLASHQWEN_DRAFT_N when loaded; 0 turns speculative decoding off, at most the loaded
    /// value's 4 and only when the head was loaded)
    pub draft_n: usize,
    /// (timing) host time gathering engram rows for short passes
    pub engram_ms: std::cell::Cell<f64>,
    /// engram rows gathered ahead: (position, its tokens back to the n-gram's first, rows)
    engram_pre: RefCell<Vec<(usize, Vec<u32>, Vec<f32>)>>,
    /// drafts from the small vocabulary (mtp.rs)
    draft_small: std::cell::Cell<bool>,
    engram: Option<Engram>,
    ple_state: Option<DevBuf>,
    /// RoPE frequencies theta_scale^p (p < n_rot / 2) as ggml computes them in f32
    rope_freq: DevBuf,
    states: Vec<LayerState>,
    sc: Scratch,
    pub max_ctx: usize,
    /// KV cache formats (keys, values)
    pub kv: (KvType, KvType),
    /// tokens processed so far (the sequence)
    pub tokens: Vec<u32>,
    /// (token, position) already in sc.tok / sc.pos from the last step's argmax: feeding that token back skips the
    /// two copies
    staged: Option<(u32, usize)>,
    /// When set, `step` records named intermediate tensors (llama.cpp's names, see tools/refdump) here.
    pub trace: Option<RefCell<Vec<(String, Vec<f32>)>>>,
    /// The token step captured as two CUDA graphs, the layers before the engram's (head) and the rest (tail),
    /// built on the first step that runs without tracing or profiling: the head runs while the CPU gathers the
    /// engram rows.
    graphs: Option<[flashqwen_cuda::cudarc::driver::CudaGraph; 2]>,
    /// Run the step kernel by kernel instead of through the graph (FLASHQWEN_NO_GRAPH=1, tracing, profiling).
    pub eager: bool,
    /// Scratch of the batched prefill, allocated on its first use.
    batch: Option<prefill::Batch>,
    /// The prompt cache's snapshot of the recurrent state (see generate.rs).
    snap: Option<generate::Snapshot>,
    /// The image encoder (an mmproj), when loaded.
    pub vision: Option<crate::vision::Vision>,
    /// The images among the tokens (and the rest of the current prompt's), in order: their cells and M-RoPE
    /// positions (`mrope_sync`).
    imgs: Vec<ImgSpan>,
    /// Images of the next `begin`'s prompt (`set_images`).
    next_images: Vec<(usize, crate::vision::Prepared)>,
    /// Image embeddings the prefill writes over the placeholder tokens' rows: (first cell, cells, rows [n][n_embd]).
    inject: RefCell<Vec<(usize, usize, DevBuf)>>,
    /// (checks) rows to inject instead of encoding the next prompt's images (the first image's)
    pub image_rows_override: Option<Vec<f32>>,
    /// parallel streams (--parallel; 1 without), each with max_ctx positions
    pub n_streams: usize,
    /// the stream the single-sequence calls (begin, prefill, generate) work on: `states`, `ple_state`, `rope_freq`
    /// are views of its slices of `mem`, and `tokens`, `imgs`, `snap` its own
    stream: usize,
    mem: StreamMem,
    parked: Vec<Parked>,
    /// the decode passes of parallel streams (par.rs)
    par: par::Par,
    /// (checks) a parallel step of one row on the selected stream runs the single-stream short pass instead of the
    /// row-table kernels (they must agree exactly)
    pub par_reference: bool,
    /// a parallel step of one row runs the single-sequence step on that stream (off for checks of the row kernels)
    pub par_single_step: bool,
    /// MoE layers with their routed experts in system RAM (--offload; off.rs)
    off: Option<off::Offload>,
}

/// An image in the cache: cells start.. (nx x ny merged tokens in raster order) and the hash of its pixels (equal
/// spans, equal cache contents).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImgSpan {
    pub start: usize,
    pub nx: usize,
    pub ny: usize,
    pub hash: u64,
}

impl ImgSpan {
    pub fn end(&self) -> usize {
        self.start + self.nx * self.ny
    }
}

/// Uploads tensors and keeps their buffers alive.
struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    bufs: Vec<DevBuf>,
    bytes: usize,
}

impl Loader<'_> {
    fn mat(&mut self, name: &str) -> Result<Mat> {
        let t = self.model.require(name)?.clone();
        let (buf, m) = ops::upload_tensor(self.gpu, self.model, &t)?;
        self.bytes += buf.bytes;
        self.bufs.push(buf);
        self.model.release(&t);
        Ok(m)
    }

    /// A table read a few rows per token (the token embeddings), kept in mapped system RAM instead of VRAM.
    fn host_mat(&mut self, name: &str) -> Result<(flashqwen_cuda::HostBuf, Mat)> {
        let t = self.model.require(name)?.clone();
        let fmt = t.ty.id();
        ensure!(codecs::supported(fmt) || codecs::is_float(fmt), "{name}: format {} has no GPU decoder", t.ty.name());
        let r = ops::host_matrix(self.gpu, fmt, t.dims[0] as usize, self.model.data(&t))?;
        self.model.release(&t);
        Ok(r)
    }

    /// A vector (norm weights, biases, conv kernels) as f32, whatever its stored type.
    fn vec_f32(&mut self, name: &str) -> Result<u64> {
        let t = self.model.require(name)?.clone();
        let fmt = t.ty.id();
        ensure!(codecs::is_float(fmt), "{name}: expected a float tensor, found {}", t.ty.name());
        let n = t.n_elements() as usize;
        let v = codecs::dequant_row(fmt, self.model.data(&t), n);
        let buf = self.gpu.upload_f32(&v)?;
        let p = buf.ptr;
        self.bytes += buf.bytes;
        self.bufs.push(buf);
        Ok(p)
    }

    /// Tensors with the same row size uploaded as one matrix, stacked row-wise per expert: for each of `experts`
    /// experts, its rows of every tensor in turn. A single format (`None` otherwise, nothing uploaded).
    fn stack(&mut self, names: &[String], experts: usize) -> Result<Option<Mat>> {
        let ts: Vec<TensorInfo> = names.iter().map(|n| self.model.require(n).cloned()).collect::<Result<_>>()?;
        let (fmt, k) = (ts[0].ty.id(), ts[0].dims[0]);
        if ts.iter().any(|t| t.ty.id() != fmt || t.dims[0] != k) {
            return Ok(None);
        }
        ensure!(codecs::supported(fmt) || codecs::is_float(fmt), "{}: format {} has no GPU decoder", ts[0].name, ts[0].ty.name());
        let total: usize = ts.iter().map(|t| t.n_bytes).sum();
        let buf = self.gpu.alloc(total + ops::PAD)?;
        let (mut off, mut gfmt) = (0, fmt);
        for e in 0..experts {
            for t in &ts {
                let per = t.n_bytes / experts;
                let (f, bytes) = ops::repack(fmt, k as usize, &self.model.data(t)[e * per..(e + 1) * per]);
                self.gpu.write(buf.ptr + off as u64, &bytes)?;
                (off, gfmt) = (off + per, f);
            }
        }
        let rows = ts.iter().map(|t| (t.n_elements() / t.dims[0]) as usize).sum();
        for t in &ts {
            self.model.release(t);
        }
        let m = Mat { ptr: buf.ptr, fmt: gfmt, n: rows, k: k as usize };
        self.bytes += buf.bytes;
        self.bufs.push(buf);
        Ok(Some(m))
    }

    fn gate_up(&mut self, gate: String, up: String, experts: usize) -> Result<GateUp> {
        Ok(match self.stack(&[gate.clone(), up.clone()], experts)? {
            Some(m) => GateUp::Stacked(m),
            None => GateUp::Split(self.mat(&gate)?, self.mat(&up)?),
        })
    }

    /// The weights of layer l (blk.l.*; the trunk's, or the MTP head's block). `staging`: the routed experts go to
    /// system RAM (returned) and the layer's expert matrices point into this staging buffer.
    fn layer(&mut self, cfg: &Config, l: usize, staging: Option<u64>) -> Result<(Layer, Option<(flashqwen_cuda::HostBuf, crate::cpu_moe::CpuLayer)>)> {
        let ld = self;
        let p = |s: &str| format!("blk.{l}.{s}");
        let mixer = if cfg.is_recurrent[l] {
            Mixer::Delta {
                qkvz: ld.mat(&p("attn_qkv_gate.weight"))?,
                ba: ld.mat(&p("ssm_beta_alpha.weight"))?,
                conv: ld.vec_f32(&p("ssm_conv1d.weight"))?,
                dt_bias: ld.vec_f32(&p("ssm_dt.bias"))?,
                ssm_a: ld.vec_f32(&p("ssm_a"))?,
                norm: ld.vec_f32(&p("ssm_norm.weight"))?,
                out: ld.mat(&p("ssm_out.weight"))?,
            }
        } else {
            Mixer::Attn {
                q: ld.mat(&p("attn_q.weight"))?,
                k: ld.mat(&p("attn_k.weight"))?,
                v: ld.mat(&p("attn_v.weight"))?,
                q_norm: ld.vec_f32(&p("attn_q_norm.weight"))?,
                k_norm: ld.vec_f32(&p("attn_k_norm.weight"))?,
                out: ld.mat(&p("attn_output.weight"))?,
                idx_k: ld.mat(&p("indexer.k_proj.weight"))?,
                idx_q: ld.mat(&p("indexer.q_proj.weight"))?,
                idx_k_norm: ld.vec_f32(&p("indexer.k_norm.weight"))?,
                idx_q_norm: ld.vec_f32(&p("indexer.q_norm.weight"))?,
            }
        };
        let ple = match &cfg.ple {
            Some(pc) if pc.layer == l => Some(PleW {
                key: ld.mat(&p("ple_key.weight"))?,
                value: ld.mat(&p("ple_value.weight"))?,
                norm_key: ld.vec_f32(&p("ple_norm_key.weight"))?,
                norm_query: ld.vec_f32(&p("ple_norm_query.weight"))?,
                norm_conv: ld.vec_f32(&p("ple_norm_conv.weight"))?,
                conv: ld.vec_f32(&p("ple_conv1d.weight"))?,
            }),
            _ => None,
        };
        let router = ld
            .stack(&[p("ffn_gate_inp.weight"), p("ffn_gate_inp_shexp.weight")], 1)?
            .filter(|m| m.fmt == codecs::F32)
            .context("router and shared-expert gate: expected F32 tensors of the same width")?;
        let (gate_up, down, host) = match staging {
            Some(st) => {
                let (gu, dn, hb, cl) = ld.host_experts(cfg, l, st)?;
                (gu, dn, Some((hb, cl)))
            }
            None => (ld.gate_up(p("ffn_gate_exps.weight"), p("ffn_up_exps.weight"), cfg.n_expert)?, ld.mat(&p("ffn_down_exps.weight"))?, None),
        };
        let moe = Moe {
            router,
            gate_up,
            down,
            sh_gate_up: ld.gate_up(p("ffn_gate_shexp.weight"), p("ffn_up_shexp.weight"), 1)?,
            sh_down: ld.mat(&p("ffn_down_shexp.weight"))?,
        };
        let hc_attn = ld.hc(&p("hc_attn"), &cfg, true)?;
        let hc_ffn = ld.hc(&p("hc_ffn"), &cfg, true)?;
        Ok((Layer { hc_attn, hc_ffn, mixer, moe, ple }, host))
    }

    fn hc(&mut self, prefix: &str, cfg: &Config, inject: bool) -> Result<Hc> {
        let down_name = if inject { format!("{prefix}_down_inject.weight") } else { format!("{prefix}_down.weight") };
        let hc = Hc { norm: self.vec_f32(&format!("{prefix}_norm.weight"))?, down: self.mat(&down_name)?, up: self.mat(&format!("{prefix}_up.weight"))?, has_inject: inject };
        ensure!(hc.down.k == cfg.hc_dim() && hc.down.n == cfg.hc_rank + if inject { cfg.hc } else { 0 }, "{down_name}: unexpected shape");
        ensure!(hc.up.k == cfg.hc_rank && hc.up.n == cfg.hc_dim(), "{prefix}_up: unexpected shape");
        Ok(hc)
    }
}

/// Attention layers with a cache: the trunk's, and the MTP head's when drafting.
fn n_attn_loaded(cfg: &Config) -> usize {
    let n = cfg.n_layer + usize::from(draft_n() > 0 && cfg.n_layer_mtp > 0);
    cfg.is_recurrent[..n].iter().filter(|r| !**r).count()
}

/// Attention layers whose cache grows with the context (not a windowed MTP head's).
fn n_attn_ctx(cfg: &Config) -> usize {
    n_attn_loaded(cfg) - usize::from(windowed(cfg))
}

/// The fixed bytes of a windowed MTP head's cache: its keys, values and pooled indexer keys.
fn window_bytes(cfg: &Config, k: KvType, v: KvType) -> usize {
    if windowed(cfg) { draft_window() * (cfg.n_head_kv * (k.row_bytes() + v.row_bytes()) + cfg.idx_head_dim * 4 / cfg.idx_block) } else { 0 }
}

/// KV cache bytes per context position (all sparse attention layers, keys and values).
pub fn kv_bytes_per_token(cfg: &Config, k: KvType, v: KvType) -> usize {
    let n_attn = n_attn_ctx(cfg);
    n_attn * cfg.n_head_kv * (k.row_bytes() + v.row_bytes())
}

/// Device bytes per context position: the KV cache, the indexer's pooled keys and the block scores of a decode step
/// and of a slice of a prefill chunk.
pub fn ctx_bytes_per_token(cfg: &Config, k: KvType, v: KvType) -> usize {
    let n_attn = n_attn_ctx(cfg);
    kv_bytes_per_token(cfg, k, v) + (n_attn * cfg.idx_head_dim * 4 + 4 * (1 + Engine::ubatch().min(prefill::SCORE_ROWS))) / cfg.idx_block
}

/// VRAM left free for everything that does not grow with the context: the decode and prefill scratch (503 MiB for
/// a full 1024-token chunk with the MTP head, 448 without), the CUDA graphs, the prompt cache snapshot and the
/// allocator's slack. On Windows an allocation past the VRAM does not fail: it pages memory out to the host and
/// decoding slows by a fifth, so this must hold the peak: about 230 MiB were left after a long prompt (256 MiB less
/// was 64 MiB short).
fn ctx_reserve() -> usize {
    const CHUNK_SCRATCH_PER_TOKEN: usize = 504 << 10;
    (472 << 20) + Engine::ubatch().max(64) * CHUNK_SCRATCH_PER_TOKEN
}
/// More with the image encoder: its output rows stay through the prefill, beside the chunk scratch.
const AUTO_CTX_RESERVE_VISION: usize = 128 << 20;

/// Device bytes of one stream's state besides its share of the context: the DeltaNet states and convs, the indexer
/// key rings and the engram conv. A parallel stream takes this twice (its state and its prompt cache snapshot).
fn stream_state_bytes(cfg: &Config) -> usize {
    let layers = (0..cfg.n_layer)
        .map(|l| {
            if cfg.is_recurrent[l] {
                (cfg.ssm_conv - 1) * cfg.ssm_conv_dim() + cfg.ssm_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim
            } else {
                cfg.idx_block * cfg.idx_head_dim
            }
        })
        .sum::<usize>();
    let ple = cfg.ple.as_ref().map_or(0, |p| (p.conv_kernel - 1) * p.ngram * cfg.hc_dim());
    4 * (layers + ple)
}

/// The longest context (a multiple of 4096, at most the model's) whose cache fits in the free VRAM.
fn auto_ctx(gpu: &Gpu, cfg: &Config, (k, v): (KvType, KvType), vision: bool, extra: usize, streams: usize) -> Result<usize> {
    let reserve = ctx_reserve() + if vision { AUTO_CTX_RESERVE_VISION } else { 0 } + extra + window_bytes(cfg, k, v);
    let room = crate::offload::effective_free_vram(gpu.free_vram()?, gpu.info.total_mem)?.saturating_sub(reserve);
    let n = (room / ctx_bytes_per_token(cfg, k, v)).min(cfg.context_length * streams) / 4096 * 4096;
    ensure!(n >= 4096, "no room for a 4096-token context with the {} KV cache ({} MiB free after the weights)", kv::pair_name(k, v), (room + reserve) >> 20);
    Ok(n)
}

fn kv_oom(cfg: &Config, max_ctx: usize, (k, v): (KvType, KvType)) -> String {
    let per = kv_bytes_per_token(cfg, k, v);
    format!(
        "no room for the {} KV cache of {max_ctx} positions ({:.1} GiB, {per} bytes per position): use a smaller --ctx or a smaller --kv (q4 takes {} bytes per position)",
        kv::pair_name(k, v),
        (per * max_ctx) as f64 / (1u64 << 30) as f64,
        kv_bytes_per_token(cfg, KvType::Q4, KvType::Q4)
    )
}

/// The engram rows of the token at `pos` of `tokens` (n_heads x head_dim values), dequantized and scaled.
fn engram_rows(cfg: &Config, model: &Model, eg: Option<&Engram>, tokens: &[u32], pos: usize) -> Result<Vec<f32>> {
    let (Some(p), Some(eg)) = (&cfg.ple, eg) else { bail!("no engram") };
    let tok = tokens[pos];
    let prev: Vec<Option<u32>> = (1..p.ngram).map(|j| pos.checked_sub(j).map(|i| tokens[i])).collect();
    let mut rows = vec![0u32; p.n_heads()];
    p.rows(tok, &prev, &mut rows);
    let fmt = eg.t.ty.id();
    let rb = codecs::row_bytes(fmt, p.head_dim);
    let data = model.data(&eg.t);
    let ranges: Vec<(usize, usize)> = rows.iter().map(|&r| (r as usize * rb, rb)).filter(|&(o, n)| o + n <= data.len()).collect();
    // rows not yet in RAM (until the background read of the table is through) load concurrently
    model.prefetch(&eg.t, &ranges);
    let mut e = Vec::with_capacity(p.n_heads() * p.head_dim);
    for &r in &rows {
        let off = r as usize * rb;
        ensure!(off + rb <= data.len(), "engram row {r} out of range");
        codecs::dequant_row_into(fmt, &data[off..off + rb], p.head_dim, &mut e);
    }
    if eg.scale != 1.0 {
        e.iter_mut().for_each(|v| *v *= eg.scale);
    }
    Ok(e)
}

fn f32buf(gpu: &Gpu, n: usize) -> Result<DevBuf> {
    gpu.alloc(n * 4)
}

/// The rope table the kernels read (mrope_pos in kernels/common.cuh): the frequencies as ggml computes them
/// (theta_scale = base^(-2 / n_rot), then theta_scale^p, in f32), each rotated pair's M-RoPE section as int bits
/// (interleaved: pair p turns with t, h or w as p % 3, while p < 3 x that section's size; the text model's
/// `rope.dimension_sections`), then the image header {delta, img_end, 0, 0} of a cache without images. The engine
/// appends room for the per-cell image positions.
pub fn rope_freqs(base: f32, n_rot: usize, sections: [u32; 4]) -> Result<Vec<f32>> {
    let ts = base.powf(-2.0 / n_rot as f32);
    let half = n_rot / 2;
    let mut t: Vec<f32> = (0..half).map(|p| ts.powf(p as f32)).collect();
    let plain = sections.iter().all(|&s| s == 0);
    for p in 0..half {
        let sec = if plain {
            0
        } else {
            match p % 3 {
                1 if p < 3 * sections[1] as usize => 1,
                2 if p < 3 * sections[2] as usize => 2,
                0 if p < 3 * sections[0] as usize => 0,
                // the fourth section (llama.cpp's z, 0 for text) would turn text differently from plain rope
                _ => bail!("rope sections {sections:?} leave pair {p} of {half} to the fourth section (unsupported)"),
            }
        };
        t.push(f32::from_bits(sec));
    }
    t.extend([0.0; 4]);
    Ok(t)
}

/// Where the per-cell image positions start in the rope table (in values).
pub fn mrope_table_off(n_rot: usize) -> usize {
    n_rot + 4
}

fn grid(n: usize) -> (u32, u32) {
    (n.div_ceil(256) as u32, 1)
}

impl Engine {
    /// Load the model (every part of a split GGUF) onto GPU 0 with room for `max_ctx` positions (0: the longest
    /// context that fits in the free VRAM, see `auto_ctx`).
    /// Which MoE layers keep their experts in system RAM (offload.rs): what the GPU needs besides the experts is
    /// every other weight, the context's cache (`max_ctx`, or MIN_AUTO_CTX for --ctx auto) and the scratch reserve.
    /// Offloading turns speculative decoding off (the MTP head's 0.6 GB go to the plan); it does not combine with
    /// parallel streams.
    fn plan_offload(gpu: &Gpu, model: &Model, cfg: &Config, kv: (KvType, KvType), max_ctx: usize, vision: bool, n: usize) -> Result<crate::offload::Plan> {
        let eb: Vec<usize> = (0..cfg.n_layer).map(|l| off::expert_bytes(model, l)).collect();
        let free = crate::offload::effective_free_vram(gpu.free_vram()?, gpu.info.total_mem)?;
        let engram = model.tensor("per_layer_token_embd.weight").map_or(0, |t| t.n_bytes);
        let make = || -> Result<crate::offload::Plan> {
            let mtp = format!("blk.{}.", cfg.n_layer);
            let exps = |name: &str| name.starts_with("blk.") && name.contains("_exps.") && !name.starts_with(&mtp);
            // every tensor the GPU holds but the experts: not the engram table and token embeddings (RAM) nor the MTP
            // head unless drafting
            let other_w: usize = model
                .tensors()
                .filter(|t| !exps(&t.name) && !t.name.starts_with("per_layer_token_embd") && t.name != "token_embd.weight" && (draft_n() > 0 || !t.name.starts_with(&mtp)))
                .map(|t| t.n_bytes + ops::PAD)
                .sum();
            let ctx = if max_ctx > 0 { max_ctx } else { MIN_AUTO_CTX.min(cfg.context_length) * n };
            let reserve = ctx_reserve() + if vision { AUTO_CTX_RESERVE_VISION } else { 0 } + (n - 1) * 2 * stream_state_bytes(cfg) + window_bytes(cfg, kv.0, kv.1);
            let other = other_w + ctx * ctx_bytes_per_token(cfg, kv.0, kv.1) + reserve;
            crate::offload::plan(&eb, other, free, &format!("for a {ctx}-token context"))
        };
        use std::sync::atomic::Ordering::Relaxed;
        let mut p = make()?;
        if p.n_cpu() > 0 && crate::offload::mode(cfg.n_layer)?.is_none() {
            // Offloading costs decode speed: first try to make room on the GPU with 512-token prompt chunks (half
            // the chunk scratch, ~8% slower prefill), then without the MTP head, then both.
            let drafting = draft_n() > 0;
            let small_ok = Self::ubatch_env().is_none();
            let tries = [(false, true), (true, false), (true, true)];
            let fit = tries.into_iter().filter(|&(off, small)| (drafting || !off) && (small_ok || !small)).find_map(|(off, small)| {
                DRAFTS_OFF.store(off, Relaxed);
                SMALL_CHUNKS.store(small, Relaxed);
                make().ok().filter(|q| q.n_cpu() == 0).map(|q| (q, off, small))
            });
            match fit {
                Some((q, off, small)) => {
                    p = q;
                    let what = match (off, small) {
                        (false, _) => "512-token prompt chunks",
                        (true, false) => "speculative decoding off (the MTP head takes 0.6 GB)",
                        (true, true) => "speculative decoding off and 512-token prompt chunks",
                    };
                    eprintln!("note: {what}, so the whole model fits on the GPU");
                }
                None => {
                    SMALL_CHUNKS.store(false, Relaxed);
                    DRAFTS_OFF.store(drafting, Relaxed);
                    p = make()?;
                }
            }
        }
        if p.n_cpu() > 0 && DRAFTS_OFF.load(Relaxed) | (draft_n() > 0) {
            DRAFTS_OFF.store(true, Relaxed);
            p = make()?;
            eprintln!("note: speculative decoding is off while MoE layers run on the CPU (the MTP head's memory goes to the model)");
        }
        ensure!(p.n_cpu() == 0 || n == 1, "--parallel needs the whole model on the GPU, but {} MoE layers would have to go to the CPU: use a smaller --ctx or --kv q4", p.n_cpu());
        crate::offload::check_ram(&p, engram)?;
        Ok(p)
    }

    pub fn load(path: &str, max_ctx: usize) -> Result<Self> {
        Self::load_with(path, max_ctx, None)
    }

    /// `load`, with the image encoder of an mmproj GGUF: (path, min image tokens, max image tokens; 0 the defaults).
    pub fn load_with(path: &str, max_ctx: usize, mmproj: Option<(&str, usize, usize)>) -> Result<Self> {
        let t0 = Instant::now();
        let model = Model::open(path)?;
        let n_vocab = model.require("token_embd.weight")?.dims[1] as usize;
        let cfg = Config::from_gguf(model.meta())?.with_vocab(n_vocab);
        ensure!(max_ctx <= cfg.context_length * n_streams_env(), "--ctx {max_ctx} is above the model's context length {} (per stream)", cfg.context_length);
        ensure!(cfg.idx_head_dim <= 1024 && cfg.idx_top_k / cfg.idx_block >= 1, "unsupported indexer shape");
        ensure!(cfg.ssm_head_dim == 128, "DeltaNet head size {} (the kernels take 128)", cfg.ssm_head_dim);
        ensure!(cfg.head_dim == 256, "attention head size {} (the kernels take 256)", cfg.head_dim);
        ensure!([1, 2, 4, 8].contains(&(cfg.n_head / cfg.n_head_kv.max(1))), "{} query heads per KV head (the kernels take 1, 2, 4 or 8)", cfg.n_head / cfg.n_head_kv.max(1));
        let kv = KvType::from_env()?;
        ensure!(cfg.n_expert <= 256 && cfg.n_expert_used <= 32 && cfg.n_embd % 256 == 0, "more than 256 experts or an embedding width not a multiple of 256");
        ensure!(cfg.n_ff_shexp == cfg.n_ff_exp && cfg.n_ff_exp % 32 == 0, "shared expert size {} differs from the experts' {}", cfg.n_ff_shexp, cfg.n_ff_exp);
        let gpu = Gpu::new(0)?;
        // the image encoder first: its memory counts in the offload plan (its scratch takes the prefill chunk's place
        // while it runs)
        let vision = match mmproj {
            Some((path, lo, hi)) => {
                let v = crate::vision::Vision::load(&gpu, path, lo, hi)?;
                ensure!(v.p.out == cfg.n_embd, "the mmproj's output width {} is not the model's embedding width {}", v.p.out, cfg.n_embd);
                ensure!(cfg.ple.as_ref().is_some_and(|p| p.image_token != 0), "the model names no image token (ple.image_token_id)");
                Some(v)
            }
            None => None,
        };
        let n = n_streams_env();
        let plan = Self::plan_offload(&gpu, &model, &cfg, kv, max_ctx, vision.is_some(), n)?;
        let staging = if plan.n_cpu() > 0 { Some(gpu.alloc(plan.staging).context("the GPU staging buffer for offloaded experts")?) } else { None };
        let mut ld = Loader { gpu: &gpu, model: &model, bufs: Vec::new(), bytes: 0 };
        let (mut host_bufs, mut cpu_layers): (Vec<Option<flashqwen_cuda::HostBuf>>, Vec<Option<crate::cpu_moe::CpuLayer>>) = (Vec::new(), Vec::new());
        let mut host_bytes = 0usize;

        // one row per token: read over PCIe from system RAM, the VRAM goes to the context
        let (embd_host, embd) = ld.host_mat("token_embd.weight")?;
        let output = ld.mat("output.weight")?;
        let hc_out = ld.hc("output_hc", &cfg, false)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let st = staging.as_ref().filter(|_| plan.on_cpu[l]).map(|b| b.ptr);
            let (layer, host) = ld.layer(&cfg, l, st)?;
            layers.push(layer);
            match host {
                Some((hb, cl)) => {
                    host_bytes += hb.bytes;
                    host_bufs.push(Some(hb));
                    cpu_layers.push(Some(cl));
                }
                None => {
                    host_bufs.push(None);
                    cpu_layers.push(None);
                }
            }
            let ram = if host_bytes > 0 { format!(", {:.1} GB in RAM", host_bytes as f64 / 1e9) } else { String::new() };
            eprint!("\rloading: layer {}/{} ({:.1} GB{ram})", l + 1, cfg.n_layer, ld.bytes as f64 / 1e9);
        }
        // the MTP head (layer n_layer) only when drafting
        let mtp = if draft_n() > 0 && cfg.n_layer_mtp > 0 {
            let l = cfg.n_layer;
            layers.push(ld.layer(&cfg, l, None)?.0);
            let p = |s: &str| format!("blk.{l}.nextn.{s}");
            let m = Mtp { eh_proj: ld.mat(&p("eh_proj.weight"))?, enorm: ld.vec_f32(&p("enorm.weight"))?, hnorm: ld.vec_f32(&p("hnorm.weight"))?, hc_head: ld.hc(&format!("blk.{l}.nextn.hc_head"), &cfg, false)? };
            ensure!(m.eh_proj.k == 2 * cfg.n_embd && m.eh_proj.n == cfg.n_embd, "nextn.eh_proj: unexpected shape");
            eprint!("\rloading: MTP head ({:.1} GB)      ", ld.bytes as f64 / 1e9);
            Some(m)
        } else {
            None
        };

        eprintln!();
        let weight_bytes = ld.bytes;
        let weights = std::mem::take(&mut ld.bufs);

        let engram = match &cfg.ple {
            Some(_) => {
                let t = model.require("per_layer_token_embd.weight")?.clone();
                ensure!(t.dims[0] as usize == cfg.ple.as_ref().unwrap().head_dim, "engram row size {} differs from the PLE head size", t.dims[0]);
                let scale = match model.tensor("per_layer_token_embd.scale") {
                    Some(s) => f32::from_le_bytes(model.data(s)[..4].try_into().unwrap()),
                    None => 1.0,
                };
                // the table is read at 16 random rows per token: from RAM once this background read is through, not
                // from the disk (FLASHQWEN_NO_WARM=1 leaves it to the OS cache)
                if !std::env::var("FLASHQWEN_NO_WARM").is_ok_and(|v| v == "1") {
                    model.warm(&t);
                    // FLASHQWEN_WAIT_WARM=1: wait for it (benchmarks: rows read from the disk skew the timings)
                    if std::env::var("FLASHQWEN_WAIT_WARM").is_ok_and(|v| v == "1") {
                        let t0 = std::time::Instant::now();
                        model.wait_warm();
                        eprintln!("engram table read in {:.1} s", t0.elapsed().as_secs_f64());
                    }
                }
                Some(Engram { t, scale })
            }
            None => None,
        };

        let (d, hcd) = (cfg.n_embd, cfg.hc_dim());
        // parallel streams: the context (given or auto) divided between them, each with its own states
        ensure!(n == 1 || mtp.is_none(), "speculative decoding (--draft-n) does not combine with --parallel yet: pass --draft-n 0");
        let total = if max_ctx == 0 { auto_ctx(&gpu, &cfg, kv, vision.is_some(), (n - 1) * 2 * stream_state_bytes(&cfg), n)? } else { max_ctx };
        // (a multiple of the indexer block per stream: the streams' pooled keys follow each other; a lone stream
        // takes at least one block, so a short validate or test run is not refused)
        let max_ctx = if n == 1 { total.max(256) } else { total / n / 256 * 256 };
        ensure!(max_ctx >= 256, "--ctx {total} leaves less than 256 positions per stream for --parallel {n}");
        // a windowed MTP head: its cache a ring of draft_window() cells (when shorter than the context)
        let mtp_wrap = if windowed(&cfg) && draft_window() < max_ctx { draft_window() } else { 0 };
        let mut states = Vec::with_capacity(layers.len());
        for l in 0..layers.len() {
            let cells = if l == cfg.n_layer && mtp_wrap > 0 { mtp_wrap } else { max_ctx };
            states.push(if cfg.is_recurrent[l] {
                LayerState::Delta {
                    conv: f32buf(&gpu, n * (cfg.ssm_conv - 1) * cfg.ssm_conv_dim())?,
                    s: f32buf(&gpu, n * cfg.ssm_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim)?,
                }
            } else {
                let rows = n * cells * cfg.n_head_kv;
                LayerState::Attn {
                    k: gpu.alloc(rows * kv.0.row_bytes()).with_context(|| kv_oom(&cfg, n * max_ctx, kv))?,
                    v: gpu.alloc(rows * kv.1.row_bytes()).with_context(|| kv_oom(&cfg, n * max_ctx, kv))?,
                    // the raw indexer keys of the block being filled (a ring of idx_block keys)
                    kraw: f32buf(&gpu, n * cfg.idx_block * cfg.idx_head_dim)?,
                    kpool: f32buf(&gpu, n * cells.div_ceil(cfg.idx_block) * cfg.idx_head_dim)?,
                }
            });
        }
        let ple_mem = match &cfg.ple {
            Some(p) => Some(f32buf(&gpu, n * (p.conv_kernel - 1) * p.ngram * hcd)?),
            None => None,
        };
        let eu = cfg.n_expert_used;
        let qkvz_n = layers.iter().find_map(|l| if let Mixer::Delta { qkvz, .. } = &l.mixer { Some(qkvz.n) } else { None }).unwrap_or(0);
        // two blocks per SM over the KV heads
        let attn_ns = (2 * gpu.info.sm_count as usize / cfg.n_head_kv.max(1)).clamp(1, 64);
        let sc = Scratch {
            h: f32buf(&gpu, hcd)?,
            xn: f32buf(&gpu, hcd)?,
            li: f32buf(&gpu, cfg.hc_rank + cfg.hc)?,
            lo: f32buf(&gpu, cfg.hc_rank)?,
            inject: f32buf(&gpu, cfg.hc)?,
            gate: f32buf(&gpu, hcd)?,
            x: f32buf(&gpu, d)?,
            y: f32buf(&gpu, d)?,
            q8: Q8::new(&gpu, hcd.max((eu + 1) * cfg.n_ff_exp).max(cfg.n_head * cfg.head_dim).max(if mtp.is_some() { 2 * hcd } else { 0 }))?,
            qkvz: f32buf(&gpu, qkvz_n)?,
            ba: f32buf(&gpu, 2 * cfg.ssm_v_heads)?,
            conv: f32buf(&gpu, cfg.ssm_conv_dim())?,
            dno: f32buf(&gpu, cfg.ssm_value_dim())?,
            dn: f32buf(&gpu, cfg.ssm_value_dim())?,
            qg: f32buf(&gpu, 2 * cfg.n_head * cfg.head_dim)?,
            kin: f32buf(&gpu, cfg.n_head_kv * cfg.head_dim)?,
            vin: f32buf(&gpu, cfg.n_head_kv * cfg.head_dim)?,
            qrot: f32buf(&gpu, cfg.n_head * cfg.head_dim)?,
            att: f32buf(&gpu, cfg.n_head * cfg.head_dim)?,
            
            attn_ns,
            attn_part: f32buf(&gpu, cfg.n_head * attn_ns * cfg.head_dim)?,
            attn_ml: f32buf(&gpu, cfg.n_head * attn_ns * 2)?,
            qi: f32buf(&gpu, cfg.idx_n_head * cfg.idx_head_dim)?,
            iscore: f32buf(&gpu, max_ctx.div_ceil(cfg.idx_block))?,
            cells: gpu.alloc((cfg.idx_top_k + cfg.idx_block) * 4)?,
            n_cells: gpu.alloc(4)?,
            router: f32buf(&gpu, cfg.n_expert + 1)?,
            ids: gpu.alloc(eu * 4)?,
            wts: f32buf(&gpu, eu)?,
            done: gpu.alloc(4)?,
            next_host: gpu.alloc_host(64, true)?,
            drafts_host: gpu.alloc_host(64, true)?,
            eg: f32buf(&gpu, (eu + 1) * 2 * cfg.n_ff_exp)?,
            ed: f32buf(&gpu, (eu + 1) * d)?,
            e: f32buf(&gpu, d)?,
            key: f32buf(&gpu, hcd)?,
            keyn: f32buf(&gpu, hcd)?,
            qn: f32buf(&gpu, hcd)?,
            pgate: f32buf(&gpu, cfg.hc)?,
            val: f32buf(&gpu, d)?,
            gv: f32buf(&gpu, hcd)?,
            u: f32buf(&gpu, hcd)?,
            pconv: f32buf(&gpu, hcd)?,
            tok: gpu.alloc(4)?,
            logits: f32buf(&gpu, n_vocab)?,
            pos: gpu.alloc(4)?,
            kr: f32buf(&gpu, cfg.idx_head_dim)?,
            inv: f32buf(&gpu, cfg.hc * cfg.n_embd.div_ceil(256))?,
            amax_v: f32buf(&gpu, AMAX_BLOCKS)?,
            amax_i: gpu.alloc(AMAX_BLOCKS * 4)?,
            next: gpu.alloc(4)?,
            pen: gpu.alloc(generate::MAX_PENALIZED * 8)?,
            mtp_in: f32buf(&gpu, if mtp.is_some() { 2 * hcd } else { 1 })?,
            dlogits: f32buf(&gpu, if mtp.is_some() { n_vocab } else { 1 })?,
            dnext: gpu.alloc(64)?,
        };
        let off = match staging {
            Some(st) => Some(off::Offload::new(&gpu, &cfg, plan.on_cpu.clone(), host_bufs, cpu_layers, st)?),
            None => None,
        };
        let streams = if n > 1 { format!(" x {n} streams") } else { String::new() };
        let offl = off.as_ref().map_or(String::new(), |o| format!(" | {} of {} MoE layers on the CPU ({:.2} GB of experts in RAM, {})", o.n_cpu_decode(), cfg.n_layer, o.host_bytes as f64 / 1e9, o.describe()));
        eprintln!("loaded {:.2} GB of weights in {:.1} s | context {max_ctx} tokens{streams}, {} KV cache{offl}", weight_bytes as f64 / 1e9, t0.elapsed().as_secs_f64(), kv::pair_name(kv.0, kv.1));
        let mut rope = rope_freqs(cfg.rope_base, cfg.n_rot, cfg.rope_sections)?;
        rope.resize(mrope_table_off(cfg.n_rot) + 3 * max_ctx, 0.0);
        let rope_mem = gpu.upload_f32(&rope.repeat(n))?;
        let mem = StreamMem { states, ple: ple_mem, rope: rope_mem };
        let (states, ple_state, rope_freq) = mem.view(n, 0);
        let par = par::Par::new(&gpu, n)?;
        let mtp_h = match &mtp {
            Some(_) => {
                let b = f32buf(&gpu, (Self::ubatch().max(prefill::VERIFY_MAX) + 1) * hcd)?;
                gpu.write(b.ptr, &vec![0u8; b.bytes])?;
                Some(b)
            }
            None => None,
        };
        let mtp_ring = match &mtp {
            Some(_) => Some(f32buf(&gpu, cfg.idx_block * cfg.idx_head_dim)?),
            None => None,
        };
        Ok(Self { gpu, cfg, model, mtp_wrap, _weights: weights, _embd_host: embd_host, embd, output, hc_out, layers, mtp, mtp_h, mtp_ring, vsnap: None, slots: None, spec: SpecStats::default(), enqueue_ms: Default::default(), draft_n: draft_n(), engram_ms: Default::default(), engram_pre: Default::default(), draft_small: Default::default(), engram, ple_state, rope_freq, states, sc, max_ctx, kv, tokens: Vec::new(), staged: None, trace: None, graphs: None, eager: std::env::var("FLASHQWEN_NO_GRAPH").is_ok_and(|v| v == "1"), batch: None, snap: None, vision, imgs: Vec::new(), next_images: Vec::new(), inject: Default::default(), image_rows_override: None, n_streams: n, stream: 0, mem, parked: (0..n).map(|_| Parked::default()).collect(), par, par_reference: false, par_single_step: true, off })
    }

    /// The ring size of layer l's cache for the kernels (0: the whole context).
    pub(crate) fn wrap(&self, l: usize) -> i32 {
        if l == self.cfg.n_layer { self.mtp_wrap as i32 } else { 0 }
    }

    /// Forget the sequence: zero every recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        let zero = |b: &DevBuf| self.gpu.write(b.ptr, &vec![0u8; b.bytes]);
        for s in &self.states {
            if let LayerState::Delta { conv, s } = s {
                zero(conv)?;
                zero(s)?;
            }
        }
        if let Some(p) = &self.ple_state {
            zero(p)?;
        }
        if let Some(h) = &self.mtp_h {
            // the head's row at position 0 has no residual before it
            self.gpu.write(h.ptr, &vec![0u8; self.cfg.hc_dim() * 4])?;
        }
        self.tokens.clear();
        self.staged = None;
        if let Some(s) = &mut self.snap {
            s.forget();
        }
        if !self.imgs.is_empty() {
            self.imgs.clear();
            self.mrope_sync()?;
        }
        Ok(())
    }

    /// Write the images' M-RoPE positions into the rope table (layout: mrope_pos in kernels/common.cuh). An image
    /// of nx x ny tokens from cell s, whose text position would be r0 = s - delta, puts cell s + i at (t, h, w) =
    /// (r0, r0 + i / nx, r0 + i % nx); the text after it goes on from r0 + max(nx, ny) (delta grows by
    /// nx ny - max(nx, ny)). The table covers the cells up to the last image's end; later cells are cell - delta.
    pub(crate) fn mrope_sync(&self) -> Result<()> {
        let mut head = [0i32; 4];
        let mut table: Vec<i32> = Vec::new();
        // FLASHQWEN_NO_MROPE=1 (checks): images at plain sequential positions
        let plain = std::env::var("FLASHQWEN_NO_MROPE").is_ok_and(|v| v == "1");
        if let Some(last) = self.imgs.last().filter(|_| !plain) {
            table.reserve(3 * last.end());
            let (mut delta, mut cell) = (0usize, 0usize);
            for s in &self.imgs {
                while cell < s.start {
                    let v = (cell - delta) as i32;
                    table.extend([v, v, v]);
                    cell += 1;
                }
                let r0 = (s.start - delta) as i32;
                for i in 0..s.nx * s.ny {
                    table.extend([r0, r0 + (i / s.nx) as i32, r0 + (i % s.nx) as i32]);
                }
                cell = s.end();
                delta += s.nx * s.ny - s.nx.max(s.ny);
            }
            head = [delta as i32, last.end() as i32, 0, 0];
        }
        // the header right after the frequencies and sections (n_rot values), the per-cell table after it
        if !table.is_empty() {
            self.gpu.write(self.rope_freq.ptr + (mrope_table_off(self.cfg.n_rot) * 4) as u64, flashqwen_cuda::as_bytes(&table))?;
        }
        self.gpu.write(self.rope_freq.ptr + (self.cfg.n_rot * 4) as u64, flashqwen_cuda::as_bytes(&head))
    }

    /// The image placeholder token (the PLE metadata's; 0 when the model names none).
    pub fn image_token(&self) -> u32 {
        self.cfg.ple.as_ref().map_or(0, |p| p.image_token)
    }

    /// The images of the next `begin` (or `generate`) prompt: (index of the image's first placeholder token in the
    /// prompt, the prepared image). Each image's placeholders are `nx x ny` image tokens in a row.
    pub fn set_images(&mut self, images: Vec<(usize, crate::vision::Prepared)>) {
        self.next_images = images;
    }

    /// Write the image rows of the chunk at b.pos0 (t tokens) over the embeddings at `x` (prompt passes only).
    pub(crate) fn inject_rows(&self, x: u64, t: usize) -> Result<()> {
        let b = self.batch.as_ref().unwrap();
        let inj = self.inject.borrow();
        if b.short.get() || inj.is_empty() {
            return Ok(());
        }
        let (pos0, rb) = (b.pos0.get(), self.cfg.n_embd * 4);
        for (start, n, e) in inj.iter() {
            let (lo, hi) = (pos0.max(*start), (pos0 + t).min(start + n));
            if lo < hi {
                self.gpu.copy(x + ((lo - pos0) * rb) as u64, e.at((lo - start) * rb), (hi - lo) * rb)?;
            }
        }
        Ok(())
    }

    /// Record `n` floats at `ptr` under `name` when tracing.
    fn tap(&self, name: impl FnOnce() -> String, ptr: u64, n: usize) -> Result<()> {
        if let Some(t) = &self.trace {
            let v = self.gpu.read_f32(ptr, n)?;
            t.borrow_mut().push((name(), v));
        }
        Ok(())
    }

    /// While tracing: q and k after the conv and their l2 norm (as llama.cpp's q/k_conv_predelta).
    fn tap_delta(&self, l: usize) -> Result<()> {
        let Some(t) = &self.trace else { return Ok(()) };
        let c = &self.cfg;
        let n = c.ssm_k_heads * 128;
        let conv = self.gpu.read_f32(self.sc.conv.ptr, 2 * n)?;
        let mut t = t.borrow_mut();
        t.push((format!("conv_output_silu-{l}"), self.gpu.read_f32(self.sc.conv.ptr, c.ssm_conv_dim())?));
        for (i, name) in ["q_conv_predelta", "k_conv_predelta"].iter().enumerate() {
            let mut v = conv[i * n..(i + 1) * n].to_vec();
            for h in v.chunks_mut(128) {
                let nrm = h.iter().map(|x| x * x).sum::<f32>().sqrt().max(c.rms_eps);
                h.iter_mut().for_each(|x| *x /= nrm);
            }
            t.push((format!("{name}-{l}"), v));
        }
        Ok(())
    }

    /// While tracing: the routed sum and the gated shared expert, rebuilt on the CPU from the MoE scratch.
    fn tap_moe(&self, l: usize) -> Result<()> {
        let Some(t) = &self.trace else { return Ok(()) };
        let (c, s) = (&self.cfg, &self.sc);
        let (d, eu) = (c.n_embd, c.n_expert_used);
        let ed = self.gpu.read_f32(s.ed.ptr, eu * d)?;
        let wts = self.gpu.read_f32(s.wts.ptr, eu)?;
        let sd = self.gpu.read_f32(s.ed.at(c.n_expert_used * d * 4), d)?;
        let sg = self.gpu.read_f32(s.router.at(c.n_expert * 4), 1)?[0];
        let routed: Vec<f32> = (0..d).map(|i| (0..eu).map(|e| wts[e] * ed[e * d + i]).sum()).collect();
        let g = 1.0 / (1.0 + (-sg).exp());
        let mut t = t.borrow_mut();
        t.push((format!("ffn_moe_out-{l}"), routed));
        t.push((format!("ffn_moe_logits-{l}"), self.gpu.read_f32(s.router.ptr, c.n_expert)?));
        t.push((format!("ffn_shexp-{l}"), sd.clone()));
        t.push((format!("shared_expert_gate-{l}"), vec![sg]));
        t.push((format!("ffn_shexp_gated-{l}"), sd.iter().map(|v| v * g).collect()));
        Ok(())
    }

    fn launch(&self, name: &str, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.gpu.launch(name, grid, block, args)
    }

    /// y (+)= W x with x quantized into the shared q8 scratch first (for quantized W).
    fn mv(&self, w: &Mat, x: u64, y: u64) -> Result<()> {
        if !codecs::is_float(w.fmt) {
            self.sc.q8.quantize(&self.gpu, x, w.k)?;
        }
        ops::matvec(&self.gpu, w, x, &self.sc.q8, y, false)
    }

    /// Several matrices reading the same x: quantize once, and one launch for each group of the same format
    /// (ops::matvec_multi) where it can.
    fn mv_shared(&self, x: u64, k: usize, outs: &[(&Mat, u64)]) -> Result<()> {
        if outs.iter().any(|(w, _)| !codecs::is_float(w.fmt)) {
            self.sc.q8.quantize(&self.gpu, x, k)?;
        }
        let mut done = vec![false; outs.len()];
        for i in 0..outs.len() {
            if done[i] {
                continue;
            }
            let group: Vec<usize> = (i..outs.len()).filter(|&j| !done[j] && outs[j].0.fmt == outs[i].0.fmt && outs[j].0.k == outs[i].0.k).collect();
            let mats: Vec<(&Mat, u64)> = group.iter().map(|&j| outs[j]).collect();
            if ops::matvec_multi(&self.gpu, &mats, x, &self.sc.q8)? {
                group.iter().for_each(|&j| done[j] = true);
            } else {
                ops::matvec(&self.gpu, outs[i].0, x, &self.sc.q8, outs[i].1, false)?;
                done[i] = true;
            }
        }
        Ok(())
    }

    fn rms(&self, x: u64, w: u64, y: u64, groups: usize, d: usize, w_stride: usize) -> Result<()> {
        self.launch("fq_rms", (groups as u32, 1), 256, &[Arg::Ptr(x), Arg::Ptr(w), Arg::Ptr(y), Arg::I32(d as i32), Arg::I32(w_stride as i32), Arg::F32(self.cfg.rms_eps)])
    }

    /// The hyper-connection mix of `h`: block input into sc.x, inject weights into sc.inject (when fused). First
    /// the pending combine of the previous block's output (`hc_post`; Pending::Moe only when fused).
    fn hc_mix(&self, hc: &Hc, pend: Pending) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        if self.hc_fused(hc) {
            let (nr, k) = (hc.down.n, hc.down.k);
            let (y, inj) = match pend {
                Pending::None => (0, 0),
                Pending::Y => (s.y.ptr, s.inject.ptr),
                Pending::Moe => (0, s.inject.ptr),
            };
            let (ed, wts, sd, sg) = if pend == Pending::Moe { (s.ed.ptr, s.wts.ptr, s.ed.at(c.n_expert_used * c.n_embd * 4), s.router.at(c.n_expert * 4)) } else { (0, 0, 0, 0) };
            let nb = c.n_embd / 256;
            self.launch(
                "fq_hc_norm",
                (c.hc as u32, nb as u32),
                256,
                &[
                    (&s.h).into(),
                    Arg::Ptr(y),
                    Arg::Ptr(inj),
                    Arg::Ptr(ed),
                    Arg::Ptr(wts),
                    Arg::Ptr(sd),
                    Arg::Ptr(sg),
                    Arg::I32(c.n_expert_used as i32),
                    Arg::Ptr(hc.norm),
                    (&s.q8.xq).into(),
                    (&s.q8.xd).into(),
                    (&s.inv).into(),
                    Arg::I32(c.n_embd as i32),
                ],
            )?;
            let t = ops::tpr(&self.gpu, nr, k, 1).clamp(32, 64);
            let inj = if hc.has_inject { s.inject.ptr } else { 0 };
            self.launch(
                &format!("fq_hc_down_{}", hc.down.fmt),
                ((nr * t).div_ceil(256) as u32, 1),
                256,
                &[
                    (&s.q8.xq).into(),
                    (&s.q8.xd).into(),
                    Arg::Ptr(hc.down.ptr),
                    Arg::I32(nr as i32),
                    Arg::I32((k / c.hc) as i32),
                    Arg::I32(c.hc_rank as i32),
                    Arg::I32(c.hc as i32),
                    (&s.lo).into(),
                    Arg::Ptr(inj),
                    Arg::I32(t as i32),
                    (&s.inv).into(),
                    Arg::I32(nb as i32),
                    Arg::F32(c.rms_eps),
                ],
            )?;
            let e = 32 / c.hc;
            return self.launch(
                &format!("fq_hc_mix2_{}", hc.up.fmt),
                ((c.n_embd / e) as u32, 1),
                256,
                &[
                    (&s.lo).into(),
                    Arg::Ptr(hc.up.ptr),
                    (&s.h).into(),
                    Arg::Ptr(hc.norm),
                    (&s.inv).into(),
                    Arg::I32(nb as i32),
                    Arg::F32(c.rms_eps),
                    (&s.gate).into(),
                    (&s.x).into(),
                    Arg::I32(c.hc as i32),
                    Arg::I32(c.n_embd as i32),
                ],
            );
        }
        ensure!(pend != Pending::Moe, "a deferred MoE sum before an unfused mix");
        if pend == Pending::Y {
            self.hc_post()?;
        }
        self.rms(s.h.ptr, hc.norm, s.xn.ptr, c.hc, c.n_embd, c.n_embd)?;
        self.mv(&hc.down, s.xn.ptr, s.li.ptr)?;
        let inj = if hc.has_inject { s.inject.ptr } else { 0 };
        self.launch("fq_hc_lo", grid(c.hc_rank + c.hc), 256, &[(&s.li).into(), (&s.lo).into(), Arg::Ptr(inj), Arg::I32(c.hc_rank as i32), Arg::I32(c.hc as i32)])?;
        self.mv(&hc.up, s.lo.ptr, s.gate.ptr)?;
        self.launch("fq_hc_pre", grid(c.n_embd), 256, &[(&s.xn).into(), (&s.gate).into(), (&s.x).into(), Arg::I32(c.n_embd as i32), Arg::I32(c.hc as i32)])
    }

    /// The fused mix applies: its shape (at most 8 streams of 256 k <= 4096 values, rank 256, 32 / HC whole) and
    /// formats with a fused kernel (FLASHQWEN_NO_FUSE=1 turns it off).
    fn hc_fused(&self, hc: &Hc) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("FLASHQWEN_NO_FUSE").is_ok_and(|v| v == "1"));
        let c = &self.cfg;
        let fmts = [8u32, 12, 13, 14, 23, codecs::Q8_0R];
        !off && !ops::f32_act() && c.n_embd % 256 == 0 && c.n_embd <= 4096 && c.hc <= 8 && c.hc_rank == 256 && 32 % c.hc == 0 && c.n_embd % (32 / c.hc) == 0 && fmts.contains(&hc.down.fmt) && fmts.contains(&hc.up.fmt)
    }

    fn hc_post(&self) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        self.launch("fq_hc_post", grid(c.hc_dim()), 256, &[(&s.h).into(), (&s.y).into(), (&s.inject).into(), Arg::I32(c.n_embd as i32), Arg::I32(c.hc as i32)])
    }

    /// Engram rows of the token at `pos` of self.tokens, gathered and dequantized on the CPU into sc.e.
    fn ple_embed(&self, pos: usize) -> Result<()> {
        if self.engram.is_none() {
            return Ok(());
        }
        let t = std::time::Instant::now();
        let e = self.engram_rows(pos)?;
        self.engram_ms.set(self.engram_ms.get() + t.elapsed().as_secs_f64() * 1e3);
        self.gpu.write(self.sc.e.ptr, flashqwen_cuda::as_bytes(&e))
    }

    /// The engram rows of the token at `pos` of self.tokens (n_heads x head_dim values), dequantized and scaled.
    fn engram_rows(&self, pos: usize) -> Result<Vec<f32>> {
        // gathered ahead (engram_prepare) for these tokens?
        let n = self.cfg.ple.as_ref().map_or(1, |p| p.ngram);
        let ctx = &self.tokens[(pos + 1).saturating_sub(n)..=pos];
        let mut pre = self.engram_pre.borrow_mut();
        if let Some(i) = pre.iter().position(|(p, c, _)| *p == pos && c == ctx) {
            return Ok(pre.swap_remove(i).2);
        }
        pre.clear();
        drop(pre);
        engram_rows(&self.cfg, &self.model, self.engram.as_ref(), &self.tokens, pos)
    }

    /// The engram rows of `tok` at position `pos` after the tokens `prev` (the last ones before it), gathered ahead
    /// of the pass that runs it (`engram_rows` takes them from there).
    pub(super) fn engram_prepare(&self, pos: usize, prev: &[u32], tok: u32) -> Result<()> {
        if self.engram.is_none() {
            return Ok(());
        }
        let n = self.cfg.ple.as_ref().map_or(1, |p| p.ngram);
        let mut ctx: Vec<u32> = prev[prev.len().saturating_sub(n - 1)..].to_vec();
        ctx.push(tok);
        let rows = engram_rows(&self.cfg, &self.model, self.engram.as_ref(), &ctx, ctx.len() - 1)?;
        self.engram_pre.borrow_mut().push((pos, ctx, rows));
        Ok(())
    }

    fn ple(&self, w: &PleW) -> Result<()> {
        let c = &self.cfg;
        let p = c.ple.as_ref().unwrap();
        let s = &self.sc;
        let (d, hcn, hcd) = (c.n_embd, c.hc, c.hc_dim());
        self.mv_shared(s.e.ptr, d, &[(&w.key, s.key.ptr), (&w.value, s.val.ptr)])?;
        self.rms(s.key.ptr, w.norm_key, s.keyn.ptr, hcn, d, d)?;
        self.rms(s.h.ptr, w.norm_query, s.qn.ptr, hcn, d, d)?;
        self.launch("fq_ple_gate", (hcn as u32, 1), 256, &[(&s.keyn).into(), (&s.qn).into(), (&s.pgate).into(), Arg::I32(d as i32)])?;
        self.launch("fq_ple_gv", grid(hcd), 256, &[(&s.val).into(), (&s.pgate).into(), (&s.gv).into(), Arg::I32(d as i32), Arg::I32(hcn as i32)])?;
        self.rms(s.gv.ptr, w.norm_conv, s.u.ptr, hcn, d, d)?;
        let st = self.ple_state.as_ref().unwrap();
        self.launch(
            "fq_conv",
            grid(hcd),
            256,
            &[(&s.u).into(), st.into(), Arg::Ptr(w.conv), (&s.pconv).into(), Arg::I32(hcd as i32), Arg::I32(p.conv_kernel as i32), Arg::I32(p.ngram as i32)],
        )?;
        self.launch("fq_add2", grid(hcd), 256, &[(&s.h).into(), (&s.gv).into(), (&s.pconv).into(), Arg::I32(hcd as i32)])
    }

    fn deltanet(&self, l: usize) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let Mixer::Delta { qkvz, ba, conv, dt_bias, ssm_a, norm, out } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Delta { conv: cst, s: sst } = &self.states[l] else { unreachable!() };
        let cd = c.ssm_conv_dim();
        if [8u32, 12, 13, 14, 23, codecs::Q8_0R].contains(&qkvz.fmt) && !ops::f32_act() {
            // the input projection with the conv as its epilogue (fq_mv_conv), then beta / alpha
            s.q8.quantize(&self.gpu, s.x.ptr, c.n_embd)?;
            let t = ops::tpr(&self.gpu, qkvz.n, qkvz.k, 1).clamp(16, 64);
            // beta / alpha in the same launch when it is repacked Q8_0 with the same input width
            let with_ba = ba.fmt == codecs::Q8_0R && ba.k == qkvz.k;
            let nb = if with_ba { ba.n } else { 0 };
            self.launch(
                &format!("fq_mv_conv_{}", qkvz.fmt),
                (((qkvz.n * t).div_ceil(256) + (nb * t).div_ceil(256)) as u32, 1),
                256,
                &[
                    Arg::Ptr(qkvz.ptr),
                    (&s.q8.xq).into(),
                    (&s.q8.xd).into(),
                    (&s.qkvz).into(),
                    Arg::I32(qkvz.n as i32),
                    Arg::I32(qkvz.k as i32),
                    Arg::I32(cd as i32),
                    cst.into(),
                    Arg::Ptr(*conv),
                    (&s.conv).into(),
                    Arg::I32(c.ssm_conv as i32),
                    Arg::I32(t as i32),
                    Arg::Ptr(ba.ptr),
                    (&s.ba).into(),
                    Arg::I32(nb as i32),
                ],
            )?;
            if !with_ba {
                ops::matvec(&self.gpu, ba, s.x.ptr, &s.q8, s.ba.ptr, false)?;
            }
        } else {
            self.mv_shared(s.x.ptr, c.n_embd, &[(qkvz, s.qkvz.ptr), (ba, s.ba.ptr)])?;
            self.launch(
                "fq_conv",
                grid(cd),
                256,
                &[(&s.qkvz).into(), cst.into(), Arg::Ptr(*conv), (&s.conv).into(), Arg::I32(cd as i32), Arg::I32(c.ssm_conv as i32), Arg::I32(1)],
            )?;
        }
        let z = s.qkvz.at(cd * 4);
        self.launch(
            "fq_deltanet",
            (c.ssm_v_heads as u32, 4),
            128,
            &[
                (&s.conv).into(),
                (&s.ba).into(),
                Arg::Ptr(*dt_bias),
                Arg::Ptr(*ssm_a),
                sst.into(),
                (&s.dno).into(),
                Arg::I32(c.ssm_k_heads as i32),
                Arg::I32(c.ssm_v_heads as i32),
                Arg::F32(c.rms_eps),
            ],
        )?;
        // gated norm into dn (f32) and its q8_1 form for the output projection
        self.launch(
            "fq_dn_out_q8",
            (c.ssm_v_heads as u32, 1),
            128,
            &[(&s.dno).into(), Arg::Ptr(z), Arg::Ptr(*norm), (&s.dn).into(), (&s.q8.xq).into(), (&s.q8.xd).into(), Arg::F32(c.rms_eps)],
        )?;
        ops::matvec(&self.gpu, out, s.dn.ptr, &s.q8, s.y.ptr, false)
    }

    fn attention(&self, l: usize) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let Mixer::Attn { q, k, v, q_norm, k_norm, out, idx_k, idx_q, idx_k_norm, idx_q_norm } = &self.layers[l].mixer else { unreachable!() };
        let LayerState::Attn { k: kc, v: vc, kraw, kpool } = &self.states[l] else { unreachable!() };
        let (hdi, bs) = (c.idx_head_dim, c.idx_block);
        self.mv_shared(s.x.ptr, c.n_embd, &[(q, s.qg.ptr), (k, s.kin.ptr), (v, s.vin.ptr), (idx_k, s.kr.ptr), (idx_q, s.qi.ptr)])?;

        // QSA: store the raw indexer key and pool the block this cell completes; score the complete blocks and
        // select the cells (every cell while at most `topb` blocks are visible)
        let rope = [Arg::I32(c.n_rot as i32), Arg::Ptr(self.rope_freq.ptr), Arg::F32(c.rms_eps)];
        let pos = Arg::Ptr(s.pos.ptr);
        let wrap = Arg::I32(self.wrap(l));
        let a = [(&s.kr).into(), kraw.into(), Arg::Ptr(*idx_k_norm), kpool.into(), pos, Arg::I32(bs as i32), Arg::I32(hdi as i32)];
        self.gpu.launch3("fq_idx_store_pool", (1, 1, 1), hdi as u32, (hdi * 4) as u32, &[&a[..], &rope[..], &[wrap]].concat())?;
        let a = [(&s.qi).into(), Arg::Ptr(*idx_q_norm), (&s.qi).into(), Arg::I32(hdi as i32), pos];
        self.gpu.launch3("fq_norm_rope", (c.idx_n_head as u32, 1, 1), hdi as u32, (hdi * 4) as u32, &[&a[..], &rope[..]].concat())?;
        self.launch(
            "fq_idx_score",
            ((self.max_ctx / bs).div_ceil(8).max(1) as u32, 1),
            256,
            &[(&s.qi).into(), kpool.into(), (&s.iscore).into(), pos, Arg::I32(bs as i32), Arg::I32(c.idx_n_head as i32), Arg::I32(hdi as i32), Arg::F32(1.0 / (hdi as f32).sqrt()), wrap],
        )?;
        self.launch("fq_qsa_select", (1, 1), 1024, &[(&s.iscore).into(), pos, Arg::I32((c.idx_top_k / bs) as i32), Arg::I32(bs as i32), (&s.cells).into(), (&s.n_cells).into(), wrap])?;
        let (cells, n_cells) = (s.cells.ptr, s.n_cells.ptr);
        let hd = c.head_dim;
        self.gpu.launch3(
            "fq_attn_prep",
            ((c.n_head + c.n_head_kv) as u32, 1, 1),
            hd as u32,
            (hd * 4) as u32,
            &[
                (&s.qg).into(),
                (&s.kin).into(),
                (&s.vin).into(),
                Arg::Ptr(*q_norm),
                Arg::Ptr(*k_norm),
                (&s.qrot).into(),
                kc.into(),
                vc.into(),
                Arg::I32(self.kv.0.id()),
                Arg::I32(self.kv.1.id()),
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
        let g = c.n_head / c.n_head_kv;
        {
            // split over the cells (flash decoding), then the merge with the output gate
            let ns = s.attn_ns;
            self.launch(
                &format!("fq_attn_split_{g}"),
                (c.n_head_kv as u32, ns as u32),
                256,
                &[
                    (&s.qrot).into(),
                    kc.into(),
                    vc.into(),
                    Arg::I32(self.kv.0.id()),
                    Arg::I32(self.kv.1.id()),
                    Arg::Ptr(cells),
                    Arg::Ptr(n_cells),
                    (&s.attn_part).into(),
                    (&s.attn_ml).into(),
                    Arg::I32(0),
                    Arg::I32(c.n_head_kv as i32),
                    Arg::F32(1.0 / (hd as f32).sqrt()),
                    Arg::I32(0),
                ],
            )?;
            self.launch(
                "fq_attn_combine",
                (c.n_head as u32, 1),
                hd as u32,
                &[
                    (&s.attn_part).into(),
                    (&s.attn_ml).into(),
                    (&s.qg).into(),
                    (&s.att).into(),
                    Arg::I32(c.n_head as i32),
                    Arg::I32(c.n_head_kv as i32),
                    Arg::I32(ns as i32),
                    Arg::I32(hd as i32),
                    Arg::Ptr(cells),
                    Arg::Ptr(n_cells),
                    Arg::I32(0),
                    Arg::I32(0),
                ],
            )?;
        }
        self.mv(out, s.att.ptr, s.y.ptr)
    }

    /// The MoE block into sc.y; with `defer_sum` the routed and shared outputs stay unsummed (sc.ed slots 0..eu and eu) for
    /// the next fused mix.
    fn moe(&self, l: usize, defer_sum: bool) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let m = &self.layers[l].moe;
        let (d, eu) = (c.n_embd, c.n_expert_used);
        // router and shared-expert gate (F32, one stacked matrix) read x in f32; the router kernel also quantizes
        // x to q8_1 for the projections
        let r = &m.router;
        self.launch(
            "fq_router",
            (r.n.div_ceil(4).max(d.div_ceil(256)) as u32, 1),
            256,
            &[
                Arg::Ptr(r.ptr),
                (&s.x).into(),
                (&s.router).into(),
                Arg::I32(r.n as i32),
                Arg::I32(d as i32),
                (&s.q8.xq).into(),
                (&s.q8.xd).into(),
                (&s.ids).into(),
                (&s.wts).into(),
                Arg::I32(c.n_expert as i32),
                Arg::I32(eu as i32),
                (&s.done).into(),
            ],
        )?;
        let sd = s.ed.at(eu * d * 4);
        if self.on_cpu_decode(l) {
            self.moe_cpu_step(l)?;
        } else {
            self.moe_gpu_experts(m, sd)?;
        }
        if defer_sum {
            return Ok(());
        }
        let sgate = s.router.at(c.n_expert * 4);
        self.launch("fq_moe_sum", grid(d), 256, &[(&s.ed).into(), (&s.wts).into(), Arg::Ptr(sd), Arg::Ptr(sgate), (&s.y).into(), Arg::I32(d as i32), Arg::I32(eu as i32)])
    }

    /// The decode step's experts on the GPU (after fq_router): the routed slots into ed[0..eu], the shared expert
    /// into ed[eu] (`sd`).
    fn moe_gpu_experts(&self, m: &Moe, sd: u64) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let (d, ff, eu) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        // gate | up of the routed slots into eg[0..eu], of the shared expert into eg[eu]
        let sh = s.eg.at(eu * 2 * ff * 4);
        let fused = match (&m.gate_up, &m.sh_gate_up) {
            (GateUp::Stacked(w), GateUp::Stacked(ws)) => ops::matvec_ex2(&self.gpu, w, ws, 2 * ff, s.ids.ptr, &s.q8, 0, s.eg.ptr, 2 * ff, eu)?.is_some(),
            _ => false,
        };
        if !fused {
            self.moe_gate_up_unfused(m, sh)?;
        }
        // silu(gate) * up of every slot, quantized: slot s's activations at q8 + s ff
        self.launch("fq_swiglu_q8", grid((eu + 1) * ff), 256, &[(&s.eg).into(), (&s.q8.xq).into(), (&s.q8.xd).into(), Arg::I32((eu + 1) as i32), Arg::I32(ff as i32)])?;
        if ops::matvec_ex2(&self.gpu, &m.down, &m.sh_down, d, s.ids.ptr, &s.q8, ff, s.ed.ptr, d, eu)?.is_none() {
            ops::matvec_ex(&self.gpu, &m.down, d, s.ids.ptr, &s.q8, ff, s.ed.ptr, d, eu)?;
            ops::matvec_q8(&self.gpu, &m.sh_down, s.q8.xq.at(eu * ff), s.q8.xd.at(eu * ff / 32 * 4), sd, false)?;
        }
        Ok(())
    }

    /// The gate | up projections of the routed slots into eg[0..eu] and of the shared expert into eg[eu] (`sh`),
    /// in separate launches.
    fn moe_gate_up_unfused(&self, m: &Moe, sh: u64) -> Result<()> {
        let (s, eu, ff) = (&self.sc, self.cfg.n_expert_used, self.cfg.n_ff_exp);
        match &m.gate_up {
            GateUp::Stacked(w) => ops::matvec_ex(&self.gpu, w, 2 * ff, s.ids.ptr, &s.q8, 0, s.eg.ptr, 2 * ff, eu)?,
            GateUp::Split(g, u) => {
                ops::matvec_ex(&self.gpu, g, ff, s.ids.ptr, &s.q8, 0, s.eg.ptr, 2 * ff, eu)?;
                ops::matvec_ex(&self.gpu, u, ff, s.ids.ptr, &s.q8, 0, s.eg.at(ff * 4), 2 * ff, eu)?;
            }
        }
        match &m.sh_gate_up {
            GateUp::Stacked(w) => ops::matvec(&self.gpu, w, s.x.ptr, &s.q8, sh, false)?,
            GateUp::Split(g, u) => {
                ops::matvec(&self.gpu, g, s.x.ptr, &s.q8, sh, false)?;
                ops::matvec(&self.gpu, u, s.x.ptr, &s.q8, sh + (ff * 4) as u64, false)?;
            }
        }
        Ok(())
    }

    /// Run one token through the model at the next position; returns the logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.enqueue_step(token)?;
        self.gpu.read_f32(self.sc.logits.ptr, self.cfg.n_vocab).context("reading logits")
    }

    /// The logits left by the last step or prefill.
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.gpu.read_f32(self.sc.logits.ptr, self.cfg.n_vocab)
    }

    /// The token in sc.next once the queued work is done: put into host-mapped memory by a kernel, then read
    /// after a stream sync (no device-to-host copy).
    pub(crate) fn read_next(&self) -> Result<u32> {
        let h = &self.sc.next_host;
        self.gpu.launch("fq_put_i32", (1, 1), 32, &[(&self.sc.next).into(), Arg::Ptr(h.dev)])?;
        self.gpu.sync()?;
        Ok(unsafe { std::ptr::read_volatile(h.ptr as *const i32) } as u32)
    }

    /// Run one token through the model; returns the greedy next token (argmax of the logits, on the GPU).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.enqueue_step(token)?;
        let next = self.read_next()?;
        // the step left `next` and the following position in sc.tok / sc.pos
        self.staged = Some((next, self.tokens.len()));
        Ok(next)
    }

    /// Queue the step of `token` at the next position: its inputs (token, position, engram rows) are copied in
    /// and the step runs, through the CUDA graph unless tracing, profiling or `eager`.
    fn enqueue_step(&mut self, token: u32) -> Result<()> {
        let pos = self.tokens.len();
        if pos >= self.max_ctx {
            bail!("context full ({} tokens)", self.max_ctx);
        }
        ensure!((token as usize) < self.cfg.n_vocab, "token {token} out of range");
        self.tokens.push(token);
        let s = &self.sc;
        if self.staged.take() != Some((token, pos)) {
            self.gpu.write(s.tok.ptr, &(token as i32).to_le_bytes())?;
            self.gpu.write(s.pos.ptr, &(pos as i32).to_le_bytes())?;
        }
        if self.eager || self.trace.is_some() || self.gpu.profiling() {
            let pend = self.forward_head()?;
            self.ple_embed(pos)?;
            return self.forward_tail(pend);
        }
        if self.graphs.is_none() {
            let pend = std::cell::Cell::new(Pending::None);
            let head = self.capture_graph(&|| self.forward_head().map(|p| pend.set(p)))?;
            let tail = self.capture_graph(&|| self.forward_tail(pend.get()))?;
            self.graphs = Some([head, tail]);
        }
        let [head, tail] = self.graphs.as_ref().unwrap();
        head.launch().context("launching the step graph")?;
        self.ple_embed(pos)?;
        tail.launch().context("launching the step graph")?;
        Ok(())
    }

    /// The kernels `f` queues, captured as a CUDA graph (instantiated and uploaded).
    pub(super) fn capture_graph(&self, f: &dyn Fn() -> Result<()>) -> Result<flashqwen_cuda::cudarc::driver::CudaGraph> {
        use flashqwen_cuda::cudarc::driver::sys;
        self.gpu.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let r = f();
        let g = self.gpu.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        r.context("capturing a graph")?;
        let g = g.context("instantiating a graph")?.context("empty graph")?;
        g.upload()?;
        Ok(g)
    }

    /// The layer the engram (PLE) enters at, or the layer count without one: the step splits there.
    fn split_layer(&self) -> usize {
        self.layers.iter().position(|l| l.ple.is_some()).unwrap_or(self.cfg.n_layer)
    }

    /// The kernels of one step, in two parts: the head (embedding and the layers before the engram's; the token
    /// and position already in sc.tok / sc.pos) and the tail (the rest, the engram rows in sc.e) through the logits
    /// and the greedy next token. Records the trace when tracing. The combine after each mixer / MoE
    /// (h += y * 2 sigmoid(inject)) is left pending and done by the next mix, except while tracing (the trace
    /// records h after it): the head returns whether one is pending.
    fn forward_head(&self) -> Result<Pending> {
        let c = &self.cfg;
        let s = &self.sc;
        let (d, hcd) = (c.n_embd, c.hc_dim());

        self.gpu.set_tag("embd/");
        ops::gather_rows(&self.gpu, &self.embd, s.tok.ptr, 1, s.x.ptr)?;
        self.launch("fq_hc_init", grid(hcd), 256, &[(&s.x).into(), (&s.h).into(), Arg::I32(d as i32), Arg::I32(c.hc as i32)])?;
        if let Some(t) = &self.trace {
            t.borrow_mut().clear();
        }
        self.tap(|| "model.input_embed".into(), s.x.ptr, d)?;

        let mut pend = Pending::None;
        for l in 0..self.split_layer() {
            pend = self.layer(l, pend)?;
        }
        Ok(pend)
    }

    fn forward_tail(&self, mut pend: Pending) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let d = c.n_embd;
        for l in self.split_layer()..c.n_layer {
            pend = self.layer(l, pend)?;
        }
        self.gpu.set_tag("out/");
        self.hc_mix(&self.hc_out, pend)?;
        self.tap(|| "result_norm".into(), s.x.ptr, d)?;
        self.mv(&self.output, s.x.ptr, s.logits.ptr)?;
        self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.logits).into(), Arg::I32(c.n_vocab as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
        self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), (&s.next).into(), (&s.tok).into(), (&s.pos).into()])?;
        self.gpu.set_tag("");
        Ok(())
    }

    /// Layer l after the pending combine `pend`; returns the one pending after it.
    fn layer(&self, l: usize, mut pend: Pending) -> Result<Pending> {
        let c = &self.cfg;
        let s = &self.sc;
        let (d, hcd) = (c.n_embd, c.hc_dim());
        {
            let layer = &self.layers[l];
            if let Some(w) = &layer.ple {
                ensure!(pend != Pending::Moe, "a deferred MoE sum before the engram");
                if pend == Pending::Y {
                    self.hc_post()?;
                }
                pend = Pending::None;
                self.gpu.set_tag("ple/");
                self.tap(|| "ple_embd".into(), s.e.ptr, d)?;
                self.ple(w)?;
                self.tap(|| format!("ple_gate-{l}"), s.pgate.ptr, c.hc)?;
                self.tap(|| format!("ple_conv_out-{l}"), s.pconv.ptr, hcd)?;
            }
            self.gpu.set_tag("hc/");
            self.hc_mix(&layer.hc_attn, pend)?;
            self.tap(|| format!("hc_mixed_attn-{l}"), s.x.ptr, d)?;
            if c.is_recurrent[l] {
                self.gpu.set_tag("delta/");
                self.deltanet(l)?;
                self.tap_delta(l)?;
                self.tap(|| format!("linear_attn_out-{l}"), s.y.ptr, d)?;
            } else {
                self.gpu.set_tag("attn/");
                self.attention(l)?;
                self.tap(|| format!("attn_output-{l}"), s.y.ptr, d)?;
            }
            self.gpu.set_tag("hc/");
            pend = if self.trace.is_none() { Pending::Y } else { Pending::None };
            if pend == Pending::None {
                self.hc_post()?;
            }
            self.tap(|| format!("hc_combine-{l}"), s.h.ptr, hcd)?;
            self.hc_mix(&layer.hc_ffn, pend)?;
            self.tap(|| format!("hc_mixed-{l}"), s.x.ptr, d)?;
            self.tap(|| format!("hc_gate-{l}"), s.gate.ptr, hcd)?;
            // the MoE sum is left to the next mix when that one is fused (not across the engram, not while tracing)
            let next_fused = if l + 1 < c.n_layer {
                let n = &self.layers[l + 1];
                n.ple.is_none() && self.hc_fused(&n.hc_attn)
            } else if l + 1 == c.n_layer {
                self.hc_fused(&self.hc_out)
            } else {
                self.mtp.as_ref().is_some_and(|m| self.hc_fused(&m.hc_head))
            };
            pend = if self.trace.is_some() { Pending::None } else if next_fused { Pending::Moe } else { Pending::Y };
            self.gpu.set_tag("moe/");
            self.moe(l, pend == Pending::Moe)?;
            self.tap_moe(l)?;
            self.tap(|| format!("ffn_out-{l}"), s.y.ptr, d)?;
            self.gpu.set_tag("hc/");
            if pend == Pending::None {
                self.hc_post()?;
            }
            self.tap(|| format!("l_last-{l}"), s.h.ptr, hcd)?;
        }
        Ok(pend)
    }
}
