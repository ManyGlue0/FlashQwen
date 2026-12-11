//! Thin launch wrappers over the generic kernels (kernels/matvec.cu): weight matrices in their GGUF formats,
//! activation quantization and the decode matvec.

use anyhow::{Result, ensure};
use flashqwen_core::codecs;
use flashqwen_core::{Model, TensorInfo};
use flashqwen_cuda::{Arg, DevBuf, Gpu};

/// Bytes added after every uploaded weight: the codecs' unaligned 32-bit loads may read up to 4 bytes past a row.
pub const PAD: usize = 16;

/// A weight matrix on the GPU: `n` rows of `k` values in ggml format `fmt` (a ggml type id), rows contiguous.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ptr: u64,
    pub fmt: u32,
    pub n: usize,
    pub k: usize,
}

impl Mat {
    pub fn row_bytes(&self) -> usize {
        codecs::row_bytes(self.fmt, self.k)
    }

    /// Rows `r0..r0 + n` of this matrix (e.g. one expert of a stacked tensor).
    pub fn rows(&self, r0: usize, n: usize) -> Mat {
        debug_assert!(r0 + n <= self.n);
        Mat { ptr: self.ptr + (r0 * self.row_bytes()) as u64, n, ..*self }
    }
}

/// Upload raw bytes with the trailing pad.
pub fn upload_padded(gpu: &Gpu, data: &[u8]) -> Result<DevBuf> {
    let buf = gpu.alloc(data.len() + PAD)?;
    gpu.write(buf.ptr, data)?;
    Ok(buf)
}

/// Rows of `k` values in format `fmt` as the GPU keeps them: Q8_0 with k a multiple of 256 becomes Q8_0R (aligned
/// groups), every other format stays as stored. Returns the GPU format and the bytes.
pub fn repack(fmt: u32, k: usize, data: &[u8]) -> (u32, std::borrow::Cow<'_, [u8]>) {
    if fmt != codecs::Q8_0 || k % 256 != 0 {
        return (fmt, data.into());
    }
    let mut out = Vec::with_capacity(data.len());
    for sb in data.chunks_exact(8 * 34) {
        for g in sb.chunks_exact(34) {
            out.extend_from_slice(&g[..2]);
        }
        for g in sb.chunks_exact(34) {
            out.extend_from_slice(&g[2..]);
        }
    }
    (codecs::Q8_0R, out.into())
}

/// Upload a matrix of rows of `k` values (repacked as `repack` says).
pub fn upload_matrix(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<(DevBuf, Mat)> {
    let n = data.len() / codecs::row_bytes(fmt, k);
    let (f, bytes) = repack(fmt, k, data);
    let buf = upload_padded(gpu, &bytes)?;
    let m = Mat { ptr: buf.ptr, fmt: f, n, k };
    Ok((buf, m))
}

/// A matrix in mapped (pinned) system RAM that kernels read over PCIe: for a table read a few rows per token.
pub fn host_matrix(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<(flashqwen_cuda::HostBuf, Mat)> {
    let n = data.len() / codecs::row_bytes(fmt, k);
    let (f, bytes) = repack(fmt, k, data);
    let hb = gpu.alloc_host(bytes.len() + PAD, true)?;
    ensure!(hb.dev != 0, "mapped system RAM has no device address");
    // SAFETY: hb holds bytes.len() + PAD bytes and does not overlap the source
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), hb.ptr, bytes.len()) };
    let m = Mat { ptr: hb.dev, fmt: f, n, k };
    Ok((hb, m))
}

/// Upload a whole tensor; the returned matrix has `dims[0]` columns and the product of the other dims as rows.
pub fn upload_tensor(gpu: &Gpu, model: &Model, t: &TensorInfo) -> Result<(DevBuf, Mat)> {
    let fmt = t.ty.id();
    ensure!(codecs::supported(fmt) || codecs::is_float(fmt), "{}: format {} has no GPU decoder", t.name, t.ty.name());
    upload_matrix(gpu, fmt, t.dims[0] as usize, model.data(t))
}

/// q8_1 activation scratch for vectors of up to `k` values.
pub struct Q8 {
    pub xq: DevBuf,
    pub xd: DevBuf,
}

impl Q8 {
    pub fn new(gpu: &Gpu, k: usize) -> Result<Self> {
        Ok(Self { xq: gpu.alloc(k)?, xd: gpu.alloc(k / 32 * 4)? })
    }

    /// Quantize the f32 vector at `x` (n values, a multiple of 32).
    pub fn quantize(&self, gpu: &Gpu, x: u64, n: usize) -> Result<()> {
        debug_assert!(n % 32 == 0 && n <= self.xq.bytes);
        gpu.launch("fq_quant_q8_1", (n.div_ceil(256) as u32, 1), 256, &[Arg::Ptr(x), (&self.xq).into(), (&self.xd).into(), Arg::I32(n as i32)])
    }
}

/// y (+)= W x. Quantized W reads the activations from `q` (already quantized from x); float W reads x itself.
/// FLASHQWEN_F32_ACT=1: quantized matvecs read the activations in f32 instead of q8_1 (accuracy experiments).
pub fn f32_act() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("FLASHQWEN_F32_ACT").is_ok_and(|v| v == "1"))
}

/// Threads per row of the quantized matvec (fq_mv_q, fq_mv_q_ex) for `slots` matrices of n rows of k values: one
/// per 32-value group up to a warp, then more while the grid would not fill the GPU twice over.
pub fn tpr(gpu: &Gpu, n: usize, k: usize, slots: usize) -> usize {
    let g = k / 32;
    let mut t = if g >= 32 { 32 } else if g >= 16 { 16 } else { 8 };
    while t < 128 && g >= 2 * t && (n * slots * t).div_ceil(256) < 2 * gpu.info.sm_count as usize {
        t *= 2;
    }
    t
}

pub fn matvec(gpu: &Gpu, w: &Mat, x: u64, q: &Q8, y: u64, add: bool) -> Result<()> {
    let grid = (w.n.div_ceil(8) as u32, 1);
    let (n, k, add) = (Arg::I32(w.n as i32), Arg::I32(w.k as i32), Arg::I32(add as i32));
    if codecs::is_float(w.fmt) {
        gpu.launch("fq_mv_f", grid, 256, &[Arg::Ptr(w.ptr), Arg::I32(w.fmt as i32), Arg::Ptr(x), Arg::Ptr(y), n, k, add])
    } else if f32_act() {
        gpu.launch("fq_mv_qx", grid, 256, &[Arg::Ptr(w.ptr), Arg::I32(w.fmt as i32), Arg::Ptr(x), Arg::Ptr(y), n, k, add])
    } else {
        let t = tpr(gpu, w.n, w.k, 1);
        let grid = ((w.n * t).div_ceil(256) as u32, 1);
        gpu.launch(&format!("fq_mv_q_{}", w.fmt), grid, 256, &[Arg::Ptr(w.ptr), (&q.xq).into(), (&q.xd).into(), Arg::Ptr(y), n, k, add, Arg::I32(t as i32)])
    }
}

/// Several matrices reading the same x in one launch (fq_mv_q_multi, fq_mv_f_multi): up to four quantized ones of
/// one format, or two float ones of one format, all with x's K. False (nothing launched) when the set does not
/// qualify.
pub fn matvec_multi(gpu: &Gpu, mats: &[(&Mat, u64)], x: u64, q: &Q8) -> Result<bool> {
    let Some((w0, _)) = mats.first() else { return Ok(false) };
    if mats.len() < 2 || mats.iter().any(|(w, _)| w.fmt != w0.fmt || w.k != w0.k) {
        return Ok(false);
    }
    let pad = |i: usize| mats.get(i).map_or((0, 0, 0), |(w, y)| (w.ptr, *y, w.n));
    if codecs::is_float(w0.fmt) {
        if mats.len() > 2 {
            return Ok(false);
        }
        let ((a, ya, na), (b, yb, nb)) = (pad(0), pad(1));
        let args = [Arg::I32(w0.fmt as i32), Arg::Ptr(x), Arg::I32(w0.k as i32), Arg::Ptr(a), Arg::Ptr(ya), Arg::I32(na as i32), Arg::Ptr(b), Arg::Ptr(yb), Arg::I32(nb as i32)];
        gpu.launch("fq_mv_f_multi", ((na.div_ceil(8) + nb.div_ceil(8)) as u32, 1), 256, &args)?;
        return Ok(true);
    }
    if mats.len() > 4 || f32_act() || ![12, 13, 14, 23, codecs::Q8_0R].contains(&w0.fmt) {
        return Ok(false);
    }
    let total: usize = mats.iter().map(|(w, _)| w.n).sum();
    let t = tpr(gpu, total, w0.k, 1);
    let rpb = 256 / t;
    let blocks: usize = mats.iter().map(|(w, _)| w.n.div_ceil(rpb)).sum();
    let mut args = vec![(&q.xq).into(), (&q.xd).into(), Arg::I32(w0.k as i32), Arg::I32(t as i32)];
    for i in 0..4 {
        let (w, y, n) = pad(i);
        args.extend([Arg::Ptr(w), Arg::Ptr(y), Arg::I32(n as i32)]);
    }
    gpu.launch(&format!("fq_mv_q_multi_{}", w0.fmt), (blocks as u32, 1), 256, &args)?;
    Ok(true)
}

/// The grouped short chain of mm_q (routed experts `w`, `n` rows each, tiles of `grp`) and the shared expert `ws`
/// (also `n` rows) over the t dense rows (activations xqs / xds, output ys rows ldys apart) in one launch
/// (fq_mv_qt_g2). False (nothing launched) when it does not apply: mm_q then runs them separately.
#[allow(clippy::too_many_arguments)]
pub fn mm_q_g2(gpu: &Gpu, w: &Mat, ws: &Mat, n: usize, xq: u64, xd: u64, y: u64, ldy: usize, t: usize, grp: (&Groups, usize), xqs: u64, xds: u64, ys: u64, ldys: usize) -> Result<bool> {
    let (g, adiv) = grp;
    let routed = [12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29];
    if t > 8 || g.bn > 8 || !routed.contains(&w.fmt) || ![13, 14, codecs::Q8_0R].contains(&ws.fmt) || ws.n != n || ws.k != w.k || w.k % 128 != 0 {
        return Ok(false);
    }
    if std::env::var("FLASHQWEN_NO_CHAIN_MV").is_ok_and(|v| v == "1") || std::env::var("FLASHQWEN_NO_G2").is_ok_and(|v| v == "1") {
        return Ok(false);
    }
    let tp = tpr(gpu, n, w.k, g.max_tiles);
    if tp != 16 && tp != 32 {
        return Ok(false);
    }
    gpu.launch3(
        &format!("fq_mv_qt_g2_{}_{}", w.fmt, ws.fmt),
        ((n * tp).div_ceil(256) as u32, (g.max_tiles + 1) as u32, 1),
        256,
        0,
        &[
            Arg::Ptr(w.ptr),
            Arg::Ptr(ws.ptr),
            Arg::I32(n as i32),
            Arg::I32(w.k as i32),
            Arg::Ptr(xq),
            Arg::Ptr(xd),
            Arg::Ptr(y),
            Arg::I32(ldy as i32),
            Arg::I32(t as i32),
            Arg::Ptr(g.ent),
            Arg::I32(adiv as i32),
            Arg::Ptr(g.tiles),
            Arg::Ptr(g.n_tiles),
            Arg::I32(tp as i32),
            Arg::Ptr(xqs),
            Arg::Ptr(xds),
            Arg::Ptr(ys),
            Arg::I32(ldys as i32),
        ],
    )?;
    Ok(true)
}

/// out[i][:] = W[rows[i]] dequantized; `rows` is a device array of i32.
pub fn gather_rows(gpu: &Gpu, w: &Mat, rows: u64, n_rows: usize, out: u64) -> Result<()> {
    gpu.launch("fq_rows", (n_rows as u32, 1), 128, &[Arg::Ptr(w.ptr), Arg::I32(w.fmt as i32), Arg::Ptr(rows), Arg::I32(w.k as i32), Arg::Ptr(out)])
}

/// MoE matvec: for slot s < slots, y[s] = W[ids[s]] . x[s] with W a stacked expert tensor of `n` rows per expert
/// (w.n = n * experts) and the slot's activations at q + s * x_stride (x_stride 0: every slot reads the same x).
/// Slot s's output goes to y + s y_stride (floats).
pub fn matvec_ex(gpu: &Gpu, w: &Mat, n: usize, ids: u64, q: &Q8, x_stride: usize, y: u64, y_stride: usize, slots: usize) -> Result<()> {
    let t = tpr(gpu, n, w.k, slots);
    gpu.launch(
        &format!("fq_mv_q_ex_{}", w.fmt),
        ((n * t).div_ceil(256) as u32, slots as u32),
        256,
        &[
            Arg::Ptr(w.ptr),
            Arg::Ptr(ids),
            (&q.xq).into(),
            (&q.xd).into(),
            Arg::I32(x_stride as i32),
            Arg::Ptr(y),
            Arg::I32(y_stride as i32),
            Arg::I32(n as i32),
            Arg::I32(w.k as i32),
            Arg::I32(t as i32),
        ],
    )
}

/// matvec_ex over `slots` routed experts plus a shared expert `ws` (same shape) as slot `slots`, in one launch
/// (fq_mv_q_ex2); None when no kernel is built for the pair of formats.
#[allow(clippy::too_many_arguments)]
pub fn matvec_ex2(gpu: &Gpu, w: &Mat, ws: &Mat, n: usize, ids: u64, q: &Q8, x_stride: usize, y: u64, y_stride: usize, slots: usize) -> Result<Option<()>> {
    if !([12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29].contains(&w.fmt) && [8, 13, 14, codecs::Q8_0R].contains(&ws.fmt)) || ws.n != n || ws.k != w.k || f32_act() {
        return Ok(None);
    }
    let t = tpr(gpu, n, w.k, slots + 1);
    gpu.launch(
        &format!("fq_mv_q_ex2_{}_{}", w.fmt, ws.fmt),
        ((n * t).div_ceil(256) as u32, (slots + 1) as u32),
        256,
        &[
            Arg::Ptr(w.ptr),
            Arg::Ptr(ws.ptr),
            Arg::Ptr(ids),
            (&q.xq).into(),
            (&q.xd).into(),
            Arg::I32(x_stride as i32),
            Arg::Ptr(y),
            Arg::I32(y_stride as i32),
            Arg::I32(n as i32),
            Arg::I32(w.k as i32),
            Arg::I32(t as i32),
        ],
    )?;
    Ok(Some(()))
}

/// y (+)= W x for a quantized W with q8_1 activations at explicit pointers (e.g. one slot of the q8 scratch).
pub fn matvec_q8(gpu: &Gpu, w: &Mat, xq: u64, xd: u64, y: u64, add: bool) -> Result<()> {
    let t = tpr(gpu, w.n, w.k, 1);
    let grid = ((w.n * t).div_ceil(256) as u32, 1);
    gpu.launch(
        &format!("fq_mv_q_{}", w.fmt),
        grid,
        256,
        &[Arg::Ptr(w.ptr), Arg::Ptr(xq), Arg::Ptr(xd), Arg::Ptr(y), Arg::I32(w.n as i32), Arg::I32(w.k as i32), Arg::I32(add as i32), Arg::I32(t as i32)],
    )
}

/// Formats with a batched matmul kernel (fq_mm_q_F_BN, kernels/mm.cu).
const MM_FORMATS: [u32; 20] = [2, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 42, codecs::Q8_0R];

/// Tokens per tile of the dense batched matmul of `n` rows for `t` tokens. 128-token tiles reuse each weight
/// fragment twice as often but halve the blocks: only when there are still 4 per SM.
pub fn mm_bn(gpu: &Gpu, n: usize, t: usize) -> usize {
    if t >= 96 && n.div_ceil(128) * t.div_ceil(128) >= 4 * gpu.info.sm_count as usize {
        128
    } else if t >= 48 {
        64
    } else if t >= 24 {
        32
    } else if t >= 12 {
        16
    } else {
        8
    }
}

/// The MoE entries of a batch grouped by expert (fq_moe_group): entry list, tiles of `bn` entries of one expert,
/// their count (device) and its bound.
pub struct Groups {
    pub ent: u64,
    pub tiles: u64,
    pub n_tiles: u64,
    pub max_tiles: usize,
    pub bn: usize,
}

/// Y[T][N] (output rows `ldy` floats apart) = X W^T for a quantized W of `n` rows (per expert, when grouped) and the
/// tokens' q8_1 activations at xq / xd (rows of w.k values). Grouped (MoE): column c of the expert tiles reads
/// activation row ent[c] / adiv and writes output row ent[c]. Formats or shapes without a batched kernel fall back
/// to one matvec per token (not grouped).
///
/// `ws`: scratch for split-K partial sums. A dense product with too few blocks to fill the GPU splits K over up to 16
/// slices when the partials fit in it, summed in slice order afterwards (fq_sum_parts).
#[allow(clippy::too_many_arguments)]
pub fn mm_q(gpu: &Gpu, w: &Mat, n: usize, xq: u64, xd: u64, y: u64, ldy: usize, t: usize, grp: Option<(&Groups, usize)>, ws: Option<&DevBuf>) -> Result<()> {
    if !MM_FORMATS.contains(&w.fmt) || w.k % 128 != 0 {
        ensure!(grp.is_none(), "format {} has no batched expert kernel", w.fmt);
        let m = Mat { n, ..*w };
        for i in 0..t {
            matvec_q8(gpu, &m, xq + (i * w.k) as u64, xd + (i * w.k / 32 * 4) as u64, y + (i * ldy * 4) as u64, false)?;
        }
        return Ok(());
    }
    // a short chain (speculative verify): every weight row decoded once for all the tokens
    if t <= 8 && grp.is_none_or(|(g, _)| g.bn <= 8) && !std::env::var("FLASHQWEN_NO_CHAIN_MV").is_ok_and(|v| v == "1") {
        let (ent, adiv, tiles, nt, ty) = match grp {
            Some((g, adiv)) => (g.ent, adiv, g.tiles, g.n_tiles, g.max_tiles),
            None => (0, 1, 0, 0, 1),
        };
        let slots = if grp.is_some() { ty } else { 1 };
        let tp = tpr(gpu, n, w.k, slots);
        return gpu.launch3(
            &format!("fq_mv_qt_{}", w.fmt),
            ((n * tp).div_ceil(256) as u32, ty as u32, 1),
            256,
            0,
            &[
                Arg::Ptr(w.ptr),
                Arg::I32(n as i32),
                Arg::I32(w.k as i32),
                Arg::Ptr(xq),
                Arg::Ptr(xd),
                Arg::Ptr(y),
                Arg::I32(ldy as i32),
                Arg::I32(t as i32),
                Arg::Ptr(ent),
                Arg::I32(adiv as i32),
                Arg::Ptr(tiles),
                Arg::Ptr(nt),
                Arg::I32(tp as i32),
            ],
        );
    }
    let (bn, ty) = match grp {
        Some((g, _)) => (g.bn, g.max_tiles),
        None => {
            let bn = mm_bn(gpu, n, t);
            (bn, t.div_ceil(bn))
        }
    };
    let (ent, adiv, tiles, nt) = match grp {
        Some((g, adiv)) => (g.ent, adiv, g.tiles, g.n_tiles),
        None => (0, 1, 0, 0),
    };
    let blocks = n.div_ceil(128) * ty;
    let (s, kslice) = if grp.is_none() { split_k(gpu, blocks, w.k, 128, t * ldy, ws) } else { (1, w.k) };
    let yo = if s > 1 { ws.unwrap().ptr } else { y };
    gpu.launch3(
        &format!("fq_mm_q_{}_{bn}", w.fmt),
        (n.div_ceil(128) as u32, ty as u32, s as u32),
        256,
        0,
        &[
            Arg::Ptr(w.ptr),
            Arg::I32(n as i32),
            Arg::I32(w.k as i32),
            Arg::Ptr(xq),
            Arg::Ptr(xd),
            Arg::Ptr(yo),
            Arg::I32(ldy as i32),
            Arg::I32(t as i32),
            Arg::Ptr(ent),
            Arg::I32(adiv as i32),
            Arg::Ptr(tiles),
            Arg::Ptr(nt),
            Arg::I32(kslice as i32),
            Arg::I64((t * ldy) as i64),
        ],
    )?;
    sum_parts(gpu, s, yo, y, ldy, n, t)
}

/// K slices for a product of `blocks` blocks over k values (slices multiples of `unit`): enough to fill the GPU
/// twice, at most 16, at least 2 units each, and partials (`per` floats per slice) that fit in `ws`.
fn split_k(gpu: &Gpu, blocks: usize, k: usize, unit: usize, per: usize, ws: Option<&DevBuf>) -> (usize, usize) {
    let Some(ws) = ws else { return (1, k) };
    let sm = gpu.info.sm_count as usize;
    if blocks >= sm {
        return (1, k);
    }
    let s = (2 * sm).div_ceil(blocks).min(16).min(k / (2 * unit)).min(ws.bytes / (4 * per).max(1));
    if s <= 1 {
        return (1, k);
    }
    let kslice = k.div_ceil(s).div_ceil(unit) * unit;
    (k.div_ceil(kslice), kslice)
}

fn sum_parts(gpu: &Gpu, s: usize, parts: u64, y: u64, ldy: usize, n: usize, t: usize) -> Result<()> {
    if s <= 1 {
        return Ok(());
    }
    gpu.launch(
        "fq_sum_parts",
        ((n * t).div_ceil(256) as u32, 1),
        256,
        &[Arg::Ptr(parts), Arg::I32(s as i32), Arg::I64((t * ldy) as i64), Arg::Ptr(y), Arg::I32(ldy as i32), Arg::I32(n as i32), Arg::I32(t as i32)],
    )
}

/// Y[T][N] (rows `ldy` apart) = X W^T for a float W (F32 / F16 / BF16) and f32 activations (rows `ldx` apart).
/// `ws` as for mm_q.
#[allow(clippy::too_many_arguments)]
pub fn mm_f(gpu: &Gpu, w: &Mat, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, ws: Option<&DevBuf>) -> Result<()> {
    ensure!(w.k % 16 == 0, "batched float matmul: K = {} is not a multiple of 16", w.k);
    // a few rows (a verify pass, draft rows): warps per weight row with every row's accumulator (fq_mv_ft)
    if t <= 8 && (w.fmt == 0 || w.fmt == 30) && ldx % 4 == 0 && x % 16 == 0 && w.ptr % 16 == 0 && std::env::var_os("FLASHQWEN_NO_MVFT").is_none() {
        // enough warps to keep the GPU's memory busy: up to 8 per row while that leaves fewer than ~16 per SM
        let mut wpr = 1;
        while wpr < 8 && w.k % (128 * wpr * 2) == 0 && w.n * wpr < 16 * 8 * gpu.info.sm_count as usize {
            wpr *= 2;
        }
        if w.k % (128 * wpr) == 0 {
            let grid = (w.n.div_ceil(8 / wpr) as u32, 1);
            let args = [Arg::Ptr(w.ptr), Arg::I32(w.fmt as i32), Arg::I32(w.n as i32), Arg::I32(w.k as i32), Arg::Ptr(x), Arg::I32(ldx as i32), Arg::Ptr(y), Arg::I32(ldy as i32), Arg::I32(t as i32), Arg::I32(wpr as i32)];
            return gpu.launch("fq_mv_ft", grid, 256, &args);
        }
    }
    // the BF16 tensor-core kernel (sm_80 on; F32 / BF16, 16-byte aligned rows of a multiple of 32 values)
    let tc = gpu.info.compute_capability.0 >= 8
        && (w.fmt == 0 || w.fmt == 30)
        && w.k % 32 == 0
        && ldx % 4 == 0
        && x % 16 == 0
        && w.ptr % 16 == 0
        && std::env::var_os("FLASHQWEN_NO_MMF_TC").is_none();
    let (bm, unit) = if tc { (128, 32) } else { (64, 16) };
    let grid = (w.n.div_ceil(bm), t.div_ceil(64));
    let (s, kslice) = split_k(gpu, grid.0 * grid.1, w.k, unit, t * ldy, ws);
    let yo = if s > 1 { ws.unwrap().ptr } else { y };
    gpu.launch3(
        if tc { "fq_mm_fm" } else { "fq_mm_f" },
        (grid.0 as u32, grid.1 as u32, s as u32),
        256,
        0,
        &[
            Arg::Ptr(w.ptr),
            Arg::I32(w.fmt as i32),
            Arg::I32(w.n as i32),
            Arg::I32(w.k as i32),
            Arg::Ptr(x),
            Arg::I32(ldx as i32),
            Arg::Ptr(yo),
            Arg::I32(ldy as i32),
            Arg::I32(t as i32),
            Arg::I32(kslice as i32),
            Arg::I64((t * ldy) as i64),
        ],
    )?;
    sum_parts(gpu, s, yo, y, ldy, w.n, t)
}
