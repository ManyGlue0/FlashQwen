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
    if !([12, 13, 14, 23].contains(&w.fmt) && [8, 14, codecs::Q8_0R].contains(&ws.fmt)) || ws.n != n || ws.k != w.k || f32_act() {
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
