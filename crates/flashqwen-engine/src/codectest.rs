//! `flashqwen codectest`: checks every weight format of a model on the GPU against the CPU decoders, on the
//! model's own tensors. For each format it takes the first matrix stored in it, runs the GPU matvec on its first
//! rows with a random vector and compares with the CPU dot over the same q8_1-quantized vector (both decoders must
//! agree to float rounding), and gathers rows with the GPU decoder against the CPU dequantization (must be exact).

use std::collections::BTreeMap;

use anyhow::Result;
use flashqwen_core::{Model, TensorInfo, codecs};
use flashqwen_cuda::{Gpu, as_bytes};

use crate::ops::{self, Q8};

/// Rows tested per format.
const ROWS: usize = 256;

pub struct Outcome {
    pub ok: bool,
    pub lines: Vec<String>,
}

fn lcg_vec(n: usize, mut s: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            // sum of 4 uniforms: roughly normal, with a few larger values like real activations
            let mut v = 0f32;
            for _ in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                v += (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            }
            v
        })
        .collect()
}

pub fn run(gpu: &Gpu, model: &Model) -> Result<Outcome> {
    // the matrices of each format, in file order
    let mut by_fmt: BTreeMap<u32, Vec<&TensorInfo>> = BTreeMap::new();
    for t in model.tensors() {
        if t.dims.len() >= 2 && t.dims[0] >= 32 {
            by_fmt.entry(t.ty.id()).or_default().push(t);
        }
    }
    let mut out = Outcome { ok: true, lines: Vec::new() };
    out.lines.push(format!("{:<8} {:<44} {:>6} {:>5}  {:>10} {:>10} {:>9}", "format", "tensor", "K", "rows", "mv vs CPU", "vs f32 x", "rows max"));
    for (&fmt, ts) in &by_fmt {
        let t = ts[0];
        let name = t.ty.name();
        if !(codecs::supported(fmt) || codecs::is_float(fmt)) {
            out.lines.push(format!("{name:<8} {:<44} no GPU decoder", t.name));
            out.ok = false;
            continue;
        }
        // the first matrix whose test rows are on disk (a download in progress leaves holes of zeros)
        let rows_of = |t: &TensorInfo| (t.n_elements() / t.dims[0]) as usize;
        let slice = |t: &TensorInfo| &model.data(t)[..rows_of(t).min(ROWS) * codecs::row_bytes(fmt, t.dims[0] as usize)];
        let Some(t) = ts.iter().copied().find(|t| slice(t).iter().any(|&b| b != 0)) else {
            out.lines.push(format!("{name:<8} {:<44} skipped: no data on disk yet (all zero)", t.name));
            continue;
        };
        let (k, n, data) = (t.dims[0] as usize, rows_of(t).min(ROWS), slice(t));
        let rb = codecs::row_bytes(fmt, k);

        // as the engine keeps it (Q8_0 repacked)
        let (_buf, w) = ops::upload_matrix(gpu, fmt, k, data)?;
        let x = lcg_vec(k, 0x5eed ^ fmt as u64);
        let xb = gpu.upload_f32(&x)?;
        let q = Q8::new(gpu, k)?;
        let y = gpu.alloc(n * 4)?;
        q.quantize(gpu, xb.ptr, k)?;
        ops::matvec(gpu, &w, xb.ptr, &q, y.ptr, false)?;
        let got = gpu.read_f32(y.ptr, n)?;

        // CPU references: over the activations the GPU sees (q8_1 for quantized formats) and over exact f32 x
        let (xq, xd) = codecs::quant_q8_1(&x);
        let xs: Vec<f32> = if codecs::is_float(fmt) { x.clone() } else { (0..k).map(|i| xq[i] as f32 * xd[i / 32]).collect() };
        let (mut err, mut err_x, mut scale) = (0f64, 0f64, 0f64);
        let mut rows_cpu = Vec::with_capacity(4 * k);
        for r in 0..n {
            let wr = codecs::dequant_row(fmt, &data[r * rb..(r + 1) * rb], k);
            let dot = |v: &[f32]| wr.iter().zip(v).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
            let (rq, rx) = (dot(&xs), dot(&x));
            err = err.max((got[r] as f64 - rq).abs());
            err_x = err_x.max((got[r] as f64 - rx).abs());
            scale = scale.max(rx.abs());
            if r < 4 {
                rows_cpu.extend_from_slice(&wr);
            }
        }
        let scale = scale.max(1e-30);

        // row gather: exact
        let n_g = n.min(4);
        let idx: Vec<i32> = (0..n_g as i32).collect();
        let ib = gpu.upload(as_bytes(&idx))?;
        let ob = gpu.alloc(n_g * k * 4)?;
        ops::gather_rows(gpu, &w, ib.ptr, n_g, ob.ptr)?;
        let rows_gpu = gpu.read_f32(ob.ptr, n_g * k)?;
        let rows_err = rows_gpu.iter().zip(&rows_cpu).fold(0f32, |m, (a, b)| m.max((a - b).abs()));

        let rel = err / scale;
        let pass = rel < 1e-4 && rows_err == 0.0;
        out.ok &= pass;
        out.lines.push(format!(
            "{name:<8} {:<44} {k:>6} {n:>5}  {:>10.2e} {:>10.2e} {:>9.1e}  {}",
            t.name,
            rel,
            err_x / scale,
            rows_err,
            if pass { "ok" } else { "FAIL" }
        ));
    }
    Ok(out)
}
