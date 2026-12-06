//! `flashqwen kbench`: times the decode matvec kernels on synthetic weights in the model's formats and shapes,
//! without loading the model. Each case rotates over enough copies of its weights to defeat the L2 cache and
//! runs inside a CUDA graph (host launch cost hidden), so the figures are the kernels' own: time per call and the
//! weight bandwidth against the DRAM roofline.

use anyhow::{Context, Result};
use flashqwen_core::codecs;
use flashqwen_cuda::cudarc::driver::sys;
use flashqwen_cuda::{DevBuf, Gpu, as_bytes};

use crate::ops::{self, Mat, Q8};

struct Case {
    label: &'static str,
    fmt: u32,
    n: usize,
    k: usize,
    /// expert slots (0: a plain matrix)
    slots: usize,
    /// calls per token
    per_token: usize,
}

const IQ4_XS: u32 = 23;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const Q6_K: u32 = 14;
const Q8_0: u32 = codecs::Q8_0R;

fn lcg_bytes(n: usize, mut s: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        v.extend_from_slice(&(s >> 16).to_le_bytes()[..6]);
    }
    v.truncate(n);
    // keep f16 scales finite and small: clear the top exponent bits of every 16-bit word's high byte
    for b in v.iter_mut().skip(1).step_by(2) {
        *b &= 0x3b;
    }
    v
}

pub fn run(gpu: &Gpu, filter: Option<&str>) -> Result<Vec<String>> {
    let cases = [
        Case { label: "expert gate+up", fmt: IQ4_XS, n: 1024, k: 2048, slots: 8, per_token: 40 },
        Case { label: "expert down", fmt: Q4_K, n: 2048, k: 512, slots: 8, per_token: 40 },
        Case { label: "delta qkvz", fmt: Q5_K, n: 12288, k: 2048, slots: 0, per_token: 30 },
        Case { label: "delta out", fmt: Q8_0, n: 2048, k: 4096, slots: 0, per_token: 30 },
        Case { label: "hc down+inject", fmt: Q8_0, n: 260, k: 8192, slots: 0, per_token: 81 },
        Case { label: "hc up", fmt: Q6_K, n: 8192, k: 256, slots: 0, per_token: 81 },
        Case { label: "shared gate+up", fmt: Q8_0, n: 1024, k: 2048, slots: 0, per_token: 40 },
        Case { label: "shared down", fmt: Q8_0, n: 2048, k: 512, slots: 0, per_token: 40 },
        Case { label: "output", fmt: Q6_K, n: 248320, k: 2048, slots: 0, per_token: 1 },
    ];
    let bw = 885e9;
    let mut lines = vec![format!("{:<16} {:>7} {:>7} {:>6} {:>5} {:>9} {:>8} {:>7} {:>10}", "case", "format", "N", "K", "tpr", "us/call", "GB/s", "of peak", "us/token")];
    let mut tot = (0f64, 0f64);
    for c in &cases {
        if filter.is_some_and(|f| !c.label.contains(f)) {
            continue;
        }
        let rb = codecs::row_bytes(c.fmt, c.k);
        let rows = if c.slots > 0 { c.n * 256 } else { c.n };
        let bytes = rb * rows;
        let copies = (128usize << 20).div_ceil(bytes).clamp(1, 64);
        let mut bufs: Vec<DevBuf> = Vec::new();
        for i in 0..copies {
            bufs.push(ops::upload_padded(gpu, &lcg_bytes(bytes, 0x9e37 + i as u64))?);
        }
        let xk = c.k * c.slots.max(1);
        let x: Vec<f32> = (0..xk).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let xb = gpu.upload_f32(&x)?;
        let q = Q8::new(gpu, xk)?;
        q.quantize(gpu, xb.ptr, xk)?;
        let ids: Vec<i32> = (0..c.slots.max(1)).map(|s| ((s * 37 + 11) % 256) as i32).collect();
        let idb = gpu.upload(as_bytes(&ids))?;
        let y = gpu.alloc(c.n * c.slots.max(1) * 4)?;
        gpu.sync()?;
        let reps = copies * 64usize.div_ceil(copies);
        gpu.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let mut r = Ok(());
        for i in 0..reps {
            let w = Mat { ptr: bufs[i % copies].ptr, fmt: c.fmt, n: rows, k: c.k };
            r = r.and(if c.slots > 0 { ops::matvec_ex(gpu, &w, c.n, idb.ptr, &q, 0, y.ptr, c.n, c.slots) } else { ops::matvec(gpu, &w, xb.ptr, &q, y.ptr, false) });
        }
        let g = gpu.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        r?;
        let g = g?.context("empty graph")?;
        g.launch()?;
        gpu.sync()?;
        let ev = |f| gpu.stream.record_event(Some(f));
        // best of several timings (clocks and the display share the GPU)
        let mut us = f64::MAX;
        for _ in 0..7 {
            let e0 = ev(sys::CUevent_flags::CU_EVENT_DEFAULT)?;
            let launches = 3;
            for _ in 0..launches {
                g.launch()?;
            }
            let e1 = ev(sys::CUevent_flags::CU_EVENT_DEFAULT)?;
            us = us.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / (launches * reps) as f64);
        }
        let moved = (rb * c.n * c.slots.max(1)) as f64;
        let gbs = moved / (us * 1e-6) / 1e9;
        let t = ops::tpr(gpu, c.n, c.k, c.slots.max(1));
        tot.0 += us * c.per_token as f64;
        tot.1 += moved / bw * 1e6 * c.per_token as f64;
        lines.push(format!(
            "{:<16} {:>7} {:>7} {:>6} {:>5} {:>9.2} {:>8.0} {:>6.0}% {:>10.0}",
            c.label,
            if c.fmt == codecs::Q8_0R { "Q8_0R".to_string() } else { flashqwen_core::GgmlType::from_id(c.fmt).name().to_string() },
            c.n,
            c.k,
            t,
            us,
            gbs,
            gbs / (bw / 1e9) * 100.0,
            us * c.per_token as f64
        ));
    }
    lines.push(format!("matvec time per token {:.0} us (roofline {:.0} us)", tot.0, tot.1));
    Ok(lines)
}
