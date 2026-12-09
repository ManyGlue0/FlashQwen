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

/// Every quantized weight format the GPU decodes (`kbench formats` / `kbench mm formats`: the expert shapes in each).
const ALL_FORMATS: [u32; 19] = [
    codecs::IQ1_S, codecs::IQ1_M, codecs::Q2_0, codecs::IQ2_XXS, codecs::IQ2_XS, codecs::IQ2_S, codecs::IQ3_XXS, codecs::IQ3_S, codecs::Q3_K,
    codecs::IQ4_XS, codecs::IQ4_NL, codecs::Q4_0, codecs::Q4_K, codecs::MXFP4, codecs::Q5_0, codecs::Q5_1, codecs::Q5_K, codecs::Q6_K, Q8_0,
];

pub fn run(gpu: &Gpu, filter: Option<&str>) -> Result<Vec<String>> {
    if filter == Some("formats") {
        let cases: Vec<Case> = ALL_FORMATS
            .iter()
            .flat_map(|&fmt| {
                [
                    Case { label: "expert gate+up", fmt, n: 1024, k: 2048, slots: 8, per_token: 40 },
                    Case { label: "expert down", fmt, n: 2048, k: 512, slots: 8, per_token: 40 },
                ]
            })
            .collect();
        return run_cases(gpu, &cases, None);
    }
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
    run_cases(gpu, &cases, filter)
}

fn run_cases(gpu: &Gpu, cases: &[Case], filter: Option<&str>) -> Result<Vec<String>> {
    let bw = 885e9;
    let mut lines = vec![format!("{:<16} {:>7} {:>7} {:>6} {:>5} {:>9} {:>8} {:>7} {:>10}", "case", "format", "N", "K", "tpr", "us/call", "GB/s", "of peak", "us/token")];
    let mut tot = (0f64, 0f64);
    for c in cases {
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

/// `flashqwen kbench mm [CASE]`: the batched prefill matmuls (kernels/mm.cu) on synthetic weights in the model's
/// formats and shapes, a chunk of 512 tokens: time per call and the effective multiply-add rate.
pub fn mm_run(gpu: &Gpu, filter: Option<&str>) -> Result<Vec<String>> {
    // (label, format, rows (per expert), K, experts: 0 dense)
    let mut cases: Vec<(&str, u32, usize, usize, usize)> = vec![
        ("delta qkvz", Q5_K, 12288, 2048, 0),
        ("attn q", Q8_0, 8192, 2048, 0),
        ("delta out", Q8_0, 2048, 4096, 0),
        ("hc down+inject", Q8_0, 260, 8192, 0),
        ("hc up", Q6_K, 8192, 256, 0),
        ("expert gate+up", IQ4_XS, 1024, 2048, 256),
        ("expert down", Q4_K, 2048, 512, 256),
    ];
    let formats = filter == Some("formats");
    let filter = if formats {
        cases = ALL_FORMATS.iter().flat_map(|&f| [("expert gate+up", f, 1024, 2048, 256), ("expert down", f, 2048, 512, 256)]).collect();
        None
    } else {
        filter
    };
    let t = 512usize;
    let eu = 8usize;
    let mut lines = vec![format!("{:<16} {:>7} {:>7} {:>6} {:>9} {:>8}", "case", "format", "N", "K", "us/call", "TMAC/s")];
    for &(label, fmt, n, k, experts) in &cases {
        if filter.is_some_and(|f| !label.contains(f)) {
            continue;
        }
        let rows = n * experts.max(1);
        let wb = ops::upload_padded(gpu, &lcg_bytes(codecs::row_bytes(fmt, k) * rows, 0x1234))?;
        let w = Mat { ptr: wb.ptr, fmt, n: rows, k };
        let xs = t * eu * k.max(1);
        let x: Vec<f32> = (0..xs).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let xb = gpu.upload_f32(&x)?;
        let q = Q8::new(gpu, xs)?;
        q.quantize(gpu, xb.ptr, xs)?;
        let y = gpu.alloc(t * eu * n * 4)?;
        let ws = gpu.alloc(16 * t * n * 4)?;
        // routing: 8 distinct pseudo-random experts per token
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut ids = Vec::with_capacity(t * eu);
        for _ in 0..t {
            let mut mine: Vec<i32> = Vec::new();
            while mine.len() < eu {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let e = ((s >> 33) % 256) as i32;
                if !mine.contains(&e) {
                    mine.push(e);
                }
            }
            ids.extend(mine);
        }
        let idb = gpu.upload(as_bytes(&ids))?;
        let bn = if experts > 0 { 32 } else { 64 };
        let max_tiles = (t * eu).div_ceil(8) + 256;
        let (ent, tiles, nt) = (gpu.alloc(t * eu * 4)?, gpu.alloc(max_tiles * 16)?, gpu.alloc(4)?);
        let grp = ops::Groups { ent: ent.ptr, tiles: tiles.ptr, n_tiles: nt.ptr, max_tiles: (t * eu).div_ceil(bn) + 256, bn };
        if experts > 0 {
            gpu.launch(
                "fq_moe_group",
                (1, 1),
                1024,
                &[(&idb).into(), flashqwen_cuda::Arg::I32((t * eu) as i32), flashqwen_cuda::Arg::I32(256), flashqwen_cuda::Arg::I32(bn as i32), (&ent).into(), (&tiles).into(), (&nt).into()],
            )?;
        }
        let call = || if experts > 0 { ops::mm_q(gpu, &w, n, q.xq.ptr, q.xd.ptr, y.ptr, n, t, Some((&grp, if k == 512 { 1 } else { eu })), None) } else { ops::mm_q(gpu, &w, n, q.xq.ptr, q.xd.ptr, y.ptr, n, t, None, Some(&ws)) };
        call()?;
        gpu.sync()?;
        let mut us = f64::MAX;
        for _ in 0..5 {
            let e0 = gpu.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..10 {
                call()?;
            }
            let e1 = gpu.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            us = us.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / 10.0);
        }
        let macs = (n * k * t * if experts > 0 { eu } else { 1 }) as f64;
        let name = if fmt == codecs::Q8_0R { "Q8_0R".to_string() } else { flashqwen_core::GgmlType::from_id(fmt).name().to_string() };
        lines.push(format!("{label:<16} {name:>7} {n:>7} {k:>6} {us:>9.1} {:>8.1}", macs / us / 1e6));
    }
    // float weights (fq_mm_f): (label, format 0 F32 / 30 BF16, rows, K)
    if formats {
        return Ok(lines);
    }
    let fcases: [(&str, u32, usize, usize); 3] = [("router", 0, 257, 2048), ("idx q", 30, 512, 2048), ("ple", 30, 8192, 2048)];
    for &(label, fmt, n, k) in &fcases {
        if filter.is_some_and(|f| !label.contains(f)) {
            continue;
        }
        let vals: Vec<f32> = (0..n * k).map(|i| ((i * 7919) % 1000) as f32 / 5000.0 - 0.1).collect();
        let wb = if fmt == 0 { gpu.upload_f32(&vals)? } else { gpu.upload(as_bytes(&vals.iter().map(|v| (v.to_bits() >> 16) as u16).collect::<Vec<u16>>()))? };
        let w = Mat { ptr: wb.ptr, fmt, n, k };
        let x: Vec<f32> = (0..t * k).map(|i| ((i * 104729) % 1000) as f32 / 500.0 - 1.0).collect();
        let xb = gpu.upload_f32(&x)?;
        let y = gpu.alloc(t * n * 4)?;
        let ws = gpu.alloc(16 * t * n * 4)?;
        let call = || ops::mm_f(gpu, &w, xb.ptr, k, y.ptr, n, t, Some(&ws));
        call()?;
        gpu.sync()?;
        let mut us = f64::MAX;
        for _ in 0..5 {
            let e0 = gpu.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..10 {
                call()?;
            }
            let e1 = gpu.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            us = us.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / 10.0);
        }
        let name = if fmt == 0 { "F32" } else { "BF16" };
        lines.push(format!("{label:<16} {name:>7} {n:>7} {k:>6} {us:>9.1} {:>8.1}", (n * k * t) as f64 / us / 1e6));
    }
    Ok(lines)
}
