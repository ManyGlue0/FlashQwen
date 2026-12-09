//! MoE layers whose routed experts stay in system RAM (`--offload`; the plan in offload.rs, the CPU kernels in
//! cpu_moe.rs).
//!
//! An offloaded layer's experts are loaded into pinned host memory in the layout they would have on the GPU, and its
//! expert matrices point into one GPU staging buffer. A decode step, or a prefill chunk of at most `cpu_rows()` tokens,
//! runs the router and the shared expert on the GPU, copies x and the chosen experts to the host-mapped exchange
//! block, runs the routed experts on the CPU from a host function node (inside the step's CUDA graph) and copies
//! their outputs back into the `ed` rows the sum reads. A longer chunk copies the layer's experts into the staging
//! buffer and runs the regular batched path on them.
//!
//! Between prompts the staging buffer holds the last offloaded layer's experts (the `resident` layer): a prompt's
//! last staged layer is that one, so decoding runs it on the GPU from there, and only the others on the CPU.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use flashqwen_core::{Config, codecs};
use flashqwen_cuda::{Arg, DevBuf, HostBuf};

use super::{Engine, GateUp, Loader, prefill::Batch};
use crate::cpu_moe::{self, CPU_ROWS, CpuExp, CpuLayer, CpuMoe, HostCb};
use crate::ops::{self, Mat};

pub(crate) struct Offload {
    pub on_cpu: Vec<bool>,
    /// the last offloaded layer: its experts stay in the staging buffer between prompts and run on the GPU
    resident: usize,
    /// per layer: the offloaded experts (the staging buffer's layout) and their bytes
    host: Vec<Option<HostBuf>>,
    staging: DevBuf,
    /// the layer whose experts the staging buffer holds
    staged: Cell<Option<usize>>,
    /// the prefill's expert copies run on their own stream: the next offloaded layer's experts are copied while the
    /// layers before it compute (`pending`: the layer being copied, done at `ready`; the copy waits for `free`, the
    /// end of the previous staged layer's expert products)
    copy: std::sync::Arc<flashqwen_cuda::cudarc::driver::CudaStream>,
    free: flashqwen_cuda::cudarc::driver::CudaEvent,
    ready: flashqwen_cuda::cudarc::driver::CudaEvent,
    pending: Cell<Option<usize>>,
    /// another prefill chunk follows the current one (the last staged layer then copies the first one's experts)
    pub more: Cell<bool>,
    /// (before `io`: its pool stops before the block goes)
    moe: Box<CpuMoe>,
    io: HostBuf,
    /// host function data per (layer, rows), alive as long as the graphs that point to them
    cbs: RefCell<HashMap<(usize, usize), Box<HostCb>>>,
    pub host_bytes: usize,
}

impl Offload {
    pub(super) fn new(gpu: &flashqwen_cuda::Gpu, cfg: &Config, on_cpu: Vec<bool>, host: Vec<Option<HostBuf>>, layers: Vec<Option<CpuLayer>>, staging: DevBuf) -> Result<Self> {
        let lay = cpu_moe::IoLayout::new(cfg.n_embd, cfg.n_expert_used);
        let io = gpu.alloc_host(lay.bytes, true).context("the CPU offload exchange block")?;
        let moe = Box::new(CpuMoe::new(layers, cfg.n_embd, cfg.n_ff_exp, cfg.n_expert_used, io.ptr, cpu_moe::threads()));
        let host_bytes = host.iter().flatten().map(|h| h.bytes).sum();
        let copy = gpu.ctx.new_stream()?;
        let ev = || gpu.ctx.new_event(Some(flashqwen_cuda::cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING));
        let (free, ready) = (ev()?, ev()?);
        let resident = on_cpu.iter().rposition(|&c| c).context("an offload plan without offloaded layers")?;
        let h = host[resident].as_ref().context("the resident layer's experts")?;
        ensure!(h.bytes <= staging.bytes, "layer {resident}'s experts do not fit the staging buffer");
        gpu.write_from(&gpu.stream, staging.ptr, h.ptr, h.bytes)?;
        Ok(Offload { on_cpu, resident, host, staging, staged: Cell::new(Some(resident)), copy, free, ready, pending: Cell::new(None), more: Cell::new(false), moe, io, cbs: Default::default(), host_bytes })
    }

    pub fn n_cpu(&self) -> usize {
        self.on_cpu.iter().filter(|&&c| c).count()
    }

    /// The layers whose experts decoding runs on the CPU (all offloaded ones but the resident).
    pub fn n_cpu_decode(&self) -> usize {
        self.n_cpu() - 1
    }

    /// e.g. "16 threads, AVX2"
    pub fn describe(&self) -> String {
        format!("{} threads, {}", self.moe.threads(), self.moe.simd())
    }

    /// (layer visits, total ms) of the CPU experts so far
    pub fn cpu_time(&self) -> (u64, f64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.moe.calls.load(Relaxed), self.moe.nanos.load(Relaxed) as f64 / 1e6)
    }

    pub fn bench(&self, rows: usize, n_exp: usize, iters: usize) -> Option<f64> {
        let l = self.on_cpu.iter().position(|&c| c)?;        Some(self.moe.bench(l, rows, n_exp, iters))
    }

    fn cb(&self, layer: usize, rows: usize) -> *mut std::ffi::c_void {
        let mut m = self.cbs.borrow_mut();
        let b = m.entry((layer, rows)).or_insert_with(|| Box::new(HostCb { moe: &*self.moe, layer, rows }));
        &**b as *const HostCb as *mut std::ffi::c_void
    }
}

impl Loader<'_> {
    /// Layer l's routed experts into pinned host memory, laid out as `stack` / `mat` would put them on the GPU; the
    /// matrices point into the staging buffer at `staging`. Returns (gate | up, down, the host copy, the CPU view).
    pub(super) fn host_experts(&mut self, cfg: &Config, l: usize, staging: u64) -> Result<(GateUp, Mat, HostBuf, CpuLayer)> {
        let p = |s: &str| format!("blk.{l}.{s}");
        let ts: Vec<_> = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().map(|n| self.model.require(&p(n)).cloned()).collect::<Result<_>>()?;
        for t in &ts {
            ensure!(codecs::supported(t.ty.id()), "{}: format {} has no CPU or GPU decoder", t.name, t.ty.name());
        }
        let ne = cfg.n_expert;
        let total: usize = ts.iter().map(|t| t.n_bytes.next_multiple_of(256)).sum::<usize>() + ops::PAD;
        let hb = self.gpu.alloc_host(total, false).with_context(|| format!("pinning layer {l}'s experts in system RAM"))?;
        let host = hb.ptr;
        let mut off = 0usize;
        // write a tensor's experts (each repacked as the GPU path does), or two tensors interleaved per expert
        let mut put = |tsel: &[&flashqwen_core::TensorInfo]| -> (usize, u32) {
            let start = off;
            let mut gfmt = tsel[0].ty.id();
            for e in 0..ne {
                for t in tsel {
                    let per = t.n_bytes / ne;
                    let (f, bytes) = ops::repack(t.ty.id(), t.dims[0] as usize, &self.model.data(t)[e * per..(e + 1) * per]);
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), host.add(off), bytes.len()) };
                    off += bytes.len();
                    gfmt = f;
                }
            }
            off = off.next_multiple_of(256);
            (start, gfmt)
        };
        let (g, u, dn) = (&ts[0], &ts[1], &ts[2]);
        let ff = cfg.n_ff_exp;
        let k = g.dims[0] as usize;
        let mat = |o: usize, fmt: u32, n: usize, k: usize| Mat { ptr: staging + o as u64, fmt, n, k };
        let cexp = |o: usize, fmt: u32, rows: usize, k: usize| CpuExp { ptr: unsafe { host.add(o) }, fmt, rows, k };
        let (gate_up, gate, gate_r0, up, up_r0) = if g.ty.id() == u.ty.id() && g.dims[0] == u.dims[0] {
            let (o, f) = put(&[g, u]);
            (GateUp::Stacked(mat(o, f, ne * 2 * ff, k)), cexp(o, f, 2 * ff, k), 0, cexp(o, f, 2 * ff, k), ff)
        } else {
            let (og, fg) = put(&[g]);
            let (ou, fu) = put(&[u]);
            (GateUp::Split(mat(og, fg, ne * ff, k), mat(ou, fu, ne * ff, u.dims[0] as usize)), cexp(og, fg, ff, k), 0, cexp(ou, fu, ff, u.dims[0] as usize), 0)
        };
        let (od, fd) = put(&[dn]);
        let dk = dn.dims[0] as usize;
        let down = mat(od, fd, ne * cfg.n_embd, dk);
        let cl = CpuLayer { gate, gate_r0, up, up_r0, down: cexp(od, fd, cfg.n_embd, dk) };
        for t in &ts {
            self.model.release(t);
        }
        ensure!(off + ops::PAD <= hb.bytes, "layer {l}: experts outgrew their buffer");
        Ok((gate_up, down, hb, cl))
    }
}

/// Bytes of layer l's routed experts in VRAM (or in the staging buffer).
pub(super) fn expert_bytes(model: &flashqwen_core::Model, l: usize) -> usize {
    ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().filter_map(|n| model.tensor(&format!("blk.{l}.{n}"))).map(|t| t.n_bytes.next_multiple_of(256)).sum::<usize>() + ops::PAD
}

impl Engine {
    /// Whether layer l's routed experts are offloaded (in system RAM).
    pub(super) fn on_cpu(&self, l: usize) -> bool {
        self.off.as_ref().is_some_and(|o| o.on_cpu.get(l).copied().unwrap_or(false))
    }

    /// Whether a decode step runs layer l's routed experts on the CPU: offloaded and not the resident layer, which
    /// the staging buffer holds between prompts.
    pub(super) fn on_cpu_decode(&self, l: usize) -> bool {
        self.off.as_ref().is_some_and(|o| o.on_cpu.get(l).copied().unwrap_or(false) && l != o.resident)
    }

    /// Queue the CPU experts of layer l for `rows` rows: x (q8, rows `d` apart) and the experts ([rows][eu] i32) to
    /// the exchange block, the host function, its output back to `ed` ([rows][eu][d]).
    fn cpu_experts(&self, l: usize, rows: usize, xq: u64, xd: u64, ids: u64, ed: u64) -> Result<()> {
        let o = self.off.as_ref().unwrap();
        let (d, eu) = (self.cfg.n_embd, self.cfg.n_expert_used);
        let (lay, io) = (o.moe.lay, o.io.dev);
        debug_assert!(rows <= CPU_ROWS);
        self.gpu.copy(io + lay.xq as u64, xq, rows * d)?;
        self.gpu.copy(io + lay.xd as u64, xd, rows * d / 32 * 4)?;
        self.gpu.copy(io + lay.ids as u64, ids, rows * eu * 4)?;
        self.gpu.launch_host(cpu_moe::host_cb, o.cb(l, rows))?;
        self.gpu.copy(ed, io + lay.out as u64, rows * eu * d * 4)
    }

    /// The decode step's MoE of an offloaded layer (after fq_router): routed experts on the CPU into ed[0..eu], the
    /// shared expert on the GPU into ed[eu].
    pub(super) fn moe_cpu_step(&self, l: usize) -> Result<()> {
        let (s, c) = (&self.sc, &self.cfg);
        let (d, ff, eu) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        self.cpu_experts(l, 1, s.q8.xq.ptr, s.q8.xd.ptr, s.ids.ptr, s.ed.ptr)?;
        let m = &self.layers[l].moe;
        let sh = s.eg.at(eu * 2 * ff * 4);
        match &m.sh_gate_up {
            GateUp::Stacked(w) => ops::matvec(&self.gpu, w, s.x.ptr, &s.q8, sh, false)?,
            GateUp::Split(g, u) => {
                ops::matvec(&self.gpu, g, s.x.ptr, &s.q8, sh, false)?;
                ops::matvec(&self.gpu, u, s.x.ptr, &s.q8, sh + (ff * 4) as u64, false)?;
            }
        }
        let (xq, xd) = (s.q8.xq.at(eu * ff), s.q8.xd.at(eu * ff / 32 * 4));
        self.launch("fq_swiglu_q8", super::grid(ff), 256, &[Arg::Ptr(sh), Arg::Ptr(xq), Arg::Ptr(xd), Arg::I32(1), Arg::I32(ff as i32)])?;
        ops::matvec_q8(&self.gpu, &m.sh_down, xq, xd, s.ed.at(eu * d * 4), false)
    }

    /// The batched MoE of an offloaded layer for `t` rows (after the router and fq_moe_route_b): on the CPU for a few
    /// rows (false when `t` is above `cpu_rows()`: then the experts were staged and the regular path runs).
    pub(super) fn moe_cpu_b(&self, b: &Batch, l: usize, t: usize) -> Result<bool> {
        // (the resident layer is staged after any pass: a short one leaves it there for decoding)
        if t > cpu_moe::cpu_rows() || !self.on_cpu_decode(l) {
            self.stage(l)?;
            return Ok(false);
        }
        let c = &self.cfg;
        let (d, ff, eu) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        self.cpu_experts(l, t, b.q8.xq.ptr, b.q8.xd.ptr, b.ids.ptr, b.ed.ptr)?;
        let m = &self.layers[l].moe;
        let (xq, xd) = (b.q8.xq.ptr, b.q8.xd.ptr);
        let sh = b.eg.at(t * eu * 2 * ff * 4);
        match &m.sh_gate_up {
            GateUp::Stacked(w) => ops::mm_q(&self.gpu, w, 2 * ff, xq, xd, sh, 2 * ff, t, None, Some(&b.ws))?,
            GateUp::Split(g, u) => {
                ops::mm_q(&self.gpu, g, ff, xq, xd, sh, 2 * ff, t, None, Some(&b.ws))?;
                ops::mm_q(&self.gpu, u, ff, xq, xd, sh + (ff * 4) as u64, 2 * ff, t, None, Some(&b.ws))?;
            }
        }
        let (hq, hd) = (b.q8.xq.at(t * eu * ff), b.q8.xd.at(t * eu * ff / 32 * 4));
        self.launch("fq_swiglu_q8", super::grid(t * ff), 256, &[Arg::Ptr(sh), Arg::Ptr(hq), Arg::Ptr(hd), Arg::I32(t as i32), Arg::I32(ff as i32)])?;
        ops::mm_q(&self.gpu, &m.sh_down, d, hq, hd, b.ed.at(t * eu * d * 4), d, t, None, Some(&b.ws))?;
        Ok(true)
    }

    /// Have layer l's experts in the staging buffer before the work queued next: wait for their copy when it was
    /// started ahead, else copy them now.
    fn stage(&self, l: usize) -> Result<()> {
        let o = self.off.as_ref().unwrap();
        if let Some(p) = o.pending.take() {
            // the copy ahead (of l, or of another layer that must land before this one overwrites it)
            self.gpu.stream.wait(&o.ready)?;
            o.staged.set(Some(p));
        }
        if o.staged.get() == Some(l) {
            return Ok(());
        }
        let h = o.host[l].as_ref().unwrap();
        ensure!(h.bytes <= o.staging.bytes, "layer {l}'s experts do not fit the staging buffer");
        self.gpu.write_from(&self.gpu.stream, o.staging.ptr, h.ptr, h.bytes)?;
        o.staged.set(Some(l));
        Ok(())
    }

    /// After the staged layer l's expert products: copy the next offloaded layer's experts (in this chunk, or the
    /// first one's for the next chunk) on the copy stream once those products are done.
    pub(super) fn stage_next(&self, l: usize) -> Result<()> {
        let o = self.off.as_ref().unwrap();
        let next = (l + 1..o.on_cpu.len()).find(|&i| o.on_cpu[i]).or_else(|| if o.more.get() { o.on_cpu.iter().position(|&c| c) } else { None });
        let Some(next) = next.filter(|&n| n != l) else { return Ok(()) };
        o.free.record(&self.gpu.stream)?;
        o.copy.wait(&o.free)?;
        let h = o.host[next].as_ref().unwrap();
        self.gpu.write_from(&o.copy, o.staging.ptr, h.ptr, h.bytes)?;
        o.ready.record(&o.copy)?;
        o.staged.set(None);
        o.pending.set(Some(next));
        Ok(())
    }

    /// Tell the expert copies whether another prefill chunk follows this one.
    pub(super) fn offload_more(&self, more: bool) {
        if let Some(o) = &self.off {
            o.more.set(more);
        }
    }

    /// (layer visits, total ms) of the CPU experts so far, with layers offloaded
    pub fn offload_cpu_time(&self) -> Option<(u64, f64)> {
        self.off.as_ref().map(|o| o.cpu_time())
    }

    /// (bench) Microseconds of one offloaded layer's CPU experts for `rows` random rows (outside the GPU's steps).
    pub fn offload_bench(&self, rows: usize, iters: usize) -> Option<f64> {
        self.gpu.sync().ok()?;
        self.off.as_ref()?.bench(rows, self.cfg.n_expert, iters)
    }

    /// Whether a host function failed (its output was zeroed); clears the flag.
    pub fn offload_failed(&self) -> bool {
        self.off.as_ref().is_some_and(|o| o.moe.failed.swap(false, std::sync::atomic::Ordering::AcqRel))
    }
}
