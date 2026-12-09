//! CPU offload planner (`--offload`): which MoE layers keep their routed experts in system RAM so the rest of the
//! model and the context fit in VRAM.
//!
//! The routed experts are 16 of the model's 20 GB, and a token reads only 8 of a layer's 256, so a layer on the CPU
//! costs one read of ~14 MB from RAM per token (cpu_moe.rs) instead of 416 MiB of VRAM. Every layer runs once per
//! token, so they cost the same; the offloaded ones are spread evenly over the depth, which leaves GPU work between
//! them for the prefill's expert copies to overlap.
//!
//! FLASHQWEN_OFFLOAD (CLI --offload): auto (default: only what does not fit), off, all, or a number of layers.
//! FLASHQWEN_VRAM_LIMIT=<GiB>: plan as if the GPU had that much memory (simulates a smaller card).
//! FLASHQWEN_RAM_LIMIT=<GiB>: cap the measured free system RAM (tests the RAM check).

use anyhow::{Result, bail, ensure};

const GIB: f64 = (1u64 << 30) as f64;

/// System RAM left free beyond the offloaded experts and the engram (the OS, other applications, load buffers).
pub const RAM_MARGIN: usize = 2 << 30;

pub struct Plan {
    /// per trunk layer: experts in system RAM
    pub on_cpu: Vec<bool>,
    /// bytes of expert weights in system RAM
    pub host_bytes: usize,
    /// bytes of the GPU staging buffer the prefill copies a layer's experts into (0 without offload)
    pub staging: usize,
}

impl Plan {
    pub fn n_cpu(&self) -> usize {
        self.on_cpu.iter().filter(|&&c| c).count()
    }

    pub fn none(layers: usize) -> Self {
        Plan { on_cpu: vec![false; layers], host_bytes: 0, staging: 0 }
    }
}

/// `n` of `layers` layers, spread evenly over the depth.
pub fn spread(layers: usize, n: usize) -> Vec<bool> {
    let mut on = vec![false; layers];
    for i in 0..n {
        on[((2 * i + 1) * layers / (2 * n)).min(layers - 1)] = true;
    }
    on
}

/// The offload mode: None for auto, else the layer count.
pub fn mode(layers: usize) -> Result<Option<usize>> {
    let m = std::env::var("FLASHQWEN_OFFLOAD").unwrap_or_default().trim().to_ascii_lowercase();
    Ok(match m.as_str() {
        "" | "auto" => None,
        "off" | "none" => Some(0),
        "all" => Some(layers),
        n => {
            let n: usize = n.parse().map_err(|_| anyhow::anyhow!("--offload: expected auto, off, all or a number of layers, got `{n}`"))?;
            ensure!(n <= layers, "--offload {n}: the model has {layers} MoE layers");
            Some(n)
        }
    })
}

/// Free VRAM as the planner sees it: the device's, less what FLASHQWEN_VRAM_LIMIT (GiB) takes away from a card of
/// that size with the same other usage.
pub fn effective_free_vram(free: usize, total: usize) -> Result<usize> {
    match std::env::var("FLASHQWEN_VRAM_LIMIT") {
        Ok(v) if !v.trim().is_empty() => {
            let gib: f64 = v.trim().parse().map_err(|_| anyhow::anyhow!("FLASHQWEN_VRAM_LIMIT: expected GiB, got `{v}`"))?;
            Ok(free.saturating_sub(total.saturating_sub((gib * GIB) as usize)))
        }
        _ => Ok(free),
    }
}

/// Choose the offloaded layers. `expert_bytes[l]`: layer l's routed experts in VRAM; `other`: everything else the GPU
/// needs (the other weights, the context's cache, the scratch reserve); `free`: the VRAM available.
pub fn plan(expert_bytes: &[usize], other: usize, free: usize, ctx_note: &str) -> Result<Plan> {
    let layers = expert_bytes.len();
    let evaluate = |n: usize| -> (Plan, usize) {
        let on = spread(layers, n);
        let host_bytes: usize = (0..layers).filter(|&l| on[l]).map(|l| expert_bytes[l]).sum();
        let staging = (0..layers).filter(|&l| on[l]).map(|l| expert_bytes[l]).max().unwrap_or(0);
        let need = other + expert_bytes.iter().sum::<usize>() - host_bytes + staging;
        (Plan { on_cpu: on, host_bytes, staging }, need)
    };
    let p = match mode(layers)? {
        Some(n) => evaluate(n).0,
        None => match (0..=layers).map(evaluate).find(|(_, need)| *need <= free) {
            Some((p, _)) => p,
            None => {
                let (_, need) = evaluate(layers);
                bail!(
                    "not enough free GPU memory even with every MoE layer's experts in system RAM: {:.1} GiB free, about {:.1} GiB \
                     needed {ctx_note}. Use a smaller --ctx or KV cache (--kv q4), or close other GPU-heavy applications.",
                    free as f64 / GIB,
                    need as f64 / GIB
                )
            }
        },
    };
    Ok(p)
}

/// The RAM check. The offloaded experts sit in pinned memory, so they and a margin must fit in the free system RAM
/// (else refused). The engram table is read from the page cache at a few rows per token: when it does not fit as
/// well, the load goes on with a warning, as evicted rows then come from the disk (slower decode, more so on a hard
/// disk).
pub fn check_ram(p: &Plan, engram: usize) -> Result<()> {
    if p.n_cpu() == 0 {
        return Ok(());
    }
    let need = p.host_bytes + RAM_MARGIN;
    let cap = std::env::var("FLASHQWEN_RAM_LIMIT").ok().and_then(|v| v.trim().parse::<f64>().ok()).map(|g| (g * GIB) as usize);
    match free_ram().map(|f| cap.map_or(f, |c| f.min(c))) {
        Some(free) => {
            ensure!(
                free >= need,
                "not enough free system RAM to keep {} MoE layers on the CPU: {:.1} GiB free, {:.1} GiB needed ({:.1} GiB of experts, \
                 {:.0} GiB of headroom). Close other applications, or use a smaller --ctx or --kv q4 so fewer layers need offloading.",
                p.n_cpu(),
                free as f64 / GIB,
                need as f64 / GIB,
                p.host_bytes as f64 / GIB,
                RAM_MARGIN as f64 / GIB
            );
            if free < need + engram {
                eprintln!(
                    "warning: {:.1} GiB of free system RAM holds the {:.1} GiB of offloaded experts but not all of the {:.1} GiB engram \
                     table as well: rows the system evicts are read from the disk again, which slows decoding. Closing other \
                     applications, a smaller --ctx or --kv q4 helps.",
                    free as f64 / GIB,
                    p.host_bytes as f64 / GIB,
                    engram as f64 / GIB
                );
            }
        }
        None => eprintln!("warning: could not read the free system RAM; keeping {:.1} GiB of experts in it unchecked", p.host_bytes as f64 / GIB),
    }
    Ok(())
}

/// Available physical memory (Windows: ullAvailPhys, which counts the standby cache as available; Linux:
/// MemAvailable). None when unknown.
pub fn free_ram() -> Option<usize> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        }
        let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
        m.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { Some(m.avail_phys as usize) } else { None }
    }
    #[cfg(not(windows))]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
        let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn spread_is_even_and_exact() {
        for n in 0..=40 {
            let on = super::spread(40, n);
            assert_eq!(on.iter().filter(|&&c| c).count(), n);
        }
        let on = super::spread(40, 4);
        let idx: Vec<usize> = (0..40).filter(|&i| on[i]).collect();
        assert_eq!(idx, vec![5, 15, 25, 35]);
    }
}
