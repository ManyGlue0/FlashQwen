//! Commands that run the model: generate and validate.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use flashqwen_core::{Tokenizer, npy};
use flashqwen_engine::Engine;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn ctx_arg(args: &[String], default: usize) -> Result<usize> {
    match args.iter().position(|a| a == "--ctx") {
        Some(i) => args.get(i + 1).context("--ctx needs a value")?.parse().context("--ctx: not a number"),
        None => Ok(default),
    }
}

/// `generate <model> <prompt> [max_tokens]`: greedy decoding of a raw prompt (special tokens parsed).
pub fn generate(args: &[String]) -> Result<()> {
    let (path, prompt) = (&args[1], &args[2]);
    let max_new: usize = args.get(3).filter(|a| !a.starts_with("--")).map_or(Ok(64), |s| s.parse()).context("max_tokens: not a number")?;
    let mut eng = Engine::load(path, ctx_arg(args, 4096)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let ids = tok.encode(prompt, true)?;
    ensure!(!ids.is_empty(), "empty prompt");
    ensure!(ids.len() + max_new <= eng.max_ctx, "prompt + max_tokens exceed the context ({})", eng.max_ctx);
    let eos = eng.model.meta().u64("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);

    let t0 = Instant::now();
    let mut next = 0;
    for &t in &ids {
        next = eng.step_greedy(t)?;
    }
    let t_prefill = t0.elapsed().as_secs_f64();
    print!("{prompt}");
    std::io::stdout().flush()?;
    let t1 = Instant::now();
    let mut n = 0;
    while n < max_new {
        if Some(next) == eos {
            break;
        }
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(next, true)));
        std::io::stdout().flush()?;
        n += 1;
        if n == max_new {
            break;
        }
        next = eng.step_greedy(next)?;
    }
    let t_gen = t1.elapsed().as_secs_f64();
    println!();
    eprintln!(
        "prompt {} tokens in {:.2} s ({:.1} tok/s) | generated {} tokens in {:.2} s ({:.1} tok/s)",
        ids.len(),
        t_prefill,
        ids.len() as f64 / t_prefill,
        n,
        t_gen,
        n as f64 / t_gen.max(1e-9)
    );
    Ok(())
}

fn num_arg(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match args.iter().position(|a| a == flag) {
        Some(i) => args.get(i + 1).with_context(|| format!("{flag} needs a value"))?.parse().with_context(|| format!("{flag}: not a number")),
        None => Ok(default),
    }
}

/// `bench <model> [--gen N] [--profile]`: decode speed over N greedy steps after a short prompt; --profile then
/// times every kernel of a few more steps (GPU time per kernel, by model section).
pub fn bench(args: &[String]) -> Result<()> {
    let gen_n = num_arg(args, "--gen", 64)?;
    let mut eng = Engine::load(&args[1], ctx_arg(args, 4096)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let ids = tok.encode("The three largest moons of Jupiter are", true)?;
    ensure!(ids.len() + gen_n + 8 <= eng.max_ctx, "--gen too large for the context");
    let t0 = Instant::now();
    let mut next = 0;
    for &t in &ids {
        next = eng.step_greedy(t)?;
    }
    let t_pre = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    // per window of 32 tokens too: the median and best windows are steadier figures than the mean (the GPU also
    // drives the display)
    let mut windows = Vec::new();
    let mut tw = Instant::now();
    for i in 0..gen_n {
        next = eng.step_greedy(next)?;
        if (i + 1) % 32 == 0 {
            windows.push(tw.elapsed().as_secs_f64() * 1e3 / 32.0);
            tw = Instant::now();
        }
    }
    let t_gen = t1.elapsed().as_secs_f64();
    windows.sort_by(f64::total_cmp);
    let win = if windows.is_empty() { String::new() } else { format!(" | 32-token windows: median {:.2} ms ({:.1} tok/s), best {:.2} ms ({:.1} tok/s)", windows[windows.len() / 2], 1e3 / windows[windows.len() / 2], windows[0], 1e3 / windows[0]) };
    println!(
        "prompt {} tokens: {:.1} tok/s | decode {gen_n} tokens: {:.2} ms/token, {:.1} tok/s{win}",
        ids.len(),
        ids.len() as f64 / t_pre,
        t_gen * 1e3 / gen_n as f64,
        gen_n as f64 / t_gen
    );
    if args.iter().any(|a| a == "--profile") {
        let steps = 4;
        eng.gpu.profile_start();
        let tp = Instant::now();
        for _ in 0..steps {
            next = eng.step_greedy(next)?;
        }
        let wall = tp.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let rep = eng.gpu.profile_report()?;
        let total: f64 = rep.iter().map(|r| r.2).sum::<f64>() / steps as f64;
        let launches: usize = rep.iter().map(|r| r.1).sum::<usize>() / steps;
        println!("profile over {steps} steps: {launches} launches/token, kernels {total:.2} ms/token (wall {wall:.2} ms with event overhead)");
        println!("{:<28} {:>9} {:>10} {:>9} {:>6}", "kernel", "launches", "ms/token", "us/launch", "%");
        for (name, n, t) in &rep {
            let per = t / steps as f64;
            println!("{name:<28} {:>9} {per:>10.3} {:>9.1} {:>5.1}%", n / steps, t * 1e3 / *n as f64, per / total * 100.0);
        }
    }
    Ok(())
}

/// `validate <model> <refdir>`: run refdump's tokens through the engine and compare the logits at every position.
pub fn validate(args: &[String]) -> Result<()> {
    let (path, dir) = (&args[1], Path::new(&args[2]));
    let toks = npy::read(dir.join("tokens.npy"))?;
    let refl = npy::read(dir.join("logits.npy"))?;
    let ids: Vec<u32> = toks.data.iter().map(|&v| v as u32).collect();
    ensure!(refl.shape.len() == 2 && refl.shape[0] == ids.len(), "logits.npy has shape {:?} for {} tokens (dump without --every)", refl.shape, ids.len());
    let nv = refl.shape[1];
    let mut eng = Engine::load(path, ctx_arg(args, ids.len().max(16))?)?;
    ensure!(nv == eng.cfg.n_vocab, "vocabulary sizes differ: reference {nv}, model {}", eng.cfg.n_vocab);
    // intermediate tensors: compared when refdump wrote them (name -> per-token reference, worst relative error)
    // --no-trace: logits only, through the CUDA graph (tracing runs the step kernel by kernel)
    let trace = dir.join("manifest.tsv").exists() && !args.iter().any(|a| a == "--no-trace");
    if trace {
        eng.trace = Some(Default::default());
    }
    let mut refs: HashMap<String, Option<npy::Npy>> = HashMap::new();
    let mut errs: Vec<(String, f64, usize)> = Vec::new();
    // --show NAME: print the per-position error of every traced tensor whose name contains NAME
    let show = args.iter().position(|a| a == "--show").and_then(|i| args.get(i + 1)).cloned();

    println!("{:>5} {:>8}  {:>9} {:>9} {:>9}  {:>7} {:>7}  top-1", "pos", "token", "max|d|", "rms d", "KL", "ref", "ours");
    let (mut agree, mut worst_kl, mut sum_kl) = (0usize, 0f64, 0f64);
    let t0 = Instant::now();
    for (i, &t) in ids.iter().enumerate() {
        let ours = eng.step(t)?;
        if let Some(tr) = &eng.trace {
            for (name, v) in tr.borrow().iter() {
                let r = refs.entry(name.clone()).or_insert_with(|| npy::read(dir.join(format!("{name}.npy"))).ok());
                let Some(r) = r else { continue };
                let per = r.data.len() / ids.len();
                if per != v.len() {
                    continue;
                }
                let rr = &r.data[i * per..(i + 1) * per];
                let scale = rr.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-20) as f64;
                let d = v.iter().zip(rr).fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs())) / scale;
                if show.as_ref().is_some_and(|s| name.contains(s.as_str())) {
                    let rel = (v.iter().zip(rr).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>() / rr.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().max(1e-30)).sqrt();
                    println!("        {name:<24} pos {i}: max|d|/max {d:.2e}  rel L2 {rel:.2e}");
                }
                match errs.iter_mut().find(|e| e.0 == *name) {
                    Some(e) => {
                        if d > e.1 {
                            e.1 = d;
                            e.2 = i;
                        }
                    }
                    None => errs.push((name.clone(), d, i)),
                }
            }
        }
        let r = &refl.data[i * nv..(i + 1) * nv];
        let (mut maxd, mut ss) = (0f64, 0f64);
        for (a, b) in ours.iter().zip(r) {
            let d = (*a as f64 - *b as f64).abs();
            maxd = maxd.max(d);
            ss += d * d;
        }
        // KL(ref || ours) over the softmax distributions
        let lse = |v: &[f32]| {
            let m = v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) as f64;
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (lr, lo) = (lse(r), lse(&ours));
        let kl: f64 = r.iter().zip(&ours).map(|(&a, &b)| {
            let pa = (a as f64 - lr).exp();
            pa * ((a as f64 - lr) - (b as f64 - lo))
        }).sum();
        let (tr, to) = (argmax(r), argmax(&ours));
        agree += (tr == to) as usize;
        worst_kl = worst_kl.max(kl);
        sum_kl += kl;
        println!("{i:>5} {t:>8}  {maxd:>9.4} {:>9.4} {kl:>9.2e}  {tr:>7} {to:>7}  {}", (ss / nv as f64).sqrt(), if tr == to { "" } else { "DIFF" });
    }
    if trace {
        println!("intermediate tensors (worst max|d| / max|ref| over the positions):");
        for (name, e, at) in &errs {
            println!("  {name:<24} {e:>9.2e}  at pos {at}{}", if *e > 0.05 { "   <-- large" } else { "" });
        }
        let missing: Vec<&String> = refs.iter().filter(|(_, v)| v.is_none()).map(|(k, _)| k).collect();
        if !missing.is_empty() {
            println!("  (no reference dump for {} traced tensors)", missing.len());
        }
    }
    let n = ids.len();
    println!(
        "{n} positions in {:.1} s: top-1 agreement {agree}/{n}, KL mean {:.2e} max {:.2e}",
        t0.elapsed().as_secs_f64(),
        sum_kl / n as f64,
        worst_kl
    );
    Ok(())
}
