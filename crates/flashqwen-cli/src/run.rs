//! Commands that run the model: generate and validate.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use flashqwen_core::{Tokenizer, npy};
use flashqwen_engine::{Engine, Sampling};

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
        Some(i) => match args.get(i + 1).context("--ctx needs a value")?.as_str() {
            "auto" => Ok(0),
            v => v.parse().context("--ctx: not a number or `auto`"),
        },
        None => Ok(default),
    }
}

/// `generate <model> <prompt> [max_tokens]`: greedy decoding of a raw prompt (special tokens parsed).
pub fn generate(args: &[String]) -> Result<()> {
    let (path, prompt) = (&args[1], &args[2]);
    let max_new: usize = args.get(3).filter(|a| !a.starts_with("--")).map_or(Ok(64), |s| s.parse()).context("max_tokens: not a number")?;
    // --mmproj FILE with --image FILE (repeatable): each <|image_pad|> of the prompt is the next image
    let mmproj = args.iter().position(|a| a == "--mmproj").and_then(|i| args.get(i + 1));
    let image_files: Vec<&String> = args.iter().enumerate().filter(|(_, a)| *a == "--image").filter_map(|(i, _)| args.get(i + 1)).collect();
    ensure!(image_files.is_empty() || mmproj.is_some(), "--image needs --mmproj");
    let mut eng = Engine::load_with(path, ctx_arg(args, 4096)?, mmproj.map(|m| (m.as_str(), 0, 0)))?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let mut ids = tok.encode(prompt, true)?;
    if let Some(v) = &eng.vision {
        let mut prepared = Vec::new();
        for f in &image_files {
            prepared.push(v.prepare(&flashqwen_engine::vision::decode_image(&std::fs::read(f).with_context(|| format!("reading {f}"))?)?));
        }
        let (expanded, placed) = flashqwen_engine::vision::expand_images(&ids, eng.image_token(), prepared)?;
        ids = expanded;
        eng.set_images(placed);
    }
    ensure!(!ids.is_empty(), "empty prompt");
    ensure!(ids.len() + max_new <= eng.max_ctx, "prompt + max_tokens exceed the context ({})", eng.max_ctx);
    let eos = eng.model.meta().u64("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);

    let t0 = Instant::now();
    eng.begin(&ids, false)?;
    let t_prefill = t0.elapsed().as_secs_f64();
    print!("{prompt}");
    std::io::stdout().flush()?;
    let t1 = Instant::now();
    let mut n = 0;
    // greedy, through the speculative loop when drafting (--draft-n)
    eng.generate(&ids, max_new, &Sampling::greedy(), false, &mut |t| {
        if Some(t) == eos {
            return false;
        }
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(t, true)));
        let _ = std::io::stdout().flush();
        n += 1;
        true
    }, None)?;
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

/// A prompt of about `n` tokens: numbered sentences of ordinary prose.
fn long_prompt(tok: &Tokenizer, n: usize) -> Result<Vec<u32>> {
    const S: [&str; 6] = [
        "The river runs past the old mill, where the miller keeps a ledger of every sack of grain.",
        "In the spring the meadows flood, and the children count the herons standing in the shallows.",
        "A merchant from the coast arrived with salt, copper pots and news of a ship lost near the cape.",
        "The council met in the long hall to decide whether the bridge should be rebuilt in stone.",
        "Each winter the observatory on the hill records the positions of Jupiter's four largest moons.",
        "The baker's daughter wrote the figures in a careful hand: rye, barley, oats and a little wheat.",
    ];
    let mut text = String::new();
    let mut ids = tok.encode("", true)?;
    let mut i = 0;
    while ids.len() < n {
        text.push_str(&format!("{}. {} ", i + 1, S[i % S.len()]));
        i += 1;
        if i % 8 == 0 {
            ids = tok.encode(&text, true)?;
        }
    }
    ids.truncate(n);
    Ok(ids)
}

/// `bench <model> [--gen N] [--prompt N] [--profile]`: prefill speed over a prompt (default a short sentence; --prompt N:
/// N tokens of prose), then decode speed over N greedy steps; --profile then times every kernel of a few more steps
/// (GPU time per kernel, by model section).
pub fn bench(args: &[String]) -> Result<()> {
    let gen_n = num_arg(args, "--gen", 64)?;
    let prompt_n = num_arg(args, "--prompt", 0)?;
    let mut eng = Engine::load(&args[1], ctx_arg(args, 4096)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let ids = if prompt_n > 0 { long_prompt(&tok, prompt_n)? } else { tok.encode("The three largest moons of Jupiter are", true)? };
    ensure!(ids.len() + gen_n + 8 <= eng.max_ctx, "--prompt / --gen too large for the context");
    if prompt_n > 0 {
        // a first run over the same prompt allocates the batch scratch at its final size and warms the kernels; the
        // timed one starts from an empty sequence
        eng.prefill(&ids)?;
        eng.reset()?;
    }
    let t0 = Instant::now();
    let mut next = eng.prefill(&ids)?;
    let t_pre = t0.elapsed().as_secs_f64();
    let cpu0 = eng.offload_cpu_time();
    let eg0 = eng.engram_ms.get();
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
    // the engram rows come from the page cache (system RAM) once the background read of the table is through; read
    // from the disk before that (a slow disk shows here, not in the GPU's time)
    println!("  engram rows: {:.2} ms per token", (eng.engram_ms.get() - eg0) / gen_n.max(1) as f64);
    if let (Some((c0, m0)), Some((c1, m1))) = (cpu0, eng.offload_cpu_time()) {
        let calls = (c1 - c0).max(1);
        println!(
            "  CPU experts: {:.2} ms per token in {} layer visits ({:.0} us each); a layer alone on the CPU: {:.0} us",
            (m1 - m0) / gen_n as f64,
            calls / gen_n as u64,
            (m1 - m0) * 1e3 / calls as f64,
            eng.offload_bench(1, 50).unwrap_or(0.0)
        );
    }
    if args.iter().any(|a| a == "--chunks") {
        // batched passes of 2 to 8 tokens after the prompt (the cost of a speculative verify pass)
        for t in [2usize, 3, 4, 5, 8] {
            let reps = 16;
            if eng.tokens.len() + (reps + 1) * t + 8 > eng.max_ctx {
                break;
            }
            let chunk: Vec<u32> = (0..t).map(|i| ids[i % ids.len()]).collect();
            eng.prefill(&chunk)?; // allocates and warms at this size
            let tc = Instant::now();
            for _ in 0..reps {
                eng.prefill(&chunk)?;
            }
            let ms = tc.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!("batched pass of {t} tokens: {ms:.2} ms ({:.2} decode steps)", ms / (t_gen * 1e3 / gen_n as f64));
            if t == 2 && args.iter().any(|a| a == "--profile") {
                eng.gpu.profile_start();
                eng.prefill(&chunk)?;
                let rep = eng.gpu.profile_report()?;
                let total: f64 = rep.iter().map(|r| r.2).sum();
                println!("  profile: {} launches, kernels {total:.2} ms", rep.iter().map(|r| r.1).sum::<usize>());
                for (name, n, tm) in rep.iter().take(25) {
                    println!("  {name:<34} {n:>5} {tm:>8.3} ms {:>5.1}%", tm / total * 100.0);
                }
            }
        }
    }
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
    // --batch: every position's logits from one batched prefill of all the tokens (no trace)
    let batch = args.iter().any(|a| a == "--batch");
    let trace = dir.join("manifest.tsv").exists() && !args.iter().any(|a| a == "--no-trace") && !batch;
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
    let all = if batch { eng.prefill_logits(&ids)? } else { Vec::new() };
    for (i, &t) in ids.iter().enumerate() {
        let ours = if batch { all[i * nv..(i + 1) * nv].to_vec() } else { eng.step(t)? };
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

fn kl(r: &[f32], o: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lr, lo) = (lse(r), lse(o));
    r.iter().zip(o).map(|(&a, &b)| (a as f64 - lr).exp() * ((a as f64 - lr) - (b as f64 - lo))).sum()
}

/// `pcheck <model> [--prompt N] [--gen N]`: batched prefill against the token-by-token step on a prompt of N tokens of
/// prose (default 2600: past the QSA's dense window): KL of the last position's logits and the greedy continuations.
pub fn pcheck(args: &[String]) -> Result<()> {
    let n = num_arg(args, "--prompt", 2600)?;
    let gen_n = num_arg(args, "--gen", 16)?;
    let mut eng = Engine::load(&args[1], ctx_arg(args, n + gen_n + 16)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let ids = long_prompt(&tok, n)?;
    let cont = |eng: &mut Engine, mut next: u32| -> Result<Vec<u32>> {
        let mut v = vec![next];
        for _ in 1..gen_n {
            next = eng.step_greedy(next)?;
            v.push(next);
        }
        Ok(v)
    };
    let t0 = Instant::now();
    let next_b = eng.prefill(&ids)?;
    let tb = t0.elapsed().as_secs_f64();
    let lb = eng.logits()?;
    let gb = cont(&mut eng, next_b)?;
    eng.reset()?;
    let t1 = Instant::now();
    let mut next_s = 0;
    for &t in &ids {
        next_s = eng.step_greedy(t)?;
    }
    let ts = t1.elapsed().as_secs_f64();
    let ls = eng.logits()?;
    let gs = cont(&mut eng, next_s)?;
    let same = gb.iter().zip(&gs).take_while(|(a, b)| a == b).count();
    println!("{n} tokens: prefill {:.2} s, steps {:.2} s | last position KL {:.2e}, argmax {} / {} | greedy continuations agree on {same}/{gen_n} tokens", tb, ts, kl(&ls, &lb), argmax(&lb), argmax(&ls));
    println!("  prefill: {}", tok.decode(&gb, false).replace('\n', " "));
    println!("  steps:   {}", tok.decode(&gs, false).replace('\n', " "));
    Ok(())
}

/// log-softmax of a logits row in f64 terms: (log-probabilities, argmax)
fn log_probs(row: &[f32]) -> (Vec<f32>, usize) {
    let (mut m, mut am) = (f32::NEG_INFINITY, 0);
    for (i, &v) in row.iter().enumerate() {
        if v > m {
            m = v;
            am = i;
        }
    }
    let lse = m as f64 + row.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln();
    (row.iter().map(|&v| (v as f64 - lse) as f32).collect(), am)
}

/// `kvcheck <model> <text file> [--prompt N] [--formats LIST] [--every K]`: the text's first N tokens (default 16384)
/// through the batched prefill once per KV cache format (LIST comma-separated, default f16,q8,q6,q4; the first is
/// the reference): perplexity of the text, and against the reference the KL divergence and top-1 agreement at
/// every K-th position (default 16), over the positions before 8192 (attention over the whole prefix) and after
/// (the indexer's selection). A format written `f16!` runs with the other dense attention kernel: against `f16` it
/// shows the comparison's noise floor.
pub fn kvcheck(args: &[String]) -> Result<()> {
    ensure!(args.len() > 2, "usage: kvcheck <model.gguf> <text file> [--prompt N] [--formats f16,q8,q6,q4] [--every K]");
    let n = num_arg(args, "--prompt", 16384)?;
    let every = num_arg(args, "--every", 16)?.max(1);
    let list = args.iter().position(|a| a == "--formats").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "f16,q8,q6,q4".into());
    let text = std::fs::read_to_string(&args[2]).with_context(|| format!("reading {}", args[2]))?;
    let split = 8192usize;
    let mut reference: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut lines = Vec::new();
    for (fi, fmt) in list.split(',').enumerate() {
        // a trailing `!` runs the format with the other attention kernel of the dense prefix (FLASHQWEN_NO_FATTN):
        // the same math summed in another order, the noise floor of the comparison
        let (fmt, alt) = match fmt.strip_suffix('!') { Some(f) => (f, true), None => (fmt, false) };
        // SAFETY: single-threaded here; the engine of the previous format is dropped
        unsafe {
            std::env::set_var("FLASHQWEN_KV", fmt);
            if alt { std::env::set_var("FLASHQWEN_NO_FATTN", "1") } else { std::env::remove_var("FLASHQWEN_NO_FATTN") }
        }
        let mut eng = Engine::load(&args[1], n + 16)?;
        let tok = Tokenizer::from_gguf(eng.model.meta())?;
        let mut ids = tok.encode(&text, true)?;
        ensure!(ids.len() > 64, "the text is too short");
        ids.truncate(n);
        let t0 = Instant::now();
        // (nll sum, count) and (kl sum, kl max, top-1 agreements, count) for the two ranges
        let mut nll = [(0f64, 0usize); 2];
        let mut cmp = [(0f64, 0f64, 0usize, 0usize); 2];
        let mut si = 0usize;
        for (ci, chunk) in ids.chunks(64).enumerate() {
            let lg = eng.prefill_logits(chunk)?;
            let nv = lg.len() / chunk.len();
            for (j, row) in lg.chunks(nv).enumerate() {
                let p = ci * 64 + j;
                if p + 1 >= ids.len() {
                    break;
                }
                let r = (p >= split) as usize;
                let sampled = p % every == 0 && p >= 64;
                if !sampled {
                    // next-token NLL only: log-sum-exp of the row
                    let m = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    let lse = m as f64 + row.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln();
                    nll[r].0 += lse - row[ids[p + 1] as usize] as f64;
                    nll[r].1 += 1;
                    continue;
                }
                let (lp, am) = log_probs(row);
                nll[r].0 -= lp[ids[p + 1] as usize] as f64;
                nll[r].1 += 1;
                if fi == 0 {
                    reference.push((lp, am));
                } else {
                    let (rp, ram) = &reference[si];
                    let k: f64 = rp.iter().zip(&lp).map(|(&a, &b)| (a as f64).exp() * (a as f64 - b as f64)).sum();
                    let c = &mut cmp[r];
                    c.0 += k;
                    c.1 = c.1.max(k);
                    c.2 += (am == *ram) as usize;
                    c.3 += 1;
                }
                si += 1;
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let ppl = |x: (f64, usize)| if x.1 == 0 { f64::NAN } else { (x.0 / x.1 as f64).exp() };
        let both = (nll[0].0 + nll[1].0, nll[0].1 + nll[1].1);
        let bytes = flashqwen_engine::model::kv_bytes_per_token(&eng.cfg, eng.kv.0, eng.kv.1);
        let mut line = format!(
            "{:<7} {:>6} B/pos | ppl {:.4} (<{split}: {:.4}, >={split}: {:.4})",
            flashqwen_engine::kv::pair_name(eng.kv.0, eng.kv.1) + if alt { "!" } else { "" },
            bytes,
            ppl(both),
            ppl(nll[0]),
            ppl(nll[1])
        );
        if fi > 0 {
            for (r, name) in [(0, "<"), (1, ">=")] {
                let c = cmp[r];
                if c.3 > 0 {
                    line += &format!(" | {name}{split}: KL mean {:.2e} max {:.2e}, top-1 {}/{}", c.0 / c.3 as f64, c.1, c.2, c.3);
                }
            }
        }
        line += &format!(" | {} tokens in {secs:.0} s", ids.len());
        println!("{line}");
        lines.push(line);
    }
    Ok(())
}

/// `mtpcheck <model> [--prompt N] [--gen N] [--draft-n N]`: how often the MTP head's greedy drafts match the trunk's
/// greedy tokens, by draft depth (every step token by token, the head run after each).
pub fn mtpcheck(args: &[String]) -> Result<()> {
    let prompt_n = num_arg(args, "--prompt", 256)?;
    let gen_n = num_arg(args, "--gen", 256)?;
    if flashqwen_engine::model::draft_n() == 0 {
        // SAFETY: before any thread is started
        unsafe { std::env::set_var("FLASHQWEN_DRAFT_N", "3") };
    }
    let n = flashqwen_engine::model::draft_n();
    let mut eng = Engine::load(&args[1], ctx_arg(args, prompt_n + gen_n + 64)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    // --text T: a raw prompt (special tokens parsed), else the prose prompt of --prompt tokens
    let ids = match args.iter().position(|a| a == "--text").and_then(|i| args.get(i + 1)) {
        Some(t) => tok.encode(&t.replace("\\n", "\n"), true)?,
        None => long_prompt(&tok, prompt_n)?,
    };
    ensure!(ids.len() + gen_n + n + 1 <= eng.max_ctx, "--prompt / --gen too large for the context");
    ensure!(eng.has_mtp(), "the model has no MTP head");
    if let Some(temp) = args.iter().position(|a| a == "--temp").and_then(|i| args.get(i + 1)) {
        // sampled: the server's default sampling at --temp, speculative against plain, same prompt and seed
        let s = Sampling { temperature: temp.parse()?, top_p: 0.95, top_k: 20, seed: 1, ..Sampling::greedy() };
        let run = |eng: &mut Engine, drafts: usize| -> Result<(Vec<u32>, f64)> {
            eng.reset()?;
            eng.draft_n = drafts;
            eng.begin(&ids, false)?;
            let t = Instant::now();
            let (out, _) = eng.generate(&ids, gen_n, &s, false, &mut |_| true, None)?;
            Ok((out, t.elapsed().as_secs_f64()))
        };
        eng.spec.take();
        let (a, t_spec) = run(&mut eng, n)?;
        let st = eng.spec.take();
        let (b, t_plain) = run(&mut eng, 0)?;
        println!(
            "sampled, T {temp}: speculative ({n} drafts) {:.1} tok/s, {:.2} tokens per pass, {:.1}% of drafts accepted | plain {:.1} tok/s | speed-up {:.2}x",
            a.len() as f64 / t_spec,
            a.len() as f64 / st.passes.max(1) as f64,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            b.len() as f64 / t_plain,
            (a.len() as f64 / t_spec) / (b.len() as f64 / t_plain)
        );
        println!("  speculative: {}", tok.decode(&a[..a.len().min(40)], false).replace('\n', " "));
        return Ok(());
    }
    if args.iter().any(|a| a == "--spec") {
        // speculative greedy decoding against plain greedy steps, same prompt (batched prefill both times)
        let first = eng.prefill(&ids)?;
        eng.spec.take();
        let t1 = Instant::now();
        let a = eng.decode_greedy(first, gen_n)?;
        let t_spec = t1.elapsed().as_secs_f64();
        let st = eng.spec.take();
        if args.iter().any(|a| a == "--spec-only") {
            println!("speculative ({n} drafts): {:.1} tok/s, {:.2} tokens per pass", a.len() as f64 / t_spec, a.len() as f64 / st.passes.max(1) as f64);
            return Ok(());
        }
        eng.reset()?;
        let mut next = eng.prefill(&ids)?;
        let t2 = Instant::now();
        let mut b = vec![next];
        while b.len() < gen_n {
            next = eng.step_greedy(next)?;
            b.push(next);
        }
        let t_plain = t2.elapsed().as_secs_f64();
        let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        println!(
            "speculative ({n} drafts): {:.1} tok/s, {} passes, {:.2} tokens per pass, {:.1}% of drafts accepted | plain: {:.1} tok/s | speed-up {:.2}x",
            a.len() as f64 / t_spec,
            st.passes,
            a.len() as f64 / st.passes.max(1) as f64,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            b.len() as f64 / t_plain,
            t_plain / t_spec * a.len() as f64 / b.len() as f64
        );
        println!("outputs agree on the first {same} of {} tokens", a.len().min(b.len()));
        if same < a.len().min(b.len()) {
            println!("  speculative: {}", tok.decode(&a[same.saturating_sub(8)..(same + 12).min(a.len())], false).replace('\n', " "));
            println!("  plain:       {}", tok.decode(&b[same.saturating_sub(8)..(same + 12).min(b.len())], false).replace('\n', " "));
        }
        return Ok(());
    }
    let t0 = Instant::now();
    // the prompt: the head's cache filled at every position (its drafts unused)
    let mut next = 0;
    for (i, &t) in ids.iter().enumerate() {
        next = eng.step_greedy(t)?;
        let follow = ids.get(i + 1).copied().unwrap_or(next);
        if i + 1 < ids.len() {
            eng.draft_greedy(follow, 1)?;
        }
    }
    let t_prompt = t0.elapsed().as_secs_f64();
    // generation: drafts after each step, checked against the tokens the trunk then produces
    let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(gen_n);
    let mut out = vec![next];
    for _ in 0..gen_n {
        drafts.push(eng.draft_greedy(next, n)?);
        next = eng.step_greedy(next)?;
        out.push(next);
    }
    // drafts[i] follows out[i]: draft j predicts out[i + 1 + j]
    let mut hit = vec![0usize; n];
    let mut chain = vec![0usize; n];
    let mut rounds = 0;
    for (i, d) in drafts.iter().enumerate() {
        if i + n >= out.len() {
            break;
        }
        rounds += 1;
        let mut ok = true;
        for j in 0..n {
            let m = d[j] == out[i + 1 + j];
            hit[j] += m as usize;
            ok &= m;
            chain[j] += ok as usize;
        }
    }
    println!("{} prompt tokens ({:.1} s token by token), {rounds} draft rounds of {n}", ids.len(), t_prompt);
    for j in 0..n {
        println!(
            "draft {}: matches {:.1}% alone, {:.1}% with every draft before it",
            j + 1,
            100.0 * hit[j] as f64 / rounds as f64,
            100.0 * chain[j] as f64 / rounds as f64
        );
    }
    // the speculative loop with one draft drafts only after each pass: replayed on the per-position hits
    let (mut i, mut passes, mut acc) = (0, 0, 0);
    while i + 1 < drafts.len() && i + 1 < out.len() {
        passes += 1;
        if drafts[i][0] == out[i + 1] {
            acc += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    println!("replayed loop with 1 draft: {:.1}% accepted, {:.2} tokens per pass", 100.0 * acc as f64 / passes as f64, (passes + acc) as f64 / passes as f64);
    for k in 1..=n {
        let e: f64 = 1.0 + chain[..k].iter().map(|&c| c as f64 / rounds as f64).sum::<f64>();
        println!("verifying {k} draft(s): {e:.2} tokens per pass (greedy)");
    }
    println!("text: {}", tok.decode(&out[..out.len().min(80)], false).replace('\n', " "));
    Ok(())
}

/// `visioncheck <mmproj.gguf> <image> [--ref DIR] [--image-max-tokens N] [--image-min-tokens N]`: encode an image,
/// print the timing and, with --ref (a refdump --mmproj dump), the error against llama.cpp's image embeddings.
pub fn visioncheck(args: &[String]) -> Result<()> {
    use flashqwen_engine::vision::{Vision, decode_image};
    if let Some(m) = args.iter().position(|a| a == "--model").and_then(|i| args.get(i + 1)) {
        return visioncheck_text(args, m);
    }
    let gpu = flashqwen_cuda::Gpu::new(0)?;
    let v = Vision::load(&gpu, &args[1], num_arg(args, "--image-min-tokens", 0)?, num_arg(args, "--image-max-tokens", 0)?)?;
    let img = decode_image(&std::fs::read(&args[2]).with_context(|| format!("reading {}", args[2]))?)?;
    let t0 = std::time::Instant::now();
    let p = v.prepare(&img);
    let t1 = std::time::Instant::now();
    let (nx, ny) = p.grid();
    println!("image {}x{} -> {}x{} ({} tokens, grid {nx} x {ny}); weights {:.0} MiB; preprocess {:.1} ms", img.w, img.h, p.w, p.h, p.n_tokens(), v.bytes as f64 / 1048576.0, (t1 - t0).as_secs_f64() * 1e3);
    let mut out = Vec::new();
    for i in 0..3 {
        let t = std::time::Instant::now();
        let e = v.encode(&gpu, &p)?;
        out = gpu.read_f32(e.ptr, p.n_tokens() * v.p.out)?;
        println!("encode {i}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    if let Some(dir) = args.iter().position(|a| a == "--ref").and_then(|i| args.get(i + 1)) {
        let r = flashqwen_core::npy::read(std::path::Path::new(dir).join("img_embd.npy"))?;
        if std::env::var_os("FLASHQWEN_VDUMP").is_some() {
            std::fs::write(std::path::Path::new(dir).join("ours_img_embd.f32"), flashqwen_cuda::as_bytes(&out))?;
        }
        anyhow::ensure!(r.data.len() == out.len(), "reference has {} values ({:?}), FlashQwen {}", r.data.len(), r.shape, out.len());
        let d = v.p.out;
        let (mut se, mut sr, mut worst_cos, mut max_abs) = (0f64, 0f64, 1f64, 0f32);
        for (a, b) in out.chunks(d).zip(r.data.chunks(d)) {
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                se += ((x - y) as f64).powi(2);
                sr += (y as f64).powi(2);
                ab += x as f64 * y as f64;
                aa += (x as f64).powi(2);
                bb += (y as f64).powi(2);
                max_abs = max_abs.max((x - y).abs());
            }
            worst_cos = worst_cos.min(ab / (aa.sqrt() * bb.sqrt()).max(1e-30));
        }
        println!("vs reference: relative rms error {:.2e}, worst token cosine {:.6}, max abs diff {max_abs:.3e}", (se / sr).sqrt(), worst_cos);
        // the encoder's intermediate rows, where dumped: inp_pos_emb (before block 0), layer_out-L (after block L)
        let mut stages = vec![("inp_pos_emb".to_string(), 0usize)];
        stages.extend((0..v.p.n_layer).map(|l| (format!("layer_out-{l}"), l + 1)));
        for (name, stop) in stages {
            let Ok(r) = flashqwen_core::npy::read(std::path::Path::new(dir).join(format!("{name}.npy"))) else { continue };
            let x = gpu.read_f32(v.encode_to(&gpu, &p, stop)?.ptr, r.data.len())?;
            if std::env::var_os("FLASHQWEN_VDUMP").is_some() {
                std::fs::write(std::path::Path::new(dir).join(format!("ours_{name}.f32")), flashqwen_cuda::as_bytes(&x))?;
            }
            let (se, sr) = x.iter().zip(&r.data).fold((0f64, 0f64), |(e, s), (&a, &b)| (e + ((a - b) as f64).powi(2), s + (b as f64).powi(2)));
            let first = x.chunks(v.p.d).zip(r.data.chunks(v.p.d)).position(|(a, b)| a.iter().zip(b).any(|(p, q)| (p - q).abs() > 0.05 * q.abs().max(0.1)));
            println!("  {name}: relative rms error {:.2e}, first row off by 5% {first:?}", (se / sr).sqrt());
        }
    }
    Ok(())
}

/// visioncheck --model M --ref DIR: the reference prompt (refdump's tokens, the image at its -1 cells) through the
/// model with the image, against llama.cpp's last logits; with FlashQwen's image embeddings and with the
/// reference's (the text model alone).
fn visioncheck_text(args: &[String], model: &str) -> Result<()> {
    use flashqwen_engine::vision::decode_image;
    let dir = std::path::Path::new(args.iter().position(|a| a == "--ref").and_then(|i| args.get(i + 1)).context("--ref DIR")?);
    let mut eng = Engine::load_with(model, ctx_arg(args, 4096)?, Some((args[1].as_str(), num_arg(args, "--image-min-tokens", 0)?, num_arg(args, "--image-max-tokens", 0)?)))?;
    let img = decode_image(&std::fs::read(&args[2]).with_context(|| format!("reading {}", args[2]))?)?;
    let prep = eng.vision.as_ref().unwrap().prepare(&img);
    let toks = flashqwen_core::npy::read(dir.join("tokens.npy"))?;
    let start = toks.data.iter().position(|&t| t < 0.0).context("no image cells in tokens.npy")?;
    let prompt: Vec<u32> = toks.data.iter().map(|&t| if t < 0.0 { eng.image_token() } else { t as u32 }).collect();
    let n_img = toks.data.iter().filter(|&&t| t < 0.0).count();
    anyhow::ensure!(n_img == prep.n_tokens(), "the reference image has {n_img} tokens, FlashQwen's {}", prep.n_tokens());
    let rl = flashqwen_core::npy::read(dir.join("logits_last.npy"))?.data;
    let refe = flashqwen_core::npy::read(dir.join("img_embd.npy"))?.data;
    let softmax = |l: &[f32]| {
        let m = l.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f64> = l.iter().map(|&x| ((x - m) as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect::<Vec<f64>>()
    };
    let top = |l: &[f32], k: usize| {
        let mut i: Vec<usize> = (0..l.len()).collect();
        i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        i.truncate(k);
        i
    };
    // with logits_tail.npy (the text after the image, every position): mean KL and top-1 agreement over it
    let tail = flashqwen_core::npy::read(dir.join("logits_tail.npy")).ok();
    let nt = tail.as_ref().map_or(1, |t| t.shape[0]);
    let refrows: Vec<&[f32]> = match &tail {
        Some(t) => t.data.chunks(t.shape[1]).collect(),
        None => vec![&rl[..]],
    };
    for (label, rows) in [("FlashQwen image embeddings", None), ("llama.cpp image embeddings", Some(refe))] {
        eng.reset()?;
        eng.image_rows_override = rows;
        eng.set_images(vec![(start, prep.clone())]);
        let t = std::time::Instant::now();
        let n0 = prompt.len() - nt;
        let ours: Vec<f32> = if tail.is_some() {
            eng.begin(&prompt[..n0], false)?;
            eng.prefill_logits(&prompt[n0..])?
        } else {
            eng.begin(&prompt, false)?;
            eng.logits()?
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (mut kl_sum, mut kl_max, mut agree) = (0f64, 0f64, 0usize);
        for (lo, rr) in ours.chunks(rl.len()).zip(&refrows) {
            let (pr, po) = (softmax(rr), softmax(lo));
            let kl: f64 = pr.iter().zip(&po).filter(|(p, _)| **p > 0.0).map(|(p, q)| p * (p / q.max(1e-300)).ln()).sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            agree += (top(lo, 1)[0] == top(rr, 1)[0]) as usize;
        }
        println!("{label}: over {nt} positions mean KL {:.4} (max {kl_max:.3}), top-1 agreement {agree}/{nt}; {} tokens in {ms:.0} ms", kl_sum / nt as f64, prompt.len());
    }
    Ok(())
}

/// `parcheck <model> --parallel N [--gen G] [--ctx C]`: checks and speed of parallel streams. (1) One stream decodes
/// G greedy tokens through the parallel pass, then again through the single-stream short pass (the row-table kernels
/// must give the same logits bit for bit). (2) Those logits against single steps fed the same tokens, beside the
/// batched prefill's (the engine's own batched-vs-step difference). (3) N different prompts decoded together and each
/// alone: the same tokens. (4) Decode speed of the single step, one parallel row and N rows.
pub fn parcheck(args: &[String]) -> Result<()> {
    let gen_n: usize = args.iter().position(|a| a == "--gen").and_then(|i| args.get(i + 1)).map_or(Ok(128), |v| v.parse()).context("--gen")?;
    let mut eng = Engine::load(&args[1], ctx_arg(args, 0)?)?;
    let n = eng.n_streams;
    ensure!(n > 1, "parcheck needs --parallel 2 or more");
    // one row through the row-table kernels (not the single step par_step otherwise takes for one stream)
    eng.par_single_step = false;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let topics = [
        "the history of the printing press", "how a refrigerator works", "the rules of chess", "why the sky is blue",
        "the life cycle of a star", "how vaccines train the immune system", "the causes of the French Revolution", "how compilers optimize loops",
    ];
    let prompts: Vec<Vec<u32>> = (0..n)
        .map(|i| tok.encode(&format!("<|im_start|>user\nExplain {} in detail.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", topics[i % topics.len()]), true))
        .collect::<Result<_>>()?;
    let g = Sampling::greedy();
    let kl = |p: &[f32], q: &[f32]| -> (f64, bool) {
        let lse = |x: &[f32]| {
            let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
            m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
        };
        let (lp, lq) = (lse(p), lse(q));
        let k = p.iter().zip(q).map(|(&a, &b)| (a as f64 - lp).exp() * ((a as f64 - lp) - (b as f64 - lq))).sum::<f64>();
        let am = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        (k, am(p) == am(q))
    };
    let stats = |pairs: &mut dyn Iterator<Item = (f64, bool)>| {
        let (mut s, mut w, mut a, mut c) = (0.0, 0.0f64, 0, 0);
        for (d, eq) in pairs {
            s += d;
            w = w.max(d);
            a += usize::from(eq);
            c += 1;
        }
        format!("KL mean {:.2e} max {w:.2e}, argmax agreement {a}/{c}", s / c as f64)
    };
    // (1) the parallel pass against the single-stream short pass, one row on stream 0
    let p = &prompts[0];
    let mut ys = Vec::new();
    let mut runs = Vec::new();
    for reference in [false, true] {
        eng.par_reference = reference;
        eng.select_stream(0)?;
        eng.reset()?;
        eng.par_begin(0, p, &g)?;
        let mut lg = Vec::new();
        for k in 0..gen_n {
            let t = eng.par_step(&[0], &[None])?[0];
            if !reference {
                ys.push(t);
            } else if t != ys[k] {
                println!("  (the short pass picks another token at {k})");
            }
            lg.push(eng.par_logits(0)?);
        }
        runs.push(lg);
    }
    eng.par_reference = false;
    let exact = runs[0] == runs[1];
    println!("parallel pass vs the single-stream short pass ({gen_n} tokens): {}", if exact { "identical logits".to_string() } else { stats(&mut runs[0].iter().zip(&runs[1]).map(|(a, b)| kl(a, b))) });
    // (2) against single steps fed the same tokens, and the batched prefill's logits for comparison
    eng.reset()?;
    eng.begin(p, false)?;
    let mut slg = vec![eng.logits()?];
    for &t in &ys[..gen_n - 1] {
        slg.push(eng.step(t)?);
    }
    println!("  vs single steps on the same tokens: {}", stats(&mut slg.iter().zip(&runs[0]).map(|(a, b)| kl(a, b))));
    let mut all = p.clone();
    all.extend(&ys[..gen_n - 1]);
    eng.reset()?;
    eng.begin(&all[..p.len() - 1], false)?;
    let pl = eng.prefill_logits(&all[p.len() - 1..])?;
    let nv = slg[0].len();
    println!("  (the batched prefill vs single steps: {})", stats(&mut slg.iter().enumerate().map(|(k, a)| kl(a, &pl[k * nv..(k + 1) * nv]))));
    // (3) each prompt alone (one row; and timing the single step), then all together
    let mut alone = Vec::new();
    let (mut t_single, mut t_alone) = (0.0, 0.0);
    for (i, p) in prompts.iter().enumerate() {
        eng.select_stream(i)?;
        eng.reset()?;
        eng.begin(p, false)?;
        let t0 = Instant::now();
        eng.generate(p, gen_n, &g, false, &mut |_| true, None)?;
        t_single += t0.elapsed().as_secs_f64();
        eng.par_begin(i, p, &g)?;
        let t0 = Instant::now();
        let mut out = Vec::new();
        for _ in 0..gen_n {
            out.push(eng.par_step(&[i], &[None])?[0]);
        }
        t_alone += t0.elapsed().as_secs_f64();
        alone.push(out);
    }
    for (i, p) in prompts.iter().enumerate() {
        eng.par_begin(i, p, &g)?;
    }
    let rows: Vec<usize> = (0..n).collect();
    let none: Vec<Option<Vec<u32>>> = vec![None; n];
    let mut batched = vec![Vec::new(); n];
    let t0 = Instant::now();
    for _ in 0..gen_n {
        for (i, t) in eng.par_step(&rows, &none)?.into_iter().enumerate() {
            batched[i].push(t);
        }
    }
    let t_batch = t0.elapsed().as_secs_f64();
    // and one stream through par_step as serve runs it (the single step)
    eng.par_single_step = true;
    eng.par_begin(0, &prompts[0], &g)?;
    let mut via_step = Vec::new();
    for _ in 0..gen_n {
        via_step.push(eng.par_step(&[0], &[None])?[0]);
    }
    let same = (0..n).filter(|&i| batched[i] == alone[i]).count();
    let first = via_step.iter().zip(&alone[0]).position(|(a, b)| a != b).map_or("the same".to_string(), |k| format!("the same up to {k}"));
    println!("one stream through par_step's single step vs the parallel pass: {first} of {gen_n} tokens");
    let diverge: Vec<String> = (0..n).filter(|&i| batched[i] != alone[i]).map(|i| format!("{i} from {}", batched[i].iter().zip(&alone[i]).position(|(a, b)| a != b).unwrap())).collect();
    println!("{n} prompts decoded together vs each alone: {same}/{n} streams give the same {gen_n} tokens{}", if diverge.is_empty() { String::new() } else { format!(" (stream {})", diverge.join(", ")) });
    let tot = (n * gen_n) as f64;
    println!(
        "decode: single step {:.1} tok/s | parallel pass, one row {:.1} tok/s | {n} rows {:.1} tok/s in total ({:.1} per stream)",
        tot / t_single,
        tot / t_alone,
        tot / t_batch,
        gen_n as f64 / t_batch
    );
    Ok(())
}

/// FNV-1a over the bytes of `v`.
fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Fingerprints of the outputs, to diff two builds for bit-identical results: for each prompt (a slice of the text
/// file) the logits after the prefill and after each greedy step, then the tokens of speculative greedy decoding
/// (when the MTP head is loaded) with its pass counts.
pub fn bitcheck(args: &[String]) -> Result<()> {
    ensure!(args.len() > 2, "usage: bitcheck <model.gguf> <text file> [--prompts N,N,..] [--gen N]");
    let gen_n = num_arg(args, "--gen", 48)?;
    let list = args.iter().position(|a| a == "--prompts").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "300,1500,9000".into());
    let lens: Vec<usize> = list.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>().context("--prompts: expected numbers")?;
    let longest = lens.iter().copied().max().unwrap_or(0);
    let mut eng = Engine::load(&args[1], ctx_arg(args, longest + 2 * gen_n + 64)?)?;
    let tok = Tokenizer::from_gguf(eng.model.meta())?;
    let text = std::fs::read_to_string(&args[2]).with_context(|| format!("reading {}", args[2]))?;
    let all = tok.encode(&text, true)?;
    for (i, &n) in lens.iter().enumerate() {
        ensure!(n + 2 * gen_n + 8 <= eng.max_ctx, "prompt {n} too long for the context");
        // a different slice of the text for each prompt
        let start = if all.len() > n { (i * 7919) % (all.len() - n) } else { 0 };
        let mut ids: Vec<u32> = all[start..(start + n).min(all.len())].to_vec();
        while ids.len() < n {
            ids.extend_from_slice(&all[..(n - ids.len()).min(all.len())]);
        }
        eng.reset()?;
        let first = eng.prefill(&ids)?;
        let l0 = eng.logits()?;
        let (mut next, mut h, mut toks) = (first, fnv(&l0), vec![first]);
        for _ in 0..gen_n {
            let l = eng.step(next)?;
            h = h.rotate_left(5) ^ fnv(&l);
            next = argmax(&l) as u32;
            toks.push(next);
        }
        println!("prompt {n:>6} @{start}: prefill {:016x} (argmax {} / first {first}) | steps {h:016x} | tokens {:016x}", fnv(&l0), argmax(&l0), fnv(&toks.iter().map(|&t| t as f32).collect::<Vec<_>>()));
        if eng.has_mtp() && eng.draft_n > 0 {
            eng.reset()?;
            let first = eng.prefill(&ids)?;
            eng.spec.take();
            let out = eng.decode_greedy(first, gen_n)?;
            let st = eng.spec.take();
            println!("  speculative: tokens {:016x}, {} passes, {} of {} drafts accepted", fnv(&out.iter().map(|&t| t as f32).collect::<Vec<_>>()), st.passes, st.accepted, st.drafted);
        }
    }
    Ok(())
}
