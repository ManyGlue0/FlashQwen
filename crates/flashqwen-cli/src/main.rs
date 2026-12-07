mod run;

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use flashqwen_engine::kv::KvType;
use flashqwen_core::{Config, Model, Value};
use flashqwen_cuda::Gpu;
use flashqwen_cuda::cudarc::driver::{LaunchConfig, PushKernelArg};

/// Engine-wide flags accepted by every command; they are forwarded as the FLASHQWEN_* variables the engine reads.
const ENGINE_FLAGS: &[(&str, &str)] = &[
    ("--kv", "FLASHQWEN_KV"),
    ("--k", "FLASHQWEN_KV_K"),
    ("--v", "FLASHQWEN_KV_V"),
    ("--offload", "FLASHQWEN_OFFLOAD"),
    ("--draft-n", "FLASHQWEN_DRAFT_N"),
    ("--parallel", "FLASHQWEN_PARALLEL"),
];

/// `serve <model> [flags]`: the OpenAI-compatible server (see the help text).
fn serve(model: &str, flags: &[String]) -> Result<()> {
    let get = |name: &str| flags.iter().position(|a| a == name).and_then(|i| flags.get(i + 1)).cloned();
    let has = |name: &str| flags.iter().any(|a| a == name);
    fn num<T: std::str::FromStr>(v: Option<String>, name: &str) -> Result<Option<T>>
    where
        T::Err: std::fmt::Display,
    {
        v.map(|v| v.parse::<T>().map_err(|e| anyhow::anyhow!("{name} {v}: {e}"))).transpose()
    }
    let valued = [
        "--ctx", "--host", "--port", "--api-key", "--model-id", "--temp", "--top-p", "--top-k", "--min-p", "--presence-penalty",
        "--repeat-penalty", "--repeat-last-n", "--reasoning-budget", "--mmproj", "--image-min-tokens", "--image-max-tokens",
    ];
    let switches = ["--no-loop-guard", "--cors", "--insecure-no-auth", "--silent"];
    let mut i = 0;
    while i < flags.len() {
        let f = flags[i].as_str();
        if valued.contains(&f) {
            ensure!(flags.get(i + 1).is_some_and(|v| !v.starts_with("--")), "{f} needs a value");
            i += 2;
        } else {
            ensure!(switches.contains(&f), "serve: unknown option `{f}`");
            i += 1;
        }
    }
    let defaults = flashqwen_server::Overrides {
        temperature: num(get("--temp"), "--temp")?,
        top_p: num(get("--top-p"), "--top-p")?,
        top_k: num(get("--top-k"), "--top-k")?,
        min_p: num(get("--min-p"), "--min-p")?,
        presence_penalty: num(get("--presence-penalty"), "--presence-penalty")?,
        repeat_penalty: num(get("--repeat-penalty"), "--repeat-penalty")?,
        repeat_last_n: num(get("--repeat-last-n"), "--repeat-last-n")?,
    };
    let n_ctx = match get("--ctx").as_deref() {
        None | Some("auto") => 0,
        Some(v) => v.parse().with_context(|| format!("--ctx {v}: not a number or `auto`"))?,
    };
    let model_id = get("--model-id").unwrap_or_else(|| {
        let stem = std::path::Path::new(model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "qwen4".into());
        // a split model is named without its part suffix (-00001-of-00002)
        let b = stem.as_bytes();
        let n = b.len();
        let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
        if n > 15 && b[n - 15] == b'-' && digits(n - 14..n - 9) && &stem[n - 9..n - 5] == "-of-" && digits(n - 5..n) {
            stem[..n - 15].to_string()
        } else {
            stem
        }
    });
    let api_key = match get("--api-key") {
        Some(k) => Some(k),
        None => std::env::var("FLASHQWEN_API_KEY").ok().filter(|k| !k.is_empty()),
    };
    let opts = flashqwen_server::Options {
        host: get("--host").unwrap_or_else(|| "127.0.0.1".into()),
        port: num(get("--port"), "--port")?.unwrap_or(8080),
        n_ctx,
        api_key,
        insecure_no_auth: has("--insecure-no-auth"),
        cors: has("--cors"),
        model_id,
        defaults,
        reasoning_budget: num(get("--reasoning-budget"), "--reasoning-budget")?,
        loop_guard: !has("--no-loop-guard"),
        log: !has("--silent"),
        mmproj: get("--mmproj"),
        image_min_tokens: num(get("--image-min-tokens"), "--image-min-tokens")?.unwrap_or(0),
        image_max_tokens: num(get("--image-max-tokens"), "--image-max-tokens")?.unwrap_or(0),
    };
    flashqwen_server::serve(model, opts)
}

fn codectest(path: &str, part: bool) -> Result<()> {
    let model = if part { Model::open_part(path)? } else { Model::open(path)? };
    let gpu = Gpu::new(0)?;
    let r = flashqwen_engine::codectest::run(&gpu, &model)?;
    for l in &r.lines {
        println!("{l}");
    }
    ensure!(r.ok, "codectest failed");
    println!("all formats ok");
    Ok(())
}

fn main() -> Result<()> {
    let mut args: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_owned(), Some(v.to_owned())),
            _ => (a.clone(), None),
        };
        if let Some(&(_, var)) = ENGINE_FLAGS.iter().find(|(f, _)| *f == name) {
            let Some(v) = inline.or_else(|| it.next()) else { bail!("{name} needs a value") };
            match var {
                "FLASHQWEN_KV" => {
                    KvType::parse_pair(&v).with_context(|| format!("--kv {v}"))?;
                }
                "FLASHQWEN_KV_K" | "FLASHQWEN_KV_V" => {
                    KvType::parse(&v).with_context(|| format!("{name} {v}"))?;
                }
                "FLASHQWEN_OFFLOAD" => {
                    let ok = matches!(v.to_ascii_lowercase().as_str(), "auto" | "off" | "none" | "all") || v.parse::<usize>().is_ok();
                    ensure!(ok, "--offload: expected auto, off, all or a number of layers, got `{v}`");
                }
                "FLASHQWEN_DRAFT_N" => ensure!(matches!(v.parse::<usize>(), Ok(0..=4)), "--draft-n: expected 0 to 4, got `{v}`"),
                "FLASHQWEN_PARALLEL" => ensure!(matches!(v.parse::<usize>(), Ok(1..=8)), "--parallel: expected 1 to 8 streams, got `{v}`"),
                _ => {}
            }
            // SAFETY: single-threaded at this point, before any engine or server thread starts
            unsafe { std::env::set_var(var, v) };
        } else {
            args.push(a);
        }
    }
    // serve and generate draft two tokens a pass with the MTP head unless --draft-n says otherwise (0: off); parallel
    // streams decode without drafts
    let parallel = std::env::var("FLASHQWEN_PARALLEL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1) > 1;
    if matches!(args.first().map(String::as_str), Some("serve" | "generate")) && std::env::var_os("FLASHQWEN_DRAFT_N").is_none() {
        // SAFETY: single-threaded at this point, before any engine or server thread starts
        unsafe { std::env::set_var("FLASHQWEN_DRAFT_N", if parallel { "0" } else { "2" }) };
    }
    match args.first().map(String::as_str) {
        Some("smoke") => smoke(),
        Some("vraminfo") => {
            let gpu = Gpu::new(0)?;
            let (free, total) = flashqwen_cuda::cudarc::driver::result::mem_get_info()?;
            println!("{}: {} MiB total, CUDA reports {} MiB free, usable (with NVML) {} MiB", gpu.info.name, total >> 20, free >> 20, gpu.free_vram()? >> 20);
            Ok(())
        }
        Some("inspect") if args.len() > 1 => inspect(&args[1], args.iter().any(|a| a == "--all"), args.iter().any(|a| a == "--part")),
        Some("selftest") => {
            let r = flashqwen_engine::selftest::run(&Gpu::new(0)?)?;
            r.lines.iter().for_each(|l| println!("{l}"));
            ensure!(r.ok, "selftest failed");
            println!("all kernels ok");
            Ok(())
        }
        Some("kbench") if args.get(1).is_some_and(|a| a == "mm") => {
            flashqwen_engine::kbench::mm_run(&Gpu::new(0)?, args.get(2).map(String::as_str))?.iter().for_each(|l| println!("{l}"));
            Ok(())
        }
        Some("kbench") => {
            flashqwen_engine::kbench::run(&Gpu::new(0)?, args.get(1).map(String::as_str))?.iter().for_each(|l| println!("{l}"));
            Ok(())
        }
        Some("codectest") if args.len() > 1 => codectest(&args[1], args.iter().any(|a| a == "--part")),
        Some("tokenize") if args.len() > 2 => tokenize(&args[1], &args[2], args.iter().any(|a| a == "--special")),
        Some("generate") if args.len() > 2 => run::generate(&args),
        Some("validate") if args.len() > 2 => run::validate(&args),
        Some("bench") if args.len() > 1 => run::bench(&args),
        Some("pcheck") if args.len() > 1 => run::pcheck(&args),
        Some("kvcheck") if args.len() > 2 => run::kvcheck(&args),
        Some("mtpcheck") if args.len() > 1 => run::mtpcheck(&args),
        Some("visioncheck") if args.len() > 2 => run::visioncheck(&args),
        Some("parcheck") if args.len() > 1 => run::parcheck(&args),
        Some("serve") if args.len() > 1 => serve(&args[1], &args[2..]),
        Some("render") if args.len() > 1 => {
            // the prompt the server renders for a chat request body (a JSON file)
            let body: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).with_context(|| format!("reading {}", args[1]))?)?;
            print!("{}", flashqwen_server::render_request(&body)?.text);
            Ok(())
        }
        Some(cmd @ ("generate" | "bench" | "serve" | "validate" | "pcheck" | "kvcheck" | "mtpcheck" | "parcheck")) => {
            bail!("`{cmd}`: missing arguments (see the usage below or the README)")
        }
        Some("--version" | "-V" | "version") => {
            println!("flashqwen {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => bail!(
            "FlashQwen {} - Qwen4-35B-A3B inference on NVIDIA GPUs\n\n\
             usage:\n\
             \x20 flashqwen serve <model.gguf> [--ctx N|auto] [--host H] [--port P] [--api-key KEY] [--model-id NAME]\n\
             \x20               [--temp T] [--top-p P] [--top-k K] [--min-p P] [--presence-penalty P] [--repeat-penalty R]\n\
             \x20               [--repeat-last-n N] [--reasoning-budget N] [--no-loop-guard] [--cors] [--insecure-no-auth] [--silent]\n\
             \x20               [--mmproj FILE [--image-min-tokens N] [--image-max-tokens N]]\n\
             \x20   OpenAI-compatible API at /v1 (chat/completions, completions, models; /health). --ctx defaults to auto\n\
             \x20   (the longest context that fits); sampling defaults to the model's recommendation. A line per finished\n\
             \x20   request is printed (--silent turns it off). An address other machines can reach (--host 0.0.0.0) needs\n\
             \x20   --api-key KEY (or FLASHQWEN_API_KEY), or --insecure-no-auth to serve without one. --mmproj loads the\n\
             \x20   image encoder: chat messages then take images as base64 data: URLs (8 to 2116 tokens an image by\n\
             \x20   default; the token flags change the bounds)\n\
             \x20 flashqwen render <request.json>   (the prompt serve renders for a chat request body)\n\
             \x20 flashqwen generate <model.gguf> <prompt> [max_tokens] [--ctx N] [--mmproj FILE --image FILE...]   (greedy;\n\
             \x20   special tokens parsed; each <|image_pad|> of the prompt takes the next --image)\n\
             \x20 flashqwen visioncheck <mmproj.gguf> <image> [--ref DIR] [--model M]   (encoder timing; against a refdump\n\
             \x20   --mmproj dump: the embeddings, and with --model the text logits after the image)\n\
             \x20 flashqwen validate <model.gguf> <refdump-dir> [--ctx N] [--show NAME] [--no-trace] [--batch]   (logits and\n\
             \x20   traced tensors against a tools/refdump dump; --show prints the per-position error of tensors named\n\
             \x20   NAME*; --batch runs the tokens through the batched prefill)\n\
             \x20 flashqwen bench <model.gguf> [--ctx N] [--prompt N] [--gen N] [--profile]   (prefill speed over an\n\
             \x20   N-token prompt, then decode speed; --profile times every kernel of a few decode steps)\n\
             \x20 flashqwen pcheck <model.gguf> [--prompt N] [--gen N]   (batched prefill against token-by-token steps)\n\
             \x20 a split model is opened from any of its parts (e.g. ...-00001-of-00002.gguf); every part must\n\
             \x20 be in the same folder\n\
             \x20 commands that load the model take --kv K or K:V (KV cache of the sparse attention layers: f16, q8,\n\
             \x20 q6 or q4; default q8), --k K and --v V (keys / values alone), and --draft-n N: tokens the MTP head\n\
             \x20 drafts per pass for speculative decoding, 0 to 4 (serve and generate default to 2; 0 turns it off and\n\
             \x20 leaves the head's 0.6 GB to the context)\n\
             \x20 --parallel N (1 to 8): N streams with the context divided between them (--ctx 131072 --parallel 2 gives\n\
             \x20 each 65536 tokens); serve then decodes up to N requests at once in one batched pass (no MTP drafts)\n\
             \x20 flashqwen parcheck <model.gguf> --parallel N [--gen G]   (parallel decode against single streams; speed)\n\
             \x20 --offload auto|off|all|N: MoE layers whose experts stay in system RAM and run on the CPU when the model\n\
             \x20 and context do not fit in VRAM (auto, the default: only as many as needed; MTP drafts then turn off)\n\
             \x20 flashqwen inspect <model.gguf> [--all] [--part] | tokenize <model.gguf> <file> [--special]\n\
             \x20 flashqwen codectest <model.gguf> [--part]   (GPU weight decoders against the CPU ones)\n\
             \x20 flashqwen vraminfo | smoke | selftest | kbench [CASE] | kbench mm [CASE] | --version   (kbench:\n\
             \x20   matvec kernel timings; kbench mm: the batched prefill matmuls)\n\
             \x20 inspect --all prints long metadata arrays in full; --part reads one file of a split model alone",
            env!("CARGO_PKG_VERSION")
        ),
    }
}

/// Token ids of a text file as a JSON list (stdout), with timings and a decode roundtrip check (stderr). Reads only
/// the tokenizer metadata, so it works on the first part of a split model alone.
fn tokenize(model: &str, file: &str, special: bool) -> Result<()> {
    let m = Model::open_part(model)?;
    let t0 = Instant::now();
    let tok = flashqwen_core::Tokenizer::from_gguf(m.meta())?;
    let load = t0.elapsed();
    let text = std::fs::read_to_string(file)?;
    let t1 = Instant::now();
    let ids = tok.encode(&text, special)?;
    let enc = t1.elapsed();
    let s: Vec<String> = ids.iter().map(u32::to_string).collect();
    println!("[{}]", s.join(", "));
    eprintln!(
        "{} tokens | tokenizer load {:.0} ms | encode {:.1} ms | roundtrip {}",
        ids.len(),
        load.as_secs_f64() * 1e3,
        enc.as_secs_f64() * 1e3,
        if tok.decode(&ids, true) == text { "OK" } else { "MISMATCH" }
    );
    Ok(())
}

/// Model files, metadata and tensor layout: what the engine has to implement.
fn inspect(path: &str, all: bool, part: bool) -> Result<()> {
    let t = Instant::now();
    let m = if part { Model::open_part(path)? } else { Model::open(path)? };
    let g = m.meta();
    println!(
        "opened {} part(s) in {:.0} ms: {} tensors, {} metadata keys",
        m.shards.len(),
        t.elapsed().as_secs_f64() * 1e3,
        m.n_tensors(),
        g.kv.len()
    );
    for (i, (p, s)) in m.paths.iter().zip(&m.shards).enumerate() {
        let bytes: usize = s.tensors.iter().map(|t| t.n_bytes).sum();
        println!("  part {}: {} ({} tensors, {})", i + 1, p.display(), s.tensors.len(), gib(bytes));
    }

    // metadata, long arrays (vocabulary, merges) summarized
    let mut keys: Vec<&String> = g.kv.keys().collect();
    keys.sort();
    println!("\nmetadata:");
    for k in keys {
        let v = &g.kv[k];
        let shown = match v {
            Value::Arr(a) if a.len() > 16 && !all => format!("[{} values]", a.len()),
            Value::Str(s) if s.len() > 120 && !all => format!("{:?}... ({} chars)", &s[..s.char_indices().nth(100).map_or(s.len(), |c| c.0)], s.len()),
            _ => fmt_value(v),
        };
        println!("  {k} = {shown}");
    }

    // storage by type
    let mut by_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for ti in m.tensors() {
        let e = by_type.entry(ti.ty.name()).or_default();
        e.0 += 1;
        e.1 += ti.n_bytes;
    }
    println!("\ntensor types:");
    for (ty, (n, bytes)) in &by_type {
        println!("  {ty:>8}: {n:>5} tensors, {}", gib(*bytes));
    }

    // layer kinds: blocks grouped by the set of tensors they hold
    let mut layers: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut other = Vec::new();
    for ti in m.tensors() {
        match ti.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((n, rest)) if n.parse::<usize>().is_ok() => layers.entry(n.parse().unwrap()).or_default().push(rest.to_owned()),
            _ => other.push(ti),
        }
    }
    let mut kinds: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
    for (l, mut names) in layers {
        names.sort();
        match kinds.iter_mut().find(|(k, _)| *k == names) {
            Some((_, ls)) => ls.push(l),
            None => kinds.push((names, vec![l])),
        }
    }
    println!("\nnon-layer tensors:");
    for ti in other {
        println!("  {:<40} {:>8} {:?} {} (part {})", ti.name, ti.ty.name(), ti.dims, gib(ti.n_bytes), m.shard_of(&ti.name).unwrap() + 1);
    }
    for (names, ls) in &kinds {
        println!("\nlayers {}:", ranges(ls));
        let l0 = ls[0];
        for n in names {
            let ti = m.tensor(&format!("blk.{l0}.{n}")).unwrap();
            println!("  {:<36} {:>8} {:?} {}", n, ti.ty.name(), ti.dims, gib(ti.n_bytes));
        }
    }

    // what the engine makes of it, and the decode roofline: bytes read per token by the trunk
    let cfg = Config::from_gguf(g)?.with_vocab(m.tensor("token_embd.weight").map_or(0, |t| t.dims[1] as usize));
    println!("\n{cfg:#?}");
    let mut by_part: BTreeMap<&str, f64> = BTreeMap::new();
    for ti in m.tensors() {
        let layer = ti.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
        let (part, read) = match layer {
            Some(l) if l >= cfg.n_layer => continue, // MTP: only when drafting
            Some(_) if ti.name.contains("_exps.") => ("routed experts", ti.n_bytes as f64 * cfg.n_expert_used as f64 / cfg.n_expert as f64),
            Some(l) if cfg.is_recurrent[l] => ("DeltaNet layers (dense)", ti.n_bytes as f64),
            Some(_) => ("QSA layers (dense)", ti.n_bytes as f64),
            None if ti.name == "output.weight" => ("output", ti.n_bytes as f64),
            None if ti.name.starts_with("output_hc") => ("output mix", ti.n_bytes as f64),
            None => continue, // embedding and engram: a few rows per token
        };
        *by_part.entry(part).or_default() += read;
    }
    let total: f64 = by_part.values().sum();
    println!("\nweights read per decoded token:");
    for (part, b) in &by_part {
        println!("  {part:<24} {:>8.1} MB", b / 1e6);
    }
    println!("  {:<24} {:>8.1} MB -> roofline at 885 GB/s: {:.0} tok/s", "total", total / 1e6, 885e9 / total);
    Ok(())
}

fn fmt_value(v: &Value) -> String {
    match v {
        Value::Str(s) => format!("{s:?}"),
        Value::Arr(a) => format!("[{}]", a.iter().map(fmt_value).collect::<Vec<_>>().join(", ")),
        Value::F32(x) => format!("{x}"),
        Value::F64(x) => format!("{x}"),
        Value::Bool(b) => format!("{b}"),
        Value::I8(x) => format!("{x}"),
        Value::I16(x) => format!("{x}"),
        Value::I32(x) => format!("{x}"),
        Value::I64(x) => format!("{x}"),
        other => other.as_u64().map_or_else(|| format!("{other:?}"), |x| x.to_string()),
    }
}

/// [0, 1, 2, 4, 5] -> "0-2, 4-5"
fn ranges(v: &[usize]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if i == j { v[i].to_string() } else { format!("{}-{}", v[i], v[j]) });
        i = j + 1;
    }
    out.join(", ")
}

fn gib(b: usize) -> String {
    if b >= 1 << 30 {
        format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{:.1} KiB", b as f64 / 1024.0)
    }
}

/// Device info, a correctness check on a trivial kernel, and the achievable DRAM read bandwidth (decode roofline).
fn smoke() -> Result<()> {
    let gpu = Gpu::new(0)?;
    let i = &gpu.info;
    println!(
        "GPU 0: {} | sm_{}{} | {} SMs | {:.1} GiB | L2 {} MiB",
        i.name,
        i.compute_capability.0,
        i.compute_capability.1,
        i.sm_count,
        i.total_mem as f64 / (1u64 << 30) as f64,
        i.l2_bytes >> 20
    );

    let n = 1usize << 20;
    let x: Vec<f32> = (0..n).map(|k| k as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|k| 1.0 - k as f32).collect();
    let dx = gpu.stream.clone_htod(&x)?;
    let mut dy = gpu.stream.clone_htod(&y)?;
    let f = gpu.func("fq_axpy_f32")?;
    let (a, n64) = (2.0f32, n as u64);
    let mut l = gpu.stream.launch_builder(&f);
    l.arg(&a).arg(&dx).arg(&mut dy).arg(&n64);
    unsafe { l.launch(LaunchConfig::for_num_elems(n as u32)) }?;
    let out = gpu.stream.clone_dtoh(&dy)?;
    let bad = (0..n).filter(|&k| (out[k] - (a * x[k] + y[k])).abs() > 1e-3).count();
    ensure!(bad == 0, "axpy mismatch in {bad} elements");
    println!("axpy: OK");

    // read bandwidth: 2 GiB buffer, best of several passes
    let bytes = 2usize << 30;
    let words = (bytes / 16) as u64;
    let src = gpu.stream.alloc_zeros::<u8>(bytes)?;
    let sink = gpu.stream.alloc_zeros::<u32>(4096)?;
    let rb = gpu.func("fq_read_bw")?;
    let cfg = LaunchConfig { grid_dim: (i.sm_count as u32 * 8, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
    let mut best = f64::MAX;
    for _ in 0..6 {
        gpu.stream.synchronize()?;
        let t = Instant::now();
        let mut l = gpu.stream.launch_builder(&rb);
        l.arg(&src).arg(&words).arg(&sink);
        unsafe { l.launch(cfg) }?;
        gpu.stream.synchronize()?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("DRAM read bandwidth: {:.0} GB/s (decode roofline)", bytes as f64 / best / 1e9);

    // host cost of a launch: tiny kernels queued back to back, then one sync
    let small = gpu.alloc(4096)?;
    let reps = 2000;
    for _ in 0..2 {
        gpu.sync()?;
        let t = Instant::now();
        for _ in 0..reps {
            gpu.launch("fq_axpy_f32", (1, 1), 256, &[flashqwen_cuda::Arg::F32(1.0), (&small).into(), (&small).into(), flashqwen_cuda::Arg::I64(256)])?;
        }
        let tq = t.elapsed().as_secs_f64();
        gpu.sync()?;
        println!(
            "launch overhead: {:.1} us/launch queued, {:.1} us/launch with the GPU drained",
            tq * 1e6 / reps as f64,
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        );
    }
    Ok(())
}
