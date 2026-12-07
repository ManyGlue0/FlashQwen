//! OpenAI-compatible HTTP server: `/v1/chat/completions` and `/v1/completions` (streaming SSE or not), `/v1/models`,
//! `/health`. On a loopback address no API key is needed (requests must then name this machine in their Host
//! header); on any other address a bearer API key is required unless explicitly disabled. No CORS unless enabled.
//!
//! One GPU worker thread owns the engine and serves requests one at a time, in arrival order (up to MAX_PENDING
//! admitted). Prompts are rendered with the model's chat template (`flashqwen_core::chat`); generated tokens go
//! through the streaming parser, which splits reasoning (`reasoning_content`), answer text (`content`) and tool
//! calls (`tool_calls`). A request that extends or re-renders the previous conversation reuses the device state
//! (engine prompt cache).

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, ensure};
use axum::Router;
use axum::body::Body;
use axum::extract::{Json, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use flashqwen_core::Tokenizer;
use flashqwen_core::chat::{self, Event, ToolTypes};
use flashqwen_engine::vision::{Prepared, VisionParams};
use flashqwen_engine::{Engine, Sampling};
use futures_util::{FutureExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;

mod structured;

/// Server options.
#[derive(Clone, Debug)]
pub struct Options {
    pub host: String,
    pub port: u16,
    /// context length (0: the longest that fits in the free VRAM)
    pub n_ctx: usize,
    pub api_key: Option<String>,
    /// serve without an API key on an address other machines can reach (on loopback no key is needed)
    pub insecure_no_auth: bool,
    /// allow cross-origin requests from browser pages (CORS), off by default
    pub cors: bool,
    /// model id reported by /v1/models (default: file name)
    pub model_id: String,
    /// sampling defaults for requests that do not set them (None: the model's recommendation, see `Defaults`)
    pub defaults: Overrides,
    /// maximum reasoning tokens per chat request (None: unlimited)
    pub reasoning_budget: Option<usize>,
    /// close the reasoning when it starts repeating itself word for word (see `LoopGuard`)
    pub loop_guard: bool,
    /// print a line per finished request on the console (speed, cache reuse); off with --silent
    pub log: bool,
    /// the image encoder (an mmproj GGUF), or None for text only
    pub mmproj: Option<String>,
    /// image token bounds (0: the encoder's defaults)
    pub image_min_tokens: usize,
    pub image_max_tokens: usize,
}

/// Sampling defaults given on the command line; unset ones come from the model (general.sampling.*) or `Defaults`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Overrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<i32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
}

impl Defaults {
    /// The model's recommended sampling (general.sampling.* in the GGUF, Qwen's values otherwise), then `o`.
    fn resolve(meta: &flashqwen_core::Gguf, o: Overrides) -> Self {
        let f = |k: &str| meta.get(&format!("general.sampling.{k}")).and_then(|v| v.as_f64());
        let d = Self {
            temperature: f("temp").unwrap_or(1.0) as f32,
            top_p: f("top_p").unwrap_or(0.95) as f32,
            top_k: f("top_k").unwrap_or(20.0) as i32,
            min_p: f("min_p").unwrap_or(0.0) as f32,
            presence_penalty: 0.0,
            repeat_penalty: f("repeat_penalty").unwrap_or(1.0) as f32,
            repeat_last_n: 64,
        };
        Self {
            temperature: o.temperature.unwrap_or(d.temperature),
            top_p: o.top_p.unwrap_or(d.top_p),
            top_k: o.top_k.unwrap_or(d.top_k),
            min_p: o.min_p.unwrap_or(d.min_p),
            presence_penalty: o.presence_penalty.unwrap_or(d.presence_penalty),
            repeat_penalty: o.repeat_penalty.unwrap_or(d.repeat_penalty),
            repeat_last_n: o.repeat_last_n.unwrap_or(d.repeat_last_n),
        }
    }
}

/// Generation request for the GPU worker.
struct Job {
    slot: JobSlot,
    prompt: Vec<u32>,
    max_new: usize,
    reasoning_budget: Option<usize>,
    /// close looping reasoning
    loop_guard: bool,
    sampling: Sampling,
    stop: Vec<String>,
    /// raw text completion (no chat parsing)
    raw: bool,
    /// the generation prompt leaves the reasoning open
    thinking: bool,
    /// parameter types of the offered tools (tool call arguments)
    tool_types: ToolTypes,
    /// JSON schema the answer must follow (response_format), or None
    schema: Option<Value>,
    /// the prompt's images: their first placeholder token and the image, ready for the encoder
    images: Vec<(usize, Prepared)>,
    tx: mpsc::UnboundedSender<Out>,
}

/// What the worker reports back for one job.
enum Out {
    Started { prompt_tokens: usize, cached: usize },
    Ev(Event),
    Done { finish: &'static str, completion_tokens: usize },
    Error(String),
    /// the request cannot be served as asked (e.g. an unusable JSON schema): 400
    Invalid(String),
}

struct AppState {
    tok: Arc<Tokenizer>,
    jobs: std::sync::mpsc::SyncSender<Job>,
    gpu_thread: std::thread::JoinHandle<()>,
    admission: BodyAdmission,
    builds: Arc<Semaphore>,
    opts: Options,
    defaults: Defaults,
    n_ctx: usize,
    /// no API key on a loopback address: serve only requests whose Host header names this machine
    local_only: bool,
    /// the image encoder's preprocessing (None: no --mmproj) and the image placeholder token
    vision: Option<VisionParams>,
    image_token: u32,
}

/// Requests admitted at once: the one decoding and the queued ones.
const MAX_PENDING: usize = 16;
/// Smallest request body limit; the limit grows with the context (`body_limit`).
const MAX_BODY_BYTES: usize = 64 << 20;

/// Request body limit: a full context of JSON-escaped text (up to ~16 bytes per token), and never less than
/// MAX_BODY_BYTES.
fn body_limit(n_ctx: usize) -> usize {
    n_ctx.saturating_mul(16).max(MAX_BODY_BYTES)
}

struct BodyLimits {
    max_bytes: usize,
    total: Duration,
    idle: Duration,
    grace: Duration,
    /// Minimum bytes per second; zero disables the rate deadline and uses `total`.
    min_rate: usize,
}

impl Default for BodyLimits {
    fn default() -> Self {
        Self { max_bytes: MAX_BODY_BYTES, total: Duration::from_secs(15), idle: Duration::from_secs(3), grace: Duration::from_secs(2), min_rate: 64 << 10 }
    }
}

struct BodyAdmission {
    readers: Semaphore,
    limits: BodyLimits,
    pending: Arc<AtomicUsize>,
}

/// Atomically adds `n` to `counter` unless the sum would exceed `max`; returns the previous value when it added.
fn add_bounded(counter: &AtomicUsize, n: usize, max: usize) -> Option<usize> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let next = cur.checked_add(n).filter(|&total| total <= max)?;
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(prev) => return Some(prev),
            Err(actual) => cur = actual,
        }
    }
}

/// A place in the GPU queue, released when the job is dropped.
struct JobSlot {
    pending: Arc<AtomicUsize>,
}

impl JobSlot {
    fn reserve(pending: &Arc<AtomicUsize>) -> Option<Self> {
        add_bounded(pending, 1, MAX_PENDING).map(|_| Self { pending: pending.clone() })
    }
}

impl Drop for JobSlot {
    fn drop(&mut self) {
        self.pending.fetch_sub(1, Ordering::Relaxed);
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(1);

fn new_id(prefix: &str) -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}{:016x}", t ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Special tokens the worker needs.
#[derive(Clone, Copy)]
struct Specials {
    think: u32,
    think_end: u32,
    im_start: u32,
    im_end: u32,
    eot: u32,
}

impl Specials {
    fn new(tok: &Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_id(s).with_context(|| format!("special token {s} missing"));
        Ok(Self { think: id("<think>")?, think_end: id("</think>")?, im_start: id("<|im_start|>")?, im_end: id("<|im_end|>")?, eot: id("<|endoftext|>")? })
    }
}

/// Run the server until Ctrl-C.
pub fn serve(model: &str, opts: Options) -> Result<()> {
    let has_key = opts.api_key.as_deref().is_some_and(|key| !key.is_empty());
    let loopback = is_loopback_host(&opts.host);
    if !has_key && !loopback && !opts.insecure_no_auth {
        return Err(anyhow!(
            "--host {} accepts connections from other machines: set an API key (--api-key or FLASHQWEN_API_KEY), or pass \
             --insecure-no-auth to serve without one",
            opts.host
        ));
    }
    // Without a key on a loopback address, requests are served only when their Host header names this machine: a
    // web page then cannot reach the server through a DNS name that resolves to 127.0.0.1 (DNS rebinding).
    let local_only = !has_key && loopback && !opts.insecure_no_auth;
    let (jobs_tx, jobs_rx) = std::sync::mpsc::sync_channel::<Job>(MAX_PENDING);
    type Ready = (usize, Arc<Tokenizer>, Defaults, Option<VisionParams>, u32, usize);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<Ready>>();
    let mmproj = opts.mmproj.clone().map(|p| (p, opts.image_min_tokens, opts.image_max_tokens));
    let model_path = model.to_string();
    let n_ctx_req = opts.n_ctx;
    let log = opts.log;
    let overrides = opts.defaults;
    let gpu_thread = std::thread::Builder::new().name("flashqwen-gpu".into()).spawn(move || {
        let ready = Engine::load_with(&model_path, n_ctx_req, mmproj.as_ref().map(|(p, lo, hi)| (p.as_str(), *lo, *hi))).and_then(|eng| {
            let tok = Arc::new(Tokenizer::from_gguf(eng.model.meta())?);
            let sp = Specials::new(&tok)?;
            let defaults = Defaults::resolve(eng.model.meta(), overrides);
            Ok((eng, tok, sp, defaults))
        });
        match ready {
            Ok((mut eng, tok, sp, defaults)) => {
                let _ = ready_tx.send(Ok((eng.max_ctx, tok.clone(), defaults, eng.vision.as_ref().map(|v| v.p.clone()), eng.image_token(), eng.n_streams)));
                worker(&mut eng, &tok, sp, jobs_rx, log);
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        }
    })?;
    let (n_ctx, tok, defaults, vision, image_token, n_streams) = ready_rx.recv().context("GPU worker died")??;
    let state = Arc::new(AppState {
        tok,
        jobs: jobs_tx,
        gpu_thread,
        admission: BodyAdmission {
            readers: Semaphore::new(2 * MAX_PENDING),
            limits: BodyLimits { max_bytes: body_limit(n_ctx), ..BodyLimits::default() },
            pending: Arc::new(AtomicUsize::new(0)),
        },
        builds: Arc::new(Semaphore::new(2)),
        opts: opts.clone(),
        defaults,
        n_ctx,
        local_only,
        vision,
        image_token,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .layer(middleware::from_fn_with_state(state.clone(), authenticate))
        .with_state(state);
    // outermost, so that preflight requests (which carry no credentials) are answered before authentication
    let app = if opts.cors { app.layer(tower_http::cors::CorsLayer::permissive()) } else { app };
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let addr = format!("{}:{}", opts.host, opts.port);
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("binding {addr}"))?;
        println!(
            "FlashQwen serving {} on http://{addr} (context {n_ctx}{}{}) - OpenAI API at /v1 | sampling defaults: temperature {}, top_p {}, top_k {}, min_p {}",
            opts.model_id,
            if n_streams > 1 { format!(" per request, {n_streams} at once") } else { String::new() },
            if opts.mmproj.is_some() { ", images" } else { "" },
            defaults.temperature,
            defaults.top_p,
            defaults.top_k,
            defaults.min_p
        );
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

/// GPU worker: one job at a time (with --parallel, `worker_par`).
fn worker(eng: &mut Engine, tok: &Tokenizer, sp: Specials, jobs: std::sync::mpsc::Receiver<Job>, log: bool) {
    if eng.n_streams > 1 {
        return worker_par(eng, tok, sp, jobs, log);
    }
    let mut guidance: Option<Result<structured::Guidance, String>> = None;
    while let Ok(job) = jobs.recv() {
        if job.tx.is_closed() {
            continue; // the client went away while queued
        }
        let tx = job.tx.clone();
        let Some(constraint) = job_constraint(&mut guidance, tok, &job) else { continue };
        if let Err(e) = run_job(eng, tok, sp, job, constraint, log) {
            fail(&tx, &e, log);
        }
        if eng.offload_failed() {
            // a CPU expert call panicked (its output was zeroed): the request's text may be wrong
            eprintln!("error: the CPU experts of an offloaded layer failed during the last request; its output may be wrong");
        }
    }
}

/// Report a failed request to its client (and on the console unless --silent).
fn fail(tx: &mpsc::UnboundedSender<Out>, e: &anyhow::Error, log: bool) {
    if log {
        println!("[{}] request failed: {e:#}", timestamp());
    }
    let _ = tx.send(Out::Error(format!("{e:#}")));
}

/// Local wall-clock time for the console log, as "2026-11-30 15:42:07".
fn timestamp() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct WinTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            ms: u16,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLocalTime(t: *mut WinTime);
        }
        let mut t = WinTime::default();
        unsafe { GetLocalTime(&mut t) };
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second)
    }
    #[cfg(not(windows))]
    {
        #[repr(C)]
        struct Tm {
            sec: i32,
            min: i32,
            hour: i32,
            mday: i32,
            mon: i32,
            year: i32,
            wday: i32,
            yday: i32,
            isdst: i32,
            gmtoff: std::ffi::c_long,
            zone: *const std::ffi::c_char,
        }
        unsafe extern "C" {
            fn time(t: *mut i64) -> i64;
            fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
        }
        let now = unsafe { time(std::ptr::null_mut()) };
        let mut tm: Tm = unsafe { std::mem::zeroed() };
        if unsafe { localtime_r(&now, &mut tm) }.is_null() {
            return String::from("????-??-?? ??:??:??");
        }
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec)
    }
}

/// Numbers of one finished request, printed as a line on the server console.
struct RequestLog {
    /// local time the request finished (`timestamp`)
    at: String,
    id: usize,
    prompt: usize,
    cached: usize,
    /// until the first output token: prefill
    prompt_secs: f64,
    output: usize,
    /// from the first output token to the last
    decode_secs: f64,
    finish: &'static str,
    note: Option<&'static str>,
    /// speculative decoding: verify passes, drafts, drafts accepted
    spec: flashqwen_engine::SpecStats,
}

impl std::fmt::Display for RequestLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let new = self.prompt.saturating_sub(self.cached);
        write!(f, "[{}] request {}: prompt {} tokens", self.at, self.id, self.prompt)?;
        if self.cached > 0 {
            write!(f, " ({} cached)", self.cached)?;
        }
        write!(f, ", {new} processed in {:.2} s", self.prompt_secs)?;
        if self.prompt_secs > 0.0 && new > 0 {
            write!(f, " ({:.0} tok/s)", new as f64 / self.prompt_secs)?;
        }
        write!(f, " | output {} tokens in {:.2} s", self.output, self.decode_secs)?;
        // the first token comes with the prompt; the rate counts the ones after it
        if self.decode_secs > 0.0 && self.output > 1 {
            write!(f, " ({:.1} tok/s)", (self.output - 1) as f64 / self.decode_secs)?;
        }
        let sp = &self.spec;
        if sp.passes > 0 {
            write!(f, ", {:.0}% of drafts accepted", 100.0 * sp.accepted as f64 / sp.drafted.max(1) as f64)?;
        }
        write!(f, " | {}", self.finish)?;
        if let Some(n) = self.note {
            write!(f, " ({n})")?;
        }
        Ok(())
    }
}

/// Turns generated tokens into events: the chat parser, or plain text for raw completions.
enum Decoder {
    Chat(chat::Parser),
    Raw { stops: [u32; 2], pending: Vec<u8> },
}

impl Decoder {
    fn in_thinking(&self) -> bool {
        matches!(self, Decoder::Chat(p) if p.in_thinking())
    }

    fn push(&mut self, tok: &Tokenizer, id: u32) -> Vec<Event> {
        match self {
            Decoder::Chat(p) => p.push(tok, id),
            Decoder::Raw { stops, pending } => {
                if stops.contains(&id) {
                    return vec![Event::End];
                }
                pending.extend_from_slice(&tok.token_bytes(id, true));
                let valid = match std::str::from_utf8(pending) {
                    Ok(_) => pending.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(e) => e.valid_up_to() + e.error_len().unwrap(),
                };
                if valid == 0 {
                    return vec![];
                }
                let s = String::from_utf8_lossy(&pending[..valid]).into_owned();
                pending.drain(..valid);
                vec![Event::Content(s)]
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReasoningAction {
    Continue,
    ForceClose,
    Length,
}

fn reasoning_action(in_thinking: bool, count: usize, budget: Option<usize>, forced_once: bool, looped: bool) -> ReasoningAction {
    if !in_thinking {
        ReasoningAction::Continue
    } else if forced_once {
        ReasoningAction::Length
    } else if looped || budget.is_some_and(|limit| count >= limit) {
        ReasoningAction::ForceClose
    } else {
        ReasoningAction::Continue
    }
}

/// Detects reasoning that repeats itself word for word, the way models loop at low temperature: the latest
/// `WINDOW_BYTES` of reasoning text (the shortest run of recent tokens that long) seen for the `REPEATS`-th time. The
/// reasoning is then closed like a spent reasoning budget and the model answers. The window is measured in text, not
/// tokens (a short regex quoted three times is dozens of tokens but not a loop), and text the model was given in the
/// prompt does not count (reviewing code, the model quotes the same lines again and again). Only user, system and tool
/// messages count as given: clients that send the reasoning of earlier tool rounds back put the model's own loop in
/// the prompt, and that must not excuse the loop.
#[derive(Default)]
struct LoopGuard {
    /// reasoning tokens and their text lengths in bytes
    ids: Vec<u32>,
    len: Vec<u32>,
    seen: std::collections::HashMap<u64, u8>,
    /// the prompt tokens the model was given (see `given_ids`), decoded to text the first time a window repeats
    given: Vec<u32>,
    given_text: Option<String>,
}

/// The prompt tokens the model was given: everything but its own turns (from `<|im_start|>assistant` to the next
/// `<|im_start|>`: earlier answers, reasoning and tool calls).
fn given_ids(tok: &Tokenizer, prompt: &[u32], im_start: u32) -> Vec<u32> {
    let mut by_model = false;
    let mut out = Vec::with_capacity(prompt.len());
    for (i, &t) in prompt.iter().enumerate() {
        if t == im_start {
            by_model = prompt.get(i + 1).is_some_and(|&r| tok.decode(&[r], false).starts_with("assistant"));
        }
        if !by_model {
            out.push(t);
        }
    }
    out
}

impl LoopGuard {
    const WINDOW_BYTES: u32 = 200;
    const REPEATS: u8 = 3;

    fn new(tok: &Tokenizer, prompt: &[u32], im_start: u32) -> Self {
        Self { given: given_ids(tok, prompt, im_start), ..Default::default() }
    }

    /// Add a reasoning token; true once the reasoning loops.
    fn push(&mut self, tok: &Tokenizer, t: u32) -> bool {
        let Some(i) = self.repeat(t, tok.token_bytes(t, false).len()) else { return false };
        let given = &self.given;
        let text = self.given_text.get_or_insert_with(|| tok.decode(given, false));
        !text.contains(&tok.decode(&self.ids[i..], false))
    }

    /// Add a token of `bytes` text bytes; the start of the window when it is now seen for the `REPEATS`-th time.
    fn repeat(&mut self, t: u32, bytes: usize) -> Option<usize> {
        self.ids.push(t);
        self.len.push(bytes as u32);
        let (mut i, mut covered) = (self.ids.len(), 0u32);
        while i > 0 && covered < Self::WINDOW_BYTES {
            i -= 1;
            covered += self.len[i];
        }
        if covered < Self::WINDOW_BYTES {
            return None;
        }
        // FNV-1a over the window's token ids
        let h = self.ids[i..].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
        let c = self.seen.entry(h).or_insert(0);
        *c = c.saturating_add(1);
        (*c >= Self::REPEATS).then_some(i)
    }
}

/// One request being generated: turns its tokens into events (chat parser, stop strings, structured output) and
/// tracks the reasoning budget.
struct Run {
    _slot: JobSlot,
    tx: mpsc::UnboundedSender<Out>,
    parser: Decoder,
    constraint: Option<structured::Constrained>,
    constraint_error: Option<anyhow::Error>,
    reasoning_budget: Option<usize>,
    loop_guard: Option<LoopGuard>,
    /// the reasoning repeats itself (close it)
    looped: bool,
    stop: Vec<String>,
    /// longest stop string: content is held back until it cannot start one
    hold: usize,
    /// content not yet sent (may contain the start of a stop string)
    held: String,
    finish: Option<&'static str>,
    tool_called: bool,
    /// completion tokens so far (sampled and forced)
    n: usize,
    thinking_tokens: usize,
    forced_once: bool,
    sp: Specials,
    length_limited: bool,
    /// what the last token asked for
    action: ReasoningAction,
    started: bool,
    prompt: Vec<u32>,
    prompt_tokens: usize,
    max_new: usize,
    sampling: Sampling,
    log: bool,
    id: usize,
    t0: Instant,
    t_first: Option<Instant>,
    cached: usize,
}

impl Run {
    fn new(tok: &Tokenizer, sp: Specials, job: Job, constraint: Option<structured::Constrained>, log: bool) -> Result<Self> {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        let hold = job.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let parser = if job.raw {
            Decoder::Raw { stops: [sp.im_end, sp.eot], pending: Vec::new() }
        } else {
            Decoder::Chat(chat::Parser::new(tok, job.thinking, job.tool_types)?)
        };
        Ok(Self {
            _slot: job.slot,
            tx: job.tx,
            parser,
            constraint,
            constraint_error: None,
            reasoning_budget: if job.raw { None } else { job.reasoning_budget },
            loop_guard: (job.loop_guard && !job.raw && job.thinking).then(|| LoopGuard::new(tok, &job.prompt, sp.im_start)),
            looped: false,
            stop: job.stop,
            hold,
            held: String::new(),
            finish: None,
            tool_called: false,
            n: 0,
            thinking_tokens: 0,
            forced_once: false,
            sp,
            length_limited: false,
            action: ReasoningAction::Continue,
            started: false,
            prompt_tokens: job.prompt.len(),
            prompt: job.prompt,
            max_new: job.max_new,
            sampling: job.sampling,
            log,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            t0: Instant::now(),
            t_first: None,
            cached: 0,
        })
    }

    /// Send events to the client; false once the request is finished (end, stop string) or the client went away.
    fn on_events(&mut self, events: Vec<Event>) -> bool {
        for ev in events {
            match ev {
                Event::End => {
                    self.finish = Some(if self.tool_called { "tool_calls" } else { "stop" });
                }
                Event::Content(s) if self.hold > 0 => {
                    self.held.push_str(&s);
                    if let Some(pos) = self.stop.iter().filter_map(|st| self.held.find(st.as_str())).min() {
                        let before = self.held[..pos].to_string();
                        if !before.is_empty() && self.tx.send(Out::Ev(Event::Content(before))).is_err() {
                            return false;
                        }
                        self.held.clear();
                        self.finish = Some("stop");
                    } else if self.held.len() > self.hold {
                        // keep the last hold - 1 bytes (on a char boundary) in case a stop string starts there
                        let mut cut = self.held.len() - (self.hold - 1);
                        while !self.held.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        let send: String = self.held.drain(..cut).collect();
                        if self.tx.send(Out::Ev(Event::Content(send))).is_err() {
                            return false;
                        }
                    }
                }
                ev => {
                    if matches!(ev, Event::ToolCall { .. }) {
                        self.tool_called = true;
                    }
                    if self.tx.send(Out::Ev(ev)).is_err() {
                        return false; // client went away
                    }
                }
            }
            if self.finish.is_some() {
                return false;
            }
        }
        true
    }

    /// A sampled token; false to stop the current segment (finished, constraint error, or reasoning budget reached).
    fn on_token(&mut self, tok: &Tokenizer, t: u32) -> bool {
        self.t_first.get_or_insert_with(Instant::now);
        let was_thinking = self.parser.in_thinking();
        let events = self.parser.push(tok, t);
        // Count reasoning content, excluding the opening and closing tokens.
        if was_thinking && self.parser.in_thinking() {
            self.thinking_tokens += 1;
            if let Some(g) = &mut self.loop_guard {
                self.looped |= g.push(tok, t);
            }
        }
        if let Some(c) = &mut self.constraint {
            if let Err(e) = c.push(t) {
                self.constraint_error = Some(e);
                return false;
            }
        }
        if !self.on_events(events) {
            return false;
        }
        self.action = reasoning_action(self.parser.in_thinking(), self.thinking_tokens, self.reasoning_budget, self.forced_once, self.looped);
        self.action == ReasoningAction::Continue
    }

    /// Allowed tokens for the next step (structured output), or None.
    fn mask(&mut self) -> Option<Vec<u32>> {
        match self.constraint.as_mut().map(|c| c.mask()) {
            Some(Ok(m)) => m,
            Some(Err(e)) => {
                self.constraint_error = Some(e);
                None
            }
            None => None,
        }
    }

    /// Tokens the next segment may generate.
    fn remaining(&self, n_ctx: usize) -> usize {
        self.max_new.saturating_sub(self.n).min(n_ctx.saturating_sub(self.prompt.len()))
    }

    fn report_start(&mut self, cached: usize) {
        if !self.started {
            self.started = true;
            self.cached = cached;
            let _ = self.tx.send(Out::Started { prompt_tokens: self.prompt_tokens, cached });
        }
    }

    /// The segment that just ended generated `out` (of `remaining` allowed). Returns true when the reasoning budget
    /// (or the loop guard) closed the reasoning: the prompt now ends with `</think>` and generation continues from it.
    fn end_segment(&mut self, tok: &Tokenizer, out: Vec<u32>, remaining: usize) -> Result<bool> {
        self.n += out.len();
        match self.action {
            ReasoningAction::Continue => {
                self.length_limited = out.len() == remaining && self.finish.is_none();
                return Ok(false);
            }
            ReasoningAction::Length => {
                self.length_limited = true;
                return Ok(false);
            }
            ReasoningAction::ForceClose => self.forced_once = true,
        }
        self.prompt.extend(out);
        // The forced `</think>` takes the same output/context allowance as a sampled token. The model would reopen
        // the reasoning right away, so from here on it may not.
        self.sampling.ban = self.sp.think as i32;
        if self.n >= self.max_new {
            self.length_limited = true;
            return Ok(false);
        }
        let id = self.sp.think_end;
        self.prompt.push(id);
        self.n += 1;
        if let Some(c) = &mut self.constraint {
            c.push(id)?;
        }
        let events = self.parser.push(tok, id);
        if !self.on_events(events) {
            return Ok(false);
        }
        Ok(self.n < self.max_new)
    }

    /// Flush held content and report the finish reason.
    fn done(mut self, spec: flashqwen_engine::SpecStats) {
        if self.finish.is_none() && !self.held.is_empty() {
            let _ = self.tx.send(Out::Ev(Event::Content(std::mem::take(&mut self.held))));
        }
        let finish = self.finish.unwrap_or(if self.length_limited || self.n >= self.max_new { "length" } else { "stop" });
        if self.log {
            let end = Instant::now();
            let first = self.t_first.unwrap_or(end);
            let note = if self.looped {
                Some("reasoning loop closed")
            } else if self.forced_once {
                Some("reasoning budget reached")
            } else {
                None
            };
            let line = RequestLog {
                at: timestamp(),
                id: self.id,
                prompt: self.prompt_tokens,
                cached: self.cached,
                prompt_secs: (first - self.t0).as_secs_f64(),
                output: self.n,
                decode_secs: (end - first).as_secs_f64(),
                finish: if self.tx.is_closed() { "client went away" } else { finish },
                note,
                spec,
            };
            println!("{line}");
        }
        let _ = self.tx.send(Out::Done { finish, completion_tokens: self.n });
    }
}

fn run_job(eng: &mut Engine, tok: &Tokenizer, sp: Specials, mut job: Job, constraint: Option<structured::Constrained>, log: bool) -> Result<()> {
    let images = std::mem::take(&mut job.images);
    let mut run = Run::new(tok, sp, job, constraint, log)?;
    let n_ctx = eng.max_ctx;
    eng.spec.take();
    while run.n < run.max_new {
        let remaining = run.remaining(n_ctx);
        if remaining == 0 {
            run.length_limited = true;
            break;
        }
        run.action = ReasoningAction::Continue;
        let prompt = run.prompt.clone();
        let sampling = run.sampling;
        let constrained = run.constraint.is_some();
        // the snapshot for the prompt cache: after the request's own prompt, where the next turn diverges
        let snapshot = !run.started;
        let r = {
            // the engine calls these one at a time, never nested
            let cell = std::cell::RefCell::new(&mut run);
            let mut cb = |t: u32| cell.borrow_mut().on_token(tok, t);
            let mut mask = || cell.borrow_mut().mask();
            // every segment's prompt holds the images (reused from the cache after the first)
            eng.set_images(images.clone());
            eng.generate(&prompt, remaining, &sampling, snapshot, &mut cb, if constrained { Some(&mut mask) } else { None })
        };
        let (out, cached) = r?;
        if let Some(e) = run.constraint_error.take() {
            return Err(e);
        }
        run.report_start(cached);
        // the forced `</think>` needs a position
        if run.action == ReasoningAction::ForceClose && run.prompt.len() + out.len() >= n_ctx {
            run.n += out.len();
            run.length_limited = true;
            break;
        }
        if !run.end_segment(tok, out, remaining)? {
            break;
        }
    }
    run.done(eng.spec.take());
    Ok(())
}

/// A request decoding on a parallel stream.
struct Active {
    run: Run,
    images: Vec<(usize, Prepared)>,
    /// the current segment's tokens and allowance
    out: Vec<u32>,
    remaining: usize,
}

/// GPU worker with parallel streams: requests are taken into free streams between decode steps (the stream whose
/// prompt cache covers most of the prompt, else the least recently used one), each prefilled when it arrives; then
/// one batched step decodes the next token of every active request.
fn worker_par(eng: &mut Engine, tok: &Tokenizer, sp: Specials, jobs: std::sync::mpsc::Receiver<Job>, log: bool) {
    let n = eng.n_streams;
    let mut guidance: Option<Result<structured::Guidance, String>> = None;
    let mut slots: Vec<Option<Active>> = (0..n).map(|_| None).collect();
    let mut last_used = vec![0u64; n];
    let mut clock = 0u64;
    let mut open = true;
    loop {
        // admit queued requests while a stream is free (wait for one when nothing decodes)
        while open && slots.iter().any(Option::is_none) {
            let busy = slots.iter().any(Option::is_some);
            let job = if busy {
                match jobs.try_recv() {
                    Ok(j) => j,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                }
            } else {
                match jobs.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            };
            if job.tx.is_closed() {
                continue; // the client went away while queued
            }
            let free = (0..n).filter(|&s| slots[s].is_none());
            let s = free.max_by_key(|&s| (eng.par_reusable(s, &job.prompt), std::cmp::Reverse(last_used[s]))).unwrap();
            clock += 1;
            last_used[s] = clock;
            let tx = job.tx.clone();
            let Some(constraint) = job_constraint(&mut guidance, tok, &job) else { continue };
            let mut job = job;
            let images = std::mem::take(&mut job.images);
            let started = Run::new(tok, sp, job, constraint, log).and_then(|run| {
                let mut a = Active { run, images, out: Vec::new(), remaining: 0 };
                let ok = start_segment(eng, s, &mut a)?;
                Ok((a, ok))
            });
            match started {
                Ok((a, true)) => slots[s] = Some(a),
                Ok((a, false)) => a.run.done(Default::default()),
                Err(e) => fail(&tx, &e, log),
            }
        }
        let rows: Vec<usize> = (0..n).filter(|&s| slots[s].is_some()).collect();
        if rows.is_empty() {
            if !open {
                return;
            }
            continue;
        }
        let masks: Vec<Option<Vec<u32>>> = rows.iter().map(|&s| slots[s].as_mut().unwrap().run.mask()).collect();
        match eng.par_step(&rows, &masks) {
            Ok(toks) => {
                for (&s, t) in rows.iter().zip(toks) {
                    let a = slots[s].as_mut().unwrap();
                    a.out.push(t);
                    let keep = a.run.on_token(tok, t);
                    if let Some(e) = a.run.constraint_error.take() {
                        fail(&a.run.tx, &e, log);
                        eng.par_end(s);
                        slots[s] = None;
                        continue;
                    }
                    if keep && a.out.len() < a.remaining && eng.par_room(s) > 0 {
                        continue;
                    }
                    let a = slots[s].take().unwrap();
                    match end_segment_par(eng, tok, s, a) {
                        Ok(Some(a)) => slots[s] = Some(a),
                        Ok(None) => eng.par_end(s),
                        Err((tx, e)) => {
                            fail(&tx, &e, log);
                            eng.par_end(s);
                        }
                    }
                }
            }
            Err(e) => {
                // the step failed: every request decoding fails with it
                for s in rows {
                    if let Some(a) = slots[s].take() {
                        fail(&a.run.tx, &e, log);
                    }
                    eng.par_end(s);
                }
            }
        }
    }
}

/// Start the next segment of `a` on stream `s` (prefill its prompt from the stream's cache). Returns false when the
/// request has no room left (the caller finishes it).
fn start_segment(eng: &mut Engine, s: usize, a: &mut Active) -> Result<bool> {
    let run = &mut a.run;
    let remaining = run.remaining(eng.max_ctx);
    if run.n >= run.max_new || remaining == 0 {
        run.length_limited = true;
        return Ok(false);
    }
    run.action = ReasoningAction::Continue;
    eng.set_images(a.images.clone());
    // the prompt cache's snapshot: after the request's own prompt, where the next turn diverges
    let cached = eng.par_begin_with(s, &run.prompt, &run.sampling, !run.started)?;
    run.report_start(cached);
    a.out.clear();
    a.remaining = remaining;
    Ok(true)
}

/// A segment of `a` ended (as in `run_job`): the request goes on with a new segment (Some) or is finished.
fn end_segment_par(eng: &mut Engine, tok: &Tokenizer, s: usize, mut a: Active) -> Result<Option<Active>, (mpsc::UnboundedSender<Out>, anyhow::Error)> {
    let tx = a.run.tx.clone();
    let out = std::mem::take(&mut a.out);
    let run = &mut a.run;
    // the forced `</think>` needs a position
    let more = if run.action == ReasoningAction::ForceClose && run.prompt.len() + out.len() >= eng.max_ctx {
        run.n += out.len();
        run.length_limited = true;
        false
    } else {
        run.end_segment(tok, out, a.remaining).map_err(|e| (tx.clone(), e))?
    };
    if more && run.n < run.max_new {
        return match start_segment(eng, s, &mut a) {
            Ok(true) => Ok(Some(a)),
            Ok(false) => {
                a.run.done(Default::default());
                Ok(None)
            }
            Err(e) => Err((tx, e)),
        };
    }
    a.run.done(Default::default());
    Ok(None)
}

/// The structured-output constraint of a job. None when the job failed (the error was sent).
fn job_constraint(guidance: &mut Option<Result<structured::Guidance, String>>, tok: &Tokenizer, job: &Job) -> Option<Option<structured::Constrained>> {
    let Some(schema) = &job.schema else { return Some(None) };
    // built once, lazily (the first request with response_format pays for it)
    match guidance.get_or_insert_with(|| structured::Guidance::new(tok).map_err(|e| format!("{e:#}"))) {
        Err(e) => {
            let _ = job.tx.send(Out::Error(format!("structured output unavailable: {e}")));
            None
        }
        Ok(g) => match g.start(schema.clone(), job.thinking) {
            Ok(c) => Some(Some(c)),
            Err(e) => {
                let _ = job.tx.send(Out::Invalid(format!("{e:#}")));
                None
            }
        },
    }
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn keys_equal(expected: &[u8], supplied: &[u8]) -> bool {
    let mut diff = usize::from(expected.len() != supplied.len());
    for (i, &a) in expected.iter().enumerate() {
        diff |= usize::from(a ^ supplied.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

fn authorized(api_key: Option<&str>, insecure_no_auth: bool, headers: &HeaderMap) -> bool {
    let Some(key) = api_key.filter(|key| !key.is_empty()) else { return insecure_no_auth };
    let authorization = headers.get_all("authorization");
    let mut values = authorization.iter();
    let Some(value) = values.next().and_then(|v| v.to_str().ok()) else { return false };
    if values.next().is_some() {
        return false;
    }
    value.trim().strip_prefix("Bearer ").is_some_and(|supplied| keys_equal(key.as_bytes(), supplied.as_bytes()))
}

/// Whether `host` (a --host value or a Host header's name) is this machine: localhost, 127.0.0.0/8 or ::1.
fn is_loopback_host(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether a request's Host header names this machine (with or without a port).
fn host_header_is_local(headers: &HeaderMap) -> bool {
    let Some(h) = headers.get(axum::http::header::HOST).and_then(|v| v.to_str().ok()) else { return false };
    let name = match h.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => h.rsplit_once(':').map_or(h, |(name, _)| name),
    };
    is_loopback_host(name)
}

async fn authenticate(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    if request.uri().path() != "/health" {
        if state.local_only {
            if !host_header_is_local(request.headers()) {
                return err(StatusCode::FORBIDDEN, "without an API key, the server only answers requests addressed to localhost, 127.0.0.1 or [::1]");
            }
        } else if !authorized(state.opts.api_key.as_deref(), state.opts.insecure_no_auth, request.headers()) {
            return err(StatusCode::UNAUTHORIZED, "invalid API key");
        }
    }
    next.run(request).await
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.gpu_thread.is_finished() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running");
    }
    Json(json!({"status": "ok"})).into_response()
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({"object": "list", "data": [{"id": state.opts.model_id, "object": "model", "created": now(), "owned_by": "flashqwen",
        "context_length": state.n_ctx}]}))
    .into_response()
}

/// Parsed request pieces.
struct Req {
    prompt: Vec<u32>,
    max_new: usize,
    reasoning_budget: Option<usize>,
    sampling: Sampling,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    schema: Option<Value>,
    thinking: bool,
    tool_types: ToolTypes,
    images: Vec<(usize, Prepared)>,
}

/// The template options of a chat request: `chat_template_kwargs` (enable_thinking, reasoning_effort,
/// preserve_thinking) and a top-level `reasoning_effort`. An effort that is not one of the template's (xhigh, high,
/// low, off) means the default, high.
fn template_options(body: &Value) -> chat::Options {
    let kw = body.get("chat_template_kwargs").filter(|v| v.is_object());
    let k = |name: &str| kw.and_then(|o| o.get(name)).filter(|v| !v.is_null());
    let effort = body.get("reasoning_effort").filter(|v| !v.is_null()).or_else(|| k("reasoning_effort")).and_then(Value::as_str).map(str::to_string);
    chat::Options {
        reasoning_effort: effort,
        enable_thinking: k("enable_thinking").and_then(Value::as_bool),
        preserve_thinking: k("preserve_thinking").and_then(Value::as_bool).unwrap_or(true),
        ..Default::default()
    }
}

/// The prompt text of a chat request body (messages, tools, tool_choice, reasoning_effort, chat_template_kwargs), as
/// the server renders it.
pub fn render_request(body: &Value) -> Result<chat::Rendered> {
    let messages = body.get("messages").and_then(Value::as_array).ok_or_else(|| anyhow!("`messages` must be an array"))?;
    let tool_choice_none = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools = if tool_choice_none { None } else { body.get("tools").and_then(Value::as_array).map(|v| v.as_slice()) };
    chat::render(messages, tools, &template_options(body))
}

/// Prompt tokens of a request: the rendered chat (`raw` false) or a completion prompt (string or token ids), whether
/// the generation starts in the reasoning, and the offered tools' parameter types.
fn request_prompt(state: &AppState, body: &Value, raw: bool) -> Result<(Vec<u32>, bool, ToolTypes, Vec<(usize, Prepared)>)> {
    if raw {
        let p = body.get("prompt").ok_or_else(|| anyhow!("`prompt` is required"))?;
        let p = match p {
            Value::Array(a) if a.len() == 1 && !a[0].is_number() => &a[0],
            p => p,
        };
        let ids = match p {
            Value::String(s) => state.tok.encode(s, true),
            Value::Array(a) => a
                .iter()
                .map(|v| v.as_u64().filter(|&t| (t as usize) < state.tok.n_vocab()).map(|t| t as u32).ok_or_else(|| anyhow!("invalid token id in `prompt`")))
                .collect(),
            _ => Err(anyhow!("`prompt` must be a string or an array of token ids (one prompt per request)")),
        }?;
        ensure!(!ids.contains(&state.image_token) || state.image_token == 0, "image placeholder tokens in a completion prompt (send images through /v1/chat/completions)");
        return Ok((ids, false, ToolTypes::new(), Vec::new()));
    }
    let rendered = render_request(body)?;
    let tools = if body.get("tool_choice").and_then(Value::as_str) == Some("none") { None } else { body.get("tools").and_then(Value::as_array) };
    // control-token strings inside message text stay plain text (only the template's own tokens are special)
    let ids = state.tok.encode_prompt(&rendered.text, &rendered.user)?;
    let (ids, images) = if rendered.images.is_empty() {
        (ids, Vec::new())
    } else {
        let vp = state.vision.as_ref().ok_or_else(|| anyhow!("image input needs the server started with --mmproj"))?;
        let mut prepared = Vec::with_capacity(rendered.images.len());
        for (i, part) in rendered.images.iter().enumerate() {
            let img = flashqwen_engine::vision::decode_image(&image_bytes(part)?).with_context(|| format!("image {}", i + 1))?;
            prepared.push(vp.prepare(&img));
        }
        flashqwen_engine::vision::expand_images(&ids, state.image_token, prepared)?
    };
    Ok((ids, rendered.effort != "off", tools.map(|t| chat::tool_types(t)).unwrap_or_default(), images))
}

/// The bytes of an image content part: a base64 data URL in `image_url.url` (or `image_url`, `image`, `url` as a
/// string). Remote URLs are refused: the server does not fetch anything.
fn image_bytes(part: &Value) -> Result<Vec<u8>> {
    use base64::Engine as _;
    let url = part
        .get("image_url")
        .and_then(|u| u.get("url").and_then(Value::as_str).or_else(|| u.as_str()))
        .or_else(|| part.get("image").and_then(Value::as_str))
        .or_else(|| part.get("url").and_then(Value::as_str))
        .ok_or_else(|| anyhow!("an image content part without an image_url"))?;
    let Some(rest) = url.strip_prefix("data:") else {
        anyhow::bail!("images must be sent as base64 data: URLs (the server does not fetch remote images)");
    };
    let (meta, data) = rest.split_once(',').ok_or_else(|| anyhow!("malformed data: URL"))?;
    ensure!(meta.ends_with(";base64"), "data: URLs must be base64-encoded");
    let clean: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD.decode(clean.as_bytes()).context("the image's base64 data")
}

fn request_reasoning_budget(body: &Value, raw: bool, default: Option<usize>) -> Result<Option<usize>> {
    if raw {
        return Ok(None);
    }
    match body.get("thinking_token_budget").or_else(|| body.get("reasoning_budget")) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).map(Some).ok_or_else(|| anyhow!("thinking_token_budget must be a non-negative integer")),
    }
}

fn request_stop(body: &Value) -> Result<Vec<String>> {
    let values = match body.get("stop") {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(a)) => {
            if a.len() > 16 {
                return Err(anyhow!("stop accepts at most 16 strings"));
            }
            a.iter().map(|v| v.as_str().ok_or_else(|| anyhow!("stop must contain only strings"))).collect::<Result<Vec<_>>>()?
        }
        _ => return Err(anyhow!("stop must be a string or an array of strings")),
    };
    if values.iter().any(|s| s.len() > 256) {
        return Err(anyhow!("stop strings must be at most 256 bytes"));
    }
    Ok(values.into_iter().filter(|s| !s.is_empty()).map(str::to_owned).collect())
}

fn request_max_tokens(body: &Value) -> Result<Option<usize>> {
    let mut selected = None;
    for key in ["max_completion_tokens", "max_tokens"] {
        let Some(value) = body.get(key).filter(|v| !v.is_null()) else { continue };
        let n = value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0).ok_or_else(|| anyhow!("{key} must be a positive integer"))?;
        selected.get_or_insert(n);
    }
    Ok(selected)
}

fn parse_request(state: &AppState, body: &Value, raw: bool) -> Result<Req> {
    if body.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
        return Err(anyhow!("only n = 1 is supported"));
    }
    let reasoning_budget = request_reasoning_budget(body, raw, state.opts.reasoning_budget)?;
    let stop = request_stop(body)?;
    let requested_max = request_max_tokens(body)?;
    let (prompt, thinking, tool_types, images) = request_prompt(state, body, raw)?;
    if prompt.is_empty() {
        return Err(anyhow!("empty prompt"));
    }
    if prompt.len() >= state.n_ctx {
        return Err(anyhow!("prompt is {} tokens; the context is {}", prompt.len(), state.n_ctx));
    }
    let room = state.n_ctx - prompt.len();
    let max_new = requested_max.map(|v| v.min(room)).unwrap_or(if raw { room.min(16) } else { room });
    let d = state.defaults;
    let f = |k: &str, dv: f32| body.get(k).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(dv);
    // no seed given: the clock plus a request counter (the clock alone repeats for requests that arrive together)
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        t ^ COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    let sampling = Sampling {
        temperature: f("temperature", d.temperature),
        top_p: f("top_p", d.top_p),
        min_p: f("min_p", d.min_p),
        top_k: body.get("top_k").and_then(Value::as_i64).map(|v| v as i32).unwrap_or(d.top_k),
        seed,
        repeat_penalty: body.get("repeat_penalty").or_else(|| body.get("repetition_penalty")).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d.repeat_penalty),
        presence_penalty: f("presence_penalty", d.presence_penalty),
        frequency_penalty: f("frequency_penalty", 0.0),
        last_n: body.get("repeat_last_n").and_then(Value::as_i64).map(|v| v.clamp(0, 4096) as i32).unwrap_or(d.repeat_last_n),
        ban: -1,
    };
    if !(sampling.repeat_penalty > 0.0) {
        return Err(anyhow!("repeat_penalty must be positive"));
    }
    if !sampling.temperature.is_finite() || !sampling.top_p.is_finite() || !sampling.min_p.is_finite() {
        return Err(anyhow!("temperature, top_p and min_p must be numbers"));
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let schema = if raw { None } else { structured::requested_schema(body)? };
    Ok(Req { prompt, max_new, reasoning_budget, sampling, stop, stream, include_usage, schema, thinking, tool_types, images })
}

fn usage(prompt_tokens: usize, cached: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion, "total_tokens": prompt_tokens + completion,
        "prompt_tokens_details": {"cached_tokens": cached}})
}

fn json_content_type(headers: &HeaderMap) -> bool {
    let content_type = headers.get_all("content-type");
    let mut values = content_type.iter();
    let Some(value) = values.next().and_then(|v| v.to_str().ok()) else { return false };
    if values.next().is_some() {
        return false;
    }
    let media_type = value.split(';').next().unwrap_or_default().trim();
    let Some((kind, subtype)) = media_type.split_once('/') else { return false };
    if !kind.eq_ignore_ascii_case("application") || subtype.is_empty() || !subtype.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)) {
        return false;
    }
    subtype.eq_ignore_ascii_case("json") || subtype.rsplit_once('+').is_some_and(|(name, suffix)| !name.is_empty() && suffix.eq_ignore_ascii_case("json"))
}

async fn chat_completions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Body) -> Response {
    start(state, headers, body, false).await
}

async fn completions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Body) -> Response {
    start(state, headers, body, true).await
}

fn request_content_length(headers: &HeaderMap, max_bytes: usize) -> Result<Option<u64>, StatusCode> {
    let content_length = headers.get_all("content-length");
    let mut values = content_length.iter();
    let Some(value) = values.next() else { return Ok(None) };
    if values.next().is_some() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let value = value.to_str().map_err(|_| StatusCode::BAD_REQUEST)?;
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let length = value.parse::<u64>().map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
    if length > max_bytes as u64 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    Ok(Some(length))
}

#[derive(Debug, PartialEq, Eq)]
enum BodyReadError {
    TooLarge,
    TimedOut,
    Read,
}

impl IntoResponse for BodyReadError {
    fn into_response(self) -> Response {
        match self {
            Self::TooLarge => err(StatusCode::PAYLOAD_TOO_LARGE, "request body exceeds the size limit"),
            Self::TimedOut => err(StatusCode::REQUEST_TIMEOUT, "request body read timed out"),
            Self::Read => err(StatusCode::BAD_REQUEST, "could not read request body"),
        }
    }
}

async fn read_body(body: Body, limits: &BodyLimits) -> Result<Vec<u8>, BodyReadError> {
    let started = tokio::time::Instant::now();
    let mut stream = body.into_data_stream();
    let mut bytes = Vec::new();
    loop {
        let deadline = if limits.min_rate == 0 {
            limits.total
        } else {
            let rate_nanos = (bytes.len() as u128).saturating_mul(1_000_000_000) / limits.min_rate as u128;
            limits.total.min(limits.grace.saturating_add(Duration::from_nanos(rate_nanos.min(u64::MAX as u128) as u64)))
        };
        let Some(remaining) = deadline.checked_sub(started.elapsed()).filter(|d| !d.is_zero()) else {
            return match stream.next().now_or_never() {
                Some(None) => Ok(bytes),
                _ => Err(BodyReadError::TimedOut),
            };
        };
        let waiting = tokio::time::Instant::now();
        let chunk = tokio::time::timeout(limits.idle.min(remaining), stream.next()).await.map_err(|_| BodyReadError::TimedOut)?;
        let Some(chunk) = chunk else { return Ok(bytes) };
        if started.elapsed() >= deadline || waiting.elapsed() >= limits.idle {
            return Err(BodyReadError::TimedOut);
        }
        let chunk = chunk.map_err(|_| BodyReadError::Read)?;
        if chunk.len() > limits.max_bytes - bytes.len() {
            return Err(BodyReadError::TooLarge);
        }
        bytes.extend_from_slice(&chunk);
    }
}

async fn admit_body(admission: &BodyAdmission, headers: &HeaderMap, body: Body) -> Result<Vec<u8>, Response> {
    if !json_content_type(headers) {
        return Err(err(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json or application/*+json"));
    }
    if let Err(status) = request_content_length(headers, admission.limits.max_bytes) {
        return Err(if status == StatusCode::PAYLOAD_TOO_LARGE { BodyReadError::TooLarge.into_response() } else { err(status, "Content-Length must be a single non-negative integer") });
    }
    if admission.pending.load(Ordering::Relaxed) >= MAX_PENDING {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full"));
    }
    let _read_permit = match tokio::time::timeout(Duration::from_millis(250), admission.readers.acquire()).await {
        Ok(Ok(permit)) => permit,
        _ => return Err(err(StatusCode::SERVICE_UNAVAILABLE, "request body readers are busy")),
    };
    read_body(body, &admission.limits).await.map_err(IntoResponse::into_response)
}

async fn start(state: Arc<AppState>, headers: HeaderMap, body: Body, raw: bool) -> Response {
    if state.gpu_thread.is_finished() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running");
    }
    let body = match admit_body(&state.admission, &headers, body).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    // Reserve only after reading so slow uploads cannot occupy GPU queue slots; recheck races atomically.
    let Some(slot) = JobSlot::reserve(&state.admission.pending) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full");
    };
    let permit = match tokio::time::timeout(Duration::from_secs(2), state.builds.clone().acquire_owned()).await {
        Ok(Ok(permit)) => permit,
        _ => return err(StatusCode::SERVICE_UNAVAILABLE, "request preparation is busy"),
    };
    let build_state = state.clone();
    let req = match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let body: Value = serde_json::from_slice(&body).context("invalid JSON")?;
        parse_request(&build_state, &body, raw)
    })
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(_) => return err(StatusCode::INTERNAL_SERVER_ERROR, "request preparation failed"),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let stream = req.stream;
    let include_usage = req.include_usage;
    let job = Job {
        slot,
        prompt: req.prompt,
        max_new: req.max_new,
        reasoning_budget: req.reasoning_budget,
        loop_guard: state.opts.loop_guard,
        sampling: req.sampling,
        stop: req.stop,
        raw,
        thinking: req.thinking,
        tool_types: req.tool_types,
        schema: req.schema,
        images: req.images,
        tx,
    };
    if let Err(e) = state.jobs.try_send(job) {
        return match e {
            std::sync::mpsc::TrySendError::Full(_) => err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full"),
            std::sync::mpsc::TrySendError::Disconnected(_) => err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running"),
        };
    }
    let id = new_id(if raw { "cmpl-" } else { "chatcmpl-" });
    let model = state.opts.model_id.clone();
    let created = now();
    match (raw, stream) {
        (false, true) => sse_response(rx, id, model, created, include_usage).into_response(),
        (false, false) => collect_response(rx, id, model, created).await,
        (true, true) => sse_text(rx, id, model, created, include_usage).into_response(),
        (true, false) => collect_text(rx, id, model, created).await,
    }
}

async fn collect_text(mut rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64) -> Response {
    let mut text = String::new();
    let (mut prompt_tokens, mut cached) = (0, 0);
    while let Some(o) = rx.recv().await {
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s) | Event::Reasoning(s)) => text.push_str(&s),
            Out::Ev(_) => {}
            Out::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Out::Invalid(e) => return err(StatusCode::BAD_REQUEST, e),
            Out::Done { finish, completion_tokens } => {
                return Json(json!({"id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
                    "usage": usage(prompt_tokens, cached, completion_tokens)}))
                .into_response();
            }
        }
    }
    err(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly")
}

fn sse_text(rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64, include_usage: bool) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let chunk = move |text: &str, finish: Option<&str>| -> SseEvent {
        SseEvent::default().data(
            json!({"id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]})
            .to_string(),
        )
    };
    let (mut prompt_tokens, mut cached) = (0usize, 0usize);
    let events = UnboundedReceiverStream::new(rx).flat_map(move |o| {
        let mut out: Vec<SseEvent> = Vec::new();
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s) | Event::Reasoning(s)) => out.push(chunk(&s, None)),
            Out::Ev(_) => {}
            Out::Error(e) | Out::Invalid(e) => out.push(SseEvent::default().data(json!({"error": {"message": e}}).to_string())),
            Out::Done { finish, completion_tokens } => {
                out.push(chunk("", Some(finish)));
                if include_usage {
                    out.push(SseEvent::default().data(json!({"object": "text_completion", "choices": [], "usage": usage(prompt_tokens, cached, completion_tokens)}).to_string()));
                }
                out.push(SseEvent::default().data("[DONE]"));
            }
        }
        futures_util::stream::iter(out.into_iter().map(Ok))
    });
    Sse::new(events).keep_alive(KeepAlive::default())
}

async fn collect_response(mut rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64) -> Response {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut tool_calls = Vec::new();
    let (mut prompt_tokens, mut cached) = (0, 0);
    while let Some(o) = rx.recv().await {
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s)) => content.push_str(&s),
            Out::Ev(Event::Reasoning(s)) => reasoning.push_str(&s),
            Out::Ev(Event::ToolCall { name, arguments }) => {
                tool_calls.push(json!({"id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}}))
            }
            Out::Ev(Event::End) => {}
            Out::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Out::Invalid(e) => return err(StatusCode::BAD_REQUEST, e),
            Out::Done { finish, completion_tokens } => {
                let content = content.trim_end().to_string();
                let mut msg = json!({"role": "assistant", "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) }});
                let reasoning = reasoning.trim_end();
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning.to_string());
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                return Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage(prompt_tokens, cached, completion_tokens)}))
                .into_response();
            }
        }
    }
    err(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly")
}

fn sse_response(rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64, include_usage: bool) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let chunk = move |delta: Value, finish: Option<&str>| -> SseEvent {
        SseEvent::default().data(
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            .to_string(),
        )
    };
    let first = chunk(json!({"role": "assistant", "content": ""}), None);
    let mut n_tools = 0usize;
    let (mut prompt_tokens, mut cached) = (0usize, 0usize);
    let events = UnboundedReceiverStream::new(rx).flat_map(move |o| {
        let mut out: Vec<SseEvent> = Vec::new();
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s)) => out.push(chunk(json!({"content": s}), None)),
            Out::Ev(Event::Reasoning(s)) => out.push(chunk(json!({"reasoning_content": s}), None)),
            Out::Ev(Event::ToolCall { name, arguments }) => {
                out.push(chunk(json!({"tool_calls": [{"index": n_tools, "id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}}]}), None));
                n_tools += 1;
            }
            Out::Ev(Event::End) => {}
            Out::Error(e) | Out::Invalid(e) => out.push(SseEvent::default().data(json!({"error": {"message": e}}).to_string())),
            Out::Done { finish, completion_tokens } => {
                out.push(chunk(json!({}), Some(finish)));
                if include_usage {
                    out.push(SseEvent::default().data(json!({"object": "chat.completion.chunk", "choices": [], "usage": usage(prompt_tokens, cached, completion_tokens)}).to_string()));
                }
                out.push(SseEvent::default().data("[DONE]"));
            }
        }
        futures_util::stream::iter(out.into_iter().map(Ok))
    });
    let stream = futures_util::stream::once(async move { Ok(first) }).chain(events);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_and_hosts() {
        let mut h = HeaderMap::new();
        assert!(!authorized(Some("k"), false, &h));
        h.insert("authorization", "Bearer k".parse().unwrap());
        assert!(authorized(Some("k"), false, &h));
        assert!(!authorized(Some("kk"), false, &h));
        assert!(authorized(None, true, &HeaderMap::new()));
        assert!(!authorized(None, false, &HeaderMap::new()));
        for (host, local) in [("localhost:8080", true), ("127.0.0.1", true), ("[::1]:80", true), ("evil.example:8080", false), ("192.168.1.2", false)] {
            let mut h = HeaderMap::new();
            h.insert(axum::http::header::HOST, host.parse().unwrap());
            assert_eq!(host_header_is_local(&h), local, "{host}");
        }
    }

    #[test]
    fn content_types() {
        let ct = |v: &str| {
            let mut h = HeaderMap::new();
            h.insert("content-type", v.parse().unwrap());
            json_content_type(&h)
        };
        assert!(ct("application/json") && ct("application/json; charset=utf-8") && ct("application/vnd.x+json"));
        assert!(!ct("text/plain") && !ct("application/xml") && !ct("application/+json"));
    }

    #[test]
    fn reasoning_actions() {
        assert_eq!(reasoning_action(false, 100, Some(1), false, false), ReasoningAction::Continue);
        assert_eq!(reasoning_action(true, 5, Some(5), false, false), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(true, 1, None, false, true), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(true, 1, None, true, false), ReasoningAction::Length);
    }

    #[test]
    fn loop_guard_window() {
        let mut g = LoopGuard::default();
        // 10-byte tokens: a window is 20 tokens; a 7-token cycle repeats every 7
        let fired = (0..200).map(|i| g.repeat(i % 7, 10)).position(|r| r.is_some());
        assert!(fired.is_some_and(|i| i < 60), "{fired:?}");
        let mut g = LoopGuard::default();
        assert!((0..500).all(|i| g.repeat(i, 10).is_none()));
    }

    #[test]
    fn template_kwargs() {
        let o = template_options(&json!({"reasoning_effort": "low"}));
        assert_eq!(o.effort(), "low");
        let o = template_options(&json!({"reasoning_effort": "medium"}));
        assert_eq!(o.effort(), "high");
        let o = template_options(&json!({"chat_template_kwargs": {"enable_thinking": false}}));
        assert_eq!(o.effort(), "off");
        let o = template_options(&json!({"chat_template_kwargs": {"reasoning_effort": "xhigh", "preserve_thinking": false}}));
        assert_eq!(o.effort(), "xhigh");
        assert!(!o.preserve_thinking);
    }
}
