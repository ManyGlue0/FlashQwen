//! Parallel streams (`--parallel N`): N independent sequences, each with its own share of the context (max_ctx
//! positions), its own recurrent state and prompt cache. The streams' device state is one buffer per kind with N
//! equal slices (`StreamMem`); the single-sequence calls (`begin`, `prefill`) work on the selected stream through
//! views of its slices (`select_stream`). A stream is started with `par_begin` (the regular prefill of its prompt but
//! the last token), then `par_step` decodes the next token of several streams in one batched pass: the short-pass
//! path with a row table (stream, position per row), weights and experts read once for all rows, the states, KV
//! writes and attention of each row its own stream's (kernels/par.cu).

use anyhow::{Result, anyhow, ensure};
use flashqwen_cuda::{DevBuf, Gpu};

use super::generate::{Rng, Sampling, sample};
use super::{Engine, ImgSpan, LayerState};

/// Most streams: rows of one short pass (the matvec kernels take up to 8 token rows).
pub const MAX_STREAMS: usize = super::prefill::VERIFY_MAX;

/// A started stream between steps.
struct Seq {
    /// the next input and its position
    token: u32,
    pos: usize,
    sampling: Sampling,
    rng: Rng,
}

pub(crate) struct Par {
    /// i32 [MAX_STREAMS][2]: stream and position of each row of a pass
    pub(crate) rt: DevBuf,
    /// i32 [MAX_STREAMS]: the GPU sampler's token per row
    out: DevBuf,
    seqs: Vec<Option<Seq>>,
    /// rows of the pass running (stream, position), for the engram rows
    pub(crate) rows: std::cell::RefCell<Vec<(usize, usize)>>,
}

impl Par {
    pub(crate) fn new(gpu: &Gpu, n: usize) -> Result<Self> {
        Ok(Self { rt: gpu.alloc(MAX_STREAMS * 8)?, out: gpu.alloc(MAX_STREAMS * 4)?, seqs: (0..n).map(|_| None).collect(), rows: Default::default() })
    }
}

impl Engine {
    /// The stream the single-sequence calls work on.
    pub fn stream(&self) -> usize {
        self.stream
    }

    /// Make stream `s` the one `begin`, `prefill` and `generate` work on (its states, cache and prompt cache).
    pub fn select_stream(&mut self, s: usize) -> Result<()> {
        ensure!(s < self.n_streams, "stream {s} out of range ({} streams)", self.n_streams);
        if s == self.stream {
            return Ok(());
        }
        self.gpu.sync()?;
        for i in [self.stream, s] {
            // park the current stream's fields (they are then empty), then take stream s's
            let p = &mut self.parked[i];
            std::mem::swap(&mut self.tokens, &mut p.tokens);
            std::mem::swap(&mut self.imgs, &mut p.imgs);
            std::mem::swap(&mut self.snap, &mut p.snap);
        }
        (self.states, self.ple_state, self.rope_freq) = self.mem.view(self.n_streams, s);
        self.stream = s;
        self.staged = None;
        // the graphs of single-sequence passes hold the old stream's addresses (the parallel passes address every
        // stream through the row table)
        self.graphs = None;
        if let Some(b) = &self.batch {
            b.graphs.borrow_mut().retain(|(k, _), _| *k == super::prefill::Kind::Par);
        }
        Ok(())
    }

    /// The tokens of stream `s` so far.
    pub fn stream_tokens(&self, s: usize) -> &[u32] {
        if s == self.stream { &self.tokens } else { &self.parked[s].tokens }
    }

    fn stream_tokens_mut(&mut self, s: usize) -> &mut Vec<u32> {
        if s == self.stream { &mut self.tokens } else { &mut self.parked[s].tokens }
    }

    fn stream_snapshot(&self, s: usize) -> Option<(&[u32], &[ImgSpan])> {
        let snap = if s == self.stream { self.snap.as_ref() } else { self.parked[s].snap.as_ref() };
        snap.filter(|sn| !sn.tokens.is_empty()).map(|sn| (&sn.tokens[..], &sn.imgs[..]))
    }

    /// Prompt tokens stream `s` would reuse for `prompt` (as `par_begin` finds them; images aside).
    pub fn par_reusable(&self, s: usize, prompt: &[u32]) -> usize {
        let head = &prompt[..prompt.len().saturating_sub(1)];
        let toks = self.stream_tokens(s);
        let live = if !toks.is_empty() && head.starts_with(toks) { toks.len() } else { 0 };
        let snap = self.stream_snapshot(s).filter(|(t, _)| head.starts_with(t)).map_or(0, |(t, _)| t.len());
        live.max(snap)
    }

    /// Positions stream `s` has left (0 when not started).
    pub fn par_room(&self, s: usize) -> usize {
        self.par.seqs.get(s).and_then(|q| q.as_ref()).map_or(0, |q| self.max_ctx.saturating_sub(q.pos))
    }

    /// Start stream `s` on `prompt` (its images given with `set_images` before, as for `begin`): everything but the
    /// last token is prefilled (reusing the stream's cache; the state after it is the stream's prompt cache), and
    /// the last token is the stream's first input of `par_step`. Returns the prompt tokens reused.
    pub fn par_begin(&mut self, s: usize, prompt: &[u32], sampling: &Sampling) -> Result<usize> {
        self.par_begin_with(s, prompt, sampling, true)
    }

    /// `par_begin`; `snapshot` false keeps the stream's prompt cache where it is (a later segment of the same
    /// request, whose next turn diverges at the request's own prompt).
    pub fn par_begin_with(&mut self, s: usize, prompt: &[u32], sampling: &Sampling, snapshot: bool) -> Result<usize> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() < self.max_ctx, "prompt is {} tokens; a stream's context is {}", prompt.len(), self.max_ctx);
        ensure!(*prompt.last().unwrap() != self.image_token() || self.image_token() == 0, "the prompt ends inside an image");
        let images = std::mem::take(&mut self.next_images);
        self.select_stream(s)?;
        self.par.seqs[s] = None;
        let n = prompt.len();
        let reused = if n > 1 {
            self.next_images = images;
            self.begin(&prompt[..n - 1], snapshot)?
        } else {
            ensure!(images.is_empty(), "images in a one-token prompt");
            self.reset()?;
            0
        };
        self.par.seqs[s] = Some(Seq { token: prompt[n - 1], pos: n - 1, sampling: *sampling, rng: Rng::new(sampling.seed) });
        Ok(reused)
    }

    /// Stop decoding stream `s` (its tokens and prompt cache stay for the next `par_begin`).
    pub fn par_end(&mut self, s: usize) {
        if let Some(q) = self.par.seqs.get_mut(s) {
            *q = None;
        }
    }

    /// One batched decode step: every stream in `rows` (distinct, started) consumes its pending token and samples
    /// the next one, which becomes its next input. `masks`: per row the allowed tokens (one bit each) of a
    /// constrained stream, sampled on the CPU. Returns the sampled tokens in row order.
    pub fn par_step(&mut self, rows: &[usize], masks: &[Option<Vec<u32>>]) -> Result<Vec<u32>> {
        let t = rows.len();
        ensure!(t >= 1 && t <= self.n_streams && masks.len() == t, "par_step: {t} rows for {} streams", self.n_streams);
        if t == 1 && self.par_single_step && !self.par_reference {
            // one stream: the single-sequence step (faster than a pass of one row), on that stream
            let s = rows[0];
            let q = self.par.seqs.get(s).and_then(|q| q.as_ref()).ok_or_else(|| anyhow!("par_step: stream {s} was not started"))?;
            let (token, sampling) = (q.token, q.sampling);
            self.select_stream(s)?;
            let next = match &masks[0] {
                Some(m) => {
                    let mut lg = self.step(token)?;
                    let q = self.par.seqs[s].as_mut().unwrap();
                    sample(&mut lg, &q.sampling, &self.tokens, Some(m), &mut q.rng)
                }
                None if sampling.is_greedy() => self.step_greedy(token)?,
                None => self.step_sampled(token, &sampling)?,
            };
            let q = self.par.seqs[s].as_mut().unwrap();
            q.token = next;
            q.pos += 1;
            return Ok(vec![next]);
        }
        let mut tokens = Vec::with_capacity(t);
        let mut rt = Vec::with_capacity(2 * t);
        let mut at = Vec::with_capacity(t);
        for (r, &s) in rows.iter().enumerate() {
            ensure!(!rows[..r].contains(&s), "par_step: stream {s} twice");
            let q = self.par.seqs.get(s).and_then(|q| q.as_ref()).ok_or_else(|| anyhow!("par_step: stream {s} was not started"))?;
            ensure!(q.pos < self.max_ctx, "stream {s} is out of context ({})", self.max_ctx);
            tokens.push(q.token);
            rt.extend([s as i32, q.pos as i32]);
            at.push((s, q.pos));
        }
        for (&s, &tok) in rows.iter().zip(&tokens) {
            let pos = self.par.seqs[s].as_ref().unwrap().pos;
            let toks = self.stream_tokens_mut(s);
            debug_assert_eq!(toks.len(), pos);
            toks.push(tok);
        }
        self.staged = None;
        self.gpu.write(self.par.rt.ptr, flashqwen_cuda::as_bytes(&rt))?;
        *self.par.rows.borrow_mut() = at;
        self.par_pass(&tokens)?;
        let b = self.batch.as_ref().unwrap();
        let (lg, nv) = (b.vlogits.as_ref().unwrap().ptr, self.cfg.n_vocab);
        let vnext = b.vnext.ptr;
        // the GPU draws first (queued), then one read; constrained rows read their logits
        let mut gpu_rows = Vec::new();
        for (r, &s) in rows.iter().enumerate() {
            let q = self.par.seqs[s].as_ref().unwrap();
            if masks[r].is_none() && !q.sampling.is_greedy() {
                let hist = self.stream_tokens(s);
                self.sample_gpu_on(lg + (r * nv * 4) as u64, hist, &q.sampling, hist.len() as u64, self.par.out.at(r * 4), 0)?;
                gpu_rows.push(r);
            }
        }
        let greedy: Vec<i32> = self.gpu.read(vnext, t)?;
        let drawn: Vec<i32> = if gpu_rows.is_empty() { Vec::new() } else { self.gpu.read(self.par.out.ptr, t)? };
        let mut out = Vec::with_capacity(t);
        for (r, &s) in rows.iter().enumerate() {
            let next = if let Some(m) = &masks[r] {
                let mut l = self.gpu.read_f32(lg + (r * nv * 4) as u64, nv)?;
                let hist = if s == self.stream { &self.tokens } else { &self.parked[s].tokens };
                let q = self.par.seqs[s].as_mut().unwrap();
                sample(&mut l, &q.sampling, hist, Some(m), &mut q.rng)
            } else if gpu_rows.contains(&r) {
                drawn[r] as u32
            } else {
                greedy[r] as u32
            };
            let q = self.par.seqs[s].as_mut().unwrap();
            q.token = next;
            q.pos += 1;
            out.push(next);
        }
        Ok(out)
    }

    /// (checks) The logits of row `r` of the last `par_step` (greedy rows keep them).
    pub fn par_logits(&self, r: usize) -> Result<Vec<f32>> {
        let lg = self.batch.as_ref().and_then(|b| b.vlogits.as_ref()).ok_or_else(|| anyhow!("no parallel pass yet"))?;
        self.gpu.read_f32(lg.at(r * self.cfg.n_vocab * 4), self.cfg.n_vocab)
    }

    /// Stream s's slices of layer l's state (the base the row-table kernels offset from is the whole buffer).
    pub(super) fn mem_state(&self, l: usize) -> &LayerState {
        &self.mem.states[l]
    }

    pub(super) fn mem_ple(&self) -> Option<&DevBuf> {
        self.mem.ple.as_ref()
    }

    pub(super) fn mem_rope(&self) -> &DevBuf {
        &self.mem.rope
    }
}
