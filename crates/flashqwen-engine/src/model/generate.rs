//! Generation: sampling, the prompt cache, and the decode loop the server drives.
//!
//! Prompt cache: the device state after a prompt is the KV cache (positions only ever appended, so a prefix of it
//! stays valid) plus small recurrent states (DeltaNet conv and state, the PLE state, the indexer's ring of raw keys)
//! that cannot be rewound. A new prompt that extends the tokens processed continues from them; one that shares only a
//! shorter prefix restores the snapshot of those recurrent states taken after the previous prompt (`begin` with
//! `snapshot`) when it is a prefix of the new one: the usual case in a chat, where the previous answer comes back
//! rendered a little differently from how it was generated (reasoning trimmed or dropped).

use anyhow::{Result, ensure};
use flashqwen_cuda::{Arg, DevBuf};

use super::{Engine, LayerState};

/// The penalty window's distinct tokens the GPU sampler takes (the window is at most this long).
pub(crate) const MAX_PENALIZED: usize = 4096;

/// Sampling parameters of a request (llama.cpp's chain: penalties, top-k, top-p, min-p, then the temperature).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 (or less): greedy
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    /// 0 (or less): off
    pub top_k: i32,
    pub seed: u64,
    /// llama.cpp-style repetition penalty (1 = off) over the last `last_n` context tokens
    pub repeat_penalty: f32,
    /// OpenAI-style penalties over the same window
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// penalty window in tokens (0: off)
    pub last_n: i32,
    /// a token never sampled (-1: none), e.g. the reasoning opener once the server has closed the reasoning
    pub ban: i32,
}

impl Sampling {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 0, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0, last_n: 0, ban: -1 }
    }

    pub fn penalized(&self) -> bool {
        self.last_n > 0 && (self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0)
    }

    /// Plain argmax: the GPU computes it with the logits, nothing is read back.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.penalized() && self.ban < 0
    }
}

/// xoshiro256** seeded through splitmix64.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self([next(), next(), next(), next()])
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Sample a token from `logits` (changed in place). `history`: the context tokens (penalties); `mask`: allowed tokens,
/// one bit per token, 32 per word (structured output).
pub fn sample(logits: &mut [f32], s: &Sampling, history: &[u32], mask: Option<&[u32]>, rng: &mut Rng) -> u32 {
    let d = distribution(logits, s, history, mask);
    let mut r = rng.next_f64();
    for &(t, p) in &d {
        r -= p;
        if r < 0.0 {
            return t;
        }
    }
    d[d.len() - 1].0
}

/// The tokens `sample` draws from and their probabilities (in order of logit, then index). The GPU sampler
/// (fq_sample) follows the same rules.
pub fn distribution(logits: &mut [f32], s: &Sampling, history: &[u32], mask: Option<&[u32]>) -> Vec<(u32, f64)> {
    let n = logits.len();
    if let Some(m) = mask {
        for (i, l) in logits.iter_mut().enumerate() {
            if m.get(i / 32).is_none_or(|w| w >> (i % 32) & 1 == 0) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if s.penalized() {
        let window = &history[history.len().saturating_sub((s.last_n as usize).min(MAX_PENALIZED))..];
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &t in window {
            *counts.entry(t).or_default() += 1;
        }
        for (&t, &c) in &counts {
            let Some(l) = logits.get_mut(t as usize) else { continue };
            if *l == f32::NEG_INFINITY {
                continue;
            }
            *l = if *l > 0.0 { *l / s.repeat_penalty } else { *l * s.repeat_penalty };
            *l -= s.presence_penalty + s.frequency_penalty * c as f32;
        }
    }
    if s.ban >= 0 && (s.ban as usize) < n {
        logits[s.ban as usize] = f32::NEG_INFINITY;
    }
    let (best, m) = logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &l)| if l > b.1 { (i, l) } else { b });
    if s.temperature <= 0.0 || s.top_k == 1 || m == f32::NEG_INFINITY {
        return vec![(best as u32, 1.0)];
    }
    // candidates: tokens within 30 max(1, T) of the best logit (the rest has no mass that counts)
    let cut = m - 30.0 * s.temperature.max(1.0);
    let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().filter(|&(_, &l)| l >= cut).map(|(i, &l)| (i as u32, l)).collect();
    let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if s.top_k > 0 && cand.len() > s.top_k as usize {
        cand.select_nth_unstable_by(s.top_k as usize - 1, order);
        cand.truncate(s.top_k as usize);
    }
    cand.sort_unstable_by(order);
    // top-p and min-p on the untempered distribution
    let e: Vec<f64> = cand.iter().map(|&(_, l)| ((l - m) as f64).exp()).collect();
    let total: f64 = e.iter().sum();
    let mut keep = cand.len();
    if s.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, x) in e.iter().enumerate() {
            acc += x;
            if acc >= s.top_p as f64 * total {
                keep = i + 1;
                break;
            }
        }
    }
    if s.min_p > 0.0 {
        let floor = m + (s.min_p as f64).ln() as f32;
        keep = keep.min(cand.iter().take_while(|&&(_, l)| l >= floor).count()).max(1);
    }
    cand.truncate(keep.max(1));
    let w: Vec<f64> = cand.iter().map(|&(_, l)| (((l - m) / s.temperature) as f64).exp()).collect();
    let z: f64 = w.iter().sum();
    cand.iter().zip(w).map(|(&(t, _), x)| (t, x / z)).collect()
}

/// FLASHQWEN_CPU_SAMPLING=1: sample on the CPU from the logits read back (the reference for the GPU sampler).
fn cpu_sampling() -> bool {
    std::env::var("FLASHQWEN_CPU_SAMPLING").is_ok_and(|v| v == "1")
}

/// Copies of the recurrent device state after `tokens`.
pub(crate) struct Snapshot {
    pub(super) tokens: Vec<u32>,
    /// the images among the tokens
    pub(super) imgs: Vec<super::ImgSpan>,
    /// (source, copy) per buffer
    bufs: Vec<(u64, DevBuf)>,
}

impl Snapshot {
    pub(crate) fn forget(&mut self) {
        self.tokens.clear();
    }
}

impl Engine {
    /// The device buffers a snapshot copies: everything besides the KV cache that depends on the tokens so far, and
    /// the logits and argmax of the last one.
    pub(super) fn state_bufs(&self, with_mtp: bool) -> Vec<(u64, usize)> {
        let mut v = Vec::new();
        for s in &self.states {
            match s {
                LayerState::Delta { conv, s } => v.extend([(conv.ptr, conv.bytes), (s.ptr, s.bytes)]),
                LayerState::Attn { kraw, .. } => v.push((kraw.ptr, kraw.bytes)),
            }
        }
        if let Some(p) = &self.ple_state {
            v.push((p.ptr, p.bytes));
        }
        v.push((self.sc.logits.ptr, self.sc.logits.bytes));
        v.push((self.sc.next.ptr, self.sc.next.bytes));
        if let Some(h) = self.mtp_h.as_ref().filter(|_| with_mtp) {
            // the MTP head's pending residual
            v.push((h.ptr, self.cfg.hc_dim() * 4));
        }
        v
    }

    /// Copy the recurrent state into `slot` (allocated on first use); `with_mtp`: the MTP head's pending residual
    /// too (not for a speculative rollback, which keeps the verify pass's residuals).
    pub(super) fn save_state(&self, slot: &mut Option<Snapshot>, with_mtp: bool) -> Result<()> {
        let want = self.state_bufs(with_mtp);
        if slot.as_ref().is_none_or(|s| s.bufs.len() != want.len()) {
            let mut bufs = Vec::with_capacity(want.len());
            for &(src, bytes) in &want {
                bufs.push((src, self.gpu.alloc(bytes)?));
            }
            *slot = Some(Snapshot { tokens: Vec::new(), imgs: Vec::new(), bufs });
        }
        let snap = slot.as_mut().unwrap();
        for (src, copy) in &snap.bufs {
            self.gpu.copy(copy.ptr, *src, copy.bytes)?;
        }
        snap.tokens.clone_from(&self.tokens);
        let n = self.tokens.len();
        snap.imgs = self.imgs.iter().filter(|s| s.start < n).copied().collect();
        Ok(())
    }

    /// Back to the state in `snap` (tokens included).
    pub(super) fn load_state(&mut self, snap: &Snapshot) -> Result<()> {
        for (src, copy) in &snap.bufs {
            self.gpu.copy(*src, copy.ptr, copy.bytes)?;
        }
        self.tokens.clone_from(&snap.tokens);
        self.staged = None;
        if self.imgs != snap.imgs {
            self.imgs.clone_from(&snap.imgs);
            self.mrope_sync()?;
        }
        Ok(())
    }

    /// Sample the next token on the GPU from the logits left by the last step or prefill (they are changed), with
    /// the rules of `sample`; `ctr` seeds the draw with the request's seed. With `stage` the token is also left as
    /// the next step's input (right after a step, whose argmax moved the position on).
    fn sample_gpu(&self, s: &Sampling, ctr: u64, stage: bool) -> Result<u32> {
        self.sample_gpu_on(self.sc.logits.ptr, &self.tokens, s, ctr, self.sc.next.ptr, if stage { self.sc.tok.ptr } else { 0 })?;
        Ok(self.gpu.read::<i32>(self.sc.next.ptr, 1)?[0] as u32)
    }

    /// Queue the GPU draw of `sample_gpu` from the logits at `logits` (changed) after the tokens `history`: the
    /// token goes to `next` (and to `stage` when not 0).
    pub(super) fn sample_gpu_on(&self, logits: u64, history: &[u32], s: &Sampling, ctr: u64, next: u64, stage: u64) -> Result<()> {
        let mut npen = 0;
        if s.penalized() {
            let window = &history[history.len().saturating_sub((s.last_n as usize).min(MAX_PENALIZED))..];
            let mut counts: std::collections::HashMap<u32, i32> = std::collections::HashMap::new();
            for &t in window {
                *counts.entry(t).or_default() += 1;
            }
            let pairs: Vec<i32> = counts.iter().flat_map(|(&t, &c)| [t as i32, c]).collect();
            npen = counts.len();
            // (stream-ordered: a draw queued before reads its pairs before these overwrite them)
            self.gpu.write(self.sc.pen.ptr, flashqwen_cuda::as_bytes(&pairs))?;
        }
        self.gpu.launch(
            "fq_sample",
            (1, 1),
            1024,
            &[
                Arg::Ptr(logits),
                Arg::I32(self.cfg.n_vocab as i32),
                Arg::F32(s.temperature),
                Arg::F32(s.top_p),
                Arg::F32(s.min_p),
                Arg::I32(s.top_k),
                Arg::I64(s.seed as i64),
                Arg::I64(ctr as i64),
                (&self.sc.pen).into(),
                Arg::I32(npen as i32),
                Arg::F32(s.repeat_penalty),
                Arg::F32(s.presence_penalty),
                Arg::F32(s.frequency_penalty),
                Arg::I32(s.ban),
                Arg::Ptr(next),
                Arg::Ptr(stage),
            ],
        )
    }

    /// Run `token` through the model and sample the next one on the GPU (it stays staged as the next input).
    pub(super) fn step_sampled(&mut self, token: u32, s: &Sampling) -> Result<u32> {
        self.enqueue_step(token)?;
        let next = self.sample_gpu(s, self.tokens.len() as u64, true)?;
        self.staged = Some((next, self.tokens.len()));
        Ok(next)
    }

    /// Keep the recurrent state after the current tokens (one snapshot; the buffers are allocated once).
    pub fn snapshot(&mut self) -> Result<()> {
        let mut slot = self.snap.take();
        let r = self.save_state(&mut slot, true);
        self.snap = slot;
        r
    }

    /// Tokens of the snapshot (empty: none).
    pub fn snapshot_tokens(&self) -> &[u32] {
        self.snap.as_ref().map_or(&[], |s| &s.tokens)
    }

    /// Go back to the snapshot: the tokens are its tokens, the state is the state after them.
    fn restore(&mut self) -> Result<()> {
        let snap = self.snap.take().expect("a snapshot");
        let r = self.load_state(&snap);
        self.snap = Some(snap);
        r
    }

    /// Bring the device state to the end of `prompt`, reusing what it holds (see the module notes); the logits of
    /// its last token are then on the device. With `snapshot` the state after the prompt is kept for the next
    /// call. Returns the prompt tokens reused.
    pub fn begin(&mut self, prompt: &[u32], snapshot: bool) -> Result<usize> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() <= self.max_ctx, "prompt is {} tokens; the context is {}", prompt.len(), self.max_ctx);
        let images = std::mem::take(&mut self.next_images);
        let mut p = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // no images given: the cache's images within the shared prefix stand (a prompt that extends one with images)
        let spans = if images.is_empty() && !self.imgs.is_empty() {
            let kept: Vec<super::ImgSpan> = self.imgs.iter().filter(|s| s.end() <= p).copied().collect();
            let n = prompt.iter().filter(|&&t| t == self.image_token()).count();
            ensure!(n == kept.iter().map(|s| s.nx * s.ny).sum::<usize>(), "the prompt has image placeholders without images (set_images)");
            kept
        } else {
            self.image_spans(prompt, &images)?
        };
        // an image of the cache that is not the prompt's (same placeholders, other pixels) ends the shared prefix
        for s in &self.imgs {
            if s.start < p && !spans.contains(s) {
                p = p.min(s.start);
            }
        }
        let snap = self.snapshot_tokens().len();
        let snap_ok = snap > 0 && prompt.starts_with(self.snapshot_tokens()) && self.snap.as_ref().is_some_and(|s| s.imgs.iter().all(|i| spans.contains(i)));
        let reused = if p == self.tokens.len() && p > 0 {
            p
        } else if snap_ok {
            // (a reset forgets the snapshot: its KV cache positions may have been overwritten since)
            self.restore()?;
            snap
        } else {
            self.reset()?;
            0
        };
        if self.imgs != spans {
            self.imgs.clone_from(&spans);
            self.mrope_sync()?;
        }
        if reused < prompt.len() {
            // encode the images with cells still to run. Their scratch takes the place of the prefill chunk's (always
            // the larger for a prompt that holds the image), freed first: on Windows an allocation beyond the VRAM
            // does not fail but pages memory out to the host, so trying first does not work.
            let mut inj = Vec::new();
            if spans.iter().any(|s| s.end() > reused) && self.image_rows_override.is_none() {
                self.batch = None;
                self.gpu.sync()?;
            }
            for (s, (_, img)) in spans.iter().zip(&images) {
                if s.end() > reused {
                    let v = self.vision.as_ref().expect("checked by image_spans");
                    let rows = match self.image_rows_override.take() {
                        Some(r) => self.gpu.upload_f32(&r)?,
                        None => v.encode(&self.gpu, img)?,
                    };
                    inj.push((s.start, s.nx * s.ny, rows));
                }
            }
            if !inj.is_empty() {
                // the encoder's freed scratch goes back to the device before the chunk scratch is allocated again
                self.gpu.sync()?;
            }
            *self.inject.borrow_mut() = inj;
            let r = self.prefill(&prompt[reused..]);
            self.inject.borrow_mut().clear();
            r?;
        }
        if snapshot && self.snapshot_tokens() != prompt {
            self.snapshot()?;
        }
        Ok(reused)
    }

    /// The cache spans of a prompt's images (`set_images`), checked: each image's placeholders are where it says
    /// and every image token of the prompt belongs to an image.
    fn image_spans(&self, prompt: &[u32], images: &[(usize, crate::vision::Prepared)]) -> Result<Vec<super::ImgSpan>> {
        let img_tok = self.image_token();
        let mut spans = Vec::with_capacity(images.len());
        let mut covered = 0;
        for (start, img) in images {
            ensure!(self.vision.is_some(), "image input needs the image encoder (--mmproj)");
            let (nx, ny) = img.grid();
            let s = super::ImgSpan { start: *start, nx, ny, hash: img.hash };
            ensure!(spans.last().is_none_or(|l: &super::ImgSpan| l.end() <= s.start), "images out of order or overlapping");
            ensure!(s.end() <= prompt.len() && prompt[s.start..s.end()].iter().all(|&t| t == img_tok), "image at token {start}: its {} placeholder tokens are not there", nx * ny);
            covered += nx * ny;
            spans.push(s);
        }
        if img_tok != 0 {
            let n = prompt.iter().filter(|&&t| t == img_tok).count();
            ensure!(n == covered, "the prompt has {n} image placeholder tokens, the images {covered}");
        }
        Ok(spans)
    }

    /// Generate after `prompt`: up to `max_new` tokens, each passed to `on_token` (false stops). `mask` is asked
    /// before each token for the allowed ones (structured output). The last token generated is not run through the
    /// model: the tokens processed end with the one before it, so a call whose prompt extends them (the output
    /// with tokens appended, e.g. to close the reasoning) continues from the device state. Returns the generated
    /// tokens and the prompt tokens reused from the cache.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        s: &Sampling,
        snapshot: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
        mut mask: Option<&mut dyn FnMut() -> Option<Vec<u32>>>,
    ) -> Result<(Vec<u32>, usize)> {
        let reused = self.begin(prompt, snapshot)?;
        let mut out = Vec::new();
        if max_new == 0 {
            return Ok((out, reused));
        }
        let mut rng = Rng::new(s.seed);
        let greedy = s.is_greedy() && mask.is_none();
        // structured output reads the logits and samples on the CPU (the mask); otherwise the GPU samples
        let on_gpu = !greedy && !cpu_sampling() && mask.is_none();
        let mut pick = |eng: &Engine, logits: Option<Vec<f32>>| -> Result<u32> {
            let mut lg = match logits {
                Some(l) => l,
                None => eng.logits()?,
            };
            let m = mask.as_mut().and_then(|f| f());
            Ok(sample(&mut lg, s, &eng.tokens, m.as_deref(), &mut rng))
        };
        let mut next = if greedy {
            self.gpu.read::<i32>(self.sc.next.ptr, 1)?[0] as u32
        } else if on_gpu {
            self.sample_gpu(s, self.tokens.len() as u64, false)?
        } else {
            pick(self, None)?
        };
        if (greedy || on_gpu) && self.spec_ok() {
            self.spec_greedy(next, max_new, if greedy { None } else { Some(s) }, &mut out, on_token)?;
            return Ok((out, reused));
        }
        loop {
            out.push(next);
            if !on_token(next) || out.len() >= max_new || self.tokens.len() >= self.max_ctx {
                break;
            }
            next = if greedy {
                self.step_greedy(next)?
            } else if on_gpu {
                self.step_sampled(next, s)?
            } else {
                let lg = self.step(next)?;
                pick(self, Some(lg))?
            };
        }
        Ok((out, reused))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_filters() {
        let mut rng = Rng::new(1);
        let lg = vec![0.0f32, 3.0, 1.0, 2.9];
        assert_eq!(sample(&mut lg.clone(), &Sampling::greedy(), &[], None, &mut rng), 1);
        // top-k 1 is greedy at any temperature
        let s = Sampling { temperature: 1.5, top_k: 1, ..Sampling::greedy() };
        assert!((0..50).all(|_| sample(&mut lg.clone(), &s, &[], None, &mut rng) == 1));
        // only 1 and 3 survive min-p 0.5
        let s = Sampling { temperature: 1.0, min_p: 0.5, ..Sampling::greedy() };
        assert!((0..200).all(|_| matches!(sample(&mut lg.clone(), &s, &[], None, &mut rng), 1 | 3)));
        // a mask allowing only token 2
        assert_eq!(sample(&mut lg.clone(), &Sampling::greedy(), &[], Some(&[0b100]), &mut rng), 2);
        // ban
        let s = Sampling { ban: 1, ..Sampling::greedy() };
        assert_eq!(sample(&mut lg.clone(), &s, &[], None, &mut rng), 3);
        // repetition penalty turns the order
        let s = Sampling { repeat_penalty: 1.5, last_n: 8, ..Sampling::greedy() };
        assert_eq!(sample(&mut lg.clone(), &s, &[1], None, &mut rng), 3);
    }

    #[test]
    fn temperature_spreads_choices() {
        let mut rng = Rng::new(7);
        let lg = vec![1.0f32, 1.0, 1.0, -50.0];
        let s = Sampling { temperature: 1.0, ..Sampling::greedy() };
        let mut seen = [0; 4];
        for _ in 0..3000 {
            seen[sample(&mut lg.clone(), &s, &[], None, &mut rng) as usize] += 1;
        }
        assert!(seen[..3].iter().all(|&c| c > 800) && seen[3] == 0, "{seen:?}");
    }
}
