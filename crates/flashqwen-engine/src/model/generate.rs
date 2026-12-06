//! Generation: sampling, the prompt cache, and the decode loop the server drives.
//!
//! Prompt cache: the device state after a prompt is the KV cache (positions only ever appended, so a prefix of it
//! stays valid) plus small recurrent states (DeltaNet conv and state, the PLE state, the indexer's ring of raw keys)
//! that cannot be rewound. A new prompt that extends the tokens processed continues from them; one that shares only a
//! shorter prefix restores the snapshot of those recurrent states taken after the previous prompt (`begin` with
//! `snapshot`) when it is a prefix of the new one: the usual case in a chat, where the previous answer comes back
//! rendered a little differently from how it was generated (reasoning trimmed or dropped).

use anyhow::{Result, ensure};
use flashqwen_cuda::DevBuf;

use super::{Engine, LayerState};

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

    fn penalized(&self) -> bool {
        self.last_n > 0 && (self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0)
    }

    /// Plain argmax: the GPU computes it with the logits, nothing is read back.
    fn is_greedy(&self) -> bool {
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
    let n = logits.len();
    if let Some(m) = mask {
        for (i, l) in logits.iter_mut().enumerate() {
            if m.get(i / 32).is_none_or(|w| w >> (i % 32) & 1 == 0) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if s.ban >= 0 && (s.ban as usize) < n {
        logits[s.ban as usize] = f32::NEG_INFINITY;
    }
    if s.penalized() {
        let window = &history[history.len().saturating_sub(s.last_n as usize)..];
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
    let argmax = || logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &l)| if l > b.1 { (i, l) } else { b });
    let (best, m) = argmax();
    if s.temperature <= 0.0 || m == f32::NEG_INFINITY {
        return best as u32;
    }
    // candidates: tokens within e^-30 of the best at temperature max(1, T) (the rest has no mass that counts)
    let cut = m - 30.0 * s.temperature.max(1.0);
    let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().filter(|&(_, &l)| l >= cut).map(|(i, &l)| (i as u32, l)).collect();
    let desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
    if s.top_k > 0 && cand.len() > s.top_k as usize {
        cand.select_nth_unstable_by(s.top_k as usize - 1, desc);
        cand.truncate(s.top_k as usize);
    }
    cand.sort_unstable_by(desc);
    // top-p and min-p on the untempered distribution
    let probs: Vec<f64> = {
        let e: Vec<f64> = cand.iter().map(|&(_, l)| ((l - m) as f64).exp()).collect();
        let z: f64 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect()
    };
    let mut keep = cand.len();
    if s.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if acc >= s.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    if s.min_p > 0.0 {
        let floor = probs[0] * s.min_p as f64;
        keep = keep.min(probs.iter().take_while(|&&p| p >= floor).count().max(1));
    }
    cand.truncate(keep.max(1));
    let w: Vec<f64> = cand.iter().map(|&(_, l)| (((l - m) / s.temperature) as f64).exp()).collect();
    let mut r = rng.next_f64() * w.iter().sum::<f64>();
    for (i, x) in w.iter().enumerate() {
        r -= x;
        if r < 0.0 {
            return cand[i].0;
        }
    }
    cand[cand.len() - 1].0
}

/// Copies of the recurrent device state after `tokens`.
pub(crate) struct Snapshot {
    tokens: Vec<u32>,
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
    fn state_bufs(&self) -> Vec<(u64, usize)> {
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
        v
    }

    /// Keep the recurrent state after the current tokens (one snapshot; the buffers are allocated once).
    pub fn snapshot(&mut self) -> Result<()> {
        let want = self.state_bufs();
        if self.snap.as_ref().is_none_or(|s| s.bufs.len() != want.len()) {
            let mut bufs = Vec::with_capacity(want.len());
            for &(src, bytes) in &want {
                bufs.push((src, self.gpu.alloc(bytes)?));
            }
            self.snap = Some(Snapshot { tokens: Vec::new(), bufs });
        }
        let snap = self.snap.as_mut().unwrap();
        for (src, copy) in &snap.bufs {
            self.gpu.copy(copy.ptr, *src, copy.bytes)?;
        }
        snap.tokens.clone_from(&self.tokens);
        Ok(())
    }

    /// Tokens of the snapshot (empty: none).
    pub fn snapshot_tokens(&self) -> &[u32] {
        self.snap.as_ref().map_or(&[], |s| &s.tokens)
    }

    /// Go back to the snapshot: the tokens are its tokens, the state is the state after them.
    fn restore(&mut self) -> Result<()> {
        let snap = self.snap.as_ref().expect("a snapshot");
        for (src, copy) in &snap.bufs {
            self.gpu.copy(*src, copy.ptr, copy.bytes)?;
        }
        self.tokens.clone_from(&snap.tokens);
        self.staged = None;
        Ok(())
    }

    /// Bring the device state to the end of `prompt`, reusing what it holds (see the module notes); the logits of
    /// its last token are then on the device. With `snapshot` the state after the prompt is kept for the next
    /// call. Returns the prompt tokens reused.
    pub fn begin(&mut self, prompt: &[u32], snapshot: bool) -> Result<usize> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() <= self.max_ctx, "prompt is {} tokens; the context is {}", prompt.len(), self.max_ctx);
        let p = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let snap = self.snapshot_tokens().len();
        let reused = if p == self.tokens.len() && p > 0 {
            p
        } else if snap > 0 && prompt.starts_with(self.snapshot_tokens()) {
            // (a reset forgets the snapshot: its KV cache positions may have been overwritten since)
            self.restore()?;
            snap
        } else {
            self.reset()?;
            0
        };
        if reused < prompt.len() {
            self.prefill(&prompt[reused..])?;
        }
        if snapshot && self.snapshot_tokens() != prompt {
            self.snapshot()?;
        }
        Ok(reused)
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
        let mut pick = |eng: &Engine, logits: Option<Vec<f32>>| -> Result<u32> {
            let mut lg = match logits {
                Some(l) => l,
                None => eng.logits()?,
            };
            let m = mask.as_mut().and_then(|f| f());
            Ok(sample(&mut lg, s, &eng.tokens, m.as_deref(), &mut rng))
        };
        let mut next = if greedy { self.gpu.read::<i32>(self.sc.next.ptr, 1)?[0] as u32 } else { pick(self, None)? };
        loop {
            out.push(next);
            if !on_token(next) || out.len() >= max_new || self.tokens.len() >= self.max_ctx {
                break;
            }
            next = if greedy {
                self.step_greedy(next)?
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
