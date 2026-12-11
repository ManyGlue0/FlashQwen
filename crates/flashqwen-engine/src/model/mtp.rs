//! The MTP head: one more QSA block that, from the trunk's residual at position p and the token at p + 1, predicts
//! the token at p + 2. Its own residual and the drafted token feed the next draft step.

use anyhow::{Result, ensure};
use flashqwen_cuda::Arg;

use super::{AMAX_BLOCKS, Engine, LayerState, Pending};

/// The drafts' vocabulary while the text keeps to it: the first tokens of the vocabulary, the common ones (English,
/// code). Drafting over all 248K rows costs as much as a fifth of the verify pass; a text that uses tokens past
/// these (Chinese, ...) switches back to the whole vocabulary.
const DRAFT_VOCAB: usize = 100_000;
/// The drafts use the small vocabulary while the recent share of tokens past it (an average over about 64
/// tokens) stays under this: a draft of such a token is lost, which costs more than the smaller output saves
/// (~7% of a pass) once it is a few percent of the tokens.
const DRAFT_VOCAB_MISS: f32 = 0.03;

/// The running share of tokens past DRAFT_VOCAB, updated by token `t`.
fn high_share(share: f32, t: u32) -> f32 {
    share + ((t as usize >= DRAFT_VOCAB) as u32 as f32 - share) / 64.0
}
use crate::ops;

impl Engine {
    /// The output rows the drafts choose from: the first DRAFT_VOCAB tokens while the text keeps to them
    /// (`draft_small`), else all (FLASHQWEN_DRAFT_VOCAB=N: always the first N).
    pub(super) fn draft_out(&self) -> crate::ops::Mat {
        let n = match std::env::var("FLASHQWEN_DRAFT_VOCAB").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(n) => n,
            None if self.draft_small.get() => DRAFT_VOCAB,
            None => self.cfg.n_vocab,
        };
        crate::ops::Mat { n: n.clamp(1, self.cfg.n_vocab), ..self.output }
    }

    /// The graph key of a draft pass of `t` rows: the vocabulary it drafts from is part of the graph.
    fn draft_key(&self, t: usize) -> usize {
        t | (self.draft_out().n << 8)
    }

    /// Whether the MTP head is loaded (FLASHQWEN_DRAFT_N > 0 and the model has one).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// One draft step of the head: the residual H in sc.h (the trunk's after a step, or the head's own after the
    /// previous draft step) with the token in sc.tok at the position in sc.pos. Leaves the head's residual in sc.h,
    /// the draft logits in sc.dlogits and their argmax in sc.dnext.
    pub(super) fn mtp_step(&self) -> Result<()> {
        self.mtp_step_at(0, false)
    }

    /// mtp_step with the draft in dnext[i]; with `chain` also in sc.tok and sc.pos advanced: the next step's input.
    fn mtp_step_at(&self, i: usize, chain: bool) -> Result<()> {
        let m = self.mtp.as_ref().expect("the MTP head");
        let c = &self.cfg;
        let s = &self.sc;
        let d = c.n_embd;
        self.gpu.set_tag("mtp/");
        ops::gather_rows(&self.gpu, &self.embd, s.tok.ptr, 1, s.x.ptr)?;
        self.launch("fq_mtp_in", (1, 1), 1024, &[(&s.x).into(), (&s.h).into(), Arg::Ptr(m.enorm), Arg::Ptr(m.hnorm), (&s.mtp_in).into(), Arg::I32(d as i32), Arg::I32(c.hc as i32), Arg::F32(c.rms_eps)])?;
        // h[s] = eh_proj . [en ; hn[s]]: the HC streams as HC rows of one product
        s.q8.quantize(&self.gpu, s.mtp_in.ptr, 2 * c.hc_dim())?;
        ops::mm_q(&self.gpu, &m.eh_proj, d, s.q8.xq.ptr, s.q8.xd.ptr, s.h.ptr, d, c.hc, None, None)?;
        let pend = self.layer(c.n_layer, Pending::None)?;
        self.gpu.set_tag("mtp/");
        self.hc_mix(&m.hc_head, pend)?;
        self.mv(&self.draft_out(), s.x.ptr, s.dlogits.ptr)?;
        self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.dlogits).into(), Arg::I32(self.draft_out().n as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
        let (tok, pos) = if chain { (s.tok.ptr, s.pos.ptr) } else { (0, 0) };
        self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), Arg::Ptr(s.dnext.at(i * 4)), Arg::Ptr(tok), Arg::Ptr(pos)])?;
        self.gpu.set_tag("");
        Ok(())
    }

    /// The whole draft of a speculative pass as one graph, with no stop on the CPU: the head's rows `rows` at
    /// positions q0.. (as mtp_draft), `n` drafts chained on the GPU, then the next verify pass's tokens (the last
    /// row, then the drafts) put in b.tok, and the head residual of the last row to mtp_h row 0. Then the first part
    /// of that verify pass is queued behind, at the last row's position, and the drafts are read here once the GPU
    /// has them; verify_tail finishes the pass.
    fn draft_chain(&mut self, rows: &[u32], q0: usize, n: usize) -> Result<Vec<u32>> {
        let t = rows.len();
        self.ensure_batch(t.max(n + 1))?;
        self.ensure_slots(n.max(1))?;
        self.staged = None;
        let b = self.batch.as_ref().unwrap();
        let ids: Vec<i32> = rows.iter().map(|&x| x as i32).collect();
        self.gpu.write(b.tok.ptr, flashqwen_cuda::as_bytes(&ids))?;
        self.gpu.write(b.pos.ptr, &(q0 as i32).to_le_bytes())?;
        b.pos0.set(q0);
        let (hptr, hdev) = (self.sc.drafts_host.ptr as *mut i32, self.sc.drafts_host.dev);
        // (no draft of the previous pass is still to land: its graph has finished)
        unsafe { std::ptr::write_volatile(hptr.add(15), 0) };
        let key = t | (self.draft_out().n << 8) | (n << 4);
        let hb = self.cfg.hc_dim() * 4;
        let pass = || -> Result<()> {
            let (s, b) = (&self.sc, self.batch.as_ref().unwrap());
            self.mtp_b_chain(t, true, true)?;
            // the chained steps at positions q0 + t ..
            self.launch("fq_add_i32", (1, 1), 32, &[(&b.pos).into(), Arg::I32(t as i32), (&s.pos).into()])?;
            let LayerState::Attn { kraw, .. } = &self.states[self.cfg.n_layer] else { unreachable!() };
            let (ring, save) = (kraw.ptr, self.mtp_ring.as_ref().unwrap());
            if n > 1 {
                self.gpu.copy(save.ptr, ring, save.bytes)?;
                for i in 1..n {
                    self.mtp_step_at(i, true)?;
                }
                self.gpu.copy(ring, save.ptr, save.bytes)?;
            }
            self.launch("fq_spec_toks", (1, 1), 32, &[(&b.tok).into(), Arg::I32(t as i32), (&s.dnext).into(), Arg::I32(n as i32), Arg::Ptr(hdev)])?;
            let h = self.mtp_h.as_ref().unwrap();
            self.gpu.copy(h.ptr, h.at((t - 1) * hb), hb)
        };
        b.short.set(true);
        let r = self.run_pass(super::prefill::Kind::Draft, key, &pass);
        self.batch.as_ref().unwrap().short.set(false);
        r?;
        // the verify pass's first part, while the drafts land
        self.verify_head(q0 + t - 1, n + 1)?;
        let flag = unsafe { hptr.add(15) as *const i32 };
        let t0 = std::time::Instant::now();
        while unsafe { std::ptr::read_volatile(flag) } == 0 {
            std::hint::spin_loop();
            if t0.elapsed().as_secs() >= 10 {
                // (a fault in the graph: the sync reports it)
                self.gpu.sync()?;
                ensure!(unsafe { std::ptr::read_volatile(flag) } != 0, "the drafts never landed");
            }
        }
        Ok((0..n).map(|i| unsafe { std::ptr::read_volatile(hptr.add(i)) } as u32).collect())
    }

    /// `n` greedy draft tokens after a token step (single steps only for now: the trunk's residual of the last
    /// position is still in sc.h), the first one following `first`, the token at the next position. The head's
    /// cache entries past the sequence are written; the next drafts overwrite them.
    pub fn draft_greedy(&mut self, first: u32, n: usize) -> Result<Vec<u32>> {
        ensure!(self.mtp.is_some(), "no MTP head loaded (--draft-n)");
        let mut out = Vec::with_capacity(n);
        let mut cur = first;
        let pos0 = self.tokens.len();
        ensure!(pos0 + n <= self.max_ctx, "context full");
        self.staged = None;
        for i in 0..n {
            self.gpu.write(self.sc.tok.ptr, &(cur as i32).to_le_bytes())?;
            self.gpu.write(self.sc.pos.ptr, &((pos0 + i) as i32).to_le_bytes())?;
            self.mtp_step()?;
            cur = self.gpu.read::<i32>(self.sc.dnext.ptr, 1)?[0] as u32;
            out.push(cur);
        }
        Ok(out)
    }

    /// Whether generation goes through the speculative loop: the head loaded and the batched path available.
    pub(super) fn spec_ok(&self) -> bool {
        self.mtp.is_some() && self.draft_n > 0 && self.batch_ok()
    }

    /// `n` drafts after the head's rows `toks` at positions q0.. (residuals in mtp_h rows 0..): the first from the
    /// rows' pass, the others chained single steps on the head's own residual. The chained steps' indexer key ring
    /// entries are put back afterwards (their positions get real rows later; the ring still holds keys of the
    /// block being filled).
    fn mtp_draft(&mut self, toks: &[u32], q0: usize, n: usize) -> Result<Vec<u32>> {
        // the engram rows of the next verify pass's tokens are gathered while the GPU drafts: the last token here
        // (at position p) during the rows' pass, each draft during the next draft step
        let p = q0 + toks.len() - 1;
        let dnext = |eng: &Engine| -> Result<u32> { Ok(eng.gpu.read::<i32>(eng.sc.dnext.ptr, 1)?[0] as u32) };
        let mut ctx: Vec<u32> = self.tokens[..p.min(self.tokens.len())].iter().rev().take(2).rev().copied().collect();
        let key = self.draft_key(toks.len());
        self.mtp_rows(toks, q0, key)?;
        self.engram_prepare(p, &ctx, toks[toks.len() - 1])?;
        ctx.push(toks[toks.len() - 1]);
        let mut d = vec![dnext(self)?];
        if n > 1 {
            let LayerState::Attn { kraw, .. } = &self.states[self.cfg.n_layer] else { unreachable!() };
            let (ring, save) = (kraw.ptr, self.mtp_ring.as_ref().unwrap());
            self.gpu.copy(save.ptr, ring, save.bytes)?;
            for i in 1..n {
                if p + i + 1 > self.max_ctx {
                    break;
                }
                self.gpu.write(self.sc.tok.ptr, &(d[i - 1] as i32).to_le_bytes())?;
                self.gpu.write(self.sc.pos.ptr, &((p + i) as i32).to_le_bytes())?;
                self.run_pass(super::prefill::Kind::MtpStep, self.draft_key(1), &|| self.mtp_step())?;
                self.engram_prepare(p + i, &ctx, d[i - 1])?;
                ctx.push(d[i - 1]);
                d.push(dnext(self)?);
            }
            self.gpu.copy(ring, save.ptr, save.bytes)?;
            self.staged = None;
        }
        self.engram_prepare(p + d.len(), &ctx, d[d.len() - 1])?;
        Ok(d)
    }

    /// Greedy generation with MTP drafts after the first token `first` (already sampled, not yet run): each pass
    /// runs the next token and its drafts through the trunk at once and keeps the drafts the trunk agrees with.
    /// Tokens go to `out` and `on_token` as in `generate`; the processed tokens end with the one before the last
    /// emitted.
    /// With `samp` (not greedy) the drafts are taken by speculative sampling (verify_sampled): the tokens follow the
    /// sampling rules as if drawn one by one.
    pub(super) fn spec_greedy(
        &mut self,
        first: u32,
        max_new: usize,
        samp: Option<&super::generate::Sampling>,
        out: &mut Vec<u32>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()> {
        let n = self.draft_n;
        let hb = self.cfg.hc_dim() * 4;
        out.push(first);
        if !on_token(first) || out.len() >= max_new {
            return Ok(());
        }
        let mut x = first;
        // the share of tokens past the drafts' small vocabulary, from the prompt's last 256 tokens (the chat
        // template's special tokens aside) on
        let mut share = DRAFT_VOCAB_MISS;
        for &t in self.tokens.iter().rev().take(256).rev().filter(|&&t| (t as usize) < self.cfg.n_vocab.saturating_sub(1024)) {
            share = high_share(share, t);
        }
        self.draft_small.set(share < DRAFT_VOCAB_MISS);
        // FLASHQWEN_SPEC_RERUN=1: roll back by snapshot and re-run instead of the verify pass's state slots
        let check = std::env::var("FLASHQWEN_SPEC_CHECK").is_ok_and(|v| v == "1");
        let rollback_by_rerun = check || std::env::var("FLASHQWEN_SPEC_RERUN").is_ok_and(|v| v == "1");
        // the drafts chained on the GPU and the verify pass queued behind them (draft_chain), when the pass takes all
        // n drafts (room in the context and in max_new) (FLASHQWEN_SPEC_HOST=1: drafts step by step)
        let chain_ok = !rollback_by_rerun && self.verify_split_ok() && !std::env::var("FLASHQWEN_SPEC_HOST").is_ok_and(|v| v == "1");
        let chain_fits = |eng: &Engine, p: usize, emitted: usize| chain_ok && p + n + 1 <= eng.max_ctx && n <= max_new.saturating_sub(emitted);
        // the verify pass's first part already queued by draft_chain
        let mut queued = chain_fits(self, self.tokens.len(), out.len());
        let mut d = if queued { self.draft_chain(&[x], self.tokens.len(), n)? } else { self.mtp_draft(&[x], self.tokens.len(), n)? };
        // FLASHQWEN_SPEC_TIMES=1: wall time of each part of a pass (synchronized), printed at the end
        let timing = std::env::var("FLASHQWEN_SPEC_TIMES").is_ok_and(|v| v == "1");
        let mut tm = [0.0f64; 4];
        let mut mark = std::time::Instant::now();
        let mut lap = |eng: &Engine, i: usize| -> Result<()> {
            if timing {
                eng.gpu.sync()?;
                tm[i] += mark.elapsed().as_secs_f64() * 1e3;
                mark = std::time::Instant::now();
            }
            Ok(())
        };
        loop {
            let pos0 = self.tokens.len();
            if pos0 + 1 >= self.max_ctx {
                break;
            }
            // drafts that fit in the context and the tokens still wanted
            d.truncate((self.max_ctx - pos0 - 1).min(max_new - out.len()));
            let mut chunk = vec![x];
            chunk.extend_from_slice(&d);
            let mut snap = self.vsnap.take();
            lap(self, 3)?;
            if rollback_by_rerun {
                self.save_state(&mut snap, false)?;
            }
            lap(self, 0)?;
            let (k, after) = match samp {
                None => {
                    let g = if std::mem::take(&mut queued) { self.verify_tail(&chunk)? } else { self.verify_greedy(&chunk)? };
                    let k = d.iter().zip(&g).take_while(|(a, b)| a == b).count();
                    (k, g[k])
                }
                Some(s) if std::mem::take(&mut queued) => {
                    self.verify_tail_launch(&chunk)?;
                    self.sample_verified(pos0, &chunk, s)?
                }
                Some(s) => self.verify_sampled(&chunk, s)?,
            };
            lap(self, 1)?;
            self.spec.passes += 1;
            self.spec.drafted += d.len() as u64;
            self.spec.accepted += k as u64;
            // emit the accepted drafts and the trunk's token after them
            let mut fed = 0;
            let mut stop = false;
            for i in 0..=k {
                let t = if i < k { d[i] } else { after };
                share = high_share(share, t);
                out.push(t);
                fed += 1;
                if !on_token(t) || out.len() >= max_new {
                    stop = true;
                    break;
                }
            }
            // the trunk has run the whole chunk: back to the state after the tokens kept (all but the last emitted)
            if fed < chunk.len() {
                if check {
                    // (debug) the slots' state against the re-run's, per buffer: worst |a - b| / max |b|
                    self.keep_verified(pos0, fed)?;
                    let bufs = self.state_bufs(false);
                    let a: Vec<Vec<f32>> = bufs.iter().map(|&(p, n)| self.gpu.read_f32(p, n / 4)).collect::<Result<_>>()?;
                    self.load_state(snap.as_ref().unwrap())?;
                    self.rerun(&chunk[..fed])?;
                    let mut worst = (0.0f32, 0);
                    for (i, (&(p, n), a)) in bufs.iter().zip(&a).enumerate().take(bufs.len() - 2) {
                        let b = self.gpu.read_f32(p, n / 4)?;
                        let m = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                        let d = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / m;
                        if d > worst.0 {
                            worst = (d, i);
                        }
                    }
                    eprintln!("rollback to {fed} of {}: worst relative difference {:.2e} (buffer {})", chunk.len(), worst.0, worst.1);
                } else if rollback_by_rerun {
                    self.load_state(snap.as_ref().unwrap())?;
                    self.rerun(&chunk[..fed])?;
                } else {
                    self.keep_verified(pos0, fed)?;
                }
            }
            lap(self, 2)?;
            self.vsnap = snap;
            if stop || self.tokens.len() + 1 >= self.max_ctx {
                // the last kept token's residual waits for the next pass (as after a prefill)
                let h = self.mtp_h.as_ref().unwrap();
                self.gpu.copy(h.ptr, h.at((fed - 1) * hb), hb)?;
                break;
            }
            self.draft_small.set(share < DRAFT_VOCAB_MISS);
            x = after;
            let mut rows = d[..k].to_vec();
            rows.push(x);
            queued = chain_fits(self, self.tokens.len(), out.len());
            if queued {
                d = self.draft_chain(&rows, pos0 + 1, n)?;
            } else {
                d = self.mtp_draft(&rows, pos0 + 1, n)?;
                let h = self.mtp_h.as_ref().unwrap();
                self.gpu.copy(h.ptr, h.at(k * hb), hb)?;
            }
        }
        if timing {
            let p = self.spec.passes.max(1) as f64;
            eprintln!("per pass: snapshot {:.2} ms, verify {:.2} ms (queuing {:.2}, engram rows {:.2}), rollback {:.2} ms, drafts {:.2} ms", tm[0] / p, tm[1] / p, self.enqueue_ms.get() / p, self.engram_ms.get() / p, tm[2] / p, tm[3] / p);
        }
        Ok(())
    }

    /// Greedy decoding after a prefill: up to `max_new` tokens from `first` (the prefill's greedy token), through
    /// the speculative loop when the head is loaded. Returns the tokens.
    pub fn decode_greedy(&mut self, first: u32, max_new: usize) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        if self.spec_ok() {
            self.spec_greedy(first, max_new, None, &mut out, &mut |_| true)?;
            return Ok(out);
        }
        let mut next = first;
        while out.len() < max_new {
            out.push(next);
            if out.len() >= max_new || self.tokens.len() >= self.max_ctx {
                break;
            }
            next = self.step_greedy(next)?;
        }
        Ok(out)
    }
}
