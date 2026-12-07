//! The MTP head: one more QSA block that, from the trunk's residual at position p and the token at p + 1, predicts
//! the token at p + 2. Its own residual and the drafted token feed the next draft step.

use anyhow::{Result, ensure};
use flashqwen_cuda::Arg;

use super::{AMAX_BLOCKS, Engine, Pending};
use crate::ops;

impl Engine {
    /// Whether the MTP head is loaded (FLASHQWEN_DRAFT_N > 0 and the model has one).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// One draft step of the head: the residual H in sc.h (the trunk's after a step, or the head's own after the
    /// previous draft step) with the token in sc.tok at the position in sc.pos. Leaves the head's residual in sc.h,
    /// the draft logits in sc.dlogits and their argmax in sc.dnext.
    fn mtp_step(&self) -> Result<()> {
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
        self.mv(&self.output, s.x.ptr, s.dlogits.ptr)?;
        self.launch("fq_argmax_part", (AMAX_BLOCKS as u32, 1), 256, &[(&s.dlogits).into(), Arg::I32(c.n_vocab as i32), (&s.amax_v).into(), (&s.amax_i).into()])?;
        self.launch("fq_argmax_final", (1, 1), 128, &[(&s.amax_v).into(), (&s.amax_i).into(), Arg::I32(AMAX_BLOCKS as i32), (&s.dnext).into(), Arg::Ptr(0), Arg::Ptr(0)])?;
        self.gpu.set_tag("");
        Ok(())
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
}
