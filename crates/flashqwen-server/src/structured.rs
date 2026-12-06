//! Structured output (`response_format` json_schema / json_object) with llguidance.
//!
//! The model's turn is `<think>` (in the prompt) reasoning `</think>` answer `<|im_end|>`. The constraint leaves the
//! reasoning free and applies to the answer only:
//! - Free (reasoning): anything but a tool call or the end of the turn (the answer must come);
//! - Answer (after `</think>`, or from the start when the reasoning is off): the tokens the JSON schema allows, and
//!   `<|im_end|>` once the JSON is complete.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use flashqwen_core::Tokenizer;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};

/// The schema a request asks for, or None for free text. Errors are the client's (400).
pub fn requested_schema(body: &Value) -> Result<Option<Value>> {
    let Some(rf) = body.get("response_format").filter(|v| !v.is_null()) else { return Ok(None) };
    match rf.get("type").and_then(Value::as_str) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({ "type": "object" }))),
        Some("json_schema") => {
            let schema = rf
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .ok_or_else(|| anyhow!("response_format json_schema needs json_schema.schema"))?;
            Ok(Some(schema.clone()))
        }
        Some(other) => Err(anyhow!("response_format type `{other}` is not supported (text, json_object, json_schema)")),
    }
}

/// Built once per server: the vocabulary as llguidance sees it.
pub struct Guidance {
    factory: ParserFactory,
    words: usize,
    think_end: u32,
    banned_free: [u32; 3],
    im_end: u32,
}

impl Guidance {
    pub fn new(tok: &Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_id(s).with_context(|| format!("token {s} missing"));
        let (think_end, tool, im_end, eot) = (id("</think>")?, id("<tool_call>")?, id("<|im_end|>")?, id("<|endoftext|>")?);
        let n_vocab = tok.n_vocab();
        let words: Vec<Vec<u8>> = (0..n_vocab as u32)
            .map(|t| {
                if tok.is_special(t) {
                    let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
                    w.extend(tok.token_bytes(t, true));
                    w
                } else {
                    tok.token_bytes(t, false)
                }
            })
            .collect();
        // `<|im_end|>` closes the answer: it is the end of sequence for the grammar
        let trie = TokTrie::from(&TokRxInfo::new(n_vocab as u32, im_end), &words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        Ok(Self { factory, words: n_vocab.div_ceil(32), think_end, banned_free: [tool, im_end, eot], im_end })
    }

    /// The constraint of one request; `thinking`: the turn starts in its reasoning.
    pub fn start(&self, schema: Value, thinking: bool) -> Result<Constrained> {
        let parser = self.factory.create_parser(TopLevelGrammar::from_json_schema(schema)).context("JSON schema not usable")?;
        let matcher = Matcher::new(Ok(parser));
        if let Some(e) = matcher.is_error().then(|| matcher.get_error().unwrap_or_default()) {
            return Err(anyhow!("JSON schema not usable: {e}"));
        }
        Ok(Constrained {
            matcher,
            answer: !thinking,
            words: self.words,
            think_end: self.think_end,
            banned_free: self.banned_free,
            im_end: self.im_end,
        })
    }
}

/// The constraint of one request.
pub struct Constrained {
    matcher: Matcher,
    /// past the reasoning
    answer: bool,
    words: usize,
    think_end: u32,
    banned_free: [u32; 3],
    im_end: u32,
}

impl Constrained {
    /// The allowed tokens for the next step (one bit per token).
    pub fn mask(&mut self) -> Result<Option<Vec<u32>>> {
        if !self.answer {
            let mut bits = vec![u32::MAX; self.words];
            for t in self.banned_free {
                bits[(t / 32) as usize] &= !(1 << (t % 32));
            }
            return Ok(Some(bits));
        }
        if self.matcher.is_stopped() {
            let mut bits = vec![0u32; self.words];
            bits[(self.im_end / 32) as usize] |= 1 << (self.im_end % 32);
            return Ok(Some(bits));
        }
        let m = self.matcher.compute_mask_or_eos().map_err(|e| anyhow!("structured output: {e}"))?;
        let mut bits = m.as_slice().to_vec();
        bits.resize(self.words, 0);
        Ok(Some(bits))
    }

    /// Follows the generated (or forced) token.
    pub fn push(&mut self, t: u32) -> Result<()> {
        if !self.answer {
            self.answer = t == self.think_end;
        } else if t != self.im_end {
            self.matcher.consume_token(t).map_err(|e| anyhow!("structured output: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::requested_schema;
    use serde_json::json;

    #[test]
    fn response_formats() {
        assert!(requested_schema(&json!({})).unwrap().is_none());
        assert!(requested_schema(&json!({"response_format": {"type": "text"}})).unwrap().is_none());
        assert_eq!(requested_schema(&json!({"response_format": {"type": "json_object"}})).unwrap(), Some(json!({"type": "object"})));
        let schema = json!({"type": "object", "properties": {"a": {"type": "number"}}, "required": ["a"]});
        let body = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": true, "schema": schema}}});
        assert_eq!(requested_schema(&body).unwrap(), Some(schema));
        assert!(requested_schema(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "r"}}})).is_err());
        assert!(requested_schema(&json!({"response_format": {"type": "grammar"}})).is_err());
    }
}
