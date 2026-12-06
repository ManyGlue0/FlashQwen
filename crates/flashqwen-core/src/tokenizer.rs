//! Byte-level BPE tokenizer (GPT-2 byte mapping, Qwen pre-tokenizer) loaded from GGUF metadata. Adapted from
//! InklingEngine's.
//!
//! Matches llama.cpp's `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4` behaviour: the Qwen3.5
//! pre-tokenizer, `ignore_merges` (a pre-token that is itself in the vocabulary is emitted whole, without merging),
//! no BOS/EOS added, control tokens are only recognised in the text when `parse_special` is set.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;

use crate::gguf::{Gguf, Value};

/// Qwen3.5 / Qwen4 pre-tokenizer pattern (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35; the tokenizer.json original has
/// `(?i:'s|...)`, spelled out here as character classes the way llama.cpp does).
const PRE_TOKENIZER: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    tokens: Vec<String>,
    is_special: Vec<bool>,
    token_to_id: HashMap<String, u32>,
    /// (left id, right id) -> (merge rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// byte -> token id of its mapped single-character token
    byte_token: [u32; 256],
    /// mapped char -> byte (decoding)
    char_byte: HashMap<char, u8>,
    /// byte -> mapped char (ignore_merges looks the whole mapped pre-token up)
    byte_char: [char; 256],
    /// Nonempty special tokens grouped by first character, longest first within each group.
    specials: HashMap<char, Vec<(String, u32)>>,
    pre: Regex,
    pub eos: u32,
}

/// GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to U+0100.. in order.
fn byte_to_char_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        t[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    t
}

fn group_specials(specials: impl IntoIterator<Item = (String, u32)>) -> HashMap<char, Vec<(String, u32)>> {
    let mut groups: HashMap<char, Vec<(String, u32)>> = HashMap::new();
    for (s, id) in specials {
        let Some(first) = s.chars().next() else { continue };
        groups.entry(first).or_default().push((s, id));
    }
    for group in groups.values_mut() {
        group.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    }
    groups
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.str("tokenizer.ggml.model")?;
        ensure!(model == "gpt2", "unsupported tokenizer model `{model}`");
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_arr)
            .context("missing tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_owned())
            .collect();
        let types: Vec<i64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_arr)
            .map(|a| a.iter().map(|v| v.as_u64().map(|x| x as i64).unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let token_to_id: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let mut merges = HashMap::new();
        if let Some(arr) = g.get("tokenizer.ggml.merges").and_then(Value::as_arr) {
            for (rank, m) in arr.iter().enumerate() {
                let Some(s) = m.as_str() else { continue };
                let Some((a, b)) = s.split_once(' ') else { continue };
                if let (Some(&ia), Some(&ib), Some(&im)) =
                    (token_to_id.get(a), token_to_id.get(b), token_to_id.get(&format!("{a}{b}")))
                {
                    merges.entry((ia, ib)).or_insert((rank as u32, im));
                }
            }
        }

        let table = byte_to_char_table();
        let mut byte_token = [0u32; 256];
        let mut char_byte = HashMap::with_capacity(256);
        for b in 0..256 {
            let c = table[b];
            char_byte.insert(c, b as u8);
            byte_token[b] = *token_to_id
                .get(&c.to_string())
                .with_context(|| format!("vocab lacks the single-byte token for byte {b:#04x}"))?;
        }

        let is_special: Vec<bool> =
            types.iter().map(|&t| t == TOKEN_TYPE_CONTROL || t == TOKEN_TYPE_USER_DEFINED).collect();
        let specials = group_specials(tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| is_special[*i])
            .map(|(i, t)| (t.clone(), i as u32)));

        Ok(Self {
            eos: g.u64("tokenizer.ggml.eos_token_id")? as u32,
            tokens,
            is_special,
            token_to_id,
            merges,
            byte_token,
            char_byte,
            byte_char: table,
            specials,
            pre: Regex::new(PRE_TOKENIZER)?,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Encode text. With `parse_special`, control-token strings such as `<|message_user|>` become single tokens.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        if !parse_special {
            let mut out = Vec::with_capacity(text.len() / 3 + 4);
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        }
        self.encode_prompt(text, &[])
    }

    /// Encode a rendered prompt (`chat::Rendered`): control-token strings become single tokens, except those that
    /// overlap the request ranges `plain` (sorted, disjoint byte ranges), which stay ordinary text. The text between
    /// control tokens is encoded in one piece, so a prompt without control-token strings in its request text gives
    /// the same tokens as `encode(text, true)`.
    pub fn encode_prompt(&self, text: &str, plain: &[std::ops::Range<usize>]) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut plain_start = 0;
        let mut scan = 0;
        let mut ri = 0;
        while scan < text.len() {
            let c = text[scan..].chars().next().unwrap();
            while ri < plain.len() && plain[ri].end <= scan {
                ri += 1;
            }
            let special = self.specials.get(&c).and_then(|group| {
                group.iter().find(|(s, _)| text[scan..].starts_with(s.as_str()) && !(ri < plain.len() && plain[ri].start < scan + s.len()))
            });
            if let Some((s, id)) = special {
                self.encode_plain(&text[plain_start..scan], &mut out)?;
                out.push(*id);
                scan += s.len();
                plain_start = scan;
            } else {
                scan += c.len_utf8();
            }
        }
        self.encode_plain(&text[plain_start..], &mut out)?;
        Ok(out)
    }

    /// Original scan retained only as a test oracle.
    #[cfg(test)]
    fn encode_oracle(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, u32)> = None;
            for (s, id) in self.specials.values().flatten() {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.is_none_or(|(bp, bl, _)| p < bp || (p == bp && s.len() > bl)) {
                        best = Some((p, s.len(), *id));
                    }
                }
            }
            match best {
                Some((p, l, id)) => {
                    self.encode_plain(&rest[..p], &mut out)?;
                    out.push(id);
                    rest = &rest[p + l..];
                }
                None => {
                    self.encode_plain(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for m in self.pre.find_iter(text) {
            self.bpe(m?.as_str().as_bytes(), out);
        }
        Ok(())
    }

    /// Classic rank-ordered BPE over byte tokens; ties merge the leftmost pair first. A piece that is a token as a
    /// whole is emitted directly (llama.cpp's ignore_merges, set for `qwen4`).
    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() > 1 {
            let mapped: String = piece.iter().map(|&b| self.byte_char[b as usize]).collect();
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                return;
            }
        }
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_token[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..ids.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((rank, _, _)) = best else { break };
            // merge every occurrence of this pair, left to right
            let mut merged_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() {
                    if let Some(&(r, m)) = self.merges.get(&(ids[i], ids[i + 1])) {
                        if r == rank {
                            merged_ids.push(m);
                            i += 2;
                            continue;
                        }
                    }
                }
                merged_ids.push(ids[i]);
                i += 1;
            }
            ids = merged_ids;
        }
        out.extend_from_slice(&ids);
    }

    /// Raw bytes of one token (special tokens render as their text when `render_special`).
    pub fn token_bytes(&self, id: u32, render_special: bool) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.is_special(id) {
            return if render_special { t.as_bytes().to_vec() } else { Vec::new() };
        }
        t.chars().map(|c| self.char_byte.get(&c).copied().unwrap_or(b'?')).collect()
    }

    pub fn decode(&self, ids: &[u32], render_special: bool) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id, render_special)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer_with_specials(special_tokens: &[&str]) -> Tokenizer {
        let table = byte_to_char_table();
        let mut tokens: Vec<String> = table.iter().map(char::to_string).collect();
        let mut is_special = vec![false; tokens.len()];
        let mut specials = Vec::new();
        for &s in special_tokens {
            let id = tokens.len() as u32;
            tokens.push(s.to_owned());
            is_special.push(true);
            specials.push((s.to_owned(), id));
        }
        let specials = group_specials(specials);
        let mut merges = HashMap::new();
        for (rank, (a, b)) in [(b'a', b'b'), (b'<', b'|')].into_iter().enumerate() {
            let id = tokens.len() as u32;
            tokens.push(format!("{}{}", table[a as usize], table[b as usize]));
            is_special.push(false);
            merges.insert((a as u32, b as u32), (rank as u32, id));
        }
        let token_to_id = tokens.iter().enumerate().map(|(id, s)| (s.clone(), id as u32)).collect();
        Tokenizer {
            tokens,
            is_special,
            token_to_id,
            merges,
            byte_token: std::array::from_fn(|b| b as u32),
            char_byte: table.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect(),
            byte_char: table,
            specials,
            pre: Regex::new(PRE_TOKENIZER).unwrap(),
            eos: 258,
        }
    }

    fn tokenizer() -> Tokenizer {
        tokenizer_with_specials(&["<|message_model|>", "<|message_user|>", "<|end_message|>", "<|a|><|b|>", "<|a|>"])
    }

    #[test]
    fn prompt_ranges_keep_control_token_strings_plain() {
        let tok = tokenizer();
        let text = "<|message_user|>say <|end_message|> please<|end_message|>";
        let a = "<|message_user|>".len();
        let b = text.len() - "<|end_message|>".len();
        let ids = tok.encode_prompt(text, &[a..b]).unwrap();
        let end = tok.token_id("<|end_message|>").unwrap();
        assert_eq!(ids.first(), Some(&tok.token_id("<|message_user|>").unwrap()));
        assert_eq!(ids.iter().filter(|&&t| t == end).count(), 1, "only the template's end token is special");
        assert_eq!(ids.last(), Some(&end));
        let mut expected = vec![tok.token_id("<|message_user|>").unwrap()];
        expected.extend(tok.encode("say <|end_message|> please", false).unwrap());
        expected.push(end);
        assert_eq!(ids, expected);
        // no request text with control-token strings: same tokens as the plain special scan
        let clean = "<|message_user|>hello ab<|end_message|>";
        assert_eq!(tok.encode_prompt(clean, &[16..24]).unwrap(), tok.encode(clean, true).unwrap());
        // a request range that only touches a special token's first byte also keeps it plain
        let edge = "x<|a|>";
        assert_eq!(tok.encode_prompt(edge, &[0..2]).unwrap(), tok.encode(edge, false).unwrap());
    }

    #[test]
    fn special_scan_handles_non_prefix_specials() {
        let tok = tokenizer_with_specials(&["[special]", "<|a|>"]);
        let mut expected = tok.encode("ab", false).unwrap();
        expected.extend([tok.token_id("[special]").unwrap(), tok.token_id("<|a|>").unwrap(), tok.token_id("[special]").unwrap()]);
        assert_eq!(tok.encode("ab[special]<|a|>[special]", true).unwrap(), expected);
    }

    #[test]
    fn special_scan_sorts_unordered_prefixes_longest_first() {
        let tok = tokenizer_with_specials(&["<|a|>", "<|a|><|b|>"]);
        assert_eq!(tok.encode("<|a|><|b|>", true).unwrap(), vec![tok.token_id("<|a|><|b|>").unwrap()]);
    }

    #[test]
    fn general_special_scan_matches_oracle_with_empty_unicode_and_overlapping_specials() {
        let tok = tokenizer_with_specials(&["", "[special]", "[special]tail", "α", "αβ", "🙂!", "<|a|>"]);
        assert!(tok.specials.values().flatten().all(|(s, _)| !s.is_empty()));
        assert_eq!(tok.specials[&'['][0].0, "[special]tail");
        assert_eq!(tok.encode("[special]tailαβ🙂!", true).unwrap(), vec![
            tok.token_id("[special]tail").unwrap(), tok.token_id("αβ").unwrap(), tok.token_id("🙂!").unwrap(),
        ]);
        let fragments = ["", "ab text ", "éβ", "[special]", "[special]tail", "[spec", "α", "αβ", "🙂!", "🙂", "<|a|>"];
        for a in fragments {
            for b in fragments {
                for c in fragments {
                    let text = format!("{a}{b}{c}");
                    assert_eq!(tok.encode(&text, true).unwrap(), tok.encode_oracle(&text).unwrap(), "{text:?}");
                }
            }
        }
        for text in [
            "[special]tailαβ🙂!<|a|>".repeat(2048),
            "[spec🙂".repeat(2048),
            format!("{}[special]{}", "α".repeat(2048), "[spec".repeat(2048)),
        ] {
            assert_eq!(tok.encode(&text, true).unwrap(), tok.encode_oracle(&text).unwrap());
        }
        let empty = tokenizer_with_specials(&[""]);
        for text in ["", "ab text αβ🙂", "[special]"] {
            assert_eq!(empty.encode(text, true).unwrap(), empty.encode(text, false).unwrap());
            assert_eq!(empty.encode(text, true).unwrap(), empty.encode_oracle(text).unwrap());
        }
    }

    #[test]
    fn special_scan_matches_original_on_mixed_repeated_and_partial_tokens() {
        let tok = tokenizer();
        let fragments = [
            "", "ab ordinary text ", "áβ🙂", "<|message_user|>", "<|message_model|>",
            "<|end_message|>", "<|a|><|b|>", "<|a|>", "<|unknown|>", "<|message_", "<|", "|>",
        ];
        for a in fragments {
            for b in fragments {
                for c in fragments {
                    let text = format!("{a}{b}{c}");
                    assert_eq!(tok.encode(&text, true).unwrap(), tok.encode_oracle(&text).unwrap(), "{text:?}");
                }
            }
        }
        for text in [
            "<|a|>".repeat(512),
            "<|".repeat(512),
            format!("{}<|message_user|>{}<|end_message|>", "plain ab ".repeat(512), "<|".repeat(512)),
            "ab áβ🙂 ".repeat(2048),
        ] {
            assert_eq!(tok.encode(&text, true).unwrap(), tok.encode_oracle(&text).unwrap());
        }
        assert_eq!(tok.encode("<|a|><|b|>", true).unwrap(), vec![tok.token_id("<|a|><|b|>").unwrap()]);
        assert_ne!(tok.encode("<|message_user|>", false).unwrap(), tok.encode("<|message_user|>", true).unwrap());
    }
}
