//! Pure-Rust Qwen2/Qwen3 Byte-Level BPE tokenizer (`tokenizer.json`).
//! Loads HuggingFace `tokenizer.json` directly with zero external regex crates.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

#[derive(Debug)]
pub struct TokenizerError(pub String);

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        Self(format!("invalid tokenizer.json: {e}"))
    }
}

/// Pure-Rust Byte-Level BPE tokenizer compatible with Qwen2 / Qwen3 / Qwen3-VL `tokenizer.json`.
pub struct BpeTokenizer {
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (u32, u32)>,
    added_tokens: Vec<(String, u32)>,
    vocab_len: usize,
}

impl BpeTokenizer {
    /// Load a HuggingFace `tokenizer.json` file (byte-level BPE + added tokens).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let file = File::open(path.as_ref())?;
        let root: serde_json::Value = serde_json::from_reader(BufReader::new(file))?;
        Self::from_json(&root)
    }

    /// Parse from an already-loaded JSON value (useful for tests and embedded fixtures).
    pub fn from_json(root: &serde_json::Value) -> Result<Self, TokenizerError> {
        let model = root.get("model").ok_or_else(|| TokenizerError("missing model object".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| TokenizerError("missing model.vocab object".into()))?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| TokenizerError(format!("invalid vocab id for {tok:?}")))?;
            vocab.insert(tok.clone(), id);
        }

        let b2c = gpt2_byte_to_char();
        let mut byte_ids = [0u32; 256];
        let mut utf8_buf = [0u8; 4];
        for b in 0..=255u8 {
            let s = b2c[b as usize].encode_utf8(&mut utf8_buf);
            byte_ids[b as usize] =
                *vocab.get(s).ok_or_else(|| TokenizerError(format!("missing byte-level token {s:?} for byte {b}")))?;
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| TokenizerError("missing model.merges array".into()))?;

        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right) = if let Some(pair) = entry.as_array() {
                if pair.len() != 2 {
                    return Err(TokenizerError(format!("invalid merge array at rank {rank}")));
                }
                let a = pair[0].as_str().ok_or_else(|| TokenizerError(format!("invalid merge lhs at rank {rank}")))?;
                let b = pair[1].as_str().ok_or_else(|| TokenizerError(format!("invalid merge rhs at rank {rank}")))?;
                (a, b)
            } else if let Some(line) = entry.as_str() {
                line.split_once(' ').ok_or_else(|| TokenizerError(format!("invalid merge string at rank {rank}")))?
            } else {
                return Err(TokenizerError(format!("unsupported merge entry at rank {rank}")));
            };

            if let (Some(&lid), Some(&rid)) = (vocab.get(left), vocab.get(right)) {
                let mut merged = String::with_capacity(left.len() + right.len());
                merged.push_str(left);
                merged.push_str(right);
                if let Some(&mid) = vocab.get(&merged) {
                    let rank_u32 = u32::try_from(rank).map_err(|_| TokenizerError("merge rank overflow".into()))?;
                    merges.entry((lid, rid)).or_insert((rank_u32, mid));
                }
            }
        }

        let mut added_tokens = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let content = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| TokenizerError("added_token missing content".into()))?;
                let id = item
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| TokenizerError("added_token missing id".into()))?;
                added_tokens.push((content.to_owned(), id));
            }
        }
        // Longest match first so overlapping prefixes resolve deterministically.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let vocab_len = vocab.len().max(added_tokens.len());
        Ok(Self { byte_ids, merges, added_tokens, vocab_len })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_len
    }

    /// Encode text directly into Qwen token IDs without special wrapping tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        let mut pos = 0;
        let mut plain_start = 0;
        while pos < text.len() {
            let tail = &text[pos..];
            if let Some((tok, id)) =
                self.added_tokens.iter().find(|(pat, _)| !pat.is_empty() && tail.starts_with(pat.as_str()))
            {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(*id);
                pos += tok.len();
                plain_start = pos;
            } else {
                let ch_len = tail.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    fn encode_plain(&self, slice: &str, out: &mut Vec<u32>) {
        let mut work = Vec::with_capacity(64);
        let mut next = Vec::with_capacity(64);
        for chunk in qwen_pretokenize(slice) {
            work.clear();
            for &b in chunk.as_bytes() {
                work.push(self.byte_ids[b as usize]);
            }
            if work.len() <= 1 {
                out.extend_from_slice(&work);
                continue;
            }
            while work.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pair = (0u32, 0u32);
                let mut best_merged = 0u32;
                for w in work.windows(2) {
                    if let Some(&(rank, merged)) = self.merges.get(&(w[0], w[1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = (w[0], w[1]);
                            best_merged = merged;
                        }
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                next.clear();
                let mut i = 0;
                while i < work.len() {
                    if i + 1 < work.len() && work[i] == best_pair.0 && work[i + 1] == best_pair.1 {
                        next.push(best_merged);
                        i += 2;
                    } else {
                        next.push(work[i]);
                        i += 1;
                    }
                }
                std::mem::swap(&mut work, &mut next);
            }
            out.extend_from_slice(&work);
        }
    }
}

const fn gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut b = 0usize;
    let mut extra = 0u32;
    while b < 256 {
        let keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        let cp = if keep {
            b as u32
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        table[b] = char::from_u32(cp).unwrap();
        b += 1;
    }
    table
}

/// Deterministic Qwen2/Qwen3 pre-tokenizer matching:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn qwen_pretokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let len = next_qwen_chunk(&text[pos..]);
        chunks.push(&text[pos..pos + len]);
        pos += len;
    }
    chunks
}

fn next_qwen_chunk(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if bytes.first() == Some(&b'\'') {
        if bytes.len() >= 2 && matches!(bytes[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
            return 2;
        }
        if bytes.len() >= 3 {
            let two = [bytes[1].to_ascii_lowercase(), bytes[2].to_ascii_lowercase()];
            if matches!(&two, b"re" | b"ve" | b"ll") {
                return 3;
            }
        }
    }

    let mut chars = rest.char_indices();
    let (_, c0) = chars.next().expect("non-empty slice");

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if c0.is_alphabetic() {
        return consume_letters(rest, c0.len_utf8());
    }
    if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
        if let Some((idx1, c1)) = chars.next() {
            if c1.is_alphabetic() {
                return consume_letters(rest, idx1 + c1.len_utf8());
            }
        }
    }

    // 3. \p{N}
    if c0.is_numeric() {
        return c0.len_utf8();
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    let after_space = usize::from(c0 == ' ');
    let sym_tail = &rest[after_space..];
    let mut sym_len = 0;
    for (idx, c) in sym_tail.char_indices() {
        if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
            sym_len = idx + c.len_utf8();
        } else {
            break;
        }
    }
    if sym_len > 0 {
        let mut total = after_space + sym_len;
        for (idx, c) in rest[total..].char_indices() {
            if c == '\r' || c == '\n' {
                total = after_space + sym_len + idx + c.len_utf8();
            } else {
                break;
            }
        }
        return total;
    }

    // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut run_end = 0;
    let mut prev_end = 0;
    let mut last_nl_end = None;
    let mut ws_count = 0usize;
    for (idx, c) in rest.char_indices() {
        if !c.is_whitespace() {
            break;
        }
        prev_end = run_end;
        run_end = idx + c.len_utf8();
        ws_count += 1;
        if c == '\r' || c == '\n' {
            last_nl_end = Some(run_end);
        }
    }
    if let Some(nl_end) = last_nl_end {
        return nl_end;
    }
    if ws_count >= 1 {
        if run_end == rest.len() {
            return run_end;
        }
        if ws_count >= 2 {
            return prev_end;
        }
        return run_end;
    }

    c0.len_utf8()
}

fn consume_letters(rest: &str, start: usize) -> usize {
    let mut end = start;
    for (idx, c) in rest[start..].char_indices() {
        if c.is_alphabetic() {
            end = start + idx + c.len_utf8();
        } else {
            break;
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_tokenizer_json() -> serde_json::Value {
        let b2c = gpt2_byte_to_char();
        let mut vocab = serde_json::Map::new();
        let mut id = 0u64;
        for b in 0..=255u8 {
            vocab.insert(b2c[b as usize].to_string(), serde_json::json!(id));
            id += 1;
        }
        for tok in
            ["Ġh", "Ġhe", "Ġhel", "Ġhell", "Ġhello", "world", "he", "ll", "o", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld"]
        {
            vocab.insert(tok.to_string(), serde_json::json!(id));
            id += 1;
        }
        let merges = vec![
            serde_json::json!(["Ġ", "h"]),
            serde_json::json!(["Ġh", "e"]),
            serde_json::json!(["Ġhe", "l"]),
            serde_json::json!(["Ġhel", "l"]),
            serde_json::json!(["Ġhell", "o"]),
            serde_json::json!(["Ġ", "w"]),
            serde_json::json!(["Ġw", "o"]),
            serde_json::json!(["Ġwo", "r"]),
            serde_json::json!(["Ġwor", "l"]),
            serde_json::json!(["Ġworl", "d"]),
            serde_json::json!(["h", "e"]),
            serde_json::json!(["l", "l"]),
        ];
        serde_json::json!({
            "added_tokens": [
                {"id": 1000, "content": "<|im_start|>"},
                {"id": 1001, "content": "<|im_end|>"}
            ],
            "model": {
                "vocab": vocab,
                "merges": merges
            }
        })
    }

    #[test]
    fn pretokenizer_matches_qwen_regex_cases() {
        assert_eq!(
            qwen_pretokenize("A dramatic 35mm film, isn't it?"),
            vec!["A", " dramatic", " ", "3", "5", "mm", " film", ",", " isn", "'t", " it", "?"]
        );
        assert_eq!(qwen_pretokenize("  hello\n  world   "), vec![" ", " hello", "\n", " ", " world", "   "]);
        assert_eq!(
            qwen_pretokenize("I'm I'VE you'll foo... \r\nbar"),
            vec!["I", "'m", " I", "'VE", " you", "'ll", " foo", "...", " \r\n", "bar"]
        );
        assert_eq!(qwen_pretokenize(" 35"), vec![" ", "3", "5"]);
    }

    #[test]
    fn bpe_merges_and_added_tokens() {
        let tok = BpeTokenizer::from_json(&minimal_tokenizer_json()).unwrap();
        let ids = tok.encode("<|im_start|> hello world<|im_end|>");
        assert_eq!(ids.first().copied(), Some(1000));
        assert_eq!(ids.last().copied(), Some(1001));
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn gpt2_byte_table_is_bijective() {
        let table = gpt2_byte_to_char();
        let mut unique = std::collections::HashSet::new();
        for ch in table {
            assert!(unique.insert(ch));
        }
        assert_eq!(unique.len(), 256);
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert_eq!(table[b'\n' as usize], 'Ċ');
    }
}
