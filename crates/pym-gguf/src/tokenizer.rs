//! Byte-level BPE tokenizer for DeepSeek-V4.1 (GGUF `tokenizer.ggml.model = gpt2`, pre = `joyai-llm`).
//!
//! Steps for `encode`:
//!   1. cut the text at "added" tokens (control and user-defined tokens such as `<｜User｜>`, `<think>`,
//!      `｜DSML｜`), longest match first, each becomes its own id,
//!   2. split the remaining text with the three pre-tokenizer patterns from DeepSeek's tokenizer.json,
//!      applied one after another (digits in runs of up to 3, CJK runs, then the word/punctuation/space rules),
//!   3. map every byte of a piece to a printable character (the GPT-2 byte table),
//!   4. run BPE merges by rank (merge list from the GGUF file),
//! Decoding reverses this. Tested against the HF `tokenizers` library on tokenizer.json (see testdata).

use crate::error::{Error, Result};
use crate::gguf::{Array, Metadata};
use fancy_regex::Regex;
use std::collections::HashMap;

const PAT_DIGITS: &str = r"\p{N}{1,3}";
const PAT_CJK: &str = r"[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+";
const PAT_WORDS: &str = "[!\"#\\$%&'\\(\\)\\*\\+,\\-\\./:;<=>\\?@\\[\\\\\\]\\^_`\\{\\|\\}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

/// GGUF token_type values.
const TT_CONTROL: i32 = 3;
const TT_USER_DEFINED: i32 = 4;

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// tokens matched literally in text: grouped by first char, longest first
    added: HashMap<char, Vec<(String, u32)>>,
    is_added: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pats: [Regex; 3],
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
}

fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut keep: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut table = ['\0'; 256];
    let mut rev = HashMap::new();
    let mut n = 0u32;
    for b in 0..256u32 {
        let c = if keep.contains(&b) {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        table[b as usize] = c;
        rev.insert(c, b as u8);
    }
    keep.clear();
    (table, rev)
}

impl Tokenizer {
    /// Build from GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_metadata(m: &Metadata) -> Result<Tokenizer> {
        let model = m.str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::Tokenizer(format!("tokenizer model `{model}` is not supported (expected gpt2 byte-level BPE)")));
        }
        let tokens = m.str_array("tokenizer.ggml.tokens")?.to_vec();
        let types: Vec<i32> = match m.array("tokenizer.ggml.token_type") {
            Ok(Array::I32(v)) => v.clone(),
            Ok(other) => other.to_u64s().map(|v| v.into_iter().map(|x| x as i32).collect()).unwrap_or_default(),
            Err(_) => vec![1; tokens.len()],
        };
        if types.len() != tokens.len() {
            return Err(Error::Tokenizer("token_type and tokens differ in length".into()));
        }
        let merges: Vec<&str> = m.str_array("tokenizer.ggml.merges")?.iter().map(|s| s.as_str()).collect();
        let mut t = Self::new(tokens, &types, &merges)?;
        t.bos = m.u32("tokenizer.ggml.bos_token_id").ok();
        t.eos = m.u32("tokenizer.ggml.eos_token_id").ok();
        t.pad = m.u32("tokenizer.ggml.padding_token_id").ok();
        Ok(t)
    }

    /// Build from raw parts. `merges` are strings like `"Ġ t"`.
    pub fn new(tokens: Vec<String>, types: &[i32], merges: &[&str]) -> Result<Tokenizer> {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            let Some((a, b)) = line.split_once(' ') else { continue };
            let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) else { continue };
            let merged = format!("{a}{b}");
            if let Some(&im) = token_to_id.get(&merged) {
                merge_map.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }
        let mut added: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        let mut is_added = vec![false; tokens.len()];
        for (i, t) in tokens.iter().enumerate() {
            if (types[i] == TT_CONTROL || types[i] == TT_USER_DEFINED) && !t.is_empty() {
                added.entry(t.chars().next().unwrap()).or_default().push((t.clone(), i as u32));
                is_added[i] = true;
            }
        }
        for v in added.values_mut() {
            v.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        let (byte_to_char, char_to_byte) = bytes_to_unicode();
        let re = |p: &str| Regex::new(p).map_err(|e| Error::Tokenizer(format!("regex: {e}")));
        let pats = [re(PAT_DIGITS)?, re(PAT_CJK)?, re(PAT_WORDS)?];
        Ok(Tokenizer { tokens, token_to_id, merges: merge_map, added, is_added, byte_to_char, char_to_byte, pats, bos: None, eos: None, pad: None })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }
    pub fn is_special(&self, id: u32) -> bool {
        self.is_added.get(id as usize).copied().unwrap_or(false)
    }

    /// Encode text, recognising special token strings like `<｜User｜>` as single ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut seg_start = 0usize;
        let mut i = 0usize;
        let bytes = text.as_bytes();
        while i < text.len() {
            let c = text[i..].chars().next().unwrap();
            if let Some(cands) = self.added.get(&c) {
                if let Some((s, id)) = cands.iter().find(|(s, _)| bytes[i..].starts_with(s.as_bytes())) {
                    self.encode_ordinary_into(&text[seg_start..i], &mut out);
                    out.push(*id);
                    i += s.len();
                    seg_start = i;
                    continue;
                }
            }
            i += c.len_utf8();
        }
        self.encode_ordinary_into(&text[seg_start..], &mut out);
        out
    }

    /// Encode without looking for special tokens (they are tokenised as ordinary text).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        self.encode_ordinary_into(text, &mut out);
        out
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut pieces = vec![text.to_string()];
        for re in &self.pats {
            let mut next = Vec::with_capacity(pieces.len());
            for p in &pieces {
                split_isolated(re, p, &mut next);
            }
            pieces = next;
        }
        for p in &pieces {
            self.bpe(p, out);
        }
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        let mut buf = [0u8; 4];
        for b in piece.bytes() {
            let ch = self.byte_to_char[b as usize];
            let s = ch.encode_utf8(&mut buf);
            match self.token_to_id.get(&*s) {
                Some(&id) => ids.push(id),
                None => return, // cannot happen with a complete byte alphabet
            }
        }
        // Repeatedly merge the adjacent pair with the lowest rank.
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for w in 0..ids.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[w], ids[w + 1])) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, w, merged));
                    }
                }
            }
            match best {
                Some((_, w, merged)) => {
                    ids[w] = merged;
                    ids.remove(w + 1);
                }
                None => break,
            }
        }
        out.extend(ids);
    }

    /// Text for a list of ids. Invalid UTF-8 (a cut multi-byte character) becomes U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Raw bytes, useful for streaming where a character can span tokens.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let Some(t) = self.tokens.get(id as usize) else { continue };
            if self.is_added[id as usize] {
                out.extend(t.as_bytes());
            } else {
                for c in t.chars() {
                    match self.char_to_byte.get(&c) {
                        Some(&b) => out.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        out
    }
}

/// HF "Split ... behavior=Isolated": every match is its own piece, the text between matches stays as pieces too.
fn split_isolated(re: &Regex, s: &str, out: &mut Vec<String>) {
    let mut last = 0;
    for m in re.find_iter(s) {
        let Ok(m) = m else { break };
        if m.start() > last {
            out.push(s[last..m.start()].to_string());
        }
        if m.end() > m.start() {
            out.push(s[m.start()..m.end()].to_string());
        }
        last = m.end();
    }
    if last < s.len() {
        out.push(s[last..].to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::gguf::OpenOptions;
    use std::path::PathBuf;

    fn td(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(rel)
    }

    fn real() -> Tokenizer {
        let f = GgufFile::open_with(td("real/shard1.head.gguf"), OpenOptions { allow_truncated: true }).unwrap();
        Tokenizer::from_metadata(&f.header.metadata).unwrap()
    }

    #[test]
    fn matches_hf_tokenizers_on_golden_corpus() {
        let tk = real();
        assert_eq!(tk.vocab_size(), 129280);
        let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(td("golden_tok/tokenizer_golden.json")).unwrap()).unwrap();
        let cases = cases.as_array().unwrap();
        assert!(cases.len() > 100);
        let mut bad = vec![];
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got = tk.encode(text);
            if got != want {
                bad.push(format!("{:?}\n  got  {:?}\n  want {:?}", text.chars().take(60).collect::<String>(), &got[..got.len().min(20)], &want[..want.len().min(20)]));
            }
        }
        assert!(bad.is_empty(), "{} of {} cases differ:\n{}", bad.len(), cases.len(), bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
    }

    #[test]
    fn decode_roundtrips_everything_in_the_corpus() {
        let tk = real();
        let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(td("golden_tok/tokenizer_golden.json")).unwrap()).unwrap();
        for c in cases.as_array().unwrap() {
            let text = c["text"].as_str().unwrap();
            assert_eq!(tk.decode(&tk.encode(text)), text);
        }
    }

    #[test]
    fn special_tokens_and_ids() {
        let tk = real();
        assert_eq!(tk.bos, Some(0));
        assert_eq!(tk.eos, Some(1));
        assert_eq!(tk.token_id("<｜begin▁of▁sentence｜>"), Some(0));
        assert_eq!(tk.encode("<｜begin▁of▁sentence｜>"), vec![0]);
        let think = tk.token_id("<think>").unwrap();
        let end_think = tk.token_id("</think>").unwrap();
        assert_eq!((think, end_think), (128821, 128822));
        assert_eq!(tk.token_id("｜DSML｜"), Some(128825));
        assert_eq!(tk.encode("a<think>b"), vec![tk.encode("a")[0], think, tk.encode("b")[0]]);
        // with special parsing off the marker is plain text
        assert!(tk.encode_ordinary("<think>").len() > 1);
        assert!(tk.is_special(think));
        assert!(!tk.is_special(tk.encode("a")[0]));
        assert_eq!(tk.decode(&[0, think, 1]), "<｜begin▁of▁sentence｜><think><｜end▁of▁sentence｜>");
    }

    #[test]
    fn digits_split_in_threes_and_cjk_isolated() {
        let tk = real();
        // 7 digits -> groups of 3,3,1
        let ids = tk.encode("1234567");
        let parts: Vec<String> = ids.iter().map(|&i| tk.decode(&[i])).collect();
        assert_eq!(parts, vec!["123", "456", "7"]);
        assert_eq!(tk.decode(&tk.encode("你好 world")), "你好 world");
    }

    #[test]
    fn rejects_non_gpt2_models() {
        let mut m = Metadata::default();
        m.insert("tokenizer.ggml.model".into(), crate::gguf::Value::Str("llama".into()));
        assert!(Tokenizer::from_metadata(&m).is_err());
    }

    #[test]
    fn byte_table_is_a_bijection_with_known_entries() {
        let (t, r) = bytes_to_unicode();
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(r.len(), 256);
    }
}
