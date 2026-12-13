//! Tokenizer contract plus a byte level tokenizer for the mock and synthetic models.
//! The real DeepSeek tokenizer will come from pym-gguf and implement the same trait.
use crate::types::TokenId;

pub trait Tokenizer: Send + Sync {
    fn vocab_size(&self) -> usize;
    /// text to ids. Special token strings that appear in the text become their single id.
    fn encode(&self, text: &str) -> Vec<TokenId>;
    /// raw bytes of one token (special tokens give their text form)
    fn token_bytes(&self, id: TokenId) -> Vec<u8>;
    fn bos(&self) -> Option<TokenId>;
    fn eos(&self) -> Vec<TokenId>;
    fn think_start(&self) -> Option<TokenId>;
    fn think_end(&self) -> Option<TokenId>;
}

/// Ids 0..=255 are bytes. Then the special tokens below.
pub struct ByteTokenizer {
    specials: Vec<(&'static str, TokenId)>,
}

pub const SP_BOS: TokenId = 256;
pub const SP_EOS: TokenId = 257;
pub const SP_USER: TokenId = 258;
pub const SP_ASSISTANT: TokenId = 259;
pub const SP_THINK: TokenId = 260;
pub const SP_THINK_END: TokenId = 261;
pub const SP_SYSTEM: TokenId = 262;
pub const SP_PAD: TokenId = 263;
pub const BYTE_VOCAB: usize = 264;

impl Default for ByteTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteTokenizer {
    pub fn new() -> Self {
        let specials = vec![
            ("<｜begin▁of▁sentence｜>", SP_BOS),
            ("<｜end▁of▁sentence｜>", SP_EOS),
            ("<｜User｜>", SP_USER),
            ("<｜Assistant｜>", SP_ASSISTANT),
            ("</think>", SP_THINK_END),
            ("<think>", SP_THINK),
            ("<｜System｜>", SP_SYSTEM),
        ];
        Self { specials }
    }
}

impl Tokenizer for ByteTokenizer {
    fn vocab_size(&self) -> usize {
        BYTE_VOCAB
    }
    fn encode(&self, text: &str) -> Vec<TokenId> {
        let b = text.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            // special tokens all start with '<', cheap test first
            if b[i] == b'<' {
                let rest = &text[i..];
                if let Some((s, id)) = self.specials.iter().find(|(s, _)| rest.starts_with(s)) {
                    out.push(*id);
                    i += s.len();
                    continue;
                }
            }
            out.push(b[i] as TokenId);
            i += 1;
        }
        out
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        if id < 256 {
            return vec![id as u8];
        }
        match self.specials.iter().find(|(_, i)| *i == id) {
            Some((s, _)) => s.as_bytes().to_vec(),
            None => Vec::new(),
        }
    }
    fn bos(&self) -> Option<TokenId> {
        Some(SP_BOS)
    }
    fn eos(&self) -> Vec<TokenId> {
        vec![SP_EOS]
    }
    fn think_start(&self) -> Option<TokenId> {
        Some(SP_THINK)
    }
    fn think_end(&self) -> Option<TokenId> {
        Some(SP_THINK_END)
    }
}

/// Turns a stream of token ids into valid UTF-8 text, holding back an incomplete character.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, tok: &dyn Tokenizer, ids: &[TokenId]) -> String {
        for id in ids {
            self.pending.extend_from_slice(&tok.token_bytes(*id));
        }
        self.take_valid(false)
    }
    pub fn flush(&mut self) -> String {
        self.take_valid(true)
    }
    fn take_valid(&mut self, all: bool) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let good = e.valid_up_to();
                let mut s = String::from_utf8_lossy(&self.pending[..good]).into_owned();
                if all || e.error_len().is_some() {
                    // truly invalid bytes (or the end): replace and drop them
                    let drop_to = if all { self.pending.len() } else { good + e.error_len().unwrap() };
                    s.push_str(&String::from_utf8_lossy(&self.pending[good..drop_to]));
                    self.pending.drain(..drop_to);
                    if !all {
                        s.push_str(&self.take_valid(false));
                    }
                } else {
                    self.pending.drain(..good);
                }
                s
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_with_specials() {
        let t = ByteTokenizer::new();
        let ids = t.encode("<｜User｜>héllo<｜Assistant｜><think>");
        assert_eq!(ids[0], SP_USER);
        assert_eq!(*ids.last().unwrap(), SP_THINK);
        let mut u = Utf8Stream::default();
        let s = u.push(&t, &ids);
        assert_eq!(s, "<｜User｜>héllo<｜Assistant｜><think>");
    }
    #[test]
    fn utf8_split_across_tokens() {
        let t = ByteTokenizer::new();
        let ids = t.encode("é");
        assert_eq!(ids.len(), 2);
        let mut u = Utf8Stream::default();
        assert_eq!(u.push(&t, &ids[..1]), "");
        assert_eq!(u.push(&t, &ids[1..]), "é");
    }
}
