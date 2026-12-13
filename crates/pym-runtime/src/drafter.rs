//! Draft sources. A drafter proposes tokens, the engine verifies them in one forward window.
//! The real DSpark drafter (reads layers 37-39) will implement `Drafter` in the kernels crate.
use crate::sampler::Dist;
use crate::types::TokenId;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub tokens: Vec<TokenId>,
    /// per drafted position the drafter's own distribution, None = deterministic draft
    pub probs: Option<Vec<Dist>>,
}

pub trait Drafter: Send {
    fn name(&self) -> &str;
    /// Called once with the prompt, so a suffix table can be built.
    fn begin(&mut self, _prompt: &[TokenId]) {}
    /// `ctx` is everything committed so far including the token that will be fed first.
    fn propose(&mut self, ctx: &[TokenId], max: usize) -> Draft;
    /// Feedback after verification (for adaptive drafters).
    fn observe(&mut self, _proposed: usize, _accepted: usize) {}
}

pub type DrafterFactory = Box<dyn Fn() -> Box<dyn Drafter> + Send + Sync>;

pub struct NoDrafter;
impl Drafter for NoDrafter {
    fn name(&self) -> &str {
        "none"
    }
    fn propose(&mut self, _ctx: &[TokenId], _max: usize) -> Draft {
        Draft::default()
    }
}

/// Prompt lookup: find the latest earlier occurrence of the last n tokens and propose what followed it.
/// Tries n = 3 first, then 2. Keeps an incremental index so a step costs O(new tokens), not O(context).
pub struct NgramDrafter {
    maps: [HashMap<u64, usize>; 2], // key: hash of n-gram -> end position (index of its last token)
    indexed: usize,                  // all n-grams ending before this index are in the maps
    pub min_n: usize,
}

const NG: [usize; 2] = [3, 2];

fn gram_key(t: &[TokenId]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in t {
        h ^= *x as u64 + 1;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

impl Default for NgramDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl NgramDrafter {
    pub fn new() -> Self {
        Self { maps: [HashMap::new(), HashMap::new()], indexed: 0, min_n: 2 }
    }
    fn index_upto(&mut self, ctx: &[TokenId], upto: usize) {
        // index n-grams whose last token is at position e < upto
        while self.indexed < upto {
            let e = self.indexed;
            for (mi, n) in NG.iter().enumerate() {
                if e + 1 >= *n {
                    self.maps[mi].insert(gram_key(&ctx[e + 1 - n..=e]), e);
                }
            }
            self.indexed += 1;
        }
    }
}

impl Drafter for NgramDrafter {
    fn name(&self) -> &str {
        "ngram"
    }
    fn begin(&mut self, prompt: &[TokenId]) {
        self.maps = [HashMap::new(), HashMap::new()];
        self.indexed = 0;
        if prompt.len() > 1 {
            self.index_upto(prompt, prompt.len() - 1);
        }
    }
    fn propose(&mut self, ctx: &[TokenId], max: usize) -> Draft {
        if ctx.len() < 3 || max == 0 {
            return Draft::default();
        }
        // everything before the final token can be looked up as a continuation source
        let last = ctx.len() - 1;
        self.index_upto(ctx, last);
        for (mi, n) in NG.iter().enumerate() {
            if *n < self.min_n || ctx.len() < *n {
                continue;
            }
            let key = gram_key(&ctx[ctx.len() - n..]);
            if let Some(&e) = self.maps[mi].get(&key) {
                // verify the match really is equal (hash collisions) and that it is earlier than the suffix
                if e < last && ctx[e + 1 - n..=e] == ctx[ctx.len() - n..] {
                    let from = e + 1;
                    let to = (from + max).min(ctx.len());
                    if to > from {
                        return Draft { tokens: ctx[from..to].to_vec(), probs: None };
                    }
                }
            }
        }
        Draft::default()
    }
}

/// Test helper: proposes a fixed script, one token per call position.
pub struct ScriptedDrafter {
    pub script: Vec<TokenId>,
    pub offset: usize,
}
impl Drafter for ScriptedDrafter {
    fn name(&self) -> &str {
        "scripted"
    }
    fn begin(&mut self, prompt: &[TokenId]) {
        self.offset = prompt.len();
    }
    fn propose(&mut self, ctx: &[TokenId], max: usize) -> Draft {
        // ctx.len() - 1 tokens are already committed before the pending one, the pending token is script[ctx.len()-1-offset]
        let from = ctx.len().saturating_sub(self.offset);
        let to = (from + max).min(self.script.len());
        if from >= to {
            return Draft::default();
        }
        Draft { tokens: self.script[from..to].to_vec(), probs: None }
    }
}

/// Decides how many tokens to draft. Keeps a moving acceptance rate per request.
/// Rule: if recent acceptance per token is below `floor`, draft only one token every `probe_every` steps.
pub struct DraftPolicy {
    pub max_k: usize,
    pub floor: f32,
    pub probe_every: u32,
    ema: f32,
    since_probe: u32,
}

impl DraftPolicy {
    pub fn new(max_k: usize) -> Self {
        Self { max_k, floor: 0.30, probe_every: 4, ema: 0.6, since_probe: 0 }
    }
    pub fn next_k(&mut self) -> usize {
        if self.max_k == 0 {
            return 0;
        }
        if self.ema >= self.floor {
            // longer windows when the drafter is doing well
            return if self.ema > 0.8 { self.max_k } else { (self.max_k / 2).max(1) };
        }
        self.since_probe += 1;
        if self.since_probe >= self.probe_every {
            self.since_probe = 0;
            1
        } else {
            0
        }
    }
    pub fn update(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let r = accepted as f32 / proposed as f32;
        self.ema = 0.7 * self.ema + 0.3 * r;
    }
    pub fn ema(&self) -> f32 {
        self.ema
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ngram_finds_repeat() {
        let mut d = NgramDrafter::new();
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3];
        d.begin(&prompt);
        let dr = d.propose(&prompt, 4);
        assert_eq!(dr.tokens, vec![4, 5, 6, 7]);
    }
    #[test]
    fn ngram_no_match_is_empty() {
        let mut d = NgramDrafter::new();
        let p: Vec<u32> = (0..50).collect();
        d.begin(&p);
        assert!(d.propose(&p, 4).tokens.is_empty());
    }
    #[test]
    fn policy_backs_off_and_recovers() {
        let mut p = DraftPolicy::new(4);
        for _ in 0..20 {
            p.update(4, 0);
        }
        let ks: Vec<usize> = (0..8).map(|_| p.next_k()).collect();
        assert!(ks.iter().filter(|k| **k == 0).count() >= 5);
        for _ in 0..20 {
            p.update(4, 4);
        }
        assert_eq!(p.next_k(), 4);
    }
}
