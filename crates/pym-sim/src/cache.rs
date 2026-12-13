//! Resident-set bookkeeping for the GPU expert cache: groups with capacities, ordered by a policy score.
//! A "key" is layer * experts + expert. A "group" is a set of keys that compete for the same slots
//! (one GPU pool, or one layer inside a GPU pool). Capacity is counted in expert slots.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    /// evict the least recently used
    Lru,
    /// evict the least frequently used (counts persist after eviction, ties broken by recency)
    Lfu,
    /// exponentially decayed frequency, half life in decode tokens
    Aging { half_life: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Admit {
    /// every admitted miss evicts the lowest scoring resident
    Always,
    /// admit only if the newcomer scores higher than the victim (TinyLFU style gate)
    ScoreGate,
    /// frozen resident set (static profile)
    Never,
}

#[derive(Clone, Debug)]
pub struct Meta {
    pub last: u64,
    pub freq: u64,
    pub ls: f64, // log2 of decayed score, -inf when unset
    pub pf_pending: bool,
}

impl Default for Meta {
    fn default() -> Self {
        Meta { last: 0, freq: 0, ls: f64::NEG_INFINITY, pf_pending: false }
    }
}

fn lse2(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (1.0 + (lo - hi).exp2()).log2()
}

type SetKey = ((u64, u64), u32);

pub struct Cache {
    pub score: Score,
    pub admit: Admit,
    pub group_of: Vec<u16>,
    pub cap: Vec<usize>,
    pub keys_of_group: Vec<Vec<u32>>,
    pub resident: Vec<bool>,
    pub meta: Vec<Meta>,
    sets: Vec<BTreeSet<SetKey>>,
    clock: u64,
}

#[derive(Debug, PartialEq)]
pub enum Insert {
    Inserted { evicted: Option<u32> },
    Bypass,
}

impl Cache {
    pub fn new(group_of: Vec<u16>, cap: Vec<usize>, score: Score, admit: Admit) -> Cache {
        let n = group_of.len();
        let mut keys_of_group = vec![vec![]; cap.len()];
        for (k, &g) in group_of.iter().enumerate() {
            keys_of_group[g as usize].push(k as u32);
        }
        Cache {
            score,
            admit,
            group_of,
            sets: vec![BTreeSet::new(); cap.len()],
            cap,
            keys_of_group,
            resident: vec![false; n],
            meta: vec![Meta::default(); n],
            clock: 0,
        }
    }

    fn key_of(&self, k: usize) -> SetKey {
        let m = &self.meta[k];
        let s = match self.score {
            Score::Lru => (m.last, 0),
            Score::Lfu => (m.freq, m.last),
            Score::Aging { .. } => (m.ls.max(0.0).to_bits(), m.last),
        };
        (s, k as u32)
    }

    pub fn is_resident(&self, k: usize) -> bool {
        self.resident[k]
    }
    pub fn len(&self, g: usize) -> usize {
        self.sets[g].len()
    }
    pub fn total_resident(&self) -> usize {
        self.sets.iter().map(|s| s.len()).sum()
    }

    /// Record an access to key k at decode-token time t (updates counters, and the order if resident).
    pub fn touch(&mut self, k: usize, t: u64) {
        let g = self.group_of[k] as usize;
        let was = self.resident[k];
        if was {
            let old = self.key_of(k);
            self.sets[g].remove(&old);
        }
        self.clock += 1;
        let clock = self.clock;
        let half = if let Score::Aging { half_life } = self.score { half_life } else { 1.0 };
        let m = &mut self.meta[k];
        m.last = clock;
        m.freq += 1;
        m.ls = lse2(m.ls, t as f64 / half);
        if was {
            let nk = self.key_of(k);
            self.sets[g].insert(nk);
        }
    }

    /// Try to make key k resident. `force` ignores the admission gate (used by prefetch and seeding).
    pub fn try_insert(&mut self, k: usize, force: bool) -> Insert {
        let g = self.group_of[k] as usize;
        if self.resident[k] {
            return Insert::Inserted { evicted: None };
        }
        if self.cap[g] == 0 || (self.admit == Admit::Never && !force) {
            return Insert::Bypass;
        }
        let nk = self.key_of(k);
        let mut evicted = None;
        if self.sets[g].len() >= self.cap[g] {
            let victim = *self.sets[g].iter().next().unwrap();
            if !force && self.admit == Admit::ScoreGate && nk.0 <= victim.0 {
                return Insert::Bypass;
            }
            self.sets[g].remove(&victim);
            self.resident[victim.1 as usize] = false;
            self.meta[victim.1 as usize].pf_pending = false;
            evicted = Some(victim.1);
        }
        self.sets[g].insert(nk);
        self.resident[k] = true;
        Insert::Inserted { evicted }
    }

    /// Fill groups with the given keys without counting an access (static profile load).
    pub fn preload(&mut self, keys: &[u32]) {
        for &k in keys {
            let g = self.group_of[k as usize] as usize;
            if self.resident[k as usize] || self.sets[g].len() >= self.cap[g] {
                continue;
            }
            let nk = self.key_of(k as usize);
            self.sets[g].insert(nk);
            self.resident[k as usize] = true;
        }
    }

    /// Prompt seeding: per group keep the keys with the highest prefill counts (and fill leftover room with the
    /// best existing residents). Returns the number of keys newly copied in.
    pub fn seed(&mut self, counts: &[u32], t: u64) -> usize {
        let half = if let Score::Aging { half_life } = self.score { half_life } else { 1.0 };
        let mut swaps = 0;
        for g in 0..self.cap.len() {
            let cap = self.cap[g];
            if cap == 0 {
                continue;
            }
            let mut cand: Vec<(u32, u32)> =
                self.keys_of_group[g].iter().filter(|&&k| counts[k as usize] > 0).map(|&k| (counts[k as usize], k)).collect();
            cand.sort_unstable_by(|a, b| b.cmp(a));
            cand.truncate(cap);
            let mut keep: Vec<u32> = cand.iter().map(|c| c.1).collect();
            let mut is_keep = std::collections::HashSet::new();
            for &k in &keep {
                is_keep.insert(k);
            }
            let room = cap - keep.len();
            let fill: Vec<u32> =
                self.sets[g].iter().rev().map(|s| s.1).filter(|k| !is_keep.contains(k)).take(room).collect();
            keep.extend(fill);
            let keepset: std::collections::HashSet<u32> = keep.iter().copied().collect();
            let drop: Vec<SetKey> = self.sets[g].iter().filter(|s| !keepset.contains(&s.1)).copied().collect();
            for d in drop {
                self.sets[g].remove(&d);
                self.resident[d.1 as usize] = false;
            }
            for &(c, k) in &cand {
                let ku = k as usize;
                if self.resident[ku] {
                    let old = self.key_of(ku);
                    self.sets[g].remove(&old);
                }
                self.clock += 1;
                let m = &mut self.meta[ku];
                m.last = self.clock;
                m.freq += c as u64;
                m.ls = lse2(m.ls, t as f64 / half + (c as f64).log2());
                let was = self.resident[ku];
                let nk = self.key_of(ku);
                self.sets[g].insert(nk);
                self.resident[ku] = true;
                if !was {
                    swaps += 1;
                }
            }
        }
        swaps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_group(cap: usize, n: usize, score: Score, admit: Admit) -> Cache {
        Cache::new(vec![0; n], vec![cap], score, admit)
    }

    #[test]
    fn lru_evicts_oldest() {
        let mut c = one_group(2, 10, Score::Lru, Admit::Always);
        for k in [1usize, 2] {
            c.touch(k, 0);
            c.try_insert(k, false);
        }
        c.touch(1, 0); // 1 is now newest
        c.touch(3, 0);
        assert_eq!(c.try_insert(3, false), Insert::Inserted { evicted: Some(2) });
        assert!(c.is_resident(1) && c.is_resident(3) && !c.is_resident(2));
    }

    #[test]
    fn lfu_gate_protects_frequent() {
        let mut c = one_group(1, 10, Score::Lfu, Admit::ScoreGate);
        for _ in 0..5 {
            c.touch(1, 0);
        }
        c.try_insert(1, false);
        c.touch(2, 0);
        assert_eq!(c.try_insert(2, false), Insert::Bypass);
        assert!(c.is_resident(1));
        for _ in 0..6 {
            c.touch(2, 0);
        }
        assert!(matches!(c.try_insert(2, false), Insert::Inserted { evicted: Some(1) }));
    }

    #[test]
    fn aging_forgets_old_heat() {
        let mut c = one_group(1, 10, Score::Aging { half_life: 10.0 }, Admit::ScoreGate);
        for _ in 0..8 {
            c.touch(1, 0);
        }
        c.try_insert(1, false);
        // much later, key 2 accessed only 3 times but the old heat of key 1 has decayed by 2^-20
        for _ in 0..3 {
            c.touch(2, 200);
        }
        assert!(matches!(c.try_insert(2, false), Insert::Inserted { evicted: Some(1) }));
    }

    #[test]
    fn zero_capacity_and_never() {
        let mut c = one_group(0, 4, Score::Lru, Admit::Always);
        c.touch(0, 0);
        assert_eq!(c.try_insert(0, false), Insert::Bypass);
        let mut s = one_group(2, 4, Score::Lru, Admit::Never);
        s.preload(&[0, 1, 2]);
        assert_eq!(s.total_resident(), 2);
        s.touch(3, 0);
        assert_eq!(s.try_insert(3, false), Insert::Bypass);
    }

    #[test]
    fn seed_keeps_top_counts() {
        let mut c = one_group(2, 6, Score::Lfu, Admit::ScoreGate);
        let counts = [0u32, 9, 0, 5, 7, 0];
        let swaps = c.seed(&counts, 0);
        assert_eq!(swaps, 2);
        assert!(c.is_resident(1) && c.is_resident(4) && !c.is_resident(3));
        assert_eq!(c.total_resident(), 2);
    }
}
