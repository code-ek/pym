//! SYNTHETIC routing trace generator. Everything it produces is labelled synthetic.
//!
//! It exists only so the simulator can be exercised and its logic tested while no real per-token routing
//! trace is available (the real traces of the old engine were never saved, only their summaries, see FINDINGS.md).
//! Parameters are calibrated against the summary numbers MEASURED by the old engine agent in BT_01
//! (temporal reuse, oracle hit, hit by layer). Policy rankings on this data are NOT evidence about the real model.
//!
//! Model: each layer has a global Zipf popularity over experts. A "topic" has, per layer, a small hot set.
//! A token picks k distinct experts per layer: with probability p_rep an expert of the previous token (stickiness),
//! else with probability p_ctx from the topic hot set (Zipf inside), else from the global Zipf. Hot sets drift slowly.
//! A session has a prefill part (many tokens, flatter) then a decode part. Sessions can revisit earlier topics.

use crate::rng::{Discrete, Rng};
use crate::trace::{Kind, Trace};

#[derive(Clone, Debug)]
pub struct SynthConfig {
    pub layers: usize,
    pub experts: usize,
    pub k: usize,
    pub sessions: usize,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub zipf_global: f64,
    pub hot_size: usize,
    pub zipf_hot: f64,
    pub p_ctx: f64,
    pub p_rep: f64,
    /// stickiness draws from the picks of the last `recent` tokens
    pub recent: usize,
    pub p_drift: f64,
    pub p_revisit: f64,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        SynthConfig {
            layers: 40,
            experts: 384,
            k: 6,
            sessions: 16,
            prefill_tokens: 256,
            decode_tokens: 1200,
            zipf_global: 1.0,
            hot_size: 30,
            zipf_hot: 1.1,
            p_ctx: 0.55,
            p_rep: 0.4,
            recent: 2,
            p_drift: 0.012,
            p_revisit: 0.35,
            seed: 20261116,
        }
    }
}

struct Topic {
    hot: Vec<Vec<u16>>, // per layer
}

pub fn generate(cfg: &SynthConfig) -> Trace {
    let mut rng = Rng::new(cfg.seed);
    let label = format!(
        "SYNTHETIC calibrated to BT_01 summaries: {} sessions x ({} prefill + {} decode) tokens, seed {}",
        cfg.sessions, cfg.prefill_tokens, cfg.decode_tokens, cfg.seed
    );
    let mut tr = Trace::new(&label, true, cfg.layers, cfg.experts, cfg.k);
    // global popularity: a random permutation per layer ranks the experts, zipf gives the weight
    let zipf_g = Discrete::zipf(cfg.experts, cfg.zipf_global);
    let rank_to_expert: Vec<Vec<u16>> = (0..cfg.layers)
        .map(|_| {
            let mut v: Vec<u16> = (0..cfg.experts as u16).collect();
            for i in (1..v.len()).rev() {
                let j = rng.below(i + 1);
                v.swap(i, j);
            }
            v
        })
        .collect();
    let zipf_h = Discrete::zipf(cfg.hot_size, cfg.zipf_hot);
    let new_topic = |rng: &mut Rng| -> Topic {
        let hot = (0..cfg.layers)
            .map(|l| {
                let mut h: Vec<u16> = vec![];
                while h.len() < cfg.hot_size {
                    // hot sets lean on globally popular experts but are mostly topic specific
                    let e = if rng.chance(0.35) {
                        rank_to_expert[l][zipf_g.sample(rng)]
                    } else {
                        rng.below(cfg.experts) as u16
                    };
                    if !h.contains(&e) {
                        h.push(e);
                    }
                }
                h
            })
            .collect();
        Topic { hot }
    };
    let mut topics: Vec<Topic> = vec![];
    for s in 0..cfg.sessions {
        let mut topic = if !topics.is_empty() && rng.chance(cfg.p_revisit) {
            let i = rng.below(topics.len());
            Topic { hot: topics[i].hot.clone() }
        } else {
            let t = new_topic(&mut rng);
            Topic { hot: t.hot.clone() }
        };
        topics.push(Topic { hot: topic.hot.clone() });
        let mut hist: Vec<std::collections::VecDeque<Vec<u16>>> = vec![Default::default(); cfg.layers];
        let total = cfg.prefill_tokens + cfg.decode_tokens;
        for t in 0..total {
            let prefill = t < cfg.prefill_tokens;
            let mut row = Vec::with_capacity(cfg.layers * cfg.k);
            for l in 0..cfg.layers {
                if !prefill && rng.chance(cfg.p_drift) {
                    let i = rng.below(cfg.hot_size);
                    let e = rank_to_expert[l][zipf_g.sample(&mut rng)];
                    if !topic.hot[l].contains(&e) {
                        topic.hot[l][i] = e;
                    }
                }
                let (p_ctx, p_rep) = if prefill { (cfg.p_ctx * 0.6, 0.0) } else { (cfg.p_ctx, cfg.p_rep) };
                let mut recent: Vec<u16> = vec![];
                for h in hist[l].iter() {
                    for &e in h {
                        if !recent.contains(&e) {
                            recent.push(e);
                        }
                    }
                }
                let mut picks: Vec<u16> = Vec::with_capacity(cfg.k);
                let mut guard = 0;
                while picks.len() < cfg.k && guard < 200 {
                    guard += 1;
                    let e = if !recent.is_empty() && rng.chance(p_rep) {
                        recent[rng.below(recent.len())]
                    } else if rng.chance(p_ctx) {
                        topic.hot[l][zipf_h.sample(&mut rng)]
                    } else if prefill && rng.chance(0.3) {
                        rng.below(cfg.experts) as u16
                    } else {
                        rank_to_expert[l][zipf_g.sample(&mut rng)]
                    };
                    if !picks.contains(&e) {
                        picks.push(e);
                    }
                }
                while picks.len() < cfg.k {
                    let e = rng.below(cfg.experts) as u16;
                    if !picks.contains(&e) {
                        picks.push(e);
                    }
                }
                row.extend_from_slice(&picks);
                hist[l].push_back(picks);
                if hist[l].len() > cfg.recent {
                    hist[l].pop_front();
                }
            }
            tr.push(s as u32, if prefill { Kind::Prefill } else { Kind::Decode }, &row);
        }
        let _ = &mut topic;
    }
    tr
}

/// Temporal-reuse statistics, same definition as bt_trace.py: P(expert picked at token t is picked at t+1, t+2, within t+1..t+8).
pub fn reuse_stats(tr: &Trace, session: Option<u32>) -> (f64, f64, f64) {
    let toks: Vec<usize> = (0..tr.n_tokens())
        .filter(|&i| tr.meta[i].kind == Kind::Decode && session.map_or(true, |s| tr.meta[i].session == s))
        .collect();
    let (mut r1, mut r2, mut r8, mut tot) = (0u64, 0u64, 0u64, 0u64);
    for l in 0..tr.layers {
        for w in 0..toks.len().saturating_sub(8) {
            for &e in tr.picks_at(toks[w], l) {
                if e == crate::trace::NONE {
                    continue;
                }
                tot += 1;
                let has = |d: usize| tr.picks_at(toks[w + d], l).contains(&e);
                r1 += has(1) as u64;
                r2 += has(2) as u64;
                r8 += (1..=8).any(has) as u64;
            }
        }
    }
    let f = |x: u64| x as f64 / tot.max(1) as f64;
    (f(r1), f(r2), f(r8))
}

/// Oracle hit rates on one trace section: per-layer budgets and global greedy, as bt_trace.py computed them.
/// `slots_per_layer` is the real per-layer VRAM slot count of the old engine (a list of length layers).
pub fn oracle_hit(tr: &Trace, session: Option<u32>, slots_per_layer: &[usize]) -> (f64, f64) {
    let mut cnt = vec![vec![0u32; tr.experts]; tr.layers];
    let mut picks = 0u64;
    for i in 0..tr.n_tokens() {
        if tr.meta[i].kind != Kind::Decode || !session.map_or(true, |s| tr.meta[i].session == s) {
            continue;
        }
        for l in 0..tr.layers {
            for &e in tr.picks_at(i, l) {
                if e != crate::trace::NONE {
                    cnt[l][e as usize] += 1;
                    picks += 1;
                }
            }
        }
    }
    let mut per_layer = 0u64;
    for l in 0..tr.layers {
        let mut v = cnt[l].clone();
        v.sort_unstable_by(|a, b| b.cmp(a));
        per_layer += v.iter().take(slots_per_layer[l]).map(|&x| x as u64).sum::<u64>();
    }
    let mut all: Vec<u32> = cnt.iter().flatten().copied().collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    let slots: usize = slots_per_layer.iter().sum();
    let global: u64 = all.iter().take(slots).map(|&x| x as u64).sum();
    (per_layer as f64 / picks.max(1) as f64, global as f64 / picks.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> SynthConfig {
        SynthConfig { layers: 6, sessions: 4, prefill_tokens: 40, decode_tokens: 200, ..Default::default() }
    }

    #[test]
    fn deterministic_and_valid() {
        let a = generate(&small());
        let b = generate(&small());
        assert_eq!(a.picks, b.picks);
        assert!(a.synthetic);
        assert_eq!(a.n_tokens(), 4 * 240);
        for t in 0..a.n_tokens() {
            for l in 0..a.layers {
                let p = a.picks_at(t, l);
                for (i, &e) in p.iter().enumerate() {
                    assert!((e as usize) < a.experts);
                    assert!(!p[..i].contains(&e), "duplicate pick");
                }
            }
        }
    }

    #[test]
    fn reuse_is_in_the_measured_band() {
        // BT_01 MEASURED on 348 decoded prose tokens: t+1 37.6 %, t+2 31.1 %, t+1..t+8 65.2 %
        let cfg = SynthConfig { layers: 8, sessions: 1, prefill_tokens: 0, decode_tokens: 348, ..Default::default() };
        let tr = generate(&cfg);
        let (r1, r2, r8) = reuse_stats(&tr, Some(0));
        assert!((0.30..0.46).contains(&r1), "r1 {r1}");
        assert!((0.22..0.42).contains(&r2), "r2 {r2}");
        assert!((0.55..0.76).contains(&r8), "r8 {r8}");
    }
}
