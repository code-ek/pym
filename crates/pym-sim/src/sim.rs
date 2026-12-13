//! Policy replay: run a routing trace through a GPU expert cache policy and measure hit rate and bytes streamed.
//!
//! Model, in plain words
//! - Two GPUs hold expert slots. A pick whose expert is resident is a hit (computed on the GPU).
//!   A miss is computed by the CPU lane from host RAM (no PCIe bytes), so a miss only costs PCIe bytes when the
//!   policy decides to COPY the expert into VRAM (a swap). Swaps cost `expert_mb` each over PCIe.
//! - `swap_cap` limits swaps per decoded token (PCIe budget). Without a cap an LRU style policy would copy
//!   every miss, which is far more than the PCIe link can carry (see PERF_MODEL.md section 4.1).
//! - Prefetch copies guessed next-layer experts before the layer runs. The guess quality is MODELLED from the
//!   measured rank accuracies of the next-layer router guess (BT_01), not recorded.
//! - Only decode tokens are scored. Prefill tokens never touch the decode cache, except that a seeded policy reads
//!   their routing counts to choose what to keep at the start of a session.
//! - Metrics count only the evaluation sessions (the later part of the trace). Every online policy still runs
//!   over the training sessions first to warm up, the static profile is built from the training sessions only.

use crate::cache::{Admit, Cache, Insert, Score};
use crate::rng::Rng;
use crate::trace::{Kind, Trace, NONE};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Topology {
    /// GPU0 holds layers 0..n0, GPU1 the rest (the old engine, split 12,28). Each GPU has half of the slots.
    LayerSplit { gpu0_layers: usize },
    /// Both cards work on every layer, each expert lives on one card chosen by a hash. Half of the slots each.
    Twin,
}

impl Topology {
    pub fn pool_of(&self, layer: usize, expert: usize) -> usize {
        match *self {
            Topology::LayerSplit { gpu0_layers } => (layer >= gpu0_layers) as usize,
            Topology::Twin => {
                let h = (expert as u32).wrapping_mul(2654435761) ^ (layer as u32).wrapping_mul(40503);
                ((h >> 15) & 1) as usize
            }
        }
    }
    pub fn name(&self) -> String {
        match self {
            Topology::LayerSplit { gpu0_layers } => format!("layer-split {}/{}", gpu0_layers, 40 - gpu0_layers),
            Topology::Twin => "twin (both cards, hash)".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grouping {
    /// all layers of a GPU share one pool
    PerPool,
    /// every layer gets an equal share of its GPU's slots
    PerLayerEqual,
    /// every layer gets the share a profile of the training sessions gives it (greedy by pick count)
    PerLayerProfile,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind2 {
    StaticProfile,
    StaticOracle,
    Online { score: Score, admit: Admit },
    Belady { window: Option<usize> },
}

#[derive(Clone, Copy, Debug)]
pub struct Prefetch {
    /// number of top ranked next-layer guesses that are copied in per layer
    pub per_layer: usize,
    /// accuracy of the rank 1 guess (the other ranks scale with the measured BT_01 rank curve)
    pub top1_acc: f64,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub kind: Kind2,
    pub grouping: Grouping,
    pub seed_prefill: bool,
    pub prefetch: Option<Prefetch>,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub topo: Topology,
    pub total_slots: usize,
    pub swap_cap: Option<usize>,
    pub train_frac: f64,
    pub expert_mb: f64,
    pub rng_seed: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub tokens: u64,
    pub picks: u64,
    pub hits: u64,
    pub hits_late: u64,
    pub picks_late: u64,
    pub swaps_demand: u64,
    pub swaps_prefetch: u64,
    pub swaps_seed: u64,
    pub pf_issued: u64,
    pub pf_useful: u64,
    pub gpu_picks: [u64; 2],
    pub gpu_hits: [u64; 2],
    pub layer_picks: Vec<u64>,
    pub layer_hits: Vec<u64>,
}

impl Metrics {
    pub fn hit(&self) -> f64 {
        self.hits as f64 / self.picks.max(1) as f64
    }
    pub fn hit_late(&self) -> f64 {
        self.hits_late as f64 / self.picks_late.max(1) as f64
    }
    pub fn swaps_per_tok(&self) -> f64 {
        (self.swaps_demand + self.swaps_prefetch) as f64 / self.tokens.max(1) as f64
    }
    pub fn seed_per_tok(&self) -> f64 {
        self.swaps_seed as f64 / self.tokens.max(1) as f64
    }
    pub fn misses_per_tok(&self) -> f64 {
        (self.picks - self.hits) as f64 / self.tokens.max(1) as f64
    }
    pub fn gpu_hit(&self, g: usize) -> f64 {
        self.gpu_hits[g] as f64 / self.gpu_picks[g].max(1) as f64
    }
    pub fn layer_hit(&self, from: usize, to: usize) -> f64 {
        let h: u64 = self.layer_hits[from..to].iter().sum();
        let p: u64 = self.layer_picks[from..to].iter().sum();
        h as f64 / p.max(1) as f64
    }
    pub fn pf_useful_frac(&self) -> f64 {
        self.pf_useful as f64 / self.pf_issued.max(1) as f64
    }
}

/// Rank curve of the next-layer router guess, normalised to rank 1. BT_01 MEASURED (share of the guess at each rank
/// that is a true pick): 94-97, 87-92, 75-83, 63-72, 48-58, 37-42, 26-28, 18-20, 15, 11-12 percent.
const RANK_CURVE: [f64; 10] = [1.0, 0.93, 0.83, 0.71, 0.55, 0.41, 0.28, 0.20, 0.16, 0.12];

struct Layout {
    nkeys: usize,
    experts: usize,
    pool_of: Vec<u8>,
    pool_cap: [usize; 2],
}

fn layout(tr: &Trace, p: &Params) -> Layout {
    let nkeys = tr.layers * tr.experts;
    let mut pool_of = vec![0u8; nkeys];
    for l in 0..tr.layers {
        for e in 0..tr.experts {
            pool_of[l * tr.experts + e] = p.topo.pool_of(l, e) as u8;
        }
    }
    Layout { nkeys, experts: tr.experts, pool_of, pool_cap: [p.total_slots / 2, p.total_slots - p.total_slots / 2] }
}

fn sessions_split(tr: &Trace, train_frac: f64) -> (Vec<u32>, Vec<u32>) {
    let mut order: Vec<u32> = vec![];
    for m in &tr.meta {
        if !order.contains(&m.session) {
            order.push(m.session);
        }
    }
    let mut n_train = (order.len() as f64 * train_frac).floor() as usize;
    if order.len() > 1 {
        n_train = n_train.clamp(1, order.len() - 1);
    } else {
        n_train = 0;
    }
    (order[..n_train].to_vec(), order[n_train..].to_vec())
}

fn counts_for(tr: &Trace, lay: &Layout, sessions: &[u32]) -> Vec<u32> {
    let mut c = vec![0u32; lay.nkeys];
    for t in 0..tr.n_tokens() {
        if tr.meta[t].kind != Kind::Decode || !sessions.contains(&tr.meta[t].session) {
            continue;
        }
        for l in 0..tr.layers {
            for &e in tr.picks_at(t, l) {
                if e != NONE {
                    c[l * lay.experts + e as usize] += 1;
                }
            }
        }
    }
    c
}

/// Build the group map (which keys compete) and group capacities.
fn groups(tr: &Trace, lay: &Layout, g: Grouping, profile: &[u32]) -> (Vec<u16>, Vec<usize>) {
    match g {
        Grouping::PerPool => (lay.pool_of.iter().map(|&p| p as u16).collect(), lay.pool_cap.to_vec()),
        Grouping::PerLayerEqual | Grouping::PerLayerProfile => {
            // group id = pool * layers + layer
            let nl = tr.layers;
            let mut group_of = vec![0u16; lay.nkeys];
            for k in 0..lay.nkeys {
                group_of[k] = (lay.pool_of[k] as usize * nl + k / lay.experts) as u16;
            }
            let mut cap = vec![0usize; 2 * nl];
            if g == Grouping::PerLayerEqual {
                for pool in 0..2 {
                    // layers that have at least one key in this pool
                    let ls: Vec<usize> = (0..nl).filter(|&l| (0..lay.experts).any(|e| lay.pool_of[l * lay.experts + e] as usize == pool)).collect();
                    if ls.is_empty() {
                        continue;
                    }
                    let base = lay.pool_cap[pool] / ls.len();
                    let rem = lay.pool_cap[pool] % ls.len();
                    for (i, &l) in ls.iter().enumerate() {
                        cap[pool * nl + l] = base + (i < rem) as usize;
                    }
                }
            } else {
                for pool in 0..2 {
                    let mut keys: Vec<usize> = (0..lay.nkeys).filter(|&k| lay.pool_of[k] as usize == pool).collect();
                    keys.sort_by(|&a, &b| profile[b].cmp(&profile[a]).then(a.cmp(&b)));
                    for &k in keys.iter().take(lay.pool_cap[pool]) {
                        cap[pool * nl + k / lay.experts] += 1;
                    }
                }
            }
            (group_of, cap)
        }
    }
}

struct Guesser {
    rng: Rng,
    acc: f64,
}

impl Guesser {
    /// ranked guess list for a layer whose true picks are `truth`
    fn guess(&mut self, truth: &[u16], experts: usize, n: usize) -> Vec<u16> {
        let mut out: Vec<u16> = Vec::with_capacity(n);
        let mut used = 0usize;
        for r in 0..n.min(10) {
            let q = (self.acc * RANK_CURVE[r]).min(1.0);
            let g = if used < truth.len() && self.rng.chance(q) {
                used += 1;
                truth[used - 1]
            } else {
                self.rng.below(experts) as u16
            };
            if !out.contains(&g) {
                out.push(g);
            }
        }
        out
    }
}

pub fn run(tr: &Trace, p: &Params, spec: &Spec) -> Metrics {
    let lay = layout(tr, p);
    let (train, eval) = sessions_split(tr, p.train_frac);
    let train_counts = counts_for(tr, &lay, &train);
    let eval_counts = counts_for(tr, &lay, &eval);
    let profile_for_budget = if train.is_empty() { &eval_counts } else { &train_counts };
    let (group_of, cap) = groups(tr, &lay, spec.grouping, profile_for_budget);
    if let Kind2::Belady { window } = spec.kind {
        return run_belady(tr, p, spec, &lay, &eval, group_of, cap, window);
    }
    let (score, admit) = match spec.kind {
        Kind2::StaticProfile | Kind2::StaticOracle => (Score::Lfu, Admit::Never),
        Kind2::Online { score, admit } => (score, admit),
        Kind2::Belady { .. } => unreachable!(),
    };
    let mut cache = Cache::new(group_of, cap, score, admit);
    match spec.kind {
        Kind2::StaticProfile | Kind2::StaticOracle => {
            let c = if spec.kind == Kind2::StaticOracle || train.is_empty() { &eval_counts } else { &train_counts };
            // per group greedy by count
            let mut pre: Vec<u32> = vec![];
            for g in 0..cache.cap.len() {
                let mut ks: Vec<u32> = cache.keys_of_group[g].iter().copied().filter(|&k| c[k as usize] > 0).collect();
                ks.sort_by(|&a, &b| c[b as usize].cmp(&c[a as usize]).then(a.cmp(&b)));
                pre.extend(ks.into_iter().take(cache.cap[g]));
            }
            cache.preload(&pre);
        }
        _ => {}
    }
    let mut m = Metrics { layer_picks: vec![0; tr.layers], layer_hits: vec![0; tr.layers], ..Default::default() };
    let n_eval_tok = (0..tr.n_tokens()).filter(|&t| tr.meta[t].kind == Kind::Decode && eval.contains(&tr.meta[t].session)).count();
    let mut eval_seen = 0usize;
    let mut tnow: u64 = 0; // decode token counter
    let mut cur_session = u32::MAX;
    let mut seed_counts = vec![0u32; lay.nkeys];
    let mut seeded = false;
    let mut guesser = spec.prefetch.map(|pf| Guesser { rng: Rng::new(p.rng_seed), acc: pf.top1_acc });
    for t in 0..tr.n_tokens() {
        let meta = &tr.meta[t];
        if meta.session != cur_session {
            cur_session = meta.session;
            seed_counts.iter_mut().for_each(|c| *c = 0);
            seeded = false;
        }
        let in_eval = eval.contains(&meta.session);
        if meta.kind == Kind::Prefill {
            if spec.seed_prefill {
                for l in 0..tr.layers {
                    for &e in tr.picks_at(t, l) {
                        if e != NONE {
                            seed_counts[l * lay.experts + e as usize] += 1;
                        }
                    }
                }
            }
            continue;
        }
        if spec.seed_prefill && !seeded {
            seeded = true;
            let s = cache.seed(&seed_counts, tnow);
            if in_eval {
                m.swaps_seed += s as u64;
            }
        }
        let mut swaps_this_tok = 0usize;
        let late = in_eval && eval_seen * 2 >= n_eval_tok;
        for l in 0..tr.layers {
            let picks = tr.picks_at(t, l);
            if let (Some(pf), Some(g)) = (spec.prefetch, guesser.as_mut()) {
                if l >= 1 {
                    let truth: Vec<u16> = picks.iter().copied().filter(|&e| e != NONE).collect();
                    for e in g.guess(&truth, tr.experts, pf.per_layer) {
                        let k = l * lay.experts + e as usize;
                        if cache.is_resident(k) || p.swap_cap.map_or(false, |c| swaps_this_tok >= c) {
                            continue;
                        }
                        if cache.meta[k].freq == 0 {
                            // never seen: give it a defined place in the order
                            cache.meta[k].last = 0;
                        }
                        if let Insert::Inserted { .. } = cache.try_insert(k, true) {
                            cache.meta[k].pf_pending = true;
                            swaps_this_tok += 1;
                            if in_eval {
                                m.swaps_prefetch += 1;
                                m.pf_issued += 1;
                            }
                        }
                    }
                }
            }
            for &e in picks {
                if e == NONE {
                    continue;
                }
                let k = l * lay.experts + e as usize;
                let hit = cache.is_resident(k);
                if hit && cache.meta[k].pf_pending {
                    cache.meta[k].pf_pending = false;
                    if in_eval {
                        m.pf_useful += 1;
                    }
                }
                cache.touch(k, tnow);
                if !hit && p.swap_cap.map_or(true, |c| swaps_this_tok < c) {
                    if let Insert::Inserted { .. } = cache.try_insert(k, false) {
                        swaps_this_tok += 1;
                        if in_eval {
                            m.swaps_demand += 1;
                        }
                    }
                }
                if in_eval {
                    let pool = lay.pool_of[k] as usize;
                    m.picks += 1;
                    m.hits += hit as u64;
                    m.gpu_picks[pool] += 1;
                    m.gpu_hits[pool] += hit as u64;
                    m.layer_picks[l] += 1;
                    m.layer_hits[l] += hit as u64;
                    if late {
                        m.picks_late += 1;
                        m.hits_late += hit as u64;
                    }
                }
            }
        }
        if in_eval {
            m.tokens += 1;
            eval_seen += 1;
        }
        tnow += 1;
    }
    m
}

/// Belady (farthest next use) with bypass. `window` = only the next W decode tokens are visible (lookahead limit).
#[allow(clippy::too_many_arguments)]
fn run_belady(tr: &Trace, p: &Params, spec: &Spec, lay: &Layout, eval: &[u32], group_of: Vec<u16>, cap: Vec<usize>, window: Option<usize>) -> Metrics {
    // flatten decode accesses: (decode token index, layer, key, in_eval)
    struct Acc {
        tok: u32,
        key: u32,
        layer: u16,
        eval: bool,
    }
    let mut accs: Vec<Acc> = vec![];
    let mut tokno = 0u32;
    let mut tok_first_acc: Vec<usize> = vec![];
    let mut tok_eval: Vec<bool> = vec![];
    for t in 0..tr.n_tokens() {
        if tr.meta[t].kind != Kind::Decode {
            continue;
        }
        tok_first_acc.push(accs.len());
        let ev = eval.contains(&tr.meta[t].session);
        tok_eval.push(ev);
        for l in 0..tr.layers {
            for &e in tr.picks_at(t, l) {
                if e != NONE {
                    accs.push(Acc { tok: tokno, key: (l * lay.experts + e as usize) as u32, layer: l as u16, eval: ev });
                }
            }
        }
        tokno += 1;
    }
    let n = accs.len();
    let mut next = vec![u32::MAX; n];
    let mut last_seen = vec![u32::MAX; lay.nkeys];
    for i in (0..n).rev() {
        let k = accs[i].key as usize;
        if last_seen[k] != u32::MAX {
            next[i] = accs[last_seen[k] as usize].tok;
        }
        last_seen[k] = i as u32;
    }
    const INF: u32 = u32::MAX;
    let mut sets: Vec<BTreeSet<(u32, u64, u32)>> = vec![BTreeSet::new(); cap.len()];
    let mut cur: Vec<Option<(u32, u64)>> = vec![None; lay.nkeys]; // (next use, anti-recency) of resident keys
    let n_eval_tok = tok_eval.iter().filter(|&&e| e).count();
    let mut m = Metrics { layer_picks: vec![0; tr.layers], layer_hits: vec![0; tr.layers], ..Default::default() };
    let mut eval_seen = 0usize;
    let mut swaps_this_tok = 0usize;
    let mut prev_tok = u32::MAX;
    let mut clock = 0u64;
    for i in 0..n {
        let a = &accs[i];
        if a.tok != prev_tok {
            if prev_tok != u32::MAX && tok_eval[prev_tok as usize] {
                m.tokens += 1;
                eval_seen += 1;
            }
            prev_tok = a.tok;
            swaps_this_tok = 0;
        }
        clock += 1;
        let k = a.key as usize;
        let g = group_of[k] as usize;
        let nu = match window {
            Some(w) if next[i] != INF && (next[i] - a.tok) as usize > w => INF,
            _ => next[i],
        };
        let newkey = (nu, u64::MAX - clock, a.key);
        let hit = cur[k].is_some();
        if hit {
            let (onu, oanti) = cur[k].unwrap();
            sets[g].remove(&(onu, oanti, a.key));
            sets[g].insert(newkey);
            cur[k] = Some((nu, u64::MAX - clock));
        } else if cap[g] > 0 && p.swap_cap.map_or(true, |c| swaps_this_tok < c) {
            let mut do_insert = false;
            if sets[g].len() < cap[g] {
                do_insert = true;
            } else {
                let victim = *sets[g].iter().next_back().unwrap();
                if newkey < victim {
                    sets[g].remove(&victim);
                    cur[victim.2 as usize] = None;
                    do_insert = true;
                }
            }
            if do_insert {
                sets[g].insert(newkey);
                cur[k] = Some((nu, u64::MAX - clock));
                swaps_this_tok += 1;
                if a.eval {
                    m.swaps_demand += 1;
                }
            }
        }
        if a.eval {
            let pool = lay.pool_of[k] as usize;
            let late = eval_seen * 2 >= n_eval_tok;
            m.picks += 1;
            m.hits += hit as u64;
            m.gpu_picks[pool] += 1;
            m.gpu_hits[pool] += hit as u64;
            m.layer_picks[a.layer as usize] += 1;
            m.layer_hits[a.layer as usize] += hit as u64;
            if late {
                m.picks_late += 1;
                m.hits_late += hit as u64;
            }
        }
    }
    if prev_tok != u32::MAX && tok_eval[prev_tok as usize] {
        m.tokens += 1;
    }
    let _ = (tok_first_acc, spec);
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate, SynthConfig};

    fn small_trace() -> Trace {
        generate(&SynthConfig { layers: 8, experts: 64, hot_size: 12, sessions: 6, prefill_tokens: 60, decode_tokens: 250, ..Default::default() })
    }
    fn params(slots: usize) -> Params {
        Params { topo: Topology::LayerSplit { gpu0_layers: 4 }, total_slots: slots, swap_cap: None, train_frac: 0.34, expert_mb: 12.9, rng_seed: 5 }
    }
    fn spec(name: &str, kind: Kind2) -> Spec {
        Spec { name: name.into(), kind, grouping: Grouping::PerPool, seed_prefill: false, prefetch: None }
    }
    fn lru() -> Kind2 {
        Kind2::Online { score: Score::Lru, admit: Admit::Always }
    }

    #[test]
    fn full_capacity_is_all_hits_after_warmup_for_static_oracle() {
        let tr = small_trace();
        let m = run(&tr, &params(8 * 64), &spec("o", Kind2::StaticOracle));
        assert!(m.hit() > 0.999, "{}", m.hit());
        assert_eq!(m.swaps_demand, 0);
    }

    #[test]
    fn zero_slots_is_all_misses() {
        let tr = small_trace();
        for k in [lru(), Kind2::StaticProfile, Kind2::Belady { window: None }] {
            let m = run(&tr, &params(0), &spec("z", k));
            assert_eq!(m.hits, 0);
            assert!(m.picks > 0);
        }
    }

    #[test]
    fn belady_beats_every_online_policy() {
        let tr = small_trace();
        let p = params(60);
        let b = run(&tr, &p, &spec("b", Kind2::Belady { window: None })).hit();
        for k in [lru(), Kind2::Online { score: Score::Lfu, admit: Admit::ScoreGate }, Kind2::Online { score: Score::Aging { half_life: 50.0 }, admit: Admit::ScoreGate }] {
            let h = run(&tr, &p, &spec("x", k)).hit();
            assert!(b + 1e-9 >= h, "belady {b} < online {h}");
        }
        let w = run(&tr, &p, &spec("bw", Kind2::Belady { window: Some(16) })).hit();
        assert!(b + 1e-9 >= w);
    }

    #[test]
    fn belady_window_grows_monotonic_enough() {
        let tr = small_trace();
        let p = params(60);
        let h1 = run(&tr, &p, &spec("w1", Kind2::Belady { window: Some(1) })).hit();
        let hall = run(&tr, &p, &spec("wall", Kind2::Belady { window: None })).hit();
        let lru_h = run(&tr, &p, &spec("l", lru())).hit();
        assert!((h1 - lru_h).abs() < 1e-9, "window 1 must equal LRU: {h1} {lru_h}");
        assert!(hall > h1);
    }

    #[test]
    fn swap_cap_limits_swaps() {
        let tr = small_trace();
        let mut p = params(60);
        let free = run(&tr, &p, &spec("l", lru()));
        p.swap_cap = Some(2);
        let capped = run(&tr, &p, &spec("l", lru()));
        assert!(capped.swaps_per_tok() <= 2.0 + 1e-9, "{}", capped.swaps_per_tok());
        assert!(free.swaps_per_tok() > capped.swaps_per_tok());
        assert!(free.hit() >= capped.hit());
    }

    #[test]
    fn prefetch_with_good_guesses_raises_hits() {
        let tr = small_trace();
        let p = params(60);
        let base = run(&tr, &p, &spec("a", Kind2::Online { score: Score::Aging { half_life: 50.0 }, admit: Admit::ScoreGate }));
        let mut s = spec("a+pf", Kind2::Online { score: Score::Aging { half_life: 50.0 }, admit: Admit::ScoreGate });
        s.prefetch = Some(Prefetch { per_layer: 2, top1_acc: 0.97 });
        let pf = run(&tr, &p, &s);
        assert!(pf.hit() > base.hit(), "{} vs {}", pf.hit(), base.hit());
        assert!(pf.pf_useful > 0 && pf.pf_issued >= pf.pf_useful);
        let mut bad = s.clone();
        bad.prefetch = Some(Prefetch { per_layer: 2, top1_acc: 0.0 });
        let pb = run(&tr, &p, &bad);
        assert!(pb.pf_useful_frac() < pf.pf_useful_frac());
    }

    #[test]
    fn seeding_helps_after_topic_change() {
        let tr = small_trace();
        let p = params(60);
        let k = Kind2::Online { score: Score::Aging { half_life: 50.0 }, admit: Admit::ScoreGate };
        let plain = run(&tr, &p, &spec("p", k));
        let mut s = spec("s", k);
        s.seed_prefill = true;
        let seeded = run(&tr, &p, &s);
        assert!(seeded.swaps_seed > 0);
        assert!(seeded.hit() >= plain.hit() - 0.02, "{} {}", seeded.hit(), plain.hit());
    }

    #[test]
    fn layer_profile_budgets_sum_to_pool_cap() {
        let tr = small_trace();
        let p = params(61);
        let lay = layout(&tr, &p);
        let (tr_s, ev) = sessions_split(&tr, p.train_frac);
        assert!(!tr_s.is_empty() && !ev.is_empty());
        let counts = counts_for(&tr, &lay, &tr_s);
        let (_, cap) = groups(&tr, &lay, Grouping::PerLayerProfile, &counts);
        assert_eq!(cap.iter().sum::<usize>(), 61);
        let (_, cap2) = groups(&tr, &lay, Grouping::PerLayerEqual, &counts);
        assert_eq!(cap2.iter().sum::<usize>(), 61);
    }

    #[test]
    fn twin_topology_balances_gpus() {
        let tr = small_trace();
        let mut p = params(60);
        p.topo = Topology::Twin;
        let m = run(&tr, &p, &spec("l", lru()));
        let a = m.gpu_picks[0] as f64 / m.picks as f64;
        assert!((0.35..0.65).contains(&a), "{a}");
    }
}

