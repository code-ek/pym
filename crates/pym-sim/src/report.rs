//! The policy matrix and the markdown tables.

use crate::cache::{Admit, Score};
use crate::sim::{run, Grouping, Kind2, Metrics, Params, Prefetch, Spec, Topology};
use crate::trace::Trace;

pub fn spec(name: &str, kind: Kind2, grouping: Grouping, seed: bool, pf: Option<Prefetch>) -> Spec {
    Spec { name: name.to_string(), kind, grouping, seed_prefill: seed, prefetch: pf }
}

/// VRAM budgets for experts, from PERF_MODEL.md section 3 (slots of 12.9 MB over both cards).
pub const BUDGETS: [(&str, usize); 3] = [
    ("maya-like 25 GB (1939 slots)", 1939),
    ("new, drafter in VRAM 27 GB (2094)", 2094),
    ("new, drafter in host RAM 35.6 GB (2752)", 2752),
];

pub fn core_policies() -> Vec<Spec> {
    let aging = |h: f64| Kind2::Online { score: Score::Aging { half_life: h }, admit: Admit::ScoreGate };
    let lru = Kind2::Online { score: Score::Lru, admit: Admit::Always };
    let lfu = Kind2::Online { score: Score::Lfu, admit: Admit::ScoreGate };
    vec![
        spec("static profile (train sessions)", Kind2::StaticProfile, Grouping::PerPool, false, None),
        spec("static, per-layer budgets from profile", Kind2::StaticProfile, Grouping::PerLayerProfile, false, None),
        spec("static ORACLE (profile = eval data)", Kind2::StaticOracle, Grouping::PerPool, false, None),
        spec("LRU", lru, Grouping::PerPool, false, None),
        spec("LFU (persistent counts, gate)", lfu, Grouping::PerPool, false, None),
        spec("aging H=64 tokens", aging(64.0), Grouping::PerPool, false, None),
        spec("aging H=256 tokens", aging(256.0), Grouping::PerPool, false, None),
        spec("aging H=1024 tokens", aging(1024.0), Grouping::PerPool, false, None),
        spec("LRU, equal slots per layer", lru, Grouping::PerLayerEqual, false, None),
        spec("LRU, profile slots per layer", lru, Grouping::PerLayerProfile, false, None),
        spec("aging256, profile slots per layer", aging(256.0), Grouping::PerLayerProfile, false, None),
        spec("prompt-seeded aging256", aging(256.0), Grouping::PerPool, true, None),
        spec("prompt-seeded aging256, profile layers", aging(256.0), Grouping::PerLayerProfile, true, None),
        spec("aging256 + prefetch top1 (acc .92)", aging(256.0), Grouping::PerPool, false, Some(Prefetch { per_layer: 1, top1_acc: 0.92 })),
        spec("aging256 + prefetch top2 (acc .92)", aging(256.0), Grouping::PerPool, false, Some(Prefetch { per_layer: 2, top1_acc: 0.92 })),
        spec("aging256 + prefetch top3 (acc .92)", aging(256.0), Grouping::PerPool, false, Some(Prefetch { per_layer: 3, top1_acc: 0.92 })),
        spec("aging256 + prefetch top2 (acc .87)", aging(256.0), Grouping::PerPool, false, Some(Prefetch { per_layer: 2, top1_acc: 0.87 })),
        spec("aging256 + prefetch top2 (acc .97)", aging(256.0), Grouping::PerPool, false, Some(Prefetch { per_layer: 2, top1_acc: 0.97 })),
        spec("LRU + prefetch top2 (acc .92)", lru, Grouping::PerPool, false, Some(Prefetch { per_layer: 2, top1_acc: 0.92 })),
        spec("seeded aging256 + prefetch top2", aging(256.0), Grouping::PerPool, true, Some(Prefetch { per_layer: 2, top1_acc: 0.92 })),
        spec("Belady, 16-token lookahead", Kind2::Belady { window: Some(16) }, Grouping::PerPool, false, None),
        spec("Belady, 64-token lookahead", Kind2::Belady { window: Some(64) }, Grouping::PerPool, false, None),
        spec("Belady, 256-token lookahead", Kind2::Belady { window: Some(256) }, Grouping::PerPool, false, None),
        spec("Belady, full future (upper bound)", Kind2::Belady { window: None }, Grouping::PerPool, false, None),
    ]
}

pub struct Row {
    pub name: String,
    pub m: Metrics,
}

pub fn run_all(tr: &Trace, base: &Params, specs: &[Spec]) -> Vec<Row> {
    let mut out: Vec<Option<Row>> = (0..specs.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        let mut hs = vec![];
        for (i, sp) in specs.iter().enumerate() {
            hs.push((i, s.spawn(move || run(tr, base, sp))));
        }
        for (i, h) in hs {
            out[i] = Some(Row { name: specs[i].name.clone(), m: h.join().unwrap() });
        }
    });
    out.into_iter().map(|x| x.unwrap()).collect()
}

pub fn table(rows: &[Row], expert_mb: f64) -> String {
    let mut s = String::new();
    s.push_str("| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |\n");
    s.push_str("|---|---|---|---|---|---|---|---|---|---|\n");
    for r in rows {
        let m = &r.m;
        s.push_str(&format!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.0} | {:.0} | {:.0} | {:.1} | {:.1} | {} |\n",
            r.name,
            100.0 * m.hit(),
            100.0 * m.hit_late(),
            m.swaps_per_tok(),
            m.swaps_per_tok() * expert_mb,
            m.seed_per_tok() * expert_mb,
            m.misses_per_tok(),
            100.0 * m.gpu_hit(0),
            100.0 * m.gpu_hit(1),
            if m.pf_issued > 0 { format!("{:.0}", 100.0 * m.pf_useful_frac()) } else { "-".into() },
        ));
    }
    s
}

pub fn full_report(tr: &Trace, expert_mb: f64, caps: &[Option<usize>], tops: &[Topology], budgets: &[(&str, usize)]) -> String {
    let specs = core_policies();
    let mut out = String::new();
    out.push_str(&format!(
        "Trace: {} | {} layers, {} experts, top-{} | {} sessions, {} decode tokens | {}\n\n",
        tr.label,
        tr.layers,
        tr.experts,
        tr.k,
        tr.n_sessions(),
        tr.n_decode(),
        if tr.synthetic { "SYNTHETIC DATA, rankings are not evidence about the real model" } else { "real trace" }
    ));
    for top in tops {
        for (bname, slots) in budgets {
            for cap in caps {
                let p = Params { topo: *top, total_slots: *slots, swap_cap: *cap, train_frac: 0.4, expert_mb, rng_seed: 11 };
                let rows = run_all(tr, &p, &specs);
                out.push_str(&format!(
                    "### {} | budget {} | swap cap {}\n\n",
                    top.name(),
                    bname,
                    cap.map_or("unlimited".to_string(), |c| format!("{c} per token"))
                ));
                out.push_str(&table(&rows, expert_mb));
                out.push('\n');
            }
        }
    }
    out
}
