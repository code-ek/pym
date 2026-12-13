//! pymsim: command line for the Pym expert-cache simulator.
//!   pymsim gen OUT.pymt [--sessions N] [--decode N] [--prefill N] [--seed N]
//!   pymsim info FILE
//!   pymsim convert-maya IN.bin OUT.pymt [--prefill-min-t N]
//!   pymsim calibrate
//!   pymsim run [--trace FILE] [--maya FILE] [--quick] [--out FILE.md]

use pym_sim::gen::{generate, oracle_hit, reuse_stats, SynthConfig};
use pym_sim::report::{full_report, BUDGETS};
use pym_sim::sim::Topology;
use pym_sim::trace::Trace;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn load(args: &[String]) -> Trace {
    if let Some(p) = arg(args, "--trace") {
        return Trace::read(&mut BufReader::new(File::open(&p).expect("open trace"))).expect("read trace");
    }
    if let Some(p) = arg(args, "--maya") {
        let data = std::fs::read(&p).expect("read maya trace");
        return Trace::from_maya_rtrace(&data, arg(args, "--prefill-min-t").and_then(|v| v.parse().ok()).unwrap_or(16)).expect("parse maya trace");
    }
    eprintln!("no --trace or --maya given: using the SYNTHETIC trace");
    generate(&synth_cfg(args))
}

fn synth_cfg(args: &[String]) -> SynthConfig {
    let mut c = SynthConfig::default();
    if let Some(v) = arg(args, "--sessions").and_then(|v| v.parse().ok()) {
        c.sessions = v;
    }
    if let Some(v) = arg(args, "--decode").and_then(|v| v.parse().ok()) {
        c.decode_tokens = v;
    }
    if let Some(v) = arg(args, "--prefill").and_then(|v| v.parse().ok()) {
        c.prefill_tokens = v;
    }
    if let Some(v) = arg(args, "--seed").and_then(|v| v.parse().ok()) {
        c.seed = v;
    }
    c
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("gen") => {
            let out = args.get(1).expect("OUT path");
            let tr = generate(&synth_cfg(&args));
            tr.write(&mut BufWriter::new(File::create(out).unwrap())).unwrap();
            println!("wrote {} tokens ({} decode, {} sessions) to {}", tr.n_tokens(), tr.n_decode(), tr.n_sessions(), out);
        }
        Some("info") => {
            let tr = Trace::read(&mut BufReader::new(File::open(args.get(1).expect("FILE")).unwrap())).unwrap();
            println!("{}\nlayers {} experts {} k {} tokens {} decode {} sessions {} synthetic {}", tr.label, tr.layers, tr.experts, tr.k, tr.n_tokens(), tr.n_decode(), tr.n_sessions(), tr.synthetic);
            let (a, b, c) = reuse_stats(&tr, None);
            println!("reuse t+1 {:.1}% t+2 {:.1}% t+1..t+8 {:.1}%", 100.0 * a, 100.0 * b, 100.0 * c);
        }
        Some("convert-maya") => {
            let data = std::fs::read(args.get(1).expect("IN")).unwrap();
            let tr = Trace::from_maya_rtrace(&data, arg(&args, "--prefill-min-t").and_then(|v| v.parse().ok()).unwrap_or(16)).unwrap();
            tr.write(&mut BufWriter::new(File::create(args.get(2).expect("OUT")).unwrap())).unwrap();
            println!("converted {} tokens", tr.n_tokens());
        }
        Some("calibrate") => {
            // one 348-token session like BT_01, compare with the MEASURED summaries
            let cfg = SynthConfig { sessions: 1, prefill_tokens: 0, decode_tokens: 348, ..synth_cfg(&args) };
            let tr = generate(&cfg);
            let (r1, r2, r8) = reuse_stats(&tr, Some(0));
            let per_layer: Vec<usize> = (0..40).map(|l| if l < 12 { 106 } else { 45 }).collect();
            let (ol, og) = oracle_hit(&tr, Some(0), &per_layer);
            println!("metric                      synthetic   BT_01 MEASURED (348 prose tokens, 2541 slots, split 12/28)");
            println!("reuse t+1                   {:>8.1}%   37.6%", 100.0 * r1);
            println!("reuse t+2                   {:>8.1}%   31.1%", 100.0 * r2);
            println!("reuse any of t+1..t+8       {:>8.1}%   65.2%", 100.0 * r8);
            println!("oracle per-layer hit        {:>8.1}%   80.9%", 100.0 * ol);
            println!("oracle global hit           {:>8.1}%   87.5%", 100.0 * og);
        }
        Some("calib") => {
            // sanity check against the one REAL per-request number: old engine VRAM hit 0.558 mean over 288 requests
            // with 1834 expert slots (metrics snapshot) and a learned static profile plus promotion.
            let tr = load(&args);
            let p = pym_sim::sim::Params { topo: Topology::LayerSplit { gpu0_layers: 12 }, total_slots: 1834, swap_cap: Some(40), train_frac: 0.4, expert_mb: 12.9, rng_seed: 11 };
            let specs: Vec<_> = pym_sim::report::core_policies().into_iter().filter(|s| s.name.starts_with("static") || s.name == "LRU" || s.name == "aging H=256 tokens").collect();
            println!("REAL old engine (MEASURED, history_all.jsonl): mean per-request hit 55.8 %, p10 46.5, p50 58.2, p90 62.7, at 1834 slots");
            println!("{}", pym_sim::report::table(&pym_sim::report::run_all(&tr, &p, &specs), 12.9));
        }
        Some("run") => {
            let tr = load(&args);
            let quick = args.iter().any(|a| a == "--quick");
            let tops = [Topology::LayerSplit { gpu0_layers: 12 }, Topology::Twin];
            let caps: Vec<Option<usize>> = if quick { vec![Some(40)] } else { vec![None, Some(80), Some(40), Some(20)] };
            let budgets: Vec<(&str, usize)> = if quick { vec![BUDGETS[1]] } else { BUDGETS.to_vec() };
            let tops: Vec<Topology> = if quick { vec![tops[0]] } else { tops.to_vec() };
            let rep = full_report(&tr, 12.9, &caps, &tops, &budgets);
            match arg(&args, "--out") {
                Some(p) => File::create(p).unwrap().write_all(rep.as_bytes()).unwrap(),
                None => print!("{rep}"),
            }
        }
        _ => eprintln!("usage: pymsim gen|info|convert-maya|calibrate|run (see source header)"),
    }
}
