//! pym-cpu-bench: micro-benchmark of the quantised dot kernels and of the whole lane protocol.
//! Logic check on this Mac (scalar kernels, mock NUMA), speed measurement on the node (AVX2, real NUMA).
//!   cargo run --release -p pym-cpu --bin pym-cpu-bench -- [--kernels] [--lane] [--overhead]
//!     [--hidden 5120] [--inter 2304] [--fmt iq2xxs,iq2xxs,iq3xxs] [--layers 2] [--experts 16]
//!     [--parts 4] [--threads 9] [--inter-split] [--tokens 1] [--picks 3] [--iters 300] [--spin 200000] [--scalar] [--mock]

use pym_cpu::dot::{have_avx2, row_dot, ActRef, RowDot};
use pym_cpu::lane::{CpuLane, LaneConfig, Pick};
use pym_cpu::numa::Topology;
use pym_cpu::quant::*;
use pym_cpu::store::{ExpertStore, Split, SyntheticSource};
use std::sync::Arc;
use std::time::Instant;

fn arg<T: std::str::FromStr>(a: &[String], n: &str, d: T) -> T {
    a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn flag(a: &[String], n: &str) -> bool {
    a.iter().any(|x| x == n)
}
fn parse_fmt(s: &str) -> Format {
    match s.to_lowercase().replace('_', "").as_str() {
        "iq2xxs" => Format::Iq2Xxs,
        "iq2xs" => Format::Iq2Xs,
        "iq2s" => Format::Iq2S,
        "iq3xxs" => Format::Iq3Xxs,
        "iq3s" => Format::Iq3S,
        "q80" | "q8" => Format::Q8_0,
        "mxfp4" => Format::Mxfp4,
        "iq4nl" => Format::Iq4Nl,
        o => panic!("unknown format {o}"),
    }
}
fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)]
}

fn kernels(a: &[String]) {
    let hidden: usize = arg(a, "--hidden", 5120);
    let rows: usize = arg(a, "--rows", 2304);
    println!("== single thread kernels: {rows} rows x {hidden} cols per matrix (one expert gate matrix), AVX2 on this CPU: {}", have_avx2());
    println!("{:8} {:>9} {:>10} {:>10} {:>10}", "format", "kernel", "us/matrix", "GB/s", "Gw/s");
    let x: Vec<f32> = (0..hidden).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0).collect();
    for f in Format::ALL {
        // build one matrix of random blocks directly
        let rb = f.row_bytes(hidden);
        let mut mat = vec![0u8; rows * rb];
        let mut s = 88172645463325252u64;
        for b in mat.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s >> 24) as u8;
        }
        for blk in mat.chunks_mut(f.block_bytes()) {
            if f == Format::Mxfp4 {
                blk[0] = 120;
            } else {
                blk[..2].copy_from_slice(&f32_to_f16(0.03).to_le_bytes());
            }
        }
        let xq = QuantAct::new(&x, true, true);
        let act = match f.act_kind() {
            ActKind::Q8K => ActRef::K(xq.q8k.as_ref().unwrap().view()),
            ActKind::Q8_0 => ActRef::Z(xq.q8_0.as_ref().unwrap().view()),
        };
        for (name, scalar) in [("scalar", true), ("simd", false)] {
            if !scalar && !have_avx2() {
                continue;
            }
            let k = row_dot(f, scalar);
            let reps = if scalar { 3 } else { 30 };
            let mut sink = 0f32;
            let t = Instant::now();
            for _ in 0..reps {
                for r in 0..rows {
                    let row = &mat[r * rb..(r + 1) * rb];
                    sink += match (&k, &act) {
                        (RowDot::K(f), ActRef::K(a)) => f(row, a),
                        (RowDot::Z(f), ActRef::Z(a)) => f(row, a),
                        _ => unreachable!(),
                    };
                }
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let bytes = (rows * rb) as f64;
            println!("{:8} {:>9} {:>10.0} {:>10.2} {:>10.2}   (sink {:.1})", f.name(), name, us, bytes / us / 1e3, (rows * hidden) as f64 / us / 1e3, sink);
        }
    }
}

fn lane(a: &[String]) {
    let hidden: usize = arg(a, "--hidden", 5120);
    let inter: usize = arg(a, "--inter", 2304);
    let layers: usize = arg(a, "--layers", 2);
    let experts: usize = arg(a, "--experts", 16);
    let parts: usize = arg(a, "--parts", 4);
    let threads: usize = arg(a, "--threads", 9);
    let tokens: usize = arg(a, "--tokens", 1);
    let npick: usize = arg(a, "--picks", 3);
    let iters: usize = arg(a, "--iters", 300);
    let spin: u32 = arg(a, "--spin", 200_000);
    let fmts: Vec<Format> = arg(a, "--fmt", "iq2xxs,iq2xxs,iq3xxs".to_string()).split(',').map(parse_fmt).collect();
    let fm = if fmts.len() == 3 { [fmts[0], fmts[1], fmts[2]] } else { [fmts[0]; 3] };
    let topo = if flag(a, "--mock") { Topology::mock(parts, threads) } else { Topology::detect() };
    println!("== lane: {layers} layers x {experts} experts, hidden {hidden} inter {inter}, formats {:?}, parts {parts} x {threads} threads, NUMA nodes {} (mocked {}), simd {}", fm.map(|f| f.name()), topo.nodes.len(), topo.mocked, have_avx2() && !flag(a, "--scalar"));
    let t = Instant::now();
    let src = SyntheticSource::new(layers, experts, hidden, inter, fm, 11);
    let store = Arc::new(ExpertStore::build(&src, &topo, parts, if flag(a, "--inter-split") { Split::InterBlocks } else { Split::Rows }));
    println!("store built in {:.1}s, {:.0} MB, placements {:?}", t.elapsed().as_secs_f64(), store.arena_bytes() as f64 / 1e6, store.placements());
    let per_expert = store.expert_bytes(0);
    drop(src);
    let cfg = LaneConfig { threads_per_part: threads, spin_iters: spin, pin: !flag(a, "--nopin"), force_scalar: flag(a, "--scalar"), ..Default::default() };
    let mut lane = CpuLane::new(store, &topo, cfg);
    let x: Vec<f32> = (0..tokens * hidden).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0).collect();
    let mut out = vec![0f32; tokens * hidden];
    let mut seed = 12345u64;
    let mut lat = vec![];
    let mut layer = 0;
    for it in 0..iters + 20 {
        let mut picks = vec![];
        for t in 0..tokens {
            let mut ch = vec![];
            while ch.len() < npick {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let e = ((seed >> 33) % experts as u64) as u32;
                if !ch.contains(&e) {
                    ch.push(e);
                }
            }
            for e in ch {
                picks.push(Pick { expert: e, token: t as u16, weight: 0.25 });
            }
        }
        let t0 = Instant::now();
        lane.run(layer, tokens, &x, &picks, &mut out);
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if it >= 20 {
            lat.push(dt);
        }
        layer = (layer + 1) % layers;
    }
    let mean = lat.iter().sum::<f64>() / lat.len() as f64;
    let mut l2 = lat.clone();
    let (p50, p90, p99) = (pct(&mut l2, 0.5), pct(&mut l2, 0.9), pct(&mut l2, 0.99));
    let bytes = (npick * tokens) as f64 * per_expert as f64;
    println!("job latency us: mean {mean:.0} p50 {p50:.0} p90 {p90:.0} p99 {p99:.0}   ({npick} experts x {tokens} tokens, {:.1} MB of weights per job)", bytes / 1e6);
    println!("effective weight bandwidth at p50: {:.1} GB/s  ({:.2} ms per token if 40 layers each had this job)", bytes / p50 / 1e3, p50 * 40.0 / 1e3);
    println!("parks {} jobs {}", lane.stats().parks.load(std::sync::atomic::Ordering::Relaxed), lane.stats().jobs.load(std::sync::atomic::Ordering::Relaxed));
    if flag(a, "--overhead") {
        let xq0 = x[..hidden].to_vec();
        let t0 = Instant::now();
        for _ in 0..1000 {
            let _ = lane.quantise_only(0, &xq0);
        }
        println!("quantise one layer input once: {:.2} us", t0.elapsed().as_secs_f64() * 1e6 / 1000.0);
        let mut e = vec![];
        for i in 0..2000 {
            let l = (layer + i) % layers;
            // keep cyclic order
            let t0 = Instant::now();
            lane.run((layer + i) % layers, 1, &x[..hidden], &[], &mut out[..hidden]);
            e.push(t0.elapsed().as_secs_f64() * 1e6);
            let _ = l;
        }
        println!("empty job round trip (flag publish, all teams see it, done counters, caller wait): p50 {:.1} us p99 {:.1} us", pct(&mut e.clone(), 0.5), pct(&mut e, 0.99));
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let all = !flag(&a, "--kernels") && !flag(&a, "--lane");
    if flag(&a, "--kernels") || all {
        kernels(&a);
    }
    if flag(&a, "--lane") || all {
        lane(&a);
    }
}
