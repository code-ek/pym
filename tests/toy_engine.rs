//! End to end checks of the engine on the toy model: GGUF conversion, layer by layer comparison with the Python oracle,
//! chunking and rollback exactness, KV export/import/rebuild, the pym-cpu lane, the generic quant path, routing traces.
//!
//! TOLERANCES:
//! - exact profile against the Python oracle, per dumped tensor: relative L2 <= 5e-6. The oracle computes in float64 and
//!   dumps float32, the engine stores float32 and accumulates dot products in float64, so the only error source is float32
//!   storage of activations (unit roundoff 6e-8) amplified over at most 6 layers. MEASURED worst case 6.8e-7 on the toy,
//!   the limit has a 7x margin. Router expert ids must be IDENTICAL (they are integers, a flip would be a real bug).
//! - incremental versus one shot, truncate and re-feed: relative L2 <= 1e-5 of the logits (same math, different loop order
//!   for the compressor pooling and the attention key order) and the same argmax.
//! - lane (int8 activations) against the exact experts, ONE layer, same input: relative L2 <= 0.04 (the pym-cpu STATUS
//!   gives 3 percent for Q8 activations). End to end on the random toy the lane is only compared by cosine, because tiny
//!   differences flip the top 2 expert choice of a random router and a flip is a legitimate large change.

mod common;
use common::*;
use pym_engine::backend::{BackendConfig, EngineBackend, ExpertMode, LaneSettingsCfg};
use pym_engine::experts::{ExactExperts, ExpertCompute, LaneExperts, LaneSettings, Pick};
use pym_engine::forward::{Dumper, FwdOpts};
use pym_engine::mat::Precision;
use pym_gguf::config::{Layout, ModelConfig};
use pym_gguf::gguf::{GgufSet, OpenOptions};
use pym_gguf::quant::dequantize_vec;
use pym_runtime::Backend;

fn backend(replay: usize) -> EngineBackend {
    let cfg = BackendConfig { replay_window: replay, route_trace: None, ..Default::default() };
    EngineBackend::new(toy_model(), cfg).unwrap()
}

#[test]
fn converted_gguf_is_valid_for_pym_gguf_and_experts_are_lossless() {
    let set = GgufSet::open_paths(&[toy_gguf()], OpenOptions::default()).unwrap();
    let cfg = ModelConfig::from_set(&set).unwrap();
    assert_eq!((cfg.arch.as_str(), cfg.n_layers, cfg.hidden, cfg.moe.n_experts), ("deepseek41", 6, 128, 8));
    let lay = Layout::build(&set, &cfg);
    let problems = lay.validate(&set, &cfg);
    assert!(problems.is_empty(), "{problems:#?}");
    // every routed expert tensor equals the official fp4 values times the e8m0 scale, bit for bit
    let st = pym_engine::fmt::StSet::open_dir(&ckpt_dir()).unwrap();
    for (layer, e, w, role) in [(2usize, 3usize, "w1", "ffn_gate_exps"), (4, 7, "w2", "ffn_down_exps"), (0, 0, "w3", "ffn_up_exps")] {
        let (o, i, nib, sc) = st.fp4(&format!("layers.{layer}.ffn.experts.{e}.{w}.weight")).unwrap();
        let want: Vec<f32> = (0..o * i).map(|k| pym_engine::fmt::FP4_VALUES[nib[k] as usize] * pym_engine::fmt::e8m0_value(sc[k / 32])).collect();
        let r = set.tensor_ref(&format!("blk.{layer}.{role}.weight")).unwrap();
        let info = set.info(r);
        assert_eq!(info.ty, pym_gguf::GgmlType::Mxfp4);
        let got = dequantize_vec(info.ty, set.expert_data(r, e as u64).unwrap(), o * i).unwrap();
        assert_eq!(got, want, "layer {layer} expert {e} {w}");
    }
}

#[test]
fn layer_by_layer_matches_the_python_oracle() {
    let model = toy_model();
    let dir = out_dir().join("dump_exact");
    let mut st = model.new_state();
    let mut ex = ExactExperts::new(&model);
    let mut d = Dumper::new(&dir).unwrap();
    let mut o = FwdOpts { all_logits: true, dump: Some(&mut d), ..Default::default() };
    model.forward(&mut st, &GOLDEN, 0, &mut ex, &mut o).unwrap();
    d.finish();
    let mut worst = (0f64, String::new());
    let mut n = 0;
    for ent in std::fs::read_dir(ref_dump_dir()).unwrap() {
        let p = ent.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if !name.ends_with(".f32") {
            continue;
        }
        let want = read_f32(&p);
        let got = read_f32(&dir.join(&name));
        assert_eq!(want.len(), got.len(), "{name}");
        if name.contains("router_topk_ids") {
            assert_eq!(want, got, "{name}: expert ids must be identical");
        } else {
            let e = rel_l2(&want, &got);
            assert!(e <= 5e-6, "{name}: rel L2 {e:.3e}");
            if e > worst.0 {
                worst = (e, name.clone());
            }
        }
        n += 1;
    }
    assert!(n >= 90, "only {n} tensors compared");
    eprintln!("compared {n} tensors, worst rel L2 {:.3e} ({})", worst.0, worst.1);
}

#[test]
fn python_compare_tool_agrees() {
    // the same dump through testbench/tools/compare_logits.py (skipped when script, python3, or numpy are missing)
    let tool = compare_tool();
    if !tool.exists() {
        eprintln!("compare_logits.py not present in standalone checkout, skipped");
        return;
    }
    let model = toy_model();
    let dir = out_dir().join("dump_exact_py");
    let mut st = model.new_state();
    let mut ex = ExactExperts::new(&model);
    let mut d = Dumper::new(&dir).unwrap();
    let mut o = FwdOpts { all_logits: true, dump: Some(&mut d), ..Default::default() };
    model.forward(&mut st, &GOLDEN, 0, &mut ex, &mut o).unwrap();
    d.finish();
    let out = std::process::Command::new("python3")
        .args(["-I", tool.to_str().unwrap(), "tensors", ref_dump_dir().to_str().unwrap(), dir.to_str().unwrap(), "--rtol-l2", "5e-6", "--min-cos", "0.99999999"])
        .output();
    match out {
        Err(_) => eprintln!("python3 not found, skipped"),
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout).to_string();
            if s.contains("ModuleNotFoundError") || String::from_utf8_lossy(&o.stderr).contains("ModuleNotFoundError") {
                eprintln!("numpy missing, skipped");
                return;
            }
            assert!(o.status.success(), "compare_logits.py failed:\n{s}\n{}", String::from_utf8_lossy(&o.stderr));
            assert!(s.contains("\"failed\": 0"), "{s}");
        }
    }
}

#[test]
fn chunking_and_verify_windows_do_not_change_the_logits() {
    let toks = stream(60, 3);
    let mut a = backend(64);
    let sa = a.open_seq().unwrap();
    let one = a.prefill(sa, &toks, true).unwrap().logits.remove(0);
    // chunked prefill, 7 uneven chunks
    let mut b = backend(64);
    let sb = b.open_seq().unwrap();
    let mut last = vec![];
    let mut at = 0;
    for n in [1usize, 2, 9, 13, 5, 21, 9] {
        last = b.prefill(sb, &toks[at..at + n], at + n == toks.len()).unwrap().logits;
        at += n;
    }
    assert_eq!(at, toks.len());
    assert!(rel_l2(&one, &last[0]) <= 1e-5, "chunked prefill differs {:.3e}", rel_l2(&one, &last[0]));
    // token by token decode and a 5 token verify window give the same rows
    let mut c = backend(64);
    let sc = c.open_seq().unwrap();
    c.prefill(sc, &toks[..50], false).unwrap();
    let win = c.forward(sc, &toks[50..55]).unwrap().logits;
    let mut d = backend(64);
    let sd = d.open_seq().unwrap();
    d.prefill(sd, &toks[..50], false).unwrap();
    for (i, t) in toks[50..55].iter().enumerate() {
        let r = d.forward(sd, &[*t]).unwrap().logits.remove(0);
        assert!(rel_l2(&win[i], &r) <= 1e-5, "window row {i}");
        assert_eq!(argmax(&win[i]), argmax(&r));
    }
}

#[test]
fn truncate_restores_the_state_exactly() {
    let toks = stream(48, 9);
    for cut in [30usize, 31, 20, 37] {
        let mut a = backend(64);
        let s = a.open_seq().unwrap();
        a.prefill(s, &toks[..cut], false).unwrap();
        let first = a.forward(s, &toks[cut..cut + 6]).unwrap().logits;
        assert_eq!(a.seq_len(s), cut + 6);
        a.truncate(s, cut).unwrap();
        assert_eq!(a.seq_len(s), cut);
        let again = a.forward(s, &toks[cut..cut + 6]).unwrap().logits;
        for i in 0..6 {
            assert_eq!(first[i], again[i], "cut {cut} row {i}: a rolled back lane must reproduce bit for bit");
        }
        // and against a lane that never saw the rolled back tokens
        let mut b = backend(64);
        let sb = b.open_seq().unwrap();
        b.prefill(sb, &toks[..cut], false).unwrap();
        let fresh = b.forward(sb, &toks[cut..cut + 6]).unwrap().logits;
        for i in 0..6 {
            assert!(rel_l2(&fresh[i], &again[i]) <= 1e-5);
        }
    }
    // rolling back beyond the sequence is an error, not a panic
    let mut a = backend(64);
    let s = a.open_seq().unwrap();
    a.prefill(s, &toks[..10], false).unwrap();
    assert!(a.truncate(s, 11).is_err());
}

/// export the global KV of a lane, import it into a fresh lane, rebuild the window by replay, continue, compare.
fn import_roundtrip(replay: usize, n_prompt: usize) -> (f64, usize, usize) {
    let toks = stream(n_prompt + 12, 21);
    let mut a = backend(replay);
    let sa = a.open_seq().unwrap();
    a.prefill(sa, &toks[..n_prompt], false).unwrap();
    // two segments like the runtime's blocks
    let cut = (n_prompt / 2) / 2 * 2;
    let seg1 = a.export_kv(sa, 0, cut).unwrap();
    let seg2 = a.export_kv(sa, cut, n_prompt).unwrap();
    assert_eq!(seg1.bpt, a.info().kv_bytes_per_token);
    let mut b = backend(replay);
    let sb = b.open_seq().unwrap();
    b.import_kv(sb, &seg1).unwrap();
    b.import_kv(sb, &seg2).unwrap();
    let w = replay.min(n_prompt);
    b.rebuild_window(sb, &toks[n_prompt - w..n_prompt]).unwrap();
    assert_eq!(b.seq_len(sb), n_prompt);
    // continue both for 12 tokens, one by one, compare every step
    let (mut worst, mut agree) = (0f64, 0usize);
    for t in &toks[n_prompt..n_prompt + 12] {
        let la = a.forward(sa, &[*t]).unwrap().logits.remove(0);
        let lb = b.forward(sb, &[*t]).unwrap().logits.remove(0);
        worst = worst.max(rel_l2(&la, &lb));
        agree += (argmax(&la) == argmax(&lb)) as usize;
    }
    (worst, agree, 12)
}

#[test]
fn kv_export_import_rebuild_is_exact_when_the_replay_covers_the_window_chain() {
    // toy window 8, 6 layers: exact bound (8 - 1) * 6 + 1 = 43 tokens (DIFFERENCES.md section 9). Replay 64 >= 43.
    let (worst, agree, n) = import_roundtrip(64, 100);
    eprintln!("replay 64 of 100: worst rel L2 {worst:.3e}, argmax agree {agree}/{n}");
    assert!(worst <= 1e-5, "{worst:.3e}");
    assert_eq!(agree, n);
    // an odd prompt length leaves an unfinished compressor group, it must be rebuilt as well
    let (worst, _, _) = import_roundtrip(64, 101);
    assert!(worst <= 1e-5, "{worst:.3e}");
    // replay longer than the prompt means a full recompute
    let (worst, _, _) = import_roundtrip(128, 40);
    assert!(worst <= 1e-5, "{worst:.3e}");
}

#[test]
fn short_replay_is_an_approximation_and_stays_close() {
    // 16 < 43: approximate by design. Written down, not hidden: the logits differ clearly (MEASURED cosine about 0.88 on this
    // random toy, a trained model is built for this approximation, the tech report says so), the test only guards against garbage.
    let toks = stream(112, 21);
    let mut a = backend(16);
    let sa = a.open_seq().unwrap();
    a.prefill(sa, &toks[..100], false).unwrap();
    let seg = a.export_kv(sa, 0, 100).unwrap();
    let mut b = backend(16);
    let sb = b.open_seq().unwrap();
    b.import_kv(sb, &seg).unwrap();
    b.rebuild_window(sb, &toks[84..100]).unwrap();
    let la = a.forward(sa, &[toks[100]]).unwrap().logits.remove(0);
    let lb = b.forward(sb, &[toks[100]]).unwrap().logits.remove(0);
    let (e, c) = (rel_l2(&la, &lb), cosine(&la, &lb));
    eprintln!("replay 16 of 100 (exact bound 43): rel L2 {e:.3e}, cosine {c:.5}");
    assert!(c > 0.5, "cosine {c}");
}

#[test]
fn lane_experts_match_exact_experts_within_quantisation_error() {
    let model = toy_model();
    let mut exact = ExactExperts::new(&model);
    let mut lane = LaneExperts::new(&model, &LaneSettings::default()).unwrap();
    assert!(lane.padded, "the toy has hidden 128 / inter 64, the lane needs multiples of 256");
    let d = model.dim();
    let x: Vec<f32> = stream(4 * d, 5).iter().map(|v| (*v as f32 - 250.0) / 250.0).collect();
    let picks: Vec<Pick> = vec![
        Pick { token: 0, expert: 1, weight: 0.7 },
        Pick { token: 0, expert: 5, weight: 0.8 },
        Pick { token: 1, expert: 5, weight: 1.1 },
        Pick { token: 1, expert: 2, weight: 0.4 },
        Pick { token: 2, expert: 7, weight: 0.9 },
        Pick { token: 2, expert: 0, weight: 0.6 },
        Pick { token: 3, expert: 3, weight: 1.0 },
        Pick { token: 3, expert: 4, weight: 0.5 },
    ];
    let limit = model.layers[0].exp_limit;
    for layer in 0..model.n_layers() {
        let (mut a, mut b) = (vec![0f32; 4 * d], vec![0f32; 4 * d]);
        exact.run(layer, &x, 4, &picks, limit, &mut a, None).unwrap();
        lane.run(layer, &x, 4, &picks, limit, &mut b, None).unwrap();
        let e = rel_l2(&a, &b);
        eprintln!("layer {layer}: lane vs exact experts rel L2 {e:.3e}");
        assert!(e <= 0.04, "layer {layer}: {e}");
    }
    // the lane can be asked for the same layer twice in a row, the wrapper catches up with empty jobs
    let (mut a, mut b) = (vec![0f32; 4 * d], vec![0f32; 4 * d]);
    exact.run(2, &x, 4, &picks, limit, &mut a, None).unwrap();
    lane.run(2, &x, 4, &picks, limit, &mut b, None).unwrap();
    assert!(rel_l2(&a, &b) <= 0.04);
}

#[test]
fn lane_backend_runs_the_whole_model_and_tracks_the_exact_one() {
    let toks = stream(16, 77);
    let mut ex = backend(64);
    let se = ex.open_seq().unwrap();
    let le = ex.forward(se, &toks).unwrap().logits;
    let cfg = BackendConfig { experts: ExpertMode::Lane(LaneSettingsCfg::default()), replay_window: 64, route_trace: None, ..Default::default() };
    let mut ln = EngineBackend::new(toy_model(), cfg).unwrap();
    let sl = ln.open_seq().unwrap();
    let ll = ln.forward(sl, &toks).unwrap().logits;
    // a longer prompt goes through in 16 token jobs
    let long = stream(40, 78);
    let l2 = ln.prefill(sl, &long, true).unwrap();
    assert_eq!(l2.logits.len(), 1);
    assert!(l2.logits[0].iter().all(|v| v.is_finite()));
    let cos: Vec<f64> = (0..16).map(|i| cosine(&le[i], &ll[i])).collect();
    let mean = cos.iter().sum::<f64>() / 16.0;
    eprintln!("lane vs exact end to end: mean cosine {mean:.4}, min {:.4}", cos.iter().cloned().fold(1.0, f64::min));
    assert!(mean > 0.95, "mean cosine {mean}");
}

#[test]
fn q8_dense_weights_run_through_the_generic_quant_path() {
    // same model with every dense matrix stored as Q8_0 (lossy): proves nothing in the engine hard codes F32 weights
    let m8 = pym_engine::load_model(toy_gguf_q8(), &Default::default()).unwrap();
    assert!(m8.layers[0].wq_a.ty == pym_gguf::GgmlType::Q8_0);
    let toks = stream(30, 4);
    let run = |prec: Precision| {
        let cfg = BackendConfig { precision: prec, route_trace: None, ..Default::default() };
        let mut b = EngineBackend::new(m8.clone(), cfg).unwrap();
        let s = b.open_seq().unwrap();
        b.prefill(s, &toks, true).unwrap().logits.remove(0)
    };
    let exact = run(Precision::Exact);
    let actq = run(Precision::ActQuant);
    let mut f32b = backend(64);
    let s = f32b.open_seq().unwrap();
    let base = f32b.prefill(s, &toks, true).unwrap().logits.remove(0);
    assert!(exact.iter().chain(&actq).all(|v| v.is_finite()));
    let (c1, c2) = (cosine(&base, &exact), cosine(&base, &actq));
    eprintln!("Q8_0 dense vs F32 dense: cosine {c1:.4} (exact accumulate), {c2:.4} (int8 activations)");
    assert!(c1 > 0.8 && c2 > 0.8);
}

#[test]
fn routing_is_reported_and_written_in_the_simulator_format() {
    let p = out_dir().join("direct.pymt");
    let cfg = BackendConfig { route_trace: Some(p.clone()), ..Default::default() };
    let mut b = EngineBackend::new(toy_model(), cfg).unwrap();
    b.set_routing_trace(true);
    let s = b.open_seq().unwrap();
    let toks = stream(20, 1);
    let out = b.prefill(s, &toks, true).unwrap();
    let r = out.routing.expect("routing was switched on");
    assert_eq!((r.n_layers, r.topk, r.n_positions), (6, 2, 20));
    assert!(r.ids.iter().all(|e| *e < 8));
    let d = b.forward(s, &stream(3, 2)).unwrap();
    assert_eq!(d.routing.unwrap().n_positions, 3);
    assert_eq!(b.sim_tokens_written(), 23);
    drop(b);
    let tr = pym_sim::trace::Trace::read(&mut std::io::BufReader::new(std::fs::File::open(&p).unwrap())).unwrap();
    assert_eq!((tr.layers, tr.experts, tr.k, tr.n_tokens(), tr.n_decode(), tr.n_sessions()), (6, 8, 2, 23, 3, 1));
    assert_eq!(tr.picks_at(0, 0), &r.ids[0..2]);
}

#[test]
fn a_higher_bit_expert_build_drops_in_without_code_changes() {
    // routed experts stored as Q8_0 (8.5 bits) instead of MXFP4 (4.25 bits): same engine, same tests, both expert paths
    let hi = pym_engine::load_model(toy_gguf_hi_experts(), &Default::default()).unwrap();
    assert_eq!(hi.layers[0].experts.types[0], pym_gguf::GgmlType::Q8_0);
    let lo = toy_model();
    assert_eq!(lo.layers[0].experts.types[0], pym_gguf::GgmlType::Mxfp4);
    let toks = &GOLDEN[..16];
    let run = |m: &std::sync::Arc<pym_engine::Model>, lane: bool| {
        let experts = if lane { ExpertMode::Lane(LaneSettingsCfg::default()) } else { ExpertMode::Exact };
        let mut b = EngineBackend::new(m.clone(), BackendConfig { experts, route_trace: None, ..Default::default() }).unwrap();
        let s = b.open_seq().unwrap();
        b.forward(s, toks).unwrap().logits
    };
    let (base, hi_exact, hi_lane) = (run(&lo, false), run(&hi, false), run(&hi, true));
    // Q8_0 re-quantises the fp4 values with its own f16 scale, so it is close to but not equal to the MXFP4 logits (measured 0.9936)
    let c1: f64 = (0..16).map(|i| cosine(&base[i], &hi_exact[i])).sum::<f64>() / 16.0;
    let c2: f64 = (0..16).map(|i| cosine(&hi_exact[i], &hi_lane[i])).sum::<f64>() / 16.0;
    let bytes = |m: &pym_engine::Model| (0..m.n_layers()).map(|l| m.set.tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().n_bytes()).sum::<u64>();
    eprintln!("expert bytes (gate only) MXFP4 {} vs Q8_0 {} ({:.2}x); cosine exact Q8 vs exact MXFP4 {c1:.5}, lane Q8 vs exact Q8 {c2:.5}", bytes(&lo), bytes(&hi), bytes(&hi) as f64 / bytes(&lo) as f64);
    assert!(c1 > 0.98 && c2 > 0.95);
}
