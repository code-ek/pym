//! Engine level tests: scheduler, speculation, thinking budget, cancellation, cache reuse and restart, trace.
//! They use the mock and synthetic backends, so they run anywhere.
use pym_runtime::drafter::*;
use pym_runtime::engine::*;
use pym_runtime::kv::KvConfig;
use pym_runtime::metrics::Metrics;
use pym_runtime::mock::*;
use pym_runtime::synth::*;
use pym_runtime::tokenizer::*;
use pym_runtime::trace::*;
use pym_runtime::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pym-eng-test-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

struct Out {
    tokens: Vec<TokenId>,
    fin: Finish,
    cached: usize,
}

struct Pending {
    rx: UnboundedReceiver<EngineEvent>,
    cancel: Arc<AtomicBool>,
}

fn prompt(text: &str, think: bool) -> Vec<TokenId> {
    let t = ByteTokenizer::new();
    t.encode(&format!("<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜>{}", text, if think { "<think>" } else { "</think>" }))
}

fn req(id: u64, tokens: Vec<TokenId>, max: usize, think: bool) -> (GenRequest, Pending) {
    let (tx, rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let r = GenRequest {
        id,
        tokens,
        sampling: SamplingParams { temperature: 0.0, ..Default::default() },
        max_tokens: max,
        stop_tokens: vec![],
        in_think: think,
        thinking_budget: None,
        conv: None,
        class: RequestClass::Main,
        draft: true,
        cancel: cancel.clone(),
        events: tx,
        submitted: Instant::now(),
    };
    (r, Pending { rx, cancel })
}

fn collect(mut p: Pending) -> Out {
    let mut tokens = Vec::new();
    let mut cached = 0;
    loop {
        match p.rx.blocking_recv().expect("engine dropped the request") {
            EngineEvent::Started { cached_tokens, .. } => cached = cached_tokens,
            EngineEvent::Tokens(t) => tokens.extend(t),
            EngineEvent::Done(f) => return Out { tokens, fin: f, cached },
        }
    }
}

fn mock_engine(cfg: EngineConfig, mock: MockConfig, drafter: bool) -> (EngineHandle, Arc<MockStats>) {
    let b = MockBackend::new(mock);
    let stats = b.stats.clone();
    let f: Option<DrafterFactory> = if drafter { Some(Box::new(|| Box::new(NgramDrafter::new()))) } else { None };
    let h = spawn_engine(Box::new(move || Ok(Box::new(b))), cfg, f, Arc::new(Metrics::new()));
    while !h.ready.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(2));
    }
    (h, stats)
}

fn text_of(t: &[TokenId]) -> String {
    let tok = ByteTokenizer::new();
    String::from_utf8_lossy(&t.iter().flat_map(|x| tok.token_bytes(*x)).collect::<Vec<u8>>()).into_owned()
}

fn small_cfg() -> EngineConfig {
    EngineConfig { kv: KvConfig { block_tokens: 16, ram_bytes: 1 << 26, disk_bytes: 1 << 28, dir: None, max_slots: 64 }, ..Default::default() }
}

#[test]
fn mock_answer_streams_and_finishes_with_stop() {
    let (h, _) = mock_engine(small_cfg(), MockConfig::default(), false);
    let (r, p) = req(1, prompt("hello world", false), 2000, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Stop);
    assert!(text_of(&o.tokens).starts_with("Echo: hello world"));
    assert_eq!(o.fin.completion_tokens, o.tokens.len());
    h.shutdown();
}

#[test]
fn max_tokens_is_respected() {
    let (h, _) = mock_engine(small_cfg(), MockConfig::default(), true);
    let (r, p) = req(1, prompt("x", false), 37, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Length);
    assert_eq!(o.tokens.len(), 37);
    h.shutdown();
}

/// Drafting must not change a greedy answer, even when half of the drafts are wrong.
#[test]
fn greedy_output_is_identical_with_and_without_noisy_drafts_on_synth() {
    let prompt_t = prompt("tell me a story", false);
    let run = |drafter: Option<Vec<TokenId>>| -> (Out, Arc<Metrics>) {
        let b = SynthBackend::new(SynthConfig::default());
        let m = Arc::new(Metrics::new());
        let f: Option<DrafterFactory> = drafter.map(|script| -> DrafterFactory { Box::new(move || Box::new(ScriptedDrafter { script: script.clone(), offset: 0 })) });
        let h = spawn_engine(Box::new(move || Ok(Box::new(b))), EngineConfig { draft_max: 4, ..small_cfg() }, f, m.clone());
        while !h.ready.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let (r, p) = req(1, prompt_t.clone(), 60, false);
        h.submit(r);
        let o = collect(p);
        h.shutdown();
        (o, m)
    };
    let (base, _) = run(None);
    assert_eq!(base.tokens.len(), 60);
    // oracle script with every 5th token wrong
    let mut script = base.tokens.clone();
    for i in (3..script.len()).step_by(5) {
        script[i] = (script[i] + 1) % 200 + 20;
    }
    let (spec, m) = run(Some(script));
    assert_eq!(spec.tokens, base.tokens, "speculation changed the answer");
    assert!(spec.fin.timings.draft_n > 0 && spec.fin.timings.draft_n_accepted > 0);
    assert!(spec.fin.timings.draft_n_accepted < spec.fin.timings.draft_n, "some drafts must have been rejected");
    assert!(spec.fin.timings.accept_len_mean > 1.0);
    assert!(m.decode_steps.load(Relaxed) < 60, "drafting must save steps");
}

/// Exactness at the engine level with sampling: second token distribution with drafting equals the one without.
#[test]
fn sampled_distribution_is_unchanged_by_drafting_on_synth() {
    let p0 = prompt("abc", false);
    let n = 1500usize;
    let sample = |draft_tok: Option<TokenId>| -> Vec<f64> {
        let b = SynthBackend::new(SynthConfig::default());
        let f: Option<DrafterFactory> = draft_tok.map(|t| -> DrafterFactory {
            Box::new(move || {
                struct One(TokenId);
                impl Drafter for One {
                    fn name(&self) -> &str {
                        "one"
                    }
                    fn propose(&mut self, _c: &[TokenId], max: usize) -> Draft {
                        if max == 0 {
                            Draft::default()
                        } else {
                            Draft { tokens: vec![self.0], probs: None }
                        }
                    }
                }
                Box::new(One(t))
            })
        });
        let h = spawn_engine(Box::new(move || Ok(Box::new(b))), EngineConfig { draft_max: 1, ..small_cfg() }, f, Arc::new(Metrics::new()));
        while !h.ready.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut hist = vec![0f64; BYTE_VOCAB];
        for i in 0..n {
            let (mut r, pnd) = req(i as u64, p0.clone(), 2, false);
            r.sampling = SamplingParams { temperature: 1.0, top_k: 4, seed: Some(1000 + i as u64), ..Default::default() };
            h.submit(r);
            let o = collect(pnd);
            hist[o.tokens[1] as usize] += 1.0;
        }
        h.shutdown();
        hist.iter().map(|x| x / n as f64).collect()
    };
    let plain = sample(None);
    // draft the most frequent second token so both the accept and the reject path run
    let best = plain.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as TokenId;
    let spec = sample(Some(best));
    let maxdiff = plain.iter().zip(spec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(maxdiff < 0.07, "distribution moved by {maxdiff}");
}

#[test]
fn thinking_budget_closes_the_block_and_the_answer_follows() {
    let (h, _) = mock_engine(small_cfg(), MockConfig::default(), true);
    let plain_p = prompt("LONGTHINK please", true);
    let (mut r, p) = req(1, plain_p.clone(), 3000, true);
    r.thinking_budget = Some(40);
    h.submit(r);
    let o = collect(p);
    let text = text_of(&o.tokens);
    let end = text.find("</think>").expect("think end must be forced");
    assert_eq!(o.fin.timings.think_tokens, 40);
    assert!(o.fin.timings.forced_think_end);
    assert_eq!(text[..end].chars().count(), 40);
    assert!(text[end..].contains("Echo: LONGTHINK please"));
    // without drafter the same tokens come out
    let (h2, _) = mock_engine(small_cfg(), MockConfig::default(), false);
    let (mut r2, p2) = req(1, plain_p, 3000, true);
    r2.thinking_budget = Some(40);
    h2.submit(r2);
    assert_eq!(collect(p2).tokens, o.tokens);
    h.shutdown();
    h2.shutdown();
}

#[test]
fn thinking_budget_leaves_room_for_the_answer_when_max_tokens_is_small() {
    let (h, _) = mock_engine(small_cfg(), MockConfig::default(), false);
    let (mut r, p) = req(1, prompt("LONGTHINK", true), 100, true);
    r.thinking_budget = Some(1000);
    h.submit(r);
    let o = collect(p);
    // reserve = max(100/4, min(1024, 50)) = 50 -> budget is capped at 50
    assert!(o.fin.timings.think_tokens <= 50, "think tokens {}", o.fin.timings.think_tokens);
    assert!(text_of(&o.tokens).contains("</think>"));
    h.shutdown();
}

#[test]
fn cancel_during_prefill_is_prompt_and_frees_the_lane() {
    let mock = MockConfig { prefill_us_per_token: 100, max_seqs: 2, ..Default::default() };
    let (h, stats) = mock_engine(EngineConfig { chunk_idle: 1000, ..small_cfg() }, mock, false);
    let big: Vec<TokenId> = (0..30_000u32).map(|i| 20 + i % 200).collect(); // 3 s of prefill
    let (r, p) = req(1, big.clone(), 10, false);
    let cancel = p.cancel.clone();
    h.submit(r);
    std::thread::sleep(Duration::from_millis(250));
    let t = Instant::now();
    cancel.store(true, Relaxed);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Cancelled);
    assert!(t.elapsed() < Duration::from_millis(600), "cancel took {:?}", t.elapsed());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(stats.open_seqs.load(Relaxed), 0, "lane must be closed");
    // what was computed stays in the cache: the same prompt starts from there
    let (r2, p2) = req(2, big[..2000].to_vec(), 5, false);
    h.submit(r2);
    let o2 = collect(p2);
    assert!(o2.cached >= 1000, "partial prefill was not kept, cached {}", o2.cached);
    h.shutdown();
}

#[test]
fn cancel_during_decode_stops_quickly() {
    let mock = MockConfig { step_ms: 5.0, ..Default::default() };
    let (h, stats) = mock_engine(small_cfg(), mock, false);
    let (r, p) = req(1, prompt("y", false), 5000, false);
    let c = p.cancel.clone();
    h.submit(r);
    std::thread::sleep(Duration::from_millis(100));
    c.store(true, Relaxed);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Cancelled);
    assert!(o.tokens.len() < 400);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(stats.open_seqs.load(Relaxed), 0);
    h.shutdown();
}

#[test]
fn strict_extension_reuses_everything_that_was_fed() {
    let (h, stats) = mock_engine(small_cfg(), MockConfig::default(), false);
    let p1 = prompt("first question about lighthouses", false);
    let (r, p) = req(1, p1.clone(), 30, false);
    h.submit(r);
    let o1 = collect(p);
    assert_eq!(o1.cached, 0);
    let mut p2 = p1.clone();
    p2.extend_from_slice(&o1.tokens);
    p2.extend(ByteTokenizer::new().encode("<｜User｜>and the second one?<｜Assistant｜></think>"));
    let before = stats.prefill_tokens.load(Relaxed);
    let (r, p) = req(2, p2.clone(), 5, false);
    h.submit(r);
    let o2 = collect(p);
    let fed_before = p1.len() + o1.tokens.len() - 1;
    assert_eq!(o2.cached, fed_before, "everything fed in turn one must come from the cache");
    assert_eq!(stats.prefill_tokens.load(Relaxed) - before, (p2.len() - fed_before) as u64, "only the new tokens are computed");
    assert!(stats.rebuilds.load(Relaxed) >= 1);
    h.shutdown();
}

#[test]
fn edited_early_message_reuses_only_the_common_prefix() {
    let (h, _) = mock_engine(small_cfg(), MockConfig::default(), false);
    let common: Vec<TokenId> = (0..200u32).map(|i| 20 + i % 150).collect();
    let mut a = common.clone();
    a.extend((0..100u32).map(|i| 30 + i % 90));
    let mut b = common.clone();
    b.extend((0..100u32).map(|i| 31 + i % 90));
    let (r, p) = req(1, a, 3, false);
    h.submit(r);
    collect(p);
    let (r, p) = req(2, b, 3, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.cached, 200);
    h.shutdown();
}

#[test]
fn slots_and_blocks_survive_a_restart() {
    let dir = tmpdir("restart");
    let cfg = || EngineConfig { kv: KvConfig { block_tokens: 16, ram_bytes: 1 << 26, disk_bytes: 1 << 28, dir: Some(dir.clone()), max_slots: 64 }, ..Default::default() };
    let p1 = prompt("a long conversation that must survive a restart, with some more words to fill blocks", false);
    let out1;
    {
        let (h, _) = mock_engine(cfg(), MockConfig::default(), false);
        let (mut r, p) = req(1, p1.clone(), 40, false);
        r.conv = Some("conv-A".into());
        h.submit(r);
        out1 = collect(p);
        let st = h.status();
        assert!(st["slots"].as_array().unwrap().iter().any(|s| s == "conv-A"));
        h.shutdown();
    }
    let (h, stats) = mock_engine(cfg(), MockConfig::default(), false);
    let st = h.status();
    assert!(st["slots"].as_array().unwrap().iter().any(|s| s == "conv-A"), "slot lost: {st}");
    let mut p2 = p1.clone();
    p2.extend_from_slice(&out1.tokens);
    p2.extend(ByteTokenizer::new().encode("<｜User｜>next<｜Assistant｜></think>"));
    let (r, p) = req(2, p2.clone(), 5, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.cached, p1.len() + out1.tokens.len() - 1);
    assert_eq!(stats.prefill_tokens.load(Relaxed), (p2.len() - o.cached) as u64);
    h.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn tiny_cache_budget_never_breaks_answers() {
    // with almost no RAM for KV and no disk, blocks are dropped constantly: answers must stay identical
    let reference: Vec<Vec<TokenId>> = {
        let (h, _) = mock_engine(small_cfg(), MockConfig::default(), false);
        let v = (0..12u32).map(|i| { let (r, p) = req(i as u64, prompt(&format!("question number {}", i % 4), false), 60, false); h.submit(r); collect(p).tokens }).collect();
        h.shutdown();
        v
    };
    let tiny = EngineConfig { kv: KvConfig { block_tokens: 16, ram_bytes: 8 * 16 * 3, disk_bytes: 0, dir: None, max_slots: 4 }, ..Default::default() };
    let (h, _) = mock_engine(tiny, MockConfig::default(), false);
    for i in 0..12u32 {
        let (r, p) = req(i as u64, prompt(&format!("question number {}", i % 4), false), 60, false);
        h.submit(r);
        assert_eq!(collect(p).tokens, reference[i as usize], "request {i}");
    }
    h.shutdown();
}

#[test]
fn several_requests_share_lanes_and_each_gets_its_own_answer() {
    let mock = MockConfig { max_seqs: 2, step_ms: 1.0, ..Default::default() };
    let (h, _) = mock_engine(EngineConfig { max_active: 2, ..small_cfg() }, mock, true);
    let mut ps = Vec::new();
    for i in 0..6u64 {
        let (r, p) = req(i, prompt(&format!("request-{i}-text"), false), 80, false);
        h.submit(r);
        ps.push(p);
    }
    for (i, p) in ps.into_iter().enumerate() {
        let o = collect(p);
        assert!(text_of(&o.tokens).starts_with(&format!("Echo: request-{i}-text")), "{}", text_of(&o.tokens));
    }
    h.shutdown();
}

#[test]
fn tiny_requests_jump_the_queue() {
    let mock = MockConfig { max_seqs: 1, step_ms: 2.0, ..Default::default() };
    let (h, _) = mock_engine(EngineConfig { max_active: 1, ..small_cfg() }, mock, false);
    let (r0, p0) = req(0, prompt("running now", false), 60, false);
    h.submit(r0);
    std::thread::sleep(Duration::from_millis(30));
    let (mut rb, pb) = req(1, prompt("background", false), 5, false);
    rb.class = RequestClass::Background;
    let (mut rt, pt) = req(2, prompt("tiny", false), 5, false);
    rt.class = RequestClass::Tiny;
    h.submit(rb);
    h.submit(rt);
    let t0 = Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    for (name, p) in [("bg", pb), ("tiny", pt)] {
        let tx = tx.clone();
        std::thread::spawn(move || {
            collect(p);
            tx.send((name, t0.elapsed())).unwrap();
        });
    }
    collect(p0);
    let first = rx.recv().unwrap();
    assert_eq!(first.0, "tiny");
    h.shutdown();
}

#[test]
fn trace_records_routing_for_prefill_decode_and_rejected_drafts() {
    let path = std::env::temp_dir().join(format!("pym-trace-eng-{}.trc", std::process::id()));
    let b = SynthBackend::new(SynthConfig::default());
    // baseline tokens to build a noisy drafter
    let prompt_t = prompt("trace me", false);
    let base = {
        let b2 = SynthBackend::new(SynthConfig::default());
        let h = spawn_engine(Box::new(move || Ok(Box::new(b2))), small_cfg(), None, Arc::new(Metrics::new()));
        let (r, p) = req(1, prompt_t.clone(), 30, false);
        h.submit(r);
        let o = collect(p);
        h.shutdown();
        o.tokens
    };
    let mut script = base.clone();
    for i in (2..script.len()).step_by(4) {
        script[i] = (script[i] + 3) % 200 + 20;
    }
    let f: DrafterFactory = Box::new(move || Box::new(ScriptedDrafter { script: script.clone(), offset: 0 }));
    let cfg = EngineConfig { trace: Some(TraceConfig { path: path.clone(), prefill_stride: 1 }), draft_max: 3, ..small_cfg() };
    let h = spawn_engine(Box::new(move || Ok(Box::new(b))), cfg, Some(f), Arc::new(Metrics::new()));
    let (r, p) = req(77, prompt_t.clone(), 30, false);
    h.submit(r);
    let o = collect(p);
    h.shutdown();
    let t = read_trace(&path).unwrap();
    assert_eq!((t.n_layers, t.topk, t.n_experts), (4, 2, 8));
    let begin = t.records.iter().filter(|r| matches!(r, TraceRecord::Begin { req: 77, .. })).count();
    let end = t.records.iter().filter(|r| matches!(r, TraceRecord::End { req: 77, .. })).count();
    assert_eq!((begin, end), (1, 1));
    let phases = |ph: u8| t.records.iter().filter(|r| matches!(r, TraceRecord::Token { phase, .. } if *phase == ph)).count();
    assert_eq!(phases(PH_PREFILL), prompt_t.len());
    assert!(phases(PH_VERIFY_KEPT) > 0 && phases(PH_VERIFY_REJECTED) > 0, "kept {} rejected {}", phases(PH_VERIFY_KEPT), phases(PH_VERIFY_REJECTED));
    // every committed position has exactly one kept row: prompt + fed output tokens
    let kept = phases(PH_DECODE) + phases(PH_VERIFY_KEPT);
    assert_eq!(kept, o.tokens.len() - 1, "kept rows must equal fed output tokens");
    for r in &t.records {
        if let TraceRecord::Token { experts, .. } = r {
            assert_eq!(experts.len(), 8);
            assert!(experts.iter().all(|e| *e < 8));
        }
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn engine_with_a_failing_loader_reports_and_answers_errors() {
    let h = spawn_engine(Box::new(|| Err("no weights".into())), small_cfg(), None, Arc::new(Metrics::new()));
    std::thread::sleep(Duration::from_millis(50));
    assert!(!h.ready.load(Relaxed));
    assert_eq!(h.load_error.lock().unwrap().as_deref(), Some("no weights"));
    let (r, p) = req(1, prompt("x", false), 5, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Error);
    h.shutdown();
}

#[test]
fn prompt_longer_than_context_is_an_error_not_a_hang() {
    let (h, _) = mock_engine(small_cfg(), MockConfig { ctx_len: 100, ..Default::default() }, false);
    let (r, p) = req(1, (0..150u32).map(|i| 20 + i % 100).collect(), 5, false);
    h.submit(r);
    let o = collect(p);
    assert_eq!(o.fin.reason, FinishReason::Error);
    h.shutdown();
}
