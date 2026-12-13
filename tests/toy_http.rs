//! The whole stack over real HTTP on the toy model: pym-runtime (scheduler, KV tree, server) on top of the real
//! `EngineBackend`, with the real tokenizer and chat template of pym-gguf.
//!
//! The toy has RANDOM weights, so its text is noise and it will never call a tool by itself. Where a test needs a particular
//! answer (a tool call) the backend is wrapped in `Scripted`, which only replaces the choice of the next token (it adds a large
//! bonus to the logit of the scripted token). Every layer, the KV cache, the window replay and the parsing still run for real.
//! Tests that use the wrapper say so in their name.

mod common;
use common::*;
use pym_engine::backend::{BackendConfig, EngineBackend};
use pym_engine::text::{GgufRenderer, GgufTokenizer};
use pym_runtime::api::{build_router, AppState, ServerConfig};
use pym_runtime::backend::{Backend, BackendError, ForwardOut, KvSegment, ModelInfo, SeqId};
use pym_runtime::drafter::{DrafterFactory, NgramDrafter};
use pym_runtime::engine::{spawn_engine, EngineConfig, Loader};
use pym_runtime::kv::KvConfig;
use pym_runtime::metrics::Metrics;
use pym_runtime::trace::TraceConfig;
use pym_runtime::TokenId;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- scripted next token choice (test only)

struct Scripted {
    inner: EngineBackend,
    script: Vec<u32>,
    eos: u32,
    plen: HashMap<SeqId, usize>,
}

impl Scripted {
    fn force(&self, row: &mut [f32], idx: usize) {
        let tok = self.script.get(idx).copied().unwrap_or(self.eos) as usize;
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        row[tok] = m + 40.0;
    }
}

impl Backend for Scripted {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }
    fn open_seq(&mut self) -> Result<SeqId, BackendError> {
        self.inner.open_seq()
    }
    fn close_seq(&mut self, s: SeqId) {
        self.plen.remove(&s);
        self.inner.close_seq(s)
    }
    fn seq_len(&self, s: SeqId) -> usize {
        self.inner.seq_len(s)
    }
    fn prefill(&mut self, s: SeqId, t: &[TokenId], want: bool) -> Result<ForwardOut, BackendError> {
        let mut o = self.inner.prefill(s, t, want)?;
        if want {
            self.plen.insert(s, self.inner.seq_len(s));
            if let Some(r) = o.logits.first_mut() {
                self.force(r, 0);
            }
        }
        Ok(o)
    }
    fn forward(&mut self, s: SeqId, t: &[TokenId]) -> Result<ForwardOut, BackendError> {
        let mut o = self.inner.forward(s, t)?;
        let base = self.inner.seq_len(s) - t.len();
        let pl = *self.plen.get(&s).unwrap_or(&0);
        for (j, row) in o.logits.iter_mut().enumerate() {
            self.force(row, base + j + 1 - pl);
        }
        Ok(o)
    }
    fn truncate(&mut self, s: SeqId, n: usize) -> Result<(), BackendError> {
        self.inner.truncate(s, n)
    }
    fn export_kv(&mut self, s: SeqId, a: usize, b: usize) -> Result<KvSegment, BackendError> {
        self.inner.export_kv(s, a, b)
    }
    fn import_kv(&mut self, s: SeqId, seg: &KvSegment) -> Result<(), BackendError> {
        self.inner.import_kv(s, seg)
    }
    fn rebuild_window(&mut self, s: SeqId, tail: &[TokenId]) -> Result<(), BackendError> {
        self.inner.rebuild_window(s, tail)
    }
    fn set_routing_trace(&mut self, on: bool) {
        self.inner.set_routing_trace(on)
    }
}

// ---------------------------------------------------------------- server in process

struct Srv {
    addr: SocketAddr,
    rt: tokio::runtime::Runtime,
    state: Arc<AppState>,
}

#[derive(Default)]
struct Opts {
    script: Option<String>,
    trace: Option<std::path::PathBuf>,
}

fn start(o: Opts) -> Srv {
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let model = toy_model();
    let set = model.set.clone();
    let tok = GgufTokenizer::from_set(&set).unwrap();
    let script: Option<Vec<u32>> = o.script.as_ref().map(|s| pym_runtime::tokenizer::Tokenizer::encode(&tok, s));
    let think_end = pym_runtime::tokenizer::Tokenizer::think_end(&tok);
    let loader: Loader = Box::new(move || {
        let cfg = BackendConfig { replay_window: 64, max_seqs: 4, route_trace: None, ..Default::default() };
        let be = EngineBackend::new(model, cfg)?;
        Ok(match script {
            Some(s) => Box::new(Scripted { inner: be, script: s, eos: 1, plen: HashMap::new() }) as Box<dyn Backend>,
            None => Box::new(be) as Box<dyn Backend>,
        })
    });
    let f: DrafterFactory = Box::new(|| Box::new(NgramDrafter::new()));
    let ecfg = EngineConfig {
        kv: KvConfig { block_tokens: 16, ram_bytes: 1 << 26, disk_bytes: 1 << 28, dir: None, max_slots: 64 },
        chunk_idle: 64,
        chunk_busy: 32,
        think_end,
        trace: o.trace.map(|p| TraceConfig { path: p, prefill_stride: 1 }),
        ..Default::default()
    };
    let engine = spawn_engine(loader, ecfg, Some(f), Arc::new(Metrics::new()));
    let scfg = ServerConfig { heartbeat: Duration::from_millis(200), ..Default::default() };
    let state = AppState::new(scfg, engine, Arc::new(tok), Arc::new(GgufRenderer));
    let _g = rt.enter();
    let app = build_router(state.clone());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    rt.spawn(async move {
        let l = tokio::net::TcpListener::from_std(listener).unwrap();
        axum::serve(l, app).await.unwrap();
    });
    let s = Srv { addr, rt, state };
    let t = Instant::now();
    while req(s.addr, "GET", "/readyz", None).0 != 200 {
        assert!(t.elapsed() < Duration::from_secs(30), "model did not load");
        std::thread::sleep(Duration::from_millis(20));
    }
    s
}

impl Drop for Srv {
    fn drop(&mut self) {
        self.state.engine.shutdown();
        let _ = &self.rt;
    }
}

/// tiny HTTP/1.1 client: returns (status, body) with chunked bodies joined
fn req(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let b = body.map(|b| b.to_string()).unwrap_or_default();
    let r = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len());
    s.write_all(r.as_bytes()).unwrap();
    let mut rd = BufReader::new(s);
    let mut line = String::new();
    rd.read_line(&mut line).unwrap();
    let status: u16 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut chunked = false;
    loop {
        let mut l = String::new();
        rd.read_line(&mut l).unwrap();
        if l.trim().is_empty() {
            break;
        }
        if l.to_ascii_lowercase().starts_with("transfer-encoding") && l.contains("chunked") {
            chunked = true;
        }
    }
    let mut out = String::new();
    if chunked {
        loop {
            let mut l = String::new();
            if rd.read_line(&mut l).unwrap() == 0 {
                break;
            }
            let n = usize::from_str_radix(l.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            let mut buf = vec![0u8; n + 2];
            rd.read_exact(&mut buf).unwrap();
            out.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
    } else {
        rd.read_to_string(&mut out).unwrap();
    }
    (status, out)
}

fn chat(addr: SocketAddr, body: &Value) -> Value {
    let (st, b) = req(addr, "POST", "/v1/chat/completions", Some(body));
    assert_eq!(st, 200, "{b}");
    serde_json::from_str(&b).unwrap()
}

fn long_prompt() -> String {
    "The quick brown fox jumps over the lazy dog. ".repeat(6)
}

// ---------------------------------------------------------------- tests

#[test]
fn chat_completion_works_and_the_second_identical_request_is_served_from_the_cache() {
    let s = start(Opts::default());
    let body = json!({"model": "pym", "messages": [{"role": "user", "content": long_prompt()}], "temperature": 0, "max_tokens": 10, "reasoning_effort": "none"});
    let a = chat(s.addr, &body);
    assert_eq!(a["choices"][0]["finish_reason"], "length");
    assert_eq!(a["usage"]["completion_tokens"], 10);
    let prompt_tokens = a["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 100, "{a}");
    assert_eq!(a["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    // identical request: prefix comes from the KV tree (import plus bounded window replay), the answer must not change
    let b = chat(s.addr, &body);
    let cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached >= 80, "only {cached} of {prompt_tokens} prompt tokens came from the cache");
    assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"], "cache reuse changed the greedy answer");
    eprintln!("prompt {prompt_tokens} tokens, second request cached {cached}");
}

#[test]
fn streaming_chat_returns_sse_chunks_usage_and_done() {
    let s = start(Opts::default());
    let body = json!({"model": "pym", "messages": [{"role": "user", "content": "Say something."}], "temperature": 0, "max_tokens": 8, "stream": true, "reasoning_effort": "none"});
    let (st, text) = req(s.addr, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(st, 200);
    let items: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(items.last().copied(), Some("[DONE]"), "{text}");
    let chunks: Vec<Value> = items[..items.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let last = chunks.last().unwrap();
    // a random model may pick the end token on its own, so both endings are fine
    let fin = last["choices"][0]["finish_reason"].as_str().unwrap().to_string();
    assert!(fin == "length" || fin == "stop", "{fin}");
    let n = last["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n >= 1 && n <= 8);
    // the streamed text equals the non streamed text
    let streamed: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    let mut b2 = body.clone();
    b2["stream"] = json!(false);
    let plain = chat(s.addr, &b2);
    assert_eq!(plain["choices"][0]["message"]["content"].as_str().unwrap_or(""), streamed);
    assert_eq!(plain["usage"]["completion_tokens"].as_u64().unwrap(), n);
}

#[test]
fn follow_up_turn_reuses_the_previous_turn() {
    let s = start(Opts::default());
    let m1 = json!([{"role": "user", "content": long_prompt()}]);
    let a = chat(s.addr, &json!({"model": "pym", "messages": m1, "temperature": 0, "max_tokens": 6, "reasoning_effort": "none"}));
    let answer = a["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    let m2 = json!([{"role": "user", "content": long_prompt()}, {"role": "assistant", "content": answer}, {"role": "user", "content": "And now something else please."}]);
    let b = chat(s.addr, &json!({"model": "pym", "messages": m2, "temperature": 0, "max_tokens": 6, "reasoning_effort": "none"}));
    let cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached >= 80, "follow up turn reused only {cached} tokens");
}

#[test]
fn tools_are_rendered_into_the_prompt_and_the_request_is_accepted() {
    let s = start(Opts::default());
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
    let with = chat(s.addr, &json!({"model": "pym", "messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools, "temperature": 0, "max_tokens": 4, "reasoning_effort": "none"}));
    let without = chat(s.addr, &json!({"model": "pym", "messages": [{"role": "user", "content": "Weather in Paris?"}], "temperature": 0, "max_tokens": 4, "reasoning_effort": "none"}));
    let (p1, p2) = (with["usage"]["prompt_tokens"].as_u64().unwrap(), without["usage"]["prompt_tokens"].as_u64().unwrap());
    assert!(p1 > p2 + 200, "the DSML tool section is missing from the prompt ({p1} vs {p2})");
}

#[test]
fn scripted_choice_tool_call_goes_through_the_real_engine_and_comes_back_parsed() {
    let script = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let s = start(Opts { script: Some(script.to_string()), ..Default::default() });
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}]);
    let body = json!({"model": "pym", "messages": [{"role": "user", "content": "Weather in Paris for 3 days?"}], "tools": tools, "temperature": 0, "max_tokens": 300, "reasoning_effort": "none"});
    let r = chat(s.addr, &body);
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls", "{r}");
    let call = &r["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Paris", "days": 3}));
    // the same request streamed
    let mut sb = body.clone();
    sb["stream"] = json!(true);
    let (_, text) = req(s.addr, "POST", "/v1/chat/completions", Some(&sb));
    assert!(text.contains("get_weather") && text.contains("tool_calls"), "{text}");
    // speculative drafting with the prompt lookup drafter must not change the scripted answer: the second run hits the cache too
    let r2 = chat(s.addr, &body);
    assert_eq!(r2["choices"][0]["message"]["tool_calls"][0]["function"], call["function"]);
    assert!(r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
}

#[test]
fn a_real_run_writes_a_routing_trace_that_the_cache_simulator_replays() {
    let trc = out_dir().join("run.trc");
    let _ = std::fs::remove_file(&trc);
    {
        let s = start(Opts { trace: Some(trc.clone()), ..Default::default() });
        for q in ["First question about foxes.", "A different second question about dogs, a bit longer than the first."] {
            let r = chat(s.addr, &json!({"model": "pym", "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 12, "reasoning_effort": "none"}));
            assert_eq!(r["usage"]["completion_tokens"], 12);
        }
        s.state.engine.shutdown();
        std::thread::sleep(Duration::from_millis(300));
    }
    let tr = pym_engine::traces::runtime_trace_to_sim(&trc, "toy run").unwrap();
    assert_eq!((tr.layers, tr.experts, tr.k), (6, 8, 2));
    assert_eq!(tr.n_sessions(), 2);
    assert!(tr.n_decode() >= 20, "decode tokens {}", tr.n_decode());
    assert!(tr.n_tokens() > tr.n_decode());
    // replay in the simulator: 48 expert slots exist, give the GPUs half of them
    let p = pym_sim::sim::Params { topo: pym_sim::sim::Topology::Twin, total_slots: 24, swap_cap: None, train_frac: 0.4, expert_mb: 0.1, rng_seed: 1 };
    let specs: Vec<_> = pym_sim::report::core_policies().into_iter().filter(|s| s.name == "LRU" || s.name.starts_with("aging H=256")).collect();
    let rows = pym_sim::report::run_all(&tr, &p, &specs);
    assert_eq!(rows.len(), 2);
    for r in &rows {
        eprintln!("sim {:<24} picks {} hit {:.3}", r.name, r.m.picks, r.m.hit());
        assert!(r.m.picks > 0 && r.m.hit() >= 0.0 && r.m.hit() <= 1.0);
    }
}

#[test]
fn editing_an_early_message_reuses_only_the_unchanged_prefix() {
    let s = start(Opts::default());
    let sys = long_prompt().repeat(2);
    let mk = |edited: &str| {
        json!([
            {"role": "system", "content": sys},
            {"role": "user", "content": "Question one: name the first animal."},
            {"role": "assistant", "content": edited},
            {"role": "user", "content": "Question two: and the second one?"},
            {"role": "assistant", "content": "the second animal"},
            {"role": "user", "content": "Final question."}
        ])
    };
    let ask = |m: Value| chat(s.addr, &json!({"model": "pym", "messages": m, "temperature": 0, "max_tokens": 4, "reasoning_effort": "none"}));
    let base = ask(mk("the first animal"));
    let total = base["usage"]["prompt_tokens"].as_u64().unwrap();
    let edit = ask(mk("EDITED first animal"));
    let cached = edit["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    // the long system prompt (about 540 tokens) is shared, everything after the edit must be read again
    assert!(cached >= 400 && cached < total - 20, "cached {cached} of {total}");
    // the original history again is a full hit
    let again = ask(mk("the first animal"));
    assert!(again["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() + 2 >= total);
    assert_eq!(again["choices"][0]["message"], base["choices"][0]["message"]);
}

#[test]
fn parallel_greedy_requests_give_the_same_answer_as_a_single_one() {
    let s = start(Opts::default());
    let body = json!({"model": "pym", "messages": [{"role": "user", "content": "Count the foxes in the barn, please."}], "temperature": 0, "max_tokens": 24});
    let alone = chat(s.addr, &body);
    let addr = s.addr;
    let hs: Vec<_> = (0..4)
        .map(|_| {
            let b = body.clone();
            std::thread::spawn(move || chat(addr, &b))
        })
        .collect();
    for h in hs {
        let r = h.join().unwrap();
        // thinking is on by default, so the text sits in reasoning_content: compare the whole message
        assert_eq!(r["choices"][0]["message"], alone["choices"][0]["message"]);
        assert_eq!(r["usage"]["completion_tokens"], alone["usage"]["completion_tokens"]);
    }
    assert!(alone["choices"][0]["message"]["reasoning_content"].as_str().map(|t| !t.is_empty()).unwrap_or(false), "{alone}");
}
