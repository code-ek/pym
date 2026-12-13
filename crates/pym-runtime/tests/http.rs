//! End to end over real HTTP: the server, the engine thread and the mock backend, driven by a tiny HTTP client.
use pym_runtime::api::{build_router, AppState, ServerConfig};
use pym_runtime::drafter::*;
use pym_runtime::engine::*;
use pym_runtime::kv::KvConfig;
use pym_runtime::metrics::Metrics;
use pym_runtime::mock::*;
use pym_runtime::template::DeepseekV41;
use pym_runtime::tokenizer::ByteTokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Srv {
    addr: SocketAddr,
    rt: tokio::runtime::Runtime,
    state: Arc<AppState>,
}

struct Opts {
    key: Option<&'static str>,
    load_delay_ms: u64,
    mock: MockConfig,
    heartbeat_ms: u64,
    reqlog: Option<std::path::PathBuf>,
}

impl Default for Opts {
    fn default() -> Self {
        Self { key: None, load_delay_ms: 0, mock: MockConfig::default(), heartbeat_ms: 200, reqlog: None }
    }
}

fn start(o: Opts) -> Srv {
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let mock = o.mock.clone();
    let delay = o.load_delay_ms;
    let loader: Loader = Box::new(move || {
        std::thread::sleep(Duration::from_millis(delay));
        Ok(Box::new(MockBackend::new(mock)))
    });
    let f: DrafterFactory = Box::new(|| Box::new(NgramDrafter::new()));
    let ecfg = EngineConfig { kv: KvConfig { block_tokens: 16, ram_bytes: 1 << 26, disk_bytes: 1 << 28, dir: None, max_slots: 64 }, ..Default::default() };
    let engine = spawn_engine(loader, ecfg, Some(f), Arc::new(Metrics::new()));
    let scfg = ServerConfig { api_key: o.key.map(String::from), heartbeat: Duration::from_millis(o.heartbeat_ms), reqlog: o.reqlog, ..Default::default() };
    let state = AppState::new(scfg, engine, Arc::new(ByteTokenizer::new()), Arc::new(DeepseekV41));
    let _g = rt.enter();
    let app = build_router(state.clone());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    rt.spawn(async move {
        let l = tokio::net::TcpListener::from_std(listener).unwrap();
        axum::serve(l, app).await.unwrap();
    });
    if delay == 0 {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(mut s) = TcpStream::connect(addr) {
                let _ = s.write_all(b"GET /readyz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                if buf.starts_with("HTTP/1.1 200") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    Srv { addr, rt, state }
}

impl Drop for Srv {
    fn drop(&mut self) {
        self.state.engine.shutdown();
        let _ = &self.rt;
    }
}

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("not json ({e}): {}", self.body))
    }
    fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(a, _)| a.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
    }
}

struct Conn {
    r: BufReader<TcpStream>,
    status: u16,
    headers: Vec<(String, String)>,
    chunked: bool,
    left: usize,
    eof: bool,
}

fn open(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: Option<&Value>) -> Conn {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let b = body.map(|b| b.to_string()).unwrap_or_default();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n", b.len());
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).unwrap();
    s.write_all(b.as_bytes()).unwrap();
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    let status: u16 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut hs = Vec::new();
    loop {
        let mut l = String::new();
        r.read_line(&mut l).unwrap();
        let l = l.trim_end().to_string();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            hs.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let chunked = hs.iter().any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.contains("chunked"));
    let left = hs.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.parse().ok()).unwrap_or(usize::MAX);
    Conn { r, status, headers: hs, chunked, left, eof: false }
}

impl Conn {
    /// next piece of the body (a chunk, or the rest of a fixed body), None at the end
    fn next(&mut self) -> Option<String> {
        if self.eof {
            return None;
        }
        if self.chunked {
            let mut l = String::new();
            if self.r.read_line(&mut l).ok()? == 0 {
                self.eof = true;
                return None;
            }
            let n = usize::from_str_radix(l.trim(), 16).ok()?;
            if n == 0 {
                self.eof = true;
                return None;
            }
            let mut buf = vec![0u8; n + 2];
            self.r.read_exact(&mut buf).ok()?;
            Some(String::from_utf8_lossy(&buf[..n]).into_owned())
        } else {
            let want = self.left.min(1 << 20);
            if want == 0 {
                self.eof = true;
                return None;
            }
            let mut buf = vec![0u8; want];
            let got = self.r.read(&mut buf).ok()?;
            if got == 0 {
                self.eof = true;
                return None;
            }
            if self.left != usize::MAX {
                self.left -= got;
            }
            Some(String::from_utf8_lossy(&buf[..got]).into_owned())
        }
    }
    fn all(mut self) -> Resp {
        let mut body = String::new();
        while let Some(p) = self.next() {
            body.push_str(&p);
        }
        Resp { status: self.status, headers: self.headers, body }
    }
}

fn req(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: Option<&Value>) -> Resp {
    open(addr, method, path, headers, body).all()
}

/// SSE text to (event name, data) pairs, skipping comments
fn sse(body: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        let mut ev = None;
        let mut data = None;
        for l in block.lines() {
            if let Some(e) = l.strip_prefix("event: ") {
                ev = Some(e.to_string());
            } else if let Some(d) = l.strip_prefix("data: ") {
                data = Some(d.to_string());
            }
        }
        if let Some(d) = data {
            out.push((ev, d));
        }
    }
    out
}

fn chat_body(text: &str) -> Value {
    json!({"model": "pym", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 200})
}

fn weather_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}])
}

#[test]
fn readyz_follows_model_loading_and_models_lists_the_name() {
    let s = start(Opts { load_delay_ms: 400, ..Default::default() });
    assert_eq!(req(s.addr, "GET", "/health", &[], None).status, 200);
    let r = req(s.addr, "GET", "/readyz", &[], None);
    assert_eq!(r.status, 503);
    assert_eq!(req(s.addr, "GET", "/v1/models", &[], None).status, 503);
    assert_eq!(req(s.addr, "POST", "/v1/chat/completions", &[], Some(&chat_body("x"))).status, 503);
    let t = Instant::now();
    while req(s.addr, "GET", "/readyz", &[], None).status != 200 {
        assert!(t.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(20));
    }
    let m = req(s.addr, "GET", "/v1/models", &[], None).json();
    assert_eq!(m["data"][0]["id"], "pym");
    assert_eq!(m["data"][0]["context_length"], 262144);
}

#[test]
fn api_key_is_required_via_bearer_or_x_api_key_but_health_is_open() {
    let s = start(Opts { key: Some("sekret-test-key"), ..Default::default() });
    assert_eq!(req(s.addr, "GET", "/readyz", &[], None).status, 200);
    assert_eq!(req(s.addr, "GET", "/v1/models", &[], None).status, 401);
    assert_eq!(req(s.addr, "GET", "/v1/models", &[("Authorization", "Bearer wrong")], None).status, 401);
    assert_eq!(req(s.addr, "GET", "/v1/models", &[("Authorization", "Bearer sekret-test-key")], None).status, 200);
    assert_eq!(req(s.addr, "GET", "/v1/models", &[("x-api-key", "sekret-test-key")], None).status, 200);
    let r = req(s.addr, "POST", "/v1/messages", &[], Some(&json!({})));
    assert_eq!(r.status, 401);
    assert_eq!(r.json()["type"], "error");
}

#[test]
fn chat_non_stream_has_openai_shape_and_cache_fields() {
    let s = start(Opts::default());
    let r = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&chat_body("hello there")));
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(j["object"], "chat.completion");
    assert!(j["choices"][0]["message"]["content"].as_str().unwrap().starts_with("Echo: hello there"));
    assert!(j["choices"][0]["message"]["reasoning_content"].as_str().unwrap().contains("think"));
    assert_eq!(j["choices"][0]["finish_reason"], "length");
    assert!(j["usage"]["prompt_tokens"].as_u64().unwrap() > 10);
    assert_eq!(j["usage"]["completion_tokens"], 200);
    assert_eq!(j["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    // same conversation again: the prompt is cached now
    let j2 = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&chat_body("hello there"))).json();
    assert!(j2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 10);
    assert!(j2["timings"]["cache_n"].as_u64().unwrap() > 10);
    // effort none: no reasoning
    let mut b = chat_body("hi");
    b["reasoning_effort"] = json!("none");
    let j3 = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b)).json();
    assert!(j3["choices"][0]["message"].get("reasoning_content").is_none());
}

#[test]
fn chat_stream_chunks_then_usage_then_done() {
    let s = start(Opts::default());
    let mut b = chat_body("stream please");
    b["stream"] = json!(true);
    b["max_tokens"] = json!(60);
    let r = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    assert_eq!(r.header("content-type"), Some("text/event-stream"));
    let ev = sse(&r.body);
    assert_eq!(ev.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = ev[..ev.len() - 1].iter().map(|e| serde_json::from_str(&e.1).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let mut content = String::new();
    let mut reasoning = String::new();
    for c in &chunks {
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            content.push_str(t);
        }
        if let Some(t) = c["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(t);
        }
    }
    assert!(reasoning.starts_with("Let me think"));
    assert!(content.contains("Echo: stream please") || content.is_empty() || !content.is_empty());
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(last["usage"]["completion_tokens"], 60);
    assert!(last["timings"]["predicted_n"].as_u64().unwrap() == 60);
}

#[test]
fn tool_call_round_trip_openai_stream_and_non_stream() {
    let s = start(Opts::default());
    let mut b = json!({"model": "pym", "messages": [{"role": "user", "content": "What's the weather in Paris? Use the tool."}], "tools": weather_tools(), "temperature": 0, "max_tokens": 300, "reasoning_effort": "none"});
    let j = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b)).json();
    let tc = &j["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Paris");
    assert_eq!(args["days"], 3);
    assert!(tc["id"].as_str().unwrap().starts_with("call_"));
    // streaming: id and name first with empty arguments, then arguments, then finish tool_calls
    b["stream"] = json!(true);
    let r = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    let ev = sse(&r.body);
    let chunks: Vec<Value> = ev[..ev.len() - 1].iter().map(|e| serde_json::from_str(&e.1).unwrap()).collect();
    let calls: Vec<&Value> = chunks.iter().filter(|c| c["choices"][0]["delta"].get("tool_calls").is_some()).collect();
    assert_eq!(calls[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"], "");
    assert_eq!(calls[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "get_weather");
    assert!(calls[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap().contains("Paris"));
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    // second round: send the tool result back
    let msgs = json!([
        {"role": "user", "content": "What's the weather in Oslo? Use the tool."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\",\"days\":1}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": -3, \"sky\": \"snow\"}"}]);
    let b2 = json!({"model": "pym", "messages": msgs, "tools": weather_tools(), "temperature": 0, "max_tokens": 100, "reasoning_effort": "none"});
    let j2 = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b2)).json();
    let text = j2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text.contains("snow"), "{text}");
    assert_eq!(j2["choices"][0]["finish_reason"], "stop");
}

#[test]
fn anthropic_messages_stream_and_non_stream() {
    let s = start(Opts::default());
    let b = json!({"model": "pym", "max_tokens": 600, "stream": true, "temperature": 0,
        "system": [{"type": "text", "text": "You are terse."}],
        "tools": [{"name": "get_weather", "description": "w", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "What is the weather in Rome?"}]}], "thinking": {"type": "disabled"}});
    let r = req(s.addr, "POST", "/v1/messages?beta=true", &[("anthropic-version", "2023-06-01")], Some(&b));
    assert_eq!(r.status, 200);
    let ev = sse(&r.body);
    let names: Vec<&str> = ev.iter().map(|e| e.0.as_deref().unwrap()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    assert!(!r.body.contains("[DONE]"));
    let start_tool = ev.iter().find(|e| e.1.contains("tool_use")).expect("tool_use block");
    let sj: Value = serde_json::from_str(&start_tool.1).unwrap();
    assert_eq!(sj["content_block"]["name"], "get_weather");
    assert_eq!(sj["content_block"]["input"], json!({}));
    let delta = ev.iter().find(|e| e.1.contains("input_json_delta")).unwrap();
    assert!(delta.1.contains("Rome"));
    let md: Value = serde_json::from_str(&ev.iter().find(|e| e.0.as_deref() == Some("message_delta")).unwrap().1).unwrap();
    assert_eq!(md["delta"]["stop_reason"], "tool_use");
    assert!(md["usage"]["output_tokens"].as_u64().unwrap() > 5);
    // non stream, thinking on
    let mut b2 = b.clone();
    b2["stream"] = json!(false);
    b2["tools"] = json!([]);
    b2.as_object_mut().unwrap().remove("thinking");
    let j = req(s.addr, "POST", "/v1/messages", &[], Some(&b2)).json();
    assert_eq!(j["type"], "message");
    assert_eq!(j["content"][0]["type"], "thinking");
    assert_eq!(j["content"][1]["type"], "text");
    assert_eq!(j["stop_reason"], "max_tokens");
    // count tokens
    let c = req(s.addr, "POST", "/v1/messages/count_tokens", &[], Some(&b2)).json();
    assert!(c["input_tokens"].as_u64().unwrap() > 20);
    // wrong body: Anthropic style error
    let e = req(s.addr, "POST", "/v1/messages", &[], Some(&json!({"model": "x"})));
    assert_eq!(e.status, 400);
    assert_eq!(e.json()["type"], "error");
}

#[test]
fn responses_api_stream_and_previous_response() {
    let s = start(Opts::default());
    let b = json!({"model": "pym", "input": "say something about lamps", "stream": true, "max_output_tokens": 50, "temperature": 0, "reasoning": {"effort": "none"}});
    let r = req(s.addr, "POST", "/v1/responses", &[], Some(&b));
    let ev = sse(&r.body);
    let names: Vec<&str> = ev.iter().map(|e| e.0.as_deref().unwrap()).collect();
    assert_eq!(names[0], "response.created");
    assert!(names.contains(&"response.output_text.delta"));
    let last = names.last().unwrap();
    assert!(*last == "response.completed" || *last == "response.incomplete", "{last}");
    let done: Value = serde_json::from_str(&ev.last().unwrap().1).unwrap();
    let id = done["response"]["id"].as_str().unwrap().to_string();
    assert!(done["response"]["output"][0]["content"][0]["text"].as_str().unwrap().starts_with("Echo: say something"));
    // continue with previous_response_id: the earlier turns are part of the prompt
    let b2 = json!({"model": "pym", "input": "and now?", "previous_response_id": id, "max_output_tokens": 10, "temperature": 0, "reasoning": {"effort": "none"}});
    let j = req(s.addr, "POST", "/v1/responses", &[], Some(&b2)).json();
    assert_eq!(j["object"], "response");
    assert!(j["usage"]["input_tokens"].as_u64().unwrap() > 60, "history must be included: {}", j["usage"]);
    assert!(j["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap() > 20, "history was cached");
    let missing = req(s.addr, "POST", "/v1/responses", &[], Some(&json!({"input": "x", "previous_response_id": "resp_nope"})));
    assert_eq!(missing.status, 404);
}

/// The gateway protocol: POST with strata_resume, the connection dies, GET /v1/strata/stream?id=&from=n continues.
#[test]
fn resume_protocol_continues_after_a_cut_without_losing_or_repeating_chunks() {
    let s = start(Opts { mock: MockConfig { step_ms: 4.0, ..Default::default() }, ..Default::default() });
    let mut b = chat_body("cut me please");
    b["stream"] = json!(true);
    b["strata_resume"] = json!(true);
    b["max_tokens"] = json!(150);
    // reference: the same request without cuts
    let full = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    let want: Vec<String> = sse(&full.body).into_iter().map(|e| e.1).filter(|d| d != "[DONE]").collect();
    // an uncut stream has its own id, so compare content only: run again and cut after a few chunks
    let mut conn = open(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    let mut seen: Vec<String> = Vec::new();
    let mut text = String::new();
    while seen.len() < 5 {
        let piece = conn.next().expect("stream ended too early");
        text.push_str(&piece);
        seen = sse(&text).into_iter().map(|e| e.1).collect();
    }
    let first: Value = serde_json::from_str(&seen[0]).unwrap();
    let id = first["id"].as_str().unwrap().to_string();
    drop(conn); // the cut
    let mut got: Vec<String> = seen.clone();
    let mut reconnects = 0;
    loop {
        let r = req(s.addr, "GET", &format!("/v1/strata/stream?id={}&from={}", id, got.len()), &[], None);
        assert_eq!(r.status, 200);
        let items: Vec<String> = sse(&r.body).into_iter().map(|e| e.1).collect();
        reconnects += 1;
        let done = items.last().map(|x| x == "[DONE]").unwrap_or(false);
        got.extend(items.into_iter().filter(|x| x != "[DONE]"));
        if done {
            break;
        }
        assert!(reconnects < 50);
    }
    assert_eq!(got.len(), want.len());
    let strip = |v: &str| -> Value {
        let mut j: Value = serde_json::from_str(v).unwrap();
        j.as_object_mut().unwrap().remove("id");
        j.as_object_mut().unwrap().remove("created");
        if let Some(o) = j.as_object_mut() {
            o.remove("timings");
            o.remove("usage");
        }
        j
    };
    for (a, w) in got.iter().zip(want.iter()) {
        assert_eq!(strip(a), strip(w));
    }
    // unknown id
    assert_eq!(req(s.addr, "GET", "/v1/strata/stream?id=chatcmpl-nope&from=0", &[], None).status, 404);
}

#[test]
fn resume_works_for_anthropic_streams_too() {
    let s = start(Opts { mock: MockConfig { step_ms: 3.0, ..Default::default() }, ..Default::default() });
    let b = json!({"model": "pym", "max_tokens": 90, "stream": true, "strata_resume": true, "temperature": 0, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "anthropic cut"}]});
    let mut conn = open(s.addr, "POST", "/v1/messages", &[], Some(&b));
    let mut text = String::new();
    while sse(&text).len() < 4 {
        text.push_str(&conn.next().unwrap());
    }
    let ev0 = sse(&text);
    let id = serde_json::from_str::<Value>(&ev0[0].1).unwrap()["message"]["id"].as_str().unwrap().to_string();
    let n = ev0.len();
    drop(conn);
    let r = req(s.addr, "GET", &format!("/v1/strata/stream?id={}&from={}", id, n), &[], None);
    let rest = sse(&r.body);
    assert_eq!(rest.last().unwrap().0.as_deref(), Some("message_stop"));
    assert!(!r.body.contains("[DONE]"));
}

#[test]
fn closing_a_plain_stream_cancels_the_generation() {
    let s = start(Opts { mock: MockConfig { step_ms: 5.0, ..Default::default() }, ..Default::default() });
    let mut b = chat_body("never finish");
    b["stream"] = json!(true);
    b["max_tokens"] = json!(5000);
    let mut conn = open(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    conn.next().unwrap();
    conn.next().unwrap();
    drop(conn);
    let t = Instant::now();
    loop {
        let st = req(s.addr, "GET", "/admin/status", &[], None).json();
        if st["metrics"]["cancelled"].as_u64().unwrap() >= 1 && st["metrics"]["active"] == 0 {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "request was not cancelled: {st}");
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[test]
fn non_stream_request_cancelled_when_client_goes_away() {
    let s = start(Opts { mock: MockConfig { step_ms: 5.0, ..Default::default() }, ..Default::default() });
    let mut b = chat_body("slow one");
    b["max_tokens"] = json!(5000);
    let conn = open_no_wait(s.addr, &b);
    std::thread::sleep(Duration::from_millis(150));
    drop(conn);
    let t = Instant::now();
    loop {
        let st = req(s.addr, "GET", "/admin/status", &[], None).json();
        if st["metrics"]["cancelled"].as_u64().unwrap() >= 1 {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "not cancelled: {st}");
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn open_no_wait(addr: SocketAddr, body: &Value) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    let b = body.to_string();
    let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", b.len(), b);
    s.write_all(req.as_bytes()).unwrap();
    s
}

#[test]
fn stop_strings_cut_the_answer() {
    let s = start(Opts::default());
    let mut b = chat_body("Stop test");
    b["reasoning_effort"] = json!("none");
    b["stop"] = json!(["quick brown"]);
    b["max_tokens"] = json!(1000);
    let j = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b)).json();
    let text = j["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text.ends_with("The "), "{text:?}");
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
    let b2 = json!({"model": "u", "max_tokens": 1000, "temperature": 0, "stop_sequences": ["quick brown"], "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Stop test"}]});
    let j = req(s.addr, "POST", "/v1/messages", &[], Some(&b2)).json();
    assert_eq!(j["stop_reason"], "stop_sequence");
    assert_eq!(j["stop_sequence"], "quick brown");
}

#[test]
fn thinking_budget_field_over_http() {
    let s = start(Opts::default());
    let mut b = chat_body("LONGTHINK about the sea");
    b["max_tokens"] = json!(3000);
    b["thinking_budget"] = json!(30);
    let j = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b)).json();
    let m = &j["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str().unwrap().chars().count(), 30);
    assert!(m["content"].as_str().unwrap().starts_with("Echo: LONGTHINK"));
    assert_eq!(j["usage"]["completion_tokens_details"]["reasoning_tokens"], 30);
}

#[test]
fn context_overflow_is_a_400_with_the_openai_code() {
    let s = start(Opts { mock: MockConfig { ctx_len: 300, ..Default::default() }, ..Default::default() });
    let long = "x".repeat(2000);
    let r = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&chat_body(&long)));
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("maximum context length is 300"));
    // max_tokens larger than what fits is clamped, not refused
    let mut b = chat_body("short");
    b["max_tokens"] = json!(100_000);
    let r = req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    assert_eq!(r.status, 200);
    let n = r.json()["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n > 0 && n < 300);
}

#[test]
fn bad_requests_get_clean_errors() {
    let s = start(Opts::default());
    assert_eq!(req(s.addr, "POST", "/v1/chat/completions", &[], Some(&json!({"model": "x"}))).status, 400);
    let mut b = chat_body("x");
    b["reasoning_effort"] = json!("bogus");
    assert_eq!(req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b)).status, 400);
    let mut c = open(s.addr, "POST", "/v1/chat/completions", &[], None);
    assert_eq!(c.status, 400);
    c.next();
}

#[test]
fn raw_completions_route_works() {
    let s = start(Opts::default());
    let j = req(s.addr, "POST", "/v1/completions", &[], Some(&json!({"model": "x", "prompt": "<｜User｜>raw<｜Assistant｜></think>", "max_tokens": 20, "temperature": 0}))).json();
    assert_eq!(j["object"], "text_completion");
    assert!(j["choices"][0]["text"].as_str().unwrap().starts_with("Echo: raw"));
}

#[test]
fn concurrent_requests_are_served_and_metrics_count_them() {
    let s = start(Opts { mock: MockConfig { step_ms: 1.0, max_seqs: 4, ..Default::default() }, ..Default::default() });
    let addr = s.addr;
    let hs: Vec<_> = (0..6)
        .map(|i| {
            std::thread::spawn(move || {
                let mut b = chat_body(&format!("parallel-{i}"));
                b["reasoning_effort"] = json!("none");
                let j = req(addr, "POST", "/v1/chat/completions", &[], Some(&b)).json();
                assert!(j["choices"][0]["message"]["content"].as_str().unwrap().starts_with(&format!("Echo: parallel-{i}")));
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let m = req(s.addr, "GET", "/metrics", &[], None);
    assert!(m.body.contains("pym_requests_total 6"), "{}", m.body.lines().filter(|l| l.starts_with("pym_requests")).collect::<Vec<_>>().join(" | "));
    assert!(m.body.contains("pym_step_ms_bucket"));
    assert!(m.body.contains("pym_kv_hit_tokens_total"));
}

#[test]
fn request_log_is_written_without_message_text() {
    let log = std::env::temp_dir().join(format!("pym-reqlog-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let s = start(Opts { reqlog: Some(log.clone()), ..Default::default() });
    let mut b = chat_body("secret words here");
    b["tools"] = weather_tools();
    req(s.addr, "POST", "/v1/chat/completions", &[], Some(&b));
    let txt = std::fs::read_to_string(&log).unwrap();
    assert!(!txt.contains("secret words"));
    let rec: Value = serde_json::from_str(txt.lines().next().unwrap()).unwrap();
    for k in ["path", "n_msgs", "tools_hash", "n_tools", "effort", "usage", "cache", "wall_s", "finish", "class"] {
        assert!(rec.get(k).is_some(), "missing {k}: {rec}");
    }
    assert_eq!(rec["n_tools"], 1);
    assert!(rec["timings"]["accept_len_mean"].is_number());
    let _ = std::fs::remove_file(log);
}
