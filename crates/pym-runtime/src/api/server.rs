//! Router, handlers, auth, and the pump that connects the engine's token events to a dialect formatter.
use super::anthropic::{parse_messages, AnthFormatter};
use super::common::*;
use super::openai::{parse_chat, parse_completion, ChatFormatter, Defaults};
use super::responses::{parse_responses, ResponsesFormatter};
use super::stream::{Jobs, StreamJob};
use crate::engine::EngineHandle;
use crate::metrics::{Metrics, ReqLog};
use crate::template::{ChatRenderer, Message, Role};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use crate::toolparse::Segmenter;
use crate::types::*;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct ServerConfig {
    pub model_name: String,
    pub aliases: Vec<String>,
    /// never printed or logged
    pub api_key: Option<String>,
    pub heartbeat: Duration,
    pub orphan: Duration,
    pub keep_finished: Duration,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_max_tokens: usize,
    pub reqlog: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "pym".into(),
            aliases: vec!["deepseek-v4.1-flash".into()],
            api_key: None,
            heartbeat: Duration::from_secs(10),
            orphan: Duration::from_secs(300),
            keep_finished: Duration::from_secs(1800),
            default_temperature: 0.6,
            default_top_p: 1.0,
            default_max_tokens: 65_536,
            reqlog: None,
        }
    }
}

struct Stored {
    messages: Vec<Message>,
    response: Value,
}

#[derive(Default)]
struct RespStore {
    map: HashMap<String, Stored>,
    order: VecDeque<String>,
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub engine: EngineHandle,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub renderer: Arc<dyn ChatRenderer>,
    pub metrics: Arc<Metrics>,
    pub reqlog: ReqLog,
    pub jobs: Jobs,
    resp: Mutex<RespStore>,
    next_id: AtomicU64,
}

impl AppState {
    pub fn new(cfg: ServerConfig, engine: EngineHandle, tokenizer: Arc<dyn Tokenizer>, renderer: Arc<dyn ChatRenderer>) -> Arc<Self> {
        let metrics = engine.metrics.clone();
        let reqlog = ReqLog::new(cfg.reqlog.clone());
        Arc::new(Self { cfg, engine, tokenizer, renderer, metrics, reqlog, jobs: Jobs::default(), resp: Mutex::new(RespStore::default()), next_id: AtomicU64::new(1) })
    }
    fn defaults(&self) -> Defaults {
        Defaults { temperature: self.cfg.default_temperature, top_p: self.cfg.default_top_p }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    // the sweeper that cancels abandoned resumable answers and forgets old ones
    if let Ok(h) = tokio::runtime::Handle::try_current() {
        let s = state.clone();
        h.spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                s.jobs.sweep(s.cfg.orphan, s.cfg.keep_finished, 256);
            }
        });
    }
    Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/v1/models/{id}", get(model_one))
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses))
        .route("/v1/responses/{id}", get(response_get))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/strata/stream", get(resume))
        .route("/admin/status", get(admin_status))
        .route("/admin/park", post(admin_park))
        .route("/admin/save", post(admin_save))
        .layer(DefaultBodyLimit::max(512 << 20))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .with_state(state)
}

// ------------------------------------------------------------------------------------------------ small handlers

fn json_resp(status: u16, v: &Value) -> Response {
    let mut r = Response::new(Body::from(v.to_string()));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn err_resp(s: &AppState, e: ApiError, kind: ApiKind) -> Response {
    s.metrics.http_errors.fetch_add(1, Relaxed);
    json_resp(e.status, &e.body(kind))
}

async fn auth(State(s): State<Arc<AppState>>, req: axum::extract::Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    if let Some(key) = &s.cfg.api_key {
        if !(path == "/health" || path == "/readyz" || path == "/") {
            let h = req.headers();
            let given = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer "))).map(|v| v.trim().to_string()).or_else(|| h.get("x-api-key").and_then(|v| v.to_str().ok()).map(|v| v.trim().to_string()));
            let ok = given.map(|g| g.len() == key.len() && g.bytes().zip(key.bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0).unwrap_or(false);
            if !ok {
                let kind = if path.starts_with("/v1/messages") { ApiKind::Anthropic } else { ApiKind::Chat };
                let e = ApiError { status: 401, kind: "authentication_error", code: Some("invalid_api_key".into()), message: "Invalid or missing API key".into() };
                return err_resp(&s, e, kind);
            }
        }
    }
    next.run(req).await
}

async fn root() -> Response {
    json_resp(200, &json!({"name": "pym", "status": "ok"}))
}

async fn health() -> Response {
    json_resp(200, &json!({"status": "ok"}))
}

async fn readyz(State(s): State<Arc<AppState>>) -> Response {
    if s.engine.ready.load(Relaxed) {
        json_resp(200, &json!({"ready": true, "model": s.cfg.model_name, "idle_s": s.metrics.idle_seconds()}))
    } else {
        let err = s.engine.load_error.lock().unwrap().clone();
        json_resp(503, &json!({"ready": false, "loading": err.is_none(), "error": err}))
    }
}

async fn metrics(State(s): State<Arc<AppState>>) -> Response {
    let mut r = Response::new(Body::from(s.metrics.prometheus()));
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; version=0.0.4"));
    r
}

fn model_obj(s: &AppState, id: &str) -> Value {
    let ctx = s.engine.info.get().map(|i| i.ctx_len).unwrap_or(0);
    json!({"id": id, "object": "model", "created": 1_700_000_000u64, "owned_by": "pym", "context_length": ctx, "max_model_len": ctx})
}

async fn models(State(s): State<Arc<AppState>>) -> Response {
    if !s.engine.ready.load(Relaxed) {
        return err_resp(&s, ApiError::unavailable("model is loading"), ApiKind::Chat);
    }
    let mut data = vec![model_obj(&s, &s.cfg.model_name)];
    for a in &s.cfg.aliases {
        data.push(model_obj(&s, a));
    }
    json_resp(200, &json!({"object": "list", "data": data}))
}

async fn model_one(State(s): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    if !s.engine.ready.load(Relaxed) {
        return err_resp(&s, ApiError::unavailable("model is loading"), ApiKind::Chat);
    }
    // any id answers (clients probe with the name they were configured with)
    json_resp(200, &model_obj(&s, &id))
}

async fn admin_status(State(s): State<Arc<AppState>>) -> Response {
    let st = tokio::task::spawn_blocking({
        let e = s.engine.clone();
        move || e.status()
    })
    .await
    .unwrap_or(json!({}));
    json_resp(200, &json!({"engine": st, "metrics": s.metrics.json(), "resumable_streams": s.jobs.len(), "ready": s.engine.ready.load(Relaxed)}))
}

async fn admin_park(State(s): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let Some(conv) = q.get("conv").cloned() else { return err_resp(&s, ApiError::bad("conv is required"), ApiKind::Chat) };
    let n = tokio::task::spawn_blocking({
        let e = s.engine.clone();
        move || e.park(&conv)
    })
    .await
    .unwrap_or(0);
    json_resp(200, &json!({"spilled_blocks": n}))
}

async fn admin_save(State(s): State<Arc<AppState>>) -> Response {
    let n = tokio::task::spawn_blocking({
        let e = s.engine.clone();
        move || e.save_all()
    })
    .await
    .unwrap_or(0);
    json_resp(200, &json!({"saved_blocks": n}))
}

async fn resume(State(s): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let (Some(id), from) = (q.get("id"), q.get("from").and_then(|f| f.parse::<usize>().ok()).unwrap_or(0)) else {
        return err_resp(&s, ApiError::bad("id is required"), ApiKind::Chat);
    };
    let Some(job) = s.jobs.get(id) else {
        return json_resp(404, &json!({"error": {"message": "the answer is gone on the server (finished long ago or was cancelled)", "type": "not_found_error"}}));
    };
    if from > 0 {
        s.metrics.resume_reconnects.fetch_add(1, Relaxed);
    }
    sse_response(Body::from_stream(job.reader(from, s.cfg.heartbeat)))
}

fn sse_response(body: Body) -> Response {
    let mut r = Response::new(body);
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    r
}

fn parse_body(s: &AppState, body: &Bytes, kind: ApiKind) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body).map_err(|e| err_resp(s, ApiError::bad(format!("invalid JSON body: {e}")), kind)).and_then(|v| if v.is_object() { Ok(v) } else { Err(err_resp(s, ApiError::bad("body must be a JSON object"), kind)) })
}

async fn chat(State(s): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let b = match parse_body(&s, &body, ApiKind::Chat) {
        Ok(b) => b,
        Err(r) => return r,
    };
    match parse_chat(&b, &s.defaults()) {
        Ok(p) => run_plan(s, headers, "/v1/chat/completions", p).await,
        Err(e) => err_resp(&s, e, ApiKind::Chat),
    }
}

async fn completions(State(s): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let b = match parse_body(&s, &body, ApiKind::Completions) {
        Ok(b) => b,
        Err(r) => return r,
    };
    match parse_completion(&b, &s.defaults()) {
        Ok(p) => run_plan(s, headers, "/v1/completions", p).await,
        Err(e) => err_resp(&s, e, ApiKind::Completions),
    }
}

async fn messages(State(s): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let b = match parse_body(&s, &body, ApiKind::Anthropic) {
        Ok(b) => b,
        Err(r) => return r,
    };
    match parse_messages(&b, &s.defaults()) {
        Ok(p) => run_plan(s, headers, "/v1/messages", p).await,
        Err(e) => err_resp(&s, e, ApiKind::Anthropic),
    }
}

async fn count_tokens(State(s): State<Arc<AppState>>, body: Bytes) -> Response {
    let b = match parse_body(&s, &body, ApiKind::Anthropic) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let plan = match parse_messages(&b, &s.defaults()) {
        Ok(p) => p,
        Err(e) => return err_resp(&s, e, ApiKind::Anthropic),
    };
    match tokenize(&s, &plan).await {
        Ok((t, _)) => json_resp(200, &json!({"input_tokens": t.len()})),
        Err(e) => err_resp(&s, e, ApiKind::Anthropic),
    }
}

async fn responses(State(s): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let b = match parse_body(&s, &body, ApiKind::Responses) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let prev = match b["previous_response_id"].as_str() {
        Some(id) => match s.resp.lock().unwrap().map.get(id) {
            Some(st) => Some(st.messages.clone()),
            None => return err_resp(&s, ApiError { status: 404, kind: "invalid_request_error", code: Some("previous_response_not_found".into()), message: format!("previous_response_id {id} not found") }, ApiKind::Responses),
        },
        None => None,
    };
    match parse_responses(&b, &s.defaults(), prev) {
        Ok(p) => run_plan(s, headers, "/v1/responses", p).await,
        Err(e) => err_resp(&s, e, ApiKind::Responses),
    }
}

async fn response_get(State(s): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    match s.resp.lock().unwrap().map.get(&id) {
        Some(st) => json_resp(200, &st.response),
        None => json_resp(404, &json!({"error": {"type": "invalid_request_error", "message": "stored response not found"}})),
    }
}

// ------------------------------------------------------------------------------------------------ the pipeline

async fn tokenize(s: &Arc<AppState>, plan: &Plan) -> Result<(Vec<TokenId>, bool), ApiError> {
    let tok = s.tokenizer.clone();
    let rend = s.renderer.clone();
    let spec = plan.spec.clone();
    let raw = plan.raw_prompt.clone();
    tokio::task::spawn_blocking(move || -> Result<(Vec<TokenId>, bool), ApiError> {
        if let Some(r) = raw {
            return Ok((tok.encode(&r), false));
        }
        let spec = spec.ok_or_else(|| ApiError::server("no prompt"))?;
        let r = rend.render(&spec).map_err(ApiError::bad)?;
        Ok((tok.encode(&r.text), r.ends_in_think))
    })
    .await
    .map_err(|e| ApiError::server(format!("tokenizer task failed: {e}")))?
}

fn classify(plan: &Plan, prompt_n: usize, max_tokens: usize, headers: &HeaderMap) -> RequestClass {
    if let Some(h) = headers.get("x-pym-class").and_then(|v| v.to_str().ok()) {
        match h {
            "tiny" => return RequestClass::Tiny,
            "main" => return RequestClass::Main,
            "compaction" => return RequestClass::Compaction,
            "background" => return RequestClass::Background,
            _ => {}
        }
    }
    if let Some(c) = plan.class_hint {
        return c;
    }
    if let Some(spec) = &plan.spec {
        if let Some(last) = spec.messages.last() {
            if last.role == Role::User && last.content.chars().take(600).collect::<String>().contains("You are a summarization agent creating a context checkpoint") {
                return RequestClass::Compaction;
            }
        }
    }
    if prompt_n < 1500 && max_tokens <= 256 {
        return RequestClass::Tiny;
    }
    RequestClass::Main
}

struct CancelGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}
impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Relaxed);
        }
    }
}

async fn run_plan(s: Arc<AppState>, headers: HeaderMap, path: &'static str, mut plan: Plan) -> Response {
    let kind = plan.kind;
    let t_req = Instant::now();
    if !s.engine.ready.load(Relaxed) {
        return err_resp(&s, ApiError::unavailable("model is loading"), kind);
    }
    let info = match s.engine.info.get() {
        Some(i) => i.clone(),
        None => return err_resp(&s, ApiError::unavailable("model is loading"), kind),
    };
    let (tokens, in_think) = match tokenize(&s, &plan).await {
        Ok(x) => x,
        Err(e) => return err_resp(&s, e, kind),
    };
    let prompt_n = tokens.len();
    let want = plan.max_tokens.unwrap_or(s.cfg.default_max_tokens).max(1);
    if prompt_n + 1 > info.ctx_len {
        return err_resp(&s, ApiError::ctx(prompt_n, info.ctx_len, want), kind);
    }
    let max_tokens = want.min(info.ctx_len - prompt_n);
    let class = classify(&plan, prompt_n, max_tokens, &headers);
    if let Some(c) = headers.get("x-pym-conversation").and_then(|v| v.to_str().ok()) {
        plan.conv = Some(c.to_string());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let rid = s.next_id.fetch_add(1, Relaxed);
    let stops: Vec<TokenId> = vec![];
    let req = GenRequest {
        id: rid,
        tokens,
        sampling: plan.sampling.clone(),
        max_tokens,
        stop_tokens: stops,
        in_think,
        thinking_budget: plan.thinking_budget,
        conv: plan.conv.clone(),
        class,
        draft: true,
        cancel: cancel.clone(),
        events: tx,
        submitted: Instant::now(),
    };
    if !s.engine.submit(req) {
        return err_resp(&s, ApiError::unavailable("engine is not running"), kind);
    }
    let mut fmt: Box<dyn Formatter> = match kind {
        ApiKind::Anthropic => Box::new(AnthFormatter::new(&plan.model)),
        ApiKind::Responses => Box::new(ResponsesFormatter::new(&plan.model)),
        ApiKind::Completions => Box::new(ChatFormatter::new(&plan.model, true)),
        ApiKind::Chat => Box::new(ChatFormatter::new(&plan.model, false)),
    };
    let id_prefix = if kind == ApiKind::Anthropic { "toolu_" } else { "call_" };
    let seg = Segmenter::new(in_think, plan.tools_enabled, plan.stop.clone(), id_prefix);
    let ctxp = PumpCtx { s: s.clone(), rid, path, plan_meta: plan.meta.clone(), model: plan.model.clone(), class, stream: plan.stream, resume: plan.resume, t_req, kind, store: plan.store, spec_messages: plan.spec.as_ref().map(|x| x.messages.clone()) };
    if plan.stream {
        let job = StreamJob::new(fmt.id(), fmt.done_marker(), cancel.clone(), !plan.resume);
        if plan.resume {
            s.jobs.put(job.clone());
        }
        let j2 = job.clone();
        tokio::spawn(async move {
            let mut emit = |v: Vec<SseItem>| j2.push(v);
            let _ = pump(ctxp, rx, &mut fmt, seg, cancel, &mut emit).await;
            j2.finish();
        });
        return sse_response(Body::from_stream(job.reader(0, s.cfg.heartbeat)));
    }
    // not streaming: the handler future owns the request, a closed connection drops it and cancels the work
    let mut guard = CancelGuard { flag: cancel.clone(), armed: true };
    let mut emit = |_v: Vec<SseItem>| {};
    let res = pump(ctxp, rx, &mut fmt, seg, cancel, &mut emit).await;
    guard.armed = false;
    match res {
        Ok(fin) => json_resp(200, &fmt.final_json(&fin)),
        Err(e) => err_resp(&s, ApiError::server(e), kind),
    }
}

struct PumpCtx {
    s: Arc<AppState>,
    rid: u64,
    path: &'static str,
    plan_meta: Value,
    model: String,
    class: RequestClass,
    stream: bool,
    resume: bool,
    t_req: Instant,
    kind: ApiKind,
    store: bool,
    spec_messages: Option<Vec<Message>>,
}

/// Engine events to dialect output. Returns the finish info, or the engine's error message.
async fn pump(c: PumpCtx, mut rx: tokio::sync::mpsc::UnboundedReceiver<EngineEvent>, fmt: &mut Box<dyn Formatter>, mut seg: Segmenter, cancel: Arc<AtomicBool>, emit: &mut (dyn FnMut(Vec<SseItem>) + Send)) -> Result<FinishInfo, String> {
    let mut utf8 = Utf8Stream::default();
    let mut result: Result<FinishInfo, String> = Err("engine closed the request without an answer".into());
    let mut started_info = (0usize, 0usize);
    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Started { cached_tokens, prompt_tokens } => {
                started_info = (prompt_tokens, cached_tokens);
                emit(fmt.start(prompt_tokens, cached_tokens));
            }
            EngineEvent::Tokens(ids) => {
                let text = utf8.push(c.s.tokenizer.as_ref(), &ids);
                for sg in seg.feed(&text) {
                    emit(fmt.segment(sg));
                }
                if seg.stopped() {
                    cancel.store(true, Relaxed); // the answer is complete, free the engine
                }
            }
            EngineEvent::Done(fin) => {
                let tail = utf8.flush();
                for sg in seg.feed(&tail).into_iter().chain(seg.finish()) {
                    emit(fmt.segment(sg));
                }
                if fin.reason == FinishReason::Error {
                    let msg = fin.error.clone().unwrap_or_else(|| "engine error".into());
                    emit(fmt.error(&msg));
                    result = Err(msg);
                } else {
                    let info = FinishInfo { finish: fin, stop_string: seg.stop_hit().map(String::from), tool_calls: seg.tool_count(), cancelled_by_client: false };
                    emit(fmt.finish(&info));
                    result = Ok(info);
                }
                break;
            }
        }
    }
    // request log: metadata only
    let wall = c.t_req.elapsed().as_secs_f64();
    let mut rec = json!({"t": (crate::util::now_secs_f64() * 10.0).round() / 10.0, "path": c.path, "id": c.rid, "model": c.model, "class": c.class.as_str(), "stream": c.stream, "resume": c.resume, "wall_s": (wall * 100.0).round() / 100.0});
    if let Value::Object(m) = &c.plan_meta {
        for (k, v) in m {
            rec[k] = v.clone();
        }
    }
    match &result {
        Ok(f) => {
            let t = &f.finish.timings;
            rec["finish"] = json!(f.finish.reason.as_str());
            rec["usage"] = json!({"prompt_tokens": f.finish.prompt_tokens, "completion_tokens": f.finish.completion_tokens, "cached_tokens": t.cache_n});
            rec["timings"] = f.timings();
            rec["cache"] = json!({"tree_hit": t.tree_hit_tokens, "tail_hit": t.tail_hit_tokens, "disk_loads": t.disk_loads});
            rec["tool_calls"] = json!(f.tool_calls);
            rec["leaked_markup"] = json!(seg.leaked_markup);
            if let Some(s) = &f.stop_string {
                rec["stop_string"] = json!(s);
            }
            // keep the turn for previous_response_id
            if c.kind == ApiKind::Responses && c.store {
                if let (Some(mut msgs), Some(am)) = (c.spec_messages.clone(), fmt.assistant_message()) {
                    msgs.push(am);
                    let resp = fmt.final_json(f);
                    let mut st = c.s.resp.lock().unwrap();
                    st.order.push_back(fmt.id());
                    st.map.insert(fmt.id(), Stored { messages: msgs, response: resp });
                    while st.order.len() > 256 {
                        if let Some(o) = st.order.pop_front() {
                            st.map.remove(&o);
                        }
                    }
                }
            }
        }
        Err(e) => {
            rec["finish"] = json!("error");
            rec["error"] = json!(e);
        }
    }
    rec["prompt_started"] = json!({"prompt": started_info.0, "cached": started_info.1});
    c.s.reqlog.write(&rec);
    result
}
