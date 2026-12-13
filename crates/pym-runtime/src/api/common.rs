//! Pieces shared by the three dialects: the request plan, errors, effort words, the formatter trait.
use crate::template::{Effort, Message, PromptSpec, ToolDef};
use crate::toolparse::Segment;
use crate::types::*;
use serde_json::{json, Value};
use sha1_lite::hash_hex10;

/// A tiny stable hash for request log fingerprints (not security relevant).
mod sha1_lite {
    pub fn hash_hex10(s: &str) -> String {
        format!("{:010x}", crate::util::hash_str(s) & 0xff_ffff_ffff)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApiKind {
    Chat,
    Anthropic,
    Responses,
    Completions,
}

#[derive(Clone, Debug)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<String>,
    pub message: String,
}

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> Self {
        Self { status: 400, kind: "invalid_request_error", code: None, message: msg.into() }
    }
    pub fn server(msg: impl Into<String>) -> Self {
        Self { status: 500, kind: "server_error", code: None, message: msg.into() }
    }
    pub fn unavailable(msg: impl Into<String>) -> Self {
        Self { status: 503, kind: "server_error", code: Some("unavailable".into()), message: msg.into() }
    }
    pub fn ctx(prompt: usize, ctx: usize, max_tokens: usize) -> Self {
        Self {
            status: 400,
            kind: "invalid_request_error",
            code: Some("context_length_exceeded".into()),
            message: format!(
                "This model's maximum context length is {ctx} tokens. However, you requested {} tokens ({prompt} in the messages, {max_tokens} in the completion). Please reduce the length of the messages or completion.",
                prompt + max_tokens
            ),
        }
    }
    /// body in the error format of the dialect
    pub fn body(&self, kind: ApiKind) -> Value {
        match kind {
            ApiKind::Anthropic => {
                let t = match self.status {
                    400 => "invalid_request_error",
                    401 => "authentication_error",
                    404 => "not_found_error",
                    429 => "rate_limit_error",
                    503 | 529 => "overloaded_error",
                    _ => "api_error",
                };
                json!({"type": "error", "error": {"type": t, "message": self.message}})
            }
            _ => json!({"error": {"message": self.message, "type": self.kind, "param": null, "code": self.code}}),
        }
    }
}

/// Everything the server needs to run one request, independent of the dialect it came in.
pub struct Plan {
    pub kind: ApiKind,
    pub model: String,
    pub spec: Option<PromptSpec>,
    pub raw_prompt: Option<String>,
    pub max_tokens: Option<usize>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub thinking_budget: Option<usize>,
    pub stream: bool,
    pub include_usage: bool,
    pub resume: bool,
    pub conv: Option<String>,
    pub class_hint: Option<RequestClass>,
    pub tools_enabled: bool,
    pub meta: Value,
    /// Responses API: keep the finished answer for previous_response_id
    pub store: bool,
    pub previous_response_id: Option<String>,
}

impl Plan {
    pub fn new(kind: ApiKind) -> Self {
        Self {
            kind,
            model: "pym".into(),
            spec: None,
            raw_prompt: None,
            max_tokens: None,
            sampling: SamplingParams::default(),
            stop: vec![],
            thinking_budget: None,
            stream: false,
            include_usage: false,
            resume: false,
            conv: None,
            class_hint: None,
            tools_enabled: false,
            meta: Value::Null,
            store: true,
            previous_response_id: None,
        }
    }
}

/// Client spelling of a reasoning effort to the template's levels. Words follow the old Maya frontend:
/// none/off/minimal/disabled -> thinking off, low -> low, medium/high -> high, xhigh/max -> max, auto/default -> default.
pub fn parse_effort(v: &Value) -> Result<Option<Effort>, ApiError> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(Some(Effort::Off)),
        Value::Bool(true) => Ok(Some(Effort::Default)),
        Value::Number(n) => match n.as_u64() {
            Some(x) if (1..=100).contains(&x) => Ok(Some(Effort::Level(x as u8))),
            _ => Err(ApiError::bad("reasoning_effort must be an integer in [1, 100] or one of none, auto, low, medium, high, xhigh, max")),
        },
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "" => Ok(None),
            "none" | "off" | "minimal" | "disabled" | "false" => Ok(Some(Effort::Off)),
            "low" => Ok(Some(Effort::Low)),
            "medium" | "high" => Ok(Some(Effort::High)),
            "xhigh" | "max" | "maximum" => Ok(Some(Effort::Max)),
            "auto" | "default" => Ok(Some(Effort::Default)),
            other => Err(ApiError::bad(format!("unknown reasoning effort {other:?}: use none, auto, low, medium, high, xhigh or max"))),
        },
        Value::Object(o) => match o.get("effort") {
            Some(e) => parse_effort(e),
            None => Ok(None),
        },
        _ => Err(ApiError::bad("reasoning_effort has a wrong type")),
    }
}

/// text of a content value: a string, or a list of parts (text parts joined by blank lines, images become a marker)
pub fn content_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out: Vec<String> = Vec::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push(s.to_string());
                    continue;
                }
                match p.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                    "text" | "input_text" | "output_text" => out.push(p.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string()),
                    "image_url" | "input_image" | "image" => out.push("[image]".into()),
                    other => out.push(format!("[Unsupported {other}]")),
                }
            }
            out.join("\n\n")
        }
        other => other.to_string(),
    }
}

pub fn fingerprint(spec: &PromptSpec, tools_json: Option<&Value>) -> Value {
    let sys = spec.messages.first().filter(|m| m.role == crate::template::Role::System);
    json!({
        "n_msgs": spec.messages.len(),
        "roles_tail": spec.messages.iter().rev().take(4).rev().map(|m| match m.role { crate::template::Role::System => 's', crate::template::Role::User => 'u', crate::template::Role::Assistant => 'a', crate::template::Role::Tool => 't' }).collect::<String>(),
        "sys_hash": sys.map(|m| hash_hex10(&m.content)),
        "sys_chars": sys.map(|m| m.content.len()).unwrap_or(0),
        "tools_hash": tools_json.filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false)).map(|t| hash_hex10(&t.to_string())),
        "n_tools": spec.tools.len(),
        "effort": spec.effort.name(),
    })
}

/// implicit conversation key: the first user message under the system prompt names the conversation
pub fn implicit_conv(spec: &PromptSpec) -> Option<String> {
    let sys = spec.messages.first().filter(|m| m.role == crate::template::Role::System).map(|m| m.content.as_str()).unwrap_or("");
    let first_user = spec.messages.iter().find(|m| m.role == crate::template::Role::User)?;
    Some(format!("auto-{:016x}-{:016x}", crate::util::hash_str(sys), crate::util::hash_str(&first_user.content)))
}

pub fn tools_from_defs(defs: &[ToolDef]) -> Vec<ToolDef> {
    defs.to_vec()
}

pub fn message_system(text: String) -> Message {
    Message::new(crate::template::Role::System, text)
}

// -------------------------------------------------------------------------------------------------- output side

#[derive(Clone, Debug)]
pub struct SseItem {
    pub event: Option<String>,
    pub data: String,
}

impl SseItem {
    pub fn data(v: &Value) -> Self {
        Self { event: None, data: v.to_string() }
    }
    pub fn event(name: &str, v: &Value) -> Self {
        Self { event: Some(name.to_string()), data: v.to_string() }
    }
    pub fn done() -> Self {
        Self { event: None, data: "[DONE]".into() }
    }
}

#[derive(Clone, Debug)]
pub struct FinishInfo {
    pub finish: Finish,
    /// a client stop string ended the answer
    pub stop_string: Option<String>,
    pub tool_calls: usize,
    pub cancelled_by_client: bool,
}

impl FinishInfo {
    /// "stop" | "length" | "tool_calls" in OpenAI words
    pub fn openai_reason(&self) -> &'static str {
        match self.finish.reason {
            FinishReason::Length if self.stop_string.is_none() => "length",
            _ if self.tool_calls > 0 => "tool_calls",
            _ => "stop",
        }
    }
    pub fn usage(&self) -> Value {
        let f = &self.finish;
        json!({
            "prompt_tokens": f.prompt_tokens,
            "completion_tokens": f.completion_tokens,
            "total_tokens": f.prompt_tokens + f.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": f.timings.cache_n},
            "completion_tokens_details": {"reasoning_tokens": f.timings.think_tokens},
        })
    }
    /// llama.cpp / old Maya "timings" field, read by the gateway and by speed displays
    pub fn timings(&self) -> Value {
        let t = &self.finish.timings;
        json!({
            "prompt_n": t.prompt_n, "cache_n": t.cache_n, "prompt_ms": t.prompt_ms,
            "predicted_n": t.predicted_n, "predicted_ms": t.predicted_ms,
            "draft_n": t.draft_n, "draft_n_accepted": t.draft_n_accepted,
            "predicted_per_second": if t.predicted_ms > 0.0 { t.predicted_n as f64 * 1000.0 / t.predicted_ms } else { 0.0 },
            "prompt_per_second": if t.prompt_ms > 0.0 { t.prompt_n as f64 * 1000.0 / t.prompt_ms } else { 0.0 },
            "queue_ms": t.queue_ms, "steps": t.steps, "accept_len_mean": t.accept_len_mean,
            "step_ms_mean": t.step_ms_mean, "forced_think_end": t.forced_think_end,
        })
    }
}

pub trait Formatter: Send {
    /// id that names the stream for the resume protocol
    fn id(&self) -> String;
    /// Anthropic streams end with message_stop, OpenAI ones with [DONE]
    fn done_marker(&self) -> bool;
    fn start(&mut self, prompt_tokens: usize, cached_tokens: usize) -> Vec<SseItem>;
    fn segment(&mut self, s: Segment) -> Vec<SseItem>;
    fn finish(&mut self, f: &FinishInfo) -> Vec<SseItem>;
    fn error(&mut self, msg: &str) -> Vec<SseItem>;
    fn final_json(&mut self, f: &FinishInfo) -> Value;
    /// the assistant turn this answer made (Responses API keeps it for previous_response_id)
    fn assistant_message(&self) -> Option<Message> {
        None
    }
}

/// What a formatter accumulates for non streaming answers and for the Responses store.
#[derive(Default, Clone)]
pub struct Acc {
    pub reasoning: String,
    pub content: String,
    pub tools: Vec<(String, String, String)>, // id, name, arguments json
}

impl Acc {
    pub fn push(&mut self, s: &Segment) {
        match s {
            Segment::Reasoning(t) => self.reasoning.push_str(t),
            Segment::Content(t) => self.content.push_str(t),
            Segment::ToolStart { id, name, .. } => self.tools.push((id.clone(), name.clone(), String::new())),
            Segment::ToolArgs { index, json } => {
                if let Some(t) = self.tools.get_mut(*index) {
                    t.2.push_str(json)
                }
            }
            Segment::ToolEnd { .. } => {}
        }
    }
}
