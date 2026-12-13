//! Anthropic messages API (what Claude Code speaks).
//! Behaviour copied from the old Maya server: no ping events (heartbeats are SSE comments), the thinking block carries
//! an empty signature, a tool_use block opens with its id and name and an empty input and the arguments follow as
//! input_json_delta, `message_delta` carries input_tokens (without the cached part), cache_read_input_tokens and
//! output_tokens.
use super::common::*;
use super::openai::{budget_from_body, parse_tools, sort_tool_results, tool_choice_none, Defaults};
use crate::template::*;
use crate::toolparse::Segment;
use serde_json::{json, Value};

fn system_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|b| b.get("text").and_then(|t| t.as_str())).collect::<Vec<_>>().join("\n\n"),
        _ => String::new(),
    }
}

fn tool_result_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .map(|b| match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => b.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string(),
                Some(o) => format!("[Unsupported {o}]"),
                None => String::new(),
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        Value::Null => String::new(),
        o => o.to_string(),
    }
}

pub fn parse_messages(b: &Value, d: &Defaults) -> Result<Plan, ApiError> {
    let msgs = b["messages"].as_array().ok_or_else(|| ApiError::bad("messages: field required"))?;
    let mut out: Vec<Message> = Vec::new();
    let sys = system_text(&b["system"]);
    if !sys.is_empty() {
        out.push(Message::new(Role::System, sys));
    }
    for m in msgs {
        let role = m["role"].as_str().unwrap_or("user");
        match &m["content"] {
            Value::String(s) => out.push(Message::new(if role == "assistant" { Role::Assistant } else { Role::User }, s.clone())),
            Value::Array(blocks) if role == "assistant" => {
                let mut text: Vec<String> = Vec::new();
                let mut x = Message::new(Role::Assistant, "");
                let mut reasoning = String::new();
                for bl in blocks {
                    match bl["type"].as_str().unwrap_or("") {
                        "text" => text.push(bl["text"].as_str().unwrap_or("").to_string()),
                        "thinking" => reasoning.push_str(bl["thinking"].as_str().unwrap_or("")),
                        "tool_use" => x.tool_calls.push(ToolCallSpec { id: bl["id"].as_str().unwrap_or("").into(), name: bl["name"].as_str().unwrap_or("").into(), arguments: if bl["input"].is_object() { bl["input"].clone() } else { json!({}) } }),
                        _ => {}
                    }
                }
                x.content = text.join("\n\n");
                if !reasoning.is_empty() {
                    x.reasoning = Some(reasoning);
                }
                out.push(x);
            }
            Value::Array(blocks) => {
                // user turn: tool results and text in their order, the renderer joins them into one user turn
                for bl in blocks {
                    match bl["type"].as_str().unwrap_or("") {
                        "text" => out.push(Message::new(Role::User, bl["text"].as_str().unwrap_or(""))),
                        "tool_result" => {
                            let mut t = Message::new(Role::Tool, tool_result_text(&bl["content"]));
                            t.tool_call_id = bl["tool_use_id"].as_str().map(String::from);
                            out.push(t);
                        }
                        "image" => out.push(Message::new(Role::User, "[image]")),
                        other => out.push(Message::new(Role::User, format!("[Unsupported {other}]"))),
                    }
                }
            }
            _ => return Err(ApiError::bad("messages.content: invalid")),
        }
    }
    if out.iter().all(|m| m.role == Role::System) {
        return Err(ApiError::bad("messages: at least one message is required"));
    }
    sort_tool_results(&mut out);
    let tools = if tool_choice_none(b.get("tool_choice")) { vec![] } else { parse_tools(b.get("tools")) };
    // effort: output_config.effort, else the model default. thinking disabled turns thinking off.
    let mut effort = parse_effort(&b["output_config"]["effort"])?.unwrap_or(Effort::Default);
    if b["thinking"]["type"].as_str() == Some("disabled") {
        effort = Effort::Off;
    }
    let spec = PromptSpec { messages: out, tools, effort };
    let mut p = Plan::new(ApiKind::Anthropic);
    p.model = b["model"].as_str().unwrap_or("pym").to_string();
    p.meta = fingerprint(&spec, b.get("tools"));
    p.tools_enabled = !spec.tools.is_empty();
    p.conv = b["pym_conversation"].as_str().map(String::from).or_else(|| b["metadata"]["user_id"].as_str().map(|u| format!("anth-{:016x}", crate::util::hash_str(u)))).or_else(|| implicit_conv(&spec));
    p.spec = Some(spec);
    p.max_tokens = Some(b["max_tokens"].as_u64().unwrap_or(4096) as usize);
    p.sampling.temperature = b["temperature"].as_f64().map(|x| x as f32).unwrap_or(d.temperature);
    p.sampling.top_p = b["top_p"].as_f64().map(|x| x as f32).unwrap_or(d.top_p);
    p.sampling.top_k = b["top_k"].as_u64().unwrap_or(0) as usize;
    p.stop = b["stop_sequences"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    p.thinking_budget = budget_from_body(b);
    p.stream = b["stream"].as_bool().unwrap_or(false);
    p.resume = b["strata_resume"].as_bool().unwrap_or(false);
    Ok(p)
}

#[derive(PartialEq, Clone, Copy)]
enum Open {
    None,
    Thinking,
    Text,
    Tool,
}

pub struct AnthFormatter {
    id: String,
    model: String,
    prompt_tokens: usize,
    index: i64,
    open: Open,
    acc: Acc,
}

impl AnthFormatter {
    pub fn new(model: &str) -> Self {
        Self { id: format!("msg_{}", &crate::util::new_id("")[..24]), model: model.to_string(), prompt_tokens: 0, index: -1, open: Open::None, acc: Acc::default() }
    }
    fn close(&mut self, out: &mut Vec<SseItem>) {
        if self.open != Open::None {
            out.push(SseItem::event("content_block_stop", &json!({"type": "content_block_stop", "index": self.index})));
            self.open = Open::None;
        }
    }
    fn open_block(&mut self, kind: Open, block: Value, out: &mut Vec<SseItem>) {
        self.close(out);
        self.index += 1;
        self.open = kind;
        out.push(SseItem::event("content_block_start", &json!({"type": "content_block_start", "index": self.index, "content_block": block})));
    }
    fn delta(&self, d: Value) -> SseItem {
        SseItem::event("content_block_delta", &json!({"type": "content_block_delta", "index": self.index, "delta": d}))
    }
    fn stop_reason(f: &FinishInfo) -> &'static str {
        if f.stop_string.is_some() {
            "stop_sequence"
        } else if f.finish.reason == crate::types::FinishReason::Length {
            "max_tokens"
        } else if f.tool_calls > 0 {
            "tool_use"
        } else {
            "end_turn"
        }
    }
    fn usage(f: &FinishInfo) -> Value {
        let reused = f.finish.timings.cache_n.min(f.finish.prompt_tokens);
        json!({"input_tokens": f.finish.prompt_tokens - reused, "cache_read_input_tokens": reused, "cache_creation_input_tokens": 0, "output_tokens": f.finish.completion_tokens})
    }
}

impl Formatter for AnthFormatter {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn done_marker(&self) -> bool {
        false
    }
    fn start(&mut self, prompt_tokens: usize, _cached: usize) -> Vec<SseItem> {
        self.prompt_tokens = prompt_tokens;
        vec![SseItem::event("message_start", &json!({"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": prompt_tokens, "output_tokens": 0}}}))]
    }
    fn segment(&mut self, s: Segment) -> Vec<SseItem> {
        self.acc.push(&s);
        let mut out = Vec::new();
        match s {
            Segment::Reasoning(t) => {
                if t.is_empty() {
                    return out;
                }
                if self.open != Open::Thinking {
                    self.open_block(Open::Thinking, json!({"type": "thinking", "thinking": "", "signature": ""}), &mut out);
                }
                out.push(self.delta(json!({"type": "thinking_delta", "thinking": t})));
            }
            Segment::Content(t) => {
                if t.is_empty() {
                    return out;
                }
                if self.open != Open::Text {
                    self.open_block(Open::Text, json!({"type": "text", "text": ""}), &mut out);
                }
                out.push(self.delta(json!({"type": "text_delta", "text": t})));
            }
            Segment::ToolStart { id, name, .. } => {
                self.open_block(Open::Tool, json!({"type": "tool_use", "id": id, "name": name, "input": {}}), &mut out);
            }
            Segment::ToolArgs { json: j, .. } => out.push(self.delta(json!({"type": "input_json_delta", "partial_json": j}))),
            Segment::ToolEnd { .. } => self.close(&mut out),
        }
        out
    }
    fn finish(&mut self, f: &FinishInfo) -> Vec<SseItem> {
        let mut out = Vec::new();
        self.close(&mut out);
        out.push(SseItem::event("message_delta", &json!({"type": "message_delta", "delta": {"stop_reason": Self::stop_reason(f), "stop_sequence": f.stop_string}, "usage": Self::usage(f)})));
        out.push(SseItem::event("message_stop", &json!({"type": "message_stop"})));
        out
    }
    fn error(&mut self, msg: &str) -> Vec<SseItem> {
        vec![SseItem::event("error", &json!({"type": "error", "error": {"type": "api_error", "message": msg}}))]
    }
    fn final_json(&mut self, f: &FinishInfo) -> Value {
        let mut content = Vec::new();
        if !self.acc.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": self.acc.reasoning, "signature": ""}));
        }
        if !self.acc.content.is_empty() {
            content.push(json!({"type": "text", "text": self.acc.content}));
        }
        for (id, name, args) in &self.acc.tools {
            let input: Value = serde_json::from_str(args).unwrap_or_else(|_| json!({}));
            content.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
        }
        json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": content,
               "stop_reason": Self::stop_reason(f), "stop_sequence": f.stop_string, "usage": Self::usage(f), "timings": f.timings()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d() -> Defaults {
        Defaults { temperature: 0.6, top_p: 1.0 }
    }

    #[test]
    fn claude_code_style_request_parses() {
        let b = json!({"model":"pym","max_tokens":32000,"stream":true,
            "system":[{"type":"text","text":"You are Claude Code","cache_control":{"type":"ephemeral"}},{"type":"text","text":"More"}],
            "thinking":{"type":"enabled","budget_tokens":4000},
            "metadata":{"user_id":"user_abc_account__session_123"},
            "tools":[{"name":"Read","description":"read","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
            "messages":[
              {"role":"user","content":[{"type":"text","text":"read it"}]},
              {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":"s"},{"type":"text","text":"ok"},{"type":"tool_use","id":"toolu_1","name":"Read","input":{"path":"a"}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"file body"}]},{"type":"text","text":"now summarise"}]}]});
        let p = parse_messages(&b, &d()).unwrap();
        let s = p.spec.unwrap();
        assert_eq!(s.messages[0].content, "You are Claude Code\n\nMore");
        assert_eq!(s.messages.len(), 5);
        assert_eq!(s.messages[3].role, Role::Tool);
        assert_eq!(s.messages[3].content, "file body");
        assert_eq!(s.tools[0].name, "Read");
        assert_eq!(p.thinking_budget, Some(4000));
        assert!(p.conv.unwrap().starts_with("anth-"));
        let r = DeepseekV41.render(&s).unwrap();
        assert!(r.text.contains("<tool_result>file body</tool_result>\n\nnow summarise<｜Assistant｜><think>"), "{}", &r.text[r.text.len().saturating_sub(300)..]);
    }

    #[test]
    fn event_order_matches_old_server() {
        let mut f = AnthFormatter::new("pym");
        let mut ev = f.start(100, 0);
        ev.extend(f.segment(Segment::Reasoning("t".into())));
        ev.extend(f.segment(Segment::Content("hello".into())));
        ev.extend(f.segment(Segment::ToolStart { index: 0, id: "toolu_1".into(), name: "Read".into() }));
        ev.extend(f.segment(Segment::ToolArgs { index: 0, json: "{\"p\":1}".into() }));
        ev.extend(f.segment(Segment::ToolEnd { index: 0 }));
        let fin = FinishInfo { finish: crate::types::Finish { reason: crate::types::FinishReason::Stop, prompt_tokens: 100, completion_tokens: 7, timings: crate::types::Timings { cache_n: 60, ..Default::default() }, error: None }, stop_string: None, tool_calls: 1, cancelled_by_client: false };
        ev.extend(f.finish(&fin));
        let names: Vec<_> = ev.iter().map(|e| e.event.clone().unwrap()).collect();
        assert_eq!(names, ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]);
        let md: Value = serde_json::from_str(&ev[10].data).unwrap();
        assert_eq!(md["delta"]["stop_reason"], "tool_use");
        assert_eq!(md["usage"]["input_tokens"], 40);
        assert_eq!(md["usage"]["cache_read_input_tokens"], 60);
        assert_eq!(md["usage"]["output_tokens"], 7);
    }
}
