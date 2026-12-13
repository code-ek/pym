//! OpenAI Responses API: input items in, typed output items and events out.
//! Supported: string or item input, instructions, function tools, function_call and function_call_output items,
//! reasoning items, previous_response_id (the server keeps the messages of finished responses in memory),
//! streaming events with sequence numbers. Not supported: built in tools (web search, file search), background mode.
use super::common::*;
use super::openai::{budget_from_body, parse_tool_args, parse_tools, sort_tool_results, tool_choice_none, Defaults};
use crate::template::*;
use crate::toolparse::Segment;
use serde_json::{json, Value};

pub fn parse_responses(b: &Value, d: &Defaults, prev: Option<Vec<Message>>) -> Result<Plan, ApiError> {
    let mut msgs: Vec<Message> = prev.unwrap_or_default();
    if let Some(ins) = b["instructions"].as_str().filter(|s| !s.is_empty()) {
        msgs.retain(|m| m.role != Role::System);
        msgs.insert(0, Message::new(Role::System, ins));
    }
    let mut pending_reasoning: Option<String> = None;
    let items: Vec<Value> = match &b["input"] {
        Value::String(s) => vec![json!({"type": "message", "role": "user", "content": s})],
        Value::Array(a) => a.clone(),
        Value::Null => return Err(ApiError::bad("input is required")),
        _ => return Err(ApiError::bad("input must be a string or a list of items")),
    };
    for it in &items {
        let ty = it["type"].as_str().unwrap_or(if it.get("role").is_some() { "message" } else { "" });
        match ty {
            "message" => {
                let text = content_text(&it["content"]);
                let role = match it["role"].as_str().unwrap_or("user") {
                    "system" => Role::System,
                    "developer" => {
                        if msgs.is_empty() {
                            Role::System
                        } else {
                            Role::User
                        }
                    }
                    "assistant" => Role::Assistant,
                    _ => Role::User,
                };
                let mut m = Message::new(role, text);
                if role == Role::Assistant {
                    m.reasoning = pending_reasoning.take();
                }
                msgs.push(m);
            }
            "function_call" => {
                let call = ToolCallSpec { id: it["call_id"].as_str().or_else(|| it["id"].as_str()).unwrap_or("").into(), name: it["name"].as_str().unwrap_or("").into(), arguments: parse_tool_args(&it["arguments"]) };
                match msgs.last_mut() {
                    Some(l) if l.role == Role::Assistant => l.tool_calls.push(call),
                    _ => {
                        let mut m = Message::new(Role::Assistant, "");
                        m.reasoning = pending_reasoning.take();
                        m.tool_calls.push(call);
                        msgs.push(m);
                    }
                }
            }
            "function_call_output" => {
                let mut m = Message::new(Role::Tool, content_text(&it["output"]));
                m.tool_call_id = it["call_id"].as_str().map(String::from);
                msgs.push(m);
            }
            "reasoning" => {
                let t: Vec<String> = it["summary"].as_array().map(|a| a.iter().filter_map(|s| s["text"].as_str().map(String::from)).collect()).unwrap_or_default();
                let c = content_text(&it["content"]);
                let all = if !t.is_empty() { t.join("\n\n") } else { c };
                if !all.is_empty() {
                    pending_reasoning = Some(all);
                }
            }
            "" => return Err(ApiError::bad("input item without a type")),
            _ => {} // unknown items are skipped
        }
    }
    sort_tool_results(&mut msgs);
    let tools = if tool_choice_none(b.get("tool_choice")) { vec![] } else { parse_tools(b.get("tools")) };
    let mut effort = parse_effort(&b["reasoning"]["effort"])?.or(parse_effort(&b["reasoning_effort"])?).unwrap_or(Effort::Default);
    if b["reasoning"].is_object() && b["reasoning"]["effort"].is_null() && b["reasoning"]["enabled"].as_bool() == Some(false) {
        effort = Effort::Off;
    }
    let spec = PromptSpec { messages: msgs, tools, effort };
    let mut p = Plan::new(ApiKind::Responses);
    p.model = b["model"].as_str().unwrap_or("pym").to_string();
    p.meta = fingerprint(&spec, b.get("tools"));
    p.tools_enabled = !spec.tools.is_empty();
    p.conv = b["pym_conversation"].as_str().map(String::from).or_else(|| implicit_conv(&spec));
    p.spec = Some(spec);
    p.max_tokens = b["max_output_tokens"].as_u64().map(|n| n as usize);
    p.sampling.temperature = b["temperature"].as_f64().map(|x| x as f32).unwrap_or(d.temperature);
    p.sampling.top_p = b["top_p"].as_f64().map(|x| x as f32).unwrap_or(d.top_p);
    p.sampling.top_k = b["top_k"].as_u64().unwrap_or(0) as usize;
    p.thinking_budget = budget_from_body(b);
    p.stream = b["stream"].as_bool().unwrap_or(false);
    p.resume = b["strata_resume"].as_bool().unwrap_or(false);
    p.store = b["store"].as_bool().unwrap_or(true);
    p.previous_response_id = b["previous_response_id"].as_str().map(String::from);
    Ok(p)
}

#[derive(Clone)]
enum Kind {
    Reasoning,
    Message,
    Call { call_id: String, name: String },
}

#[derive(Clone)]
struct Item {
    kind: Kind,
    id: String,
    text: String, // reasoning text, message text, call arguments
    done: bool,
}

pub struct ResponsesFormatter {
    id: String,
    model: String,
    created: u64,
    seq: u64,
    items: Vec<Item>,
    open: Option<usize>,
    prompt_tokens: usize,
}

impl ResponsesFormatter {
    pub fn new(model: &str) -> Self {
        Self { id: format!("resp_{}", &crate::util::new_id("")[..24]), model: model.to_string(), created: crate::util::now_secs_f64() as u64, seq: 0, items: vec![], open: None, prompt_tokens: 0 }
    }
    fn ev(&mut self, name: &str, mut body: Value) -> SseItem {
        body["type"] = json!(name);
        body["sequence_number"] = json!(self.seq);
        self.seq += 1;
        SseItem::event(name, &body)
    }
    fn item_json(it: &Item, done: bool) -> Value {
        match &it.kind {
            Kind::Reasoning => json!({"id": it.id, "type": "reasoning", "summary": if it.text.is_empty() && !done { json!([]) } else { json!([{"type": "summary_text", "text": it.text}]) }}),
            Kind::Message => json!({"id": it.id, "type": "message", "status": if done {"completed"} else {"in_progress"}, "role": "assistant",
                                    "content": if done || !it.text.is_empty() { json!([{"type": "output_text", "text": it.text, "annotations": []}]) } else { json!([]) }}),
            Kind::Call { call_id, name } => json!({"id": it.id, "type": "function_call", "status": if done {"completed"} else {"in_progress"}, "call_id": call_id, "name": name, "arguments": it.text}),
        }
    }
    fn response_obj(&self, status: &str, f: Option<&FinishInfo>) -> Value {
        let output: Vec<Value> = self.items.iter().filter(|i| i.done).map(|i| Self::item_json(i, true)).collect();
        let mut r = json!({"id": self.id, "object": "response", "created_at": self.created, "status": status, "model": self.model, "output": output,
                           "parallel_tool_calls": true, "error": null, "incomplete_details": null});
        if let Some(f) = f {
            if f.finish.reason == crate::types::FinishReason::Length {
                r["status"] = json!("incomplete");
                r["incomplete_details"] = json!({"reason": "max_output_tokens"});
            }
            let t = &f.finish.timings;
            r["usage"] = json!({"input_tokens": f.finish.prompt_tokens, "input_tokens_details": {"cached_tokens": t.cache_n},
                                "output_tokens": f.finish.completion_tokens, "output_tokens_details": {"reasoning_tokens": t.think_tokens},
                                "total_tokens": f.finish.prompt_tokens + f.finish.completion_tokens});
            r["timings"] = f.timings();
        }
        r
    }
    fn close_open(&mut self, out: &mut Vec<SseItem>) {
        let Some(i) = self.open.take() else { return };
        self.items[i].done = true;
        let it = self.items[i].clone();
        match &it.kind {
            Kind::Reasoning => {
                out.push(self.ev("response.reasoning_summary_text.done", json!({"item_id": it.id, "output_index": i, "summary_index": 0, "text": it.text})));
                out.push(self.ev("response.reasoning_summary_part.done", json!({"item_id": it.id, "output_index": i, "summary_index": 0, "part": {"type": "summary_text", "text": it.text}})));
            }
            Kind::Message => {
                out.push(self.ev("response.output_text.done", json!({"item_id": it.id, "output_index": i, "content_index": 0, "text": it.text})));
                out.push(self.ev("response.content_part.done", json!({"item_id": it.id, "output_index": i, "content_index": 0, "part": {"type": "output_text", "text": it.text, "annotations": []}})));
            }
            Kind::Call { .. } => {
                out.push(self.ev("response.function_call_arguments.done", json!({"item_id": it.id, "output_index": i, "arguments": it.text})));
            }
        }
        out.push(self.ev("response.output_item.done", json!({"output_index": i, "item": Self::item_json(&it, true)})));
    }
    fn open_item(&mut self, kind: Kind, id_prefix: &str, out: &mut Vec<SseItem>) {
        self.close_open(out);
        let it = Item { kind, id: format!("{}_{}", id_prefix, &crate::util::new_id("")[..20]), text: String::new(), done: false };
        let i = self.items.len();
        self.items.push(it.clone());
        self.open = Some(i);
        out.push(self.ev("response.output_item.added", json!({"output_index": i, "item": Self::item_json(&it, false)})));
        match &it.kind {
            Kind::Reasoning => out.push(self.ev("response.reasoning_summary_part.added", json!({"item_id": it.id, "output_index": i, "summary_index": 0, "part": {"type": "summary_text", "text": ""}}))),
            Kind::Message => out.push(self.ev("response.content_part.added", json!({"item_id": it.id, "output_index": i, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}))),
            Kind::Call { .. } => {}
        }
    }
    /// the assistant turn of this response, for previous_response_id
    pub fn assistant_message(&self) -> Message {
        let mut m = Message::new(Role::Assistant, "");
        for it in &self.items {
            match &it.kind {
                Kind::Reasoning => m.reasoning = Some(it.text.clone()),
                Kind::Message => m.content.push_str(&it.text),
                Kind::Call { call_id, name } => m.tool_calls.push(ToolCallSpec { id: call_id.clone(), name: name.clone(), arguments: parse_tool_args(&Value::String(it.text.clone())) }),
            }
        }
        m
    }
}

impl Formatter for ResponsesFormatter {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn done_marker(&self) -> bool {
        false
    }
    fn start(&mut self, prompt_tokens: usize, _c: usize) -> Vec<SseItem> {
        self.prompt_tokens = prompt_tokens;
        let r = self.response_obj("in_progress", None);
        vec![self.ev("response.created", json!({"response": r.clone()})), self.ev("response.in_progress", json!({"response": r}))]
    }
    fn segment(&mut self, s: Segment) -> Vec<SseItem> {
        let mut out = Vec::new();
        match s {
            Segment::Reasoning(t) => {
                if t.is_empty() {
                    return out;
                }
                if !matches!(self.open.map(|i| &self.items[i].kind), Some(Kind::Reasoning)) {
                    self.open_item(Kind::Reasoning, "rs", &mut out);
                }
                let i = self.open.unwrap();
                self.items[i].text.push_str(&t);
                let id = self.items[i].id.clone();
                out.push(self.ev("response.reasoning_summary_text.delta", json!({"item_id": id, "output_index": i, "summary_index": 0, "delta": t})));
            }
            Segment::Content(t) => {
                if t.is_empty() {
                    return out;
                }
                if !matches!(self.open.map(|i| &self.items[i].kind), Some(Kind::Message)) {
                    self.open_item(Kind::Message, "msg", &mut out);
                }
                let i = self.open.unwrap();
                self.items[i].text.push_str(&t);
                let id = self.items[i].id.clone();
                out.push(self.ev("response.output_text.delta", json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t})));
            }
            Segment::ToolStart { id, name, .. } => {
                self.open_item(Kind::Call { call_id: id, name }, "fc", &mut out);
            }
            Segment::ToolArgs { json: j, .. } => {
                if let Some(i) = self.open {
                    self.items[i].text.push_str(&j);
                    let id = self.items[i].id.clone();
                    out.push(self.ev("response.function_call_arguments.delta", json!({"item_id": id, "output_index": i, "delta": j})));
                }
            }
            Segment::ToolEnd { .. } => self.close_open(&mut out),
        }
        out
    }
    fn finish(&mut self, f: &FinishInfo) -> Vec<SseItem> {
        let mut out = Vec::new();
        self.close_open(&mut out);
        let r = self.response_obj("completed", Some(f));
        let name = if r["status"] == "incomplete" { "response.incomplete" } else { "response.completed" };
        out.push(self.ev(name, json!({"response": r})));
        out
    }
    fn error(&mut self, msg: &str) -> Vec<SseItem> {
        vec![self.ev("error", json!({"code": "server_error", "message": msg, "param": null}))]
    }
    fn assistant_message(&self) -> Option<Message> {
        Some(ResponsesFormatter::assistant_message(self))
    }
    fn final_json(&mut self, f: &FinishInfo) -> Value {
        let mut sink = Vec::new();
        self.close_open(&mut sink);
        self.response_obj("completed", Some(f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d() -> Defaults {
        Defaults { temperature: 0.6, top_p: 1.0 }
    }

    #[test]
    fn items_become_messages_with_calls_attached() {
        let b = json!({"model":"x","instructions":"be brief","input":[
            {"type":"message","role":"user","content":[{"type":"input_text","text":"weather?"}]},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"need tool"}]},
            {"type":"function_call","call_id":"c1","name":"w","arguments":"{\"city\":\"Rome\"}"},
            {"type":"function_call_output","call_id":"c1","output":"sunny"}],
            "tools":[{"type":"function","name":"w","description":"d","parameters":{"type":"object","properties":{}}}]});
        let p = parse_responses(&b, &d(), None).unwrap();
        let m = p.spec.unwrap().messages;
        assert_eq!(m.len(), 4);
        assert_eq!(m[0].role, Role::System);
        assert_eq!(m[2].tool_calls[0].arguments["city"], "Rome");
        assert_eq!(m[2].reasoning.as_deref(), Some("need tool"));
        assert_eq!(m[3].role, Role::Tool);
    }

    #[test]
    fn event_sequence_for_text_answer() {
        let mut f = ResponsesFormatter::new("pym");
        let mut ev = f.start(5, 0);
        ev.extend(f.segment(Segment::Reasoning("r".into())));
        ev.extend(f.segment(Segment::Content("hi".into())));
        let fin = FinishInfo { finish: crate::types::Finish { reason: crate::types::FinishReason::Stop, prompt_tokens: 5, completion_tokens: 2, timings: Default::default(), error: None }, stop_string: None, tool_calls: 0, cancelled_by_client: false };
        ev.extend(f.finish(&fin));
        let names: Vec<_> = ev.iter().map(|e| e.event.clone().unwrap()).collect();
        assert_eq!(names.first().unwrap(), "response.created");
        assert_eq!(names.last().unwrap(), "response.completed");
        assert!(names.contains(&"response.output_text.delta".to_string()));
        let seqs: Vec<u64> = ev.iter().map(|e| serde_json::from_str::<Value>(&e.data).unwrap()["sequence_number"].as_u64().unwrap()).collect();
        assert!(seqs.windows(2).all(|w| w[1] == w[0] + 1));
        let last: Value = serde_json::from_str(&ev.last().unwrap().data).unwrap();
        assert_eq!(last["response"]["output"][1]["content"][0]["text"], "hi");
        assert_eq!(last["response"]["usage"]["output_tokens"], 2);
    }
}
