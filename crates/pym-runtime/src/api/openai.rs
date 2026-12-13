//! OpenAI chat completions (and the raw completions route).
//! Wire behaviour copied from the old Maya server because Hermes already works with it:
//! - stream: role chunk, then deltas (`reasoning_content`, `content`, `tool_calls`), then ONE last chunk that carries
//!   finish_reason, `usage` and the llama.cpp `timings` field, then `data: [DONE]`
//! - tool call: first delta has id, type and the name with empty arguments, the arguments follow as one delta
//! - non stream: empty content is "", never null
use super::common::*;
use crate::template::*;
use crate::toolparse::Segment;
use serde_json::{json, Value};

pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
}

pub fn parse_tool_args(v: &Value) -> Value {
    match v {
        Value::Object(_) => v.clone(),
        Value::String(s) => {
            // tolerate double encoded JSON
            let mut cur: Value = Value::String(s.clone());
            for _ in 0..2 {
                if let Value::String(t) = &cur {
                    match serde_json::from_str::<Value>(t) {
                        Ok(x) => cur = x,
                        Err(_) => break,
                    }
                } else {
                    break;
                }
            }
            if cur.is_object() {
                cur
            } else if s.trim().is_empty() {
                json!({})
            } else {
                json!({"arguments": s})
            }
        }
        Value::Null => json!({}),
        other => json!({"arguments": other}),
    }
}

/// The DeepSeek encoder sorts the results of one tool round by the order of the calls that asked for them.
pub fn sort_tool_results(msgs: &mut Vec<Message>) {
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].role == Role::Assistant && !msgs[i].tool_calls.is_empty() {
            let order: Vec<String> = msgs[i].tool_calls.iter().map(|c| c.id.clone()).collect();
            let mut j = i + 1;
            while j < msgs.len() && msgs[j].role == Role::Tool {
                j += 1;
            }
            if j > i + 2 {
                let run = &mut msgs[i + 1..j];
                run.sort_by_key(|m| order.iter().position(|id| Some(id) == m.tool_call_id.as_ref()).unwrap_or(usize::MAX));
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

pub fn parse_tools(v: Option<&Value>) -> Vec<ToolDef> {
    let mut out = Vec::new();
    for t in v.and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
        let f = t.get("function").unwrap_or(t);
        if let Some(name) = f.get("name").and_then(|n| n.as_str()) {
            out.push(ToolDef {
                name: name.to_string(),
                description: f.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string(),
                parameters: f.get("parameters").or_else(|| f.get("input_schema")).cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
        }
    }
    out
}

pub fn tool_choice_none(v: Option<&Value>) -> bool {
    match v {
        Some(Value::String(s)) => s == "none",
        Some(Value::Object(o)) => o.get("type").and_then(|t| t.as_str()) == Some("none"),
        _ => false,
    }
}

fn stops(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

/// effort and thinking switches in all the places clients put them
pub fn effort_from_body(b: &Value) -> Result<Option<Effort>, ApiError> {
    if let Some(e) = parse_effort(&b["reasoning_effort"])? {
        return Ok(Some(e));
    }
    if let Some(e) = parse_effort(&b["reasoning"])? {
        return Ok(Some(e));
    }
    let ctk = &b["chat_template_kwargs"];
    if let Some(e) = parse_effort(&ctk["reasoning_effort"])? {
        return Ok(Some(e));
    }
    for v in [&ctk["enable_thinking"], &ctk["thinking"], &b["enable_thinking"]] {
        if let Some(on) = v.as_bool() {
            return Ok(Some(if on { Effort::Default } else { Effort::Off }));
        }
    }
    if let Some(t) = b["thinking"].get("type").and_then(|t| t.as_str()) {
        return Ok(Some(if t == "disabled" { Effort::Off } else { Effort::Default }));
    }
    Ok(None)
}

pub fn budget_from_body(b: &Value) -> Option<usize> {
    for v in [&b["thinking_budget"], &b["thinking"]["budget_tokens"], &b["chat_template_kwargs"]["thinking_budget"]] {
        if let Some(n) = v.as_u64() {
            if n > 0 {
                return Some(n as usize);
            }
        }
    }
    None
}

pub fn parse_chat(b: &Value, d: &Defaults) -> Result<Plan, ApiError> {
    let msgs = b["messages"].as_array().ok_or_else(|| ApiError::bad("messages is required"))?;
    if msgs.is_empty() {
        return Err(ApiError::bad("messages must not be empty"));
    }
    let mut out: Vec<Message> = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or("user");
        let content = content_text(&m["content"]);
        let msg = match role {
            "system" => Message::new(Role::System, content),
            "developer" => Message::new(if i == 0 { Role::System } else { Role::User }, content),
            "user" => Message::new(Role::User, content),
            "tool" | "function" => {
                let mut x = Message::new(Role::Tool, content);
                x.tool_call_id = m["tool_call_id"].as_str().map(String::from);
                x
            }
            "assistant" => {
                let mut x = Message::new(Role::Assistant, content);
                x.reasoning = m["reasoning_content"].as_str().or_else(|| m["reasoning"].as_str()).map(String::from);
                for tc in m["tool_calls"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
                    let f = &tc["function"];
                    x.tool_calls.push(ToolCallSpec { id: tc["id"].as_str().unwrap_or("").to_string(), name: f["name"].as_str().unwrap_or("").to_string(), arguments: parse_tool_args(&f["arguments"]) });
                }
                x
            }
            other => return Err(ApiError::bad(format!("unsupported message role {other:?}"))),
        };
        out.push(msg);
    }
    sort_tool_results(&mut out);
    let tools_enabled_req = !tool_choice_none(b.get("tool_choice"));
    let tools = if tools_enabled_req { parse_tools(b.get("tools")) } else { vec![] };
    let effort = effort_from_body(b)?.unwrap_or(Effort::Default);
    let spec = PromptSpec { messages: out, tools, effort };
    let mut p = Plan::new(ApiKind::Chat);
    p.model = b["model"].as_str().unwrap_or("pym").to_string();
    p.meta = fingerprint(&spec, b.get("tools"));
    p.tools_enabled = !spec.tools.is_empty();
    p.conv = b["pym_conversation"].as_str().or_else(|| b["metadata"]["conversation_id"].as_str()).map(String::from).or_else(|| implicit_conv(&spec));
    p.spec = Some(spec);
    p.max_tokens = b["max_tokens"].as_u64().or_else(|| b["max_completion_tokens"].as_u64()).map(|n| n as usize);
    p.sampling.temperature = b["temperature"].as_f64().map(|x| x as f32).unwrap_or(d.temperature);
    p.sampling.top_p = b["top_p"].as_f64().map(|x| x as f32).unwrap_or(d.top_p);
    p.sampling.top_k = b["top_k"].as_u64().unwrap_or(0) as usize;
    p.sampling.seed = b["seed"].as_u64();
    p.stop = stops(b.get("stop"));
    p.thinking_budget = budget_from_body(b);
    p.stream = b["stream"].as_bool().unwrap_or(false);
    p.include_usage = b["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    p.resume = b["strata_resume"].as_bool().unwrap_or(false);
    Ok(p)
}

pub fn parse_completion(b: &Value, d: &Defaults) -> Result<Plan, ApiError> {
    let prompt = match &b["prompt"] {
        Value::String(s) => s.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return Err(ApiError::bad("prompt must be a string")),
    };
    let mut p = Plan::new(ApiKind::Completions);
    p.model = b["model"].as_str().unwrap_or("pym").to_string();
    p.raw_prompt = Some(prompt);
    p.max_tokens = b["max_tokens"].as_u64().map(|n| n as usize);
    p.sampling.temperature = b["temperature"].as_f64().map(|x| x as f32).unwrap_or(d.temperature);
    p.sampling.top_p = b["top_p"].as_f64().map(|x| x as f32).unwrap_or(d.top_p);
    p.sampling.top_k = b["top_k"].as_u64().unwrap_or(0) as usize;
    p.sampling.seed = b["seed"].as_u64();
    p.stop = stops(b.get("stop"));
    p.stream = b["stream"].as_bool().unwrap_or(false);
    p.resume = b["strata_resume"].as_bool().unwrap_or(false);
    p.meta = json!({"raw": true});
    Ok(p)
}

pub struct ChatFormatter {
    id: String,
    created: u64,
    model: String,
    acc: Acc,
    completion_style: bool,
}

impl ChatFormatter {
    pub fn new(model: &str, completion_style: bool) -> Self {
        Self {
            id: format!("{}{}", if completion_style { "cmpl-" } else { "chatcmpl-" }, &crate::util::new_id("")[..24]),
            created: crate::util::now_secs_f64() as u64,
            model: model.to_string(),
            acc: Acc::default(),
            completion_style,
        }
    }
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        if self.completion_style {
            let text = delta.get("content").and_then(|c| c.as_str()).unwrap_or("");
            return json!({"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
                          "choices": [{"index": 0, "text": text, "finish_reason": finish}]});
        }
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }
}

impl Formatter for ChatFormatter {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn done_marker(&self) -> bool {
        true
    }
    fn start(&mut self, _prompt: usize, _cached: usize) -> Vec<SseItem> {
        if self.completion_style {
            return vec![];
        }
        vec![SseItem::data(&self.chunk(json!({"role": "assistant", "content": ""}), None))]
    }
    fn segment(&mut self, s: Segment) -> Vec<SseItem> {
        self.acc.push(&s);
        let delta = match &s {
            Segment::Reasoning(t) if !self.completion_style => json!({"reasoning_content": t}),
            Segment::Reasoning(_) => return vec![],
            Segment::Content(t) => json!({"content": t}),
            Segment::ToolStart { index, id, name } => json!({"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}),
            Segment::ToolArgs { index, json } => json!({"tool_calls": [{"index": index, "function": {"arguments": json}}]}),
            Segment::ToolEnd { .. } => return vec![],
        };
        vec![SseItem::data(&self.chunk(delta, None))]
    }
    fn finish(&mut self, f: &FinishInfo) -> Vec<SseItem> {
        let mut last = self.chunk(json!({}), Some(f.openai_reason()));
        last["usage"] = f.usage();
        last["timings"] = f.timings();
        vec![SseItem::data(&last), SseItem::done()]
    }
    fn error(&mut self, msg: &str) -> Vec<SseItem> {
        vec![SseItem::data(&json!({"error": {"type": "server_error", "message": msg}})), SseItem::done()]
    }
    fn final_json(&mut self, f: &FinishInfo) -> Value {
        if self.completion_style {
            return json!({"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
                          "choices": [{"index": 0, "text": self.acc.content, "finish_reason": f.openai_reason()}],
                          "usage": f.usage(), "timings": f.timings()});
        }
        let mut msg = json!({"role": "assistant", "content": self.acc.content});
        if !self.acc.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.acc.reasoning);
        }
        if !self.acc.tools.is_empty() {
            msg["tool_calls"] = Value::Array(self.acc.tools.iter().map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})).collect());
        }
        json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "message": msg, "finish_reason": f.openai_reason()}],
               "usage": f.usage(), "timings": f.timings()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d() -> Defaults {
        Defaults { temperature: 0.6, top_p: 1.0 }
    }

    #[test]
    fn effort_words_follow_old_maya() {
        for (w, e) in [("none", Effort::Off), ("minimal", Effort::Off), ("low", Effort::Low), ("medium", Effort::High), ("high", Effort::High), ("xhigh", Effort::Max), ("max", Effort::Max), ("auto", Effort::Default)] {
            let b = json!({"messages":[{"role":"user","content":"x"}], "reasoning_effort": w});
            assert_eq!(parse_chat(&b, &d()).unwrap().spec.unwrap().effort, e, "{w}");
        }
        let b = json!({"messages":[{"role":"user","content":"x"}], "reasoning": {"effort": "max"}});
        assert_eq!(parse_chat(&b, &d()).unwrap().spec.unwrap().effort, Effort::Max);
        let b = json!({"messages":[{"role":"user","content":"x"}], "chat_template_kwargs": {"enable_thinking": false}});
        assert_eq!(parse_chat(&b, &d()).unwrap().spec.unwrap().effort, Effort::Off);
        let b = json!({"messages":[{"role":"user","content":"x"}], "reasoning_effort": "bogus"});
        assert!(parse_chat(&b, &d()).is_err());
    }

    #[test]
    fn tool_results_sorted_by_call_order_and_string_arguments_parsed() {
        let b = json!({"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},
                {"id":"b","type":"function","function":{"name":"g","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"b","content":"B"},
            {"role":"tool","tool_call_id":"a","content":"A"}]});
        let p = parse_chat(&b, &d()).unwrap();
        let m = p.spec.unwrap().messages;
        assert_eq!(m[2].content, "A");
        assert_eq!(m[3].content, "B");
        assert_eq!(m[1].tool_calls[0].arguments["x"], 1);
    }

    #[test]
    fn content_parts_and_budget_fields() {
        let b = json!({"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:x"}},{"type":"text","text":"b"}]}],
                       "thinking_budget": 256, "max_completion_tokens": 50, "stream": true, "stream_options": {"include_usage": true}, "strata_resume": true});
        let p = parse_chat(&b, &d()).unwrap();
        assert_eq!(p.spec.as_ref().unwrap().messages[0].content, "a\n\n[image]\n\nb");
        assert_eq!(p.thinking_budget, Some(256));
        assert_eq!(p.max_tokens, Some(50));
        assert!(p.stream && p.include_usage && p.resume);
    }

    #[test]
    fn stream_shape_matches_old_server() {
        let mut f = ChatFormatter::new("pym", false);
        let s = f.start(10, 0);
        assert!(s[0].data.contains("\"role\":\"assistant\"") && s[0].data.contains("\"content\":\"\""));
        let t = f.segment(Segment::ToolStart { index: 0, id: "call_1".into(), name: "f".into() });
        assert!(t[0].data.contains("\"arguments\":\"\"") && t[0].data.contains("\"name\":\"f\""));
        let fin = FinishInfo { finish: crate::types::Finish { reason: crate::types::FinishReason::Stop, prompt_tokens: 10, completion_tokens: 3, timings: Default::default(), error: None }, stop_string: None, tool_calls: 1, cancelled_by_client: false };
        let e = f.finish(&fin);
        assert!(e[0].data.contains("\"finish_reason\":\"tool_calls\"") && e[0].data.contains("\"usage\"") && e[0].data.contains("\"timings\""));
        assert_eq!(e[1].data, "[DONE]");
    }
}
