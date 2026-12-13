//! DeepSeek-V4.1 chat template: messages (OpenAI style JSON) -> prompt text, and model output text
//! -> structured assistant message with tool calls.
//!
//! This is a Rust rewrite of the reference `encoding/encoding.py` published with the model
//! (deepseek-ai/DeepSeek-V4.1-Flash, MIT) and is tested against it with golden cases produced by
//! running that Python file (see `tools/make_template_fixtures.py`). Rendering is plain string building:
//!
//!   `<｜begin▁of▁sentence｜>` `<｜System｜>`[Reasoning Effort: N (...)\n\n][system text][tools]
//!   `<｜User｜>`text `<｜Assistant｜>` `<think>` or `</think>` ... reasoning `</think>` answer
//!   [`\n\n<｜DSML｜ calls>` invoke blocks `</｜DSML｜ calls>`] `<｜end▁of▁sentence｜>`
//!
//! Thinking mode puts `<think>` after the assistant marker (the model writes its reasoning, then `</think>`),
//! chat mode puts `</think>` right away (no reasoning). Tool calls are written as DSML markup with
//! `string="true|false"` flags. Messages are `serde_json::Value`s so any client JSON passes through unchanged.
//!
//! Known small differences from the Python original are listed in the doc comment of each function.

use crate::error::{Error, Result};
use serde_json::{Map, Value};

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const USER: &str = "<｜User｜>";
pub const ASSISTANT: &str = "<｜Assistant｜>";
pub const SYSTEM: &str = "<｜System｜>";
pub const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
pub const IMAGE: &str = "<｜deepseek_image｜>";

const CALLS: &str = " calls";
const INVOKE: &str = " invoke";
const PARAM: &str = " parameter";

fn err<T>(m: impl Into<String>) -> Result<T> {
    Err(Error::Template(m.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

impl ThinkingMode {
    pub fn parse(s: &str) -> Result<ThinkingMode> {
        match s {
            "chat" => Ok(ThinkingMode::Chat),
            "thinking" => Ok(ThinkingMode::Thinking),
            other => err(format!("Invalid thinking_mode `{other}`")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub thinking_mode: ThinkingMode,
    /// Drop earlier turns' reasoning (default true). Forced off when any message carries tools.
    pub drop_thinking: bool,
    /// Start with the BOS text (default true, ignored when `context` is non-empty).
    pub add_bos: bool,
    /// Number 1..=100 or "low" (50) / "medium" (62) / "high" (75, default) / "max" (100).
    /// "medium" is accepted because the model's own jinja template accepts it, encoding.py does not.
    pub reasoning_effort: Option<Value>,
    /// Earlier messages that are not rendered again (they only provide context for the rules).
    pub context: Vec<Value>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions { thinking_mode: ThinkingMode::Thinking, drop_thinking: true, add_bos: true, reasoning_effort: None, context: vec![] }
    }
}

#[derive(Clone, Debug)]
pub struct Encoded {
    pub prompt: String,
    /// Image records in prompt order, one per `<｜deepseek_image｜>` of the rendered messages.
    pub images: Vec<Value>,
}

// ---------------------------------------------------------------- python-like helpers

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map_or(true, |f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn get<'a>(m: &'a Value, k: &str) -> Option<&'a Value> {
    m.as_object().and_then(|o| o.get(k))
}

/// `msg.get(k)` that treats a missing key and null the same.
fn getv<'a>(m: &'a Value, k: &str) -> &'a Value {
    static NULL: Value = Value::Null;
    get(m, k).unwrap_or(&NULL)
}

fn role(m: &Value) -> Option<&str> {
    get(m, "role").and_then(|v| v.as_str())
}

fn obj_mut(v: &mut Value) -> &mut Map<String, Value> {
    v.as_object_mut().expect("message is an object")
}

/// Python `str(x)` as used by `str.format` for the values that can show up here.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => to_json(other),
    }
}

/// `x or ""` then format.
fn or_empty(v: &Value) -> String {
    if truthy(v) {
        py_str(v)
    } else {
        String::new()
    }
}

/// Python `json.dumps(value, ensure_ascii=False)`: separators `, ` and `: `, insertion order, floats like repr.
pub fn to_json(v: &Value) -> String {
    let mut out = String::new();
    dump(v, &mut out);
    out
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&py_float(n.as_f64().unwrap_or(0.0)));
            }
        }
        Value::String(s) => dump_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_str(k, out);
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
    }
}

fn dump_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python `repr(float)`.
fn py_float(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    if !x.is_finite() {
        return if x.is_nan() { "NaN".into() } else if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let sci = format!("{:e}", x); // shortest round-trip digits, like "1.5e22"
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp10: i32 = exp.parse().unwrap();
    if (-4..16).contains(&exp10) {
        let s = format!("{x}");
        if s.contains('.') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        let sign = if exp10 < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp10.abs())
    }
}

// ---------------------------------------------------------------- tool names and arguments

fn split_tool_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String)> {
    let mut ns = namespace.map(|s| s.to_string());
    let mut name = name.to_string();
    if let Some((prefix, bare)) = name.clone().split_once("::") {
        if let Some(n) = &ns {
            if n != prefix {
                return err(format!("Conflicting tool namespaces: {n} != {prefix}"));
            }
        }
        ns = Some(prefix.to_string());
        name = bare.to_string();
    }
    if name.contains("::") {
        return err(format!("Tool name must not contain '::': {name}"));
    }
    if let Some(n) = &ns {
        if n.contains("::") {
            return err(format!("Tool namespace must not contain '::': {n}"));
        }
    }
    Ok((ns, name))
}

fn namespace_name(v: &Value) -> Result<Option<String>> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s.clone())),
        Value::Object(o) => match o.get("name").and_then(|x| x.as_str()) {
            Some(s) => Ok(Some(s.to_string())),
            None => err("tool namespace object has no name"),
        },
        _ => err("tool namespace must be a string or an object"),
    }
}

fn tool_name_for_encoding(tool: &Value) -> Result<String> {
    let ns = namespace_name(getv(tool, "namespace"))?;
    let name = getv(tool, "name").as_str().ok_or_else(|| Error::Template("tool has no name".into()))?;
    let (ns, name) = split_tool_name(name, ns.as_deref())?;
    Ok(match ns {
        None => name,
        Some(n) => format!("{n}::{name}"),
    })
}

fn tools_from_openai_format(tools: &Value) -> Result<Vec<Value>> {
    let Some(list) = tools.as_array() else { return err("tools must be a list") };
    let mut out = vec![];
    for tool in list {
        let Some(mut function) = get(tool, "function").and_then(|f| f.as_object()).cloned() else {
            return err("tool has no `function` object");
        };
        let tool_ns = get(tool, "namespace").filter(|v| !v.is_null());
        if let Some(ns) = tool_ns {
            function.insert("namespace".into(), ns.clone());
        }
        let fv = Value::Object(function.clone());
        let qualified = tool_name_for_encoding(&fv)?;
        function.insert("name".into(), Value::String(qualified));
        let namespace = function.shift_remove("namespace");
        if let Some(Value::Object(nso)) = &namespace {
            if let Some(desc) = nso.get("description").filter(|d| truthy(d)) {
                let own = function.get("description").map(or_empty).unwrap_or_default();
                function.insert("description".into(), Value::String(format!("{}\n{}", py_str(desc), own)));
            }
        }
        out.push(Value::Object(function));
    }
    Ok(out)
}

/// (name, namespace, arguments value)
fn tool_calls_from_openai_format(calls: &Value) -> Result<Vec<(String, Option<String>, Value)>> {
    let Some(list) = calls.as_array() else { return err("tool_calls must be a list") };
    let mut out = vec![];
    for tc in list {
        let f = getv(tc, "function");
        let fname = f.get("name").and_then(|v| v.as_str()).ok_or_else(|| Error::Template("tool call has no function.name".into()))?;
        let ns = [getv(tc, "namespace"), getv(f, "namespace")].into_iter().find(|v| truthy(v));
        let ns = match ns {
            None => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => return err("tool call namespace must be a string"),
        };
        let (ns, name) = split_tool_name(fname, ns)?;
        let args = f.get("arguments").cloned().ok_or_else(|| Error::Template("tool call has no function.arguments".into()))?;
        out.push((name, ns, args));
    }
    Ok(out)
}

fn encode_arguments_to_dsml(arguments: &Value) -> String {
    let mut args = arguments.clone();
    if !args.is_object() {
        for _ in 0..2 {
            if let Value::String(s) = &args {
                match serde_json::from_str::<Value>(s) {
                    Ok(v) => args = v,
                    Err(_) => break,
                }
            } else {
                break;
            }
        }
        if !args.is_object() {
            let mut m = Map::new();
            m.insert("arguments".into(), arguments.clone());
            args = Value::Object(m);
        }
    }
    let mut parts = vec![];
    for (k, v) in args.as_object().unwrap() {
        let (is_str, value) = match v {
            Value::String(s) => ("true", s.clone()),
            other => ("false", to_json(other)),
        };
        parts.push(format!("<{DSML}{PARAM} name=\"{k}\" string=\"{is_str}\">{value}</{DSML}{PARAM}>"));
    }
    parts.join("\n")
}

fn render_tools(tools: &[Value]) -> String {
    let schemas: Vec<String> = tools.iter().map(to_json).collect();
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML}{CALLS}>\" block like the following:\n\n<{DSML}{CALLS}>\n<{DSML}{INVOKE} name=\"$TOOL_NAME\">\n<{DSML}{PARAM} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML}{PARAM}>\n...\n</{DSML}{INVOKE}>\n<{DSML}{INVOKE} name=\"$TOOL_NAME2\">\n...\n</{DSML}{INVOKE}>\n</{DSML}{CALLS}>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by {THINK_START}), you MUST output your complete reasoning inside {THINK_START}...{THINK_END} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {THINK_END} with tool calls or final response.\n\n### Available Tool Schemas\n\n{}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        schemas.join("\n")
    )
}

// ---------------------------------------------------------------- preprocessing

fn merge_tool_messages(messages: &[Value]) -> Vec<Value> {
    let mut merged: Vec<Value> = vec![];
    for msg in messages {
        let mut msg = msg.clone();
        match role(&msg) {
            Some("tool") => {
                let mut content = get(&msg, "content").cloned().unwrap_or(Value::String(String::new()));
                if truthy(getv(&msg, "content_blocks")) && !content.is_string() {
                    content = getv(&msg, "content_blocks").clone();
                }
                let mut block = Map::new();
                block.insert("type".into(), "tool_result".into());
                block.insert("tool_use_id".into(), get(&msg, "tool_call_id").cloned().unwrap_or(Value::String(String::new())));
                block.insert("content".into(), content);
                let block = Value::Object(block);
                match merged.last_mut() {
                    Some(last) if role(last) == Some("user") && get(last, "content_blocks").is_some() => {
                        if let Some(Value::Array(a)) = obj_mut(last).get_mut("content_blocks") {
                            a.push(block);
                        }
                    }
                    _ => {
                        let mut m = Map::new();
                        m.insert("role".into(), "user".into());
                        m.insert("content_blocks".into(), Value::Array(vec![block]));
                        merged.push(Value::Object(m));
                    }
                }
            }
            Some("user") => {
                let blocks = match get(&msg, "content_blocks") {
                    Some(v) if !v.is_null() => v.clone(),
                    _ => {
                        let content = get(&msg, "content").cloned().unwrap_or(Value::String(String::new()));
                        if content.is_array() {
                            content
                        } else {
                            let mut b = Map::new();
                            b.insert("type".into(), "text".into());
                            b.insert("text".into(), content);
                            Value::Array(vec![Value::Object(b)])
                        }
                    }
                };
                let can_merge = merged
                    .last()
                    .map_or(false, |l| role(l) == Some("user") && get(l, "content_blocks").is_some() && getv(l, "task").is_null());
                if can_merge {
                    let last = merged.last_mut().unwrap();
                    if let (Some(Value::Array(a)), Value::Array(b)) = (obj_mut(last).get_mut("content_blocks"), blocks) {
                        a.extend(b);
                    }
                } else {
                    obj_mut(&mut msg).insert("content_blocks".into(), blocks);
                    merged.push(msg);
                }
            }
            _ => merged.push(msg),
        }
    }
    merged
}

fn sort_tool_results_by_call_order(messages: &mut [Value]) {
    let mut order: Vec<(String, usize)> = vec![];
    for msg in messages.iter_mut() {
        match role(msg) {
            Some("assistant") if truthy(getv(msg, "tool_calls")) => {
                order.clear();
                if let Some(calls) = getv(msg, "tool_calls").as_array() {
                    for (idx, tc) in calls.iter().enumerate() {
                        let id = [getv(tc, "id"), getv(getv(tc, "function"), "id")]
                            .into_iter()
                            .find(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                        if !id.is_empty() {
                            if let Some(e) = order.iter_mut().find(|(k, _)| *k == id) {
                                e.1 = idx;
                            } else {
                                order.push((id, idx));
                            }
                        }
                    }
                }
            }
            Some("user") if truthy(getv(msg, "content_blocks")) => {
                let Some(Value::Array(blocks)) = obj_mut(msg).get_mut("content_blocks") else { continue };
                let idxs: Vec<usize> = (0..blocks.len()).filter(|&i| getv(&blocks[i], "type").as_str() == Some("tool_result")).collect();
                if idxs.len() > 1 && !order.is_empty() {
                    let key = |b: &Value| -> usize {
                        let id = py_str(get(b, "tool_use_id").unwrap_or(&Value::String(String::new())));
                        order.iter().find(|(k, _)| *k == id).map(|x| x.1).unwrap_or(0)
                    };
                    let mut tool_blocks: Vec<Value> = idxs.iter().map(|&i| blocks[i].clone()).collect();
                    tool_blocks.sort_by_key(|b| key(b)); // stable, like Python's sorted
                    for (slot, b) in idxs.iter().zip(tool_blocks) {
                        blocks[*slot] = b;
                    }
                }
            }
            _ => {}
        }
    }
}

fn validate_no_image_tokens(msg: &Value) -> Result<()> {
    if let Some(s) = getv(msg, "content").as_str() {
        if s.contains(IMAGE) {
            return err(format!("Message content contains image special token '{IMAGE}'. Images should be provided as image content blocks."));
        }
    }
    if let Some(s) = getv(msg, "reasoning_content").as_str() {
        if s.contains(IMAGE) {
            return err(format!("reasoning_content contains image special token '{IMAGE}'"));
        }
    }
    Ok(())
}

fn is_image_block(b: &Value) -> bool {
    matches!(getv(b, "type").as_str(), Some("image") | Some("image_url"))
}

fn extract_image(b: &Value) -> Result<Value> {
    let mut rec = Map::new();
    rec.insert("type".into(), "image".into());
    if getv(b, "type").as_str() == Some("image_url") {
        let iu = getv(b, "image_url");
        let url = match iu {
            Value::String(s) => Value::String(s.clone()),
            other => other.get("url").cloned().unwrap_or(Value::String(String::new())),
        };
        rec.insert("url".into(), url);
    } else {
        for k in ["source", "url", "data"] {
            if let Some(v) = get(b, k) {
                rec.insert(k.into(), v.clone());
            }
        }
    }
    if !["source", "url", "data"].iter().any(|k| rec.get(*k).map_or(false, truthy)) {
        return err("Image block does not contain a valid source");
    }
    Ok(Value::Object(rec))
}

fn process_image_blocks(blocks: &[Value], images: &mut Vec<Value>) -> Result<Vec<Value>> {
    let mut out = vec![];
    for block in blocks {
        if !block.is_object() {
            out.push(block.clone());
            continue;
        }
        if is_image_block(block) {
            let mut t = Map::new();
            t.insert("type".into(), "text".into());
            t.insert("text".into(), IMAGE.into());
            out.push(Value::Object(t));
            images.push(extract_image(block)?);
        } else if getv(block, "type").as_str() == Some("tool_result") && getv(block, "content").is_array() {
            let mut b = block.clone();
            let inner = process_image_blocks(getv(block, "content").as_array().unwrap(), images)?;
            obj_mut(&mut b).insert("content".into(), Value::Array(inner));
            out.push(b);
        } else if getv(block, "type").as_str() == Some("text") {
            let text = or_empty(getv(block, "text"));
            if text.contains(IMAGE) {
                return err(format!("Text block contains image placeholder '{IMAGE}'. Images should be separate content blocks."));
            }
            out.push(block.clone());
        } else {
            out.push(block.clone());
        }
    }
    Ok(out)
}

fn process_image_messages(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>)> {
    let mut processed = vec![];
    let mut images = vec![];
    for msg in messages {
        let mut msg = msg.clone();
        validate_no_image_tokens(&msg)?;
        if getv(&msg, "content").is_array() && get(&msg, "content_blocks").is_none() {
            let c = obj_mut(&mut msg).shift_remove("content").unwrap();
            obj_mut(&mut msg).insert("content_blocks".into(), c);
        }
        if truthy(getv(&msg, "content_blocks")) {
            let blocks = getv(&msg, "content_blocks").as_array().cloned().unwrap_or_default();
            let new_blocks = process_image_blocks(&blocks, &mut images)?;
            let texts: Vec<String> = new_blocks
                .iter()
                .filter(|b| b.is_object() && getv(b, "type").as_str() == Some("text"))
                .map(|b| get(b, "text").map(py_str).unwrap_or_default())
                .collect();
            obj_mut(&mut msg).insert("content_blocks".into(), Value::Array(new_blocks));
            if !getv(&msg, "content").is_string() {
                obj_mut(&mut msg).insert("content".into(), Value::String(texts.join("\n\n")));
            }
        }
        processed.push(msg);
    }
    Ok((processed, images))
}

// ---------------------------------------------------------------- rendering

fn find_last_user_index(messages: &[Value]) -> Option<usize> {
    for idx in (0..messages.len()).rev() {
        let r = role(&messages[idx]);
        if r == Some("user") || (r == Some("system") && idx > 0) {
            if let Some(blocks) = getv(&messages[idx], "content_blocks").as_array().filter(|b| !b.is_empty()) {
                if !blocks.iter().any(|b| matches!(getv(b, "type").as_str(), Some("text") | Some("image") | Some("image_url"))) {
                    continue;
                }
            }
            return Some(idx);
        }
    }
    None
}

fn resolve_effort(effort: &Option<Value>) -> Result<u32> {
    match effort {
        None | Some(Value::Null) => Ok(75),
        Some(Value::String(s)) => match s.as_str() {
            "low" => Ok(50),
            "medium" => Ok(62),
            "high" => Ok(75),
            "max" => Ok(100),
            other => err(format!("Invalid reasoning effort for deepseek_v41: {other}, should be int within [1,100] or low/high/max")),
        },
        Some(Value::Number(n)) => match n.as_i64() {
            Some(i) if (1..=100).contains(&i) => Ok(i as u32),
            _ => err(format!("Invalid reasoning effort for deepseek_v41: {n}, should be int within [1,100]")),
        },
        Some(other) => err(format!("Invalid reasoning effort type: {}", to_json(other))),
    }
}

fn render_message(index: usize, messages: &[Value], mode: ThinkingMode, drop_thinking: bool, budget: u32) -> Result<String> {
    let msg = &messages[index];
    let last_user = find_last_user_index(messages);
    let r = role(msg);
    let thinking = mode == ThinkingMode::Thinking;

    let effort_prompt = if index == 0 && thinking {
        format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
    } else {
        String::new()
    };
    let mut prompt = String::new();
    if index == 0 && (!effort_prompt.is_empty() || r == Some("system")) {
        prompt.push_str(SYSTEM);
    }
    prompt.push_str(&effort_prompt);

    match r {
        Some("system") => {
            if index > 0 {
                prompt.push_str(SYSTEM);
            }
            prompt.push_str(&or_empty(getv(msg, "content")));
            if truthy(getv(msg, "tools")) {
                let tools = tools_from_openai_format(getv(msg, "tools"))?;
                prompt.push_str("\n\n");
                prompt.push_str(&render_tools(&tools));
            }
            let rf = getv(msg, "response_format");
            if truthy(rf) {
                prompt.push_str(&format!(
                    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                    to_json(rf)
                ));
            }
        }
        Some("user") => {
            prompt.push_str(USER);
            let blocks = getv(msg, "content_blocks");
            if truthy(blocks) {
                let mut parts = vec![];
                for block in blocks.as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
                    match getv(block, "type").as_str() {
                        Some("text") => parts.push(get(block, "text").map(py_str).unwrap_or_default()),
                        Some("tool_result") => {
                            let content = get(block, "content").cloned().unwrap_or(Value::String(String::new()));
                            let text = if let Value::Array(list) = &content {
                                let sub: Vec<String> = list
                                    .iter()
                                    .map(|b| {
                                        if getv(b, "type").as_str() == Some("text") {
                                            get(b, "text").map(py_str).unwrap_or_default()
                                        } else {
                                            format!("[Unsupported {}]", py_str(getv(b, "type")))
                                        }
                                    })
                                    .collect();
                                sub.join("\n\n")
                            } else {
                                py_str(&content)
                            };
                            parts.push(format!("<tool_result>{text}</tool_result>"));
                        }
                        other => parts.push(format!("[Unsupported {}]", other.map(|s| s.to_string()).unwrap_or("None".into()))),
                    }
                }
                prompt.push_str(&parts.join("\n\n"));
            } else {
                prompt.push_str(&or_empty(getv(msg, "content")));
            }
        }
        Some("latest_reminder") => {
            prompt.push_str(LATEST_REMINDER);
            prompt.push_str(&py_str(getv(msg, "content")));
        }
        Some("tool") => return err("deepseek_v41 merges tool messages into user; preprocess with merge_tool_messages()"),
        Some("assistant") => {
            let mut tc_content = String::new();
            if truthy(getv(msg, "tool_calls")) {
                let calls = tool_calls_from_openai_format(getv(msg, "tool_calls"))?;
                let mut list = vec![];
                for (name, ns, args) in &calls {
                    let qname = match ns {
                        Some(n) => format!("{n}::{name}"),
                        None => name.clone(),
                    };
                    // re-validate exactly as the original does through _tool_name_for_encoding
                    let mut probe = Map::new();
                    probe.insert("name".into(), name.clone().into());
                    if let Some(n) = ns {
                        probe.insert("namespace".into(), n.clone().into());
                    }
                    let checked = tool_name_for_encoding(&Value::Object(probe))?;
                    debug_assert_eq!(checked, qname);
                    list.push(format!("<{DSML}{INVOKE} name=\"{checked}\">\n{}\n</{DSML}{INVOKE}>", encode_arguments_to_dsml(args)));
                }
                tc_content = format!("\n\n<{DSML}{CALLS}>\n{}\n</{DSML}{CALLS}>", list.join("\n"));
            }
            let summary = or_empty(getv(msg, "content"));
            let rc = or_empty(getv(msg, "reasoning_content"));
            let prev_has_task = index > 0 && !getv(&messages[index - 1], "task").is_null();
            let mut thinking_part = String::new();
            if thinking && !prev_has_task && (!drop_thinking || last_user.map_or(true, |lu| index > lu)) {
                thinking_part = format!("{rc}{THINK_END}");
            }
            prompt.push_str(&thinking_part);
            prompt.push_str(&summary);
            prompt.push_str(&tc_content);
            let wo_eos = truthy(getv(msg, "wo_eos"));
            if !wo_eos {
                prompt.push_str(EOS);
            }
        }
        other => return err(format!("Unknown role: {}", other.unwrap_or("None"))),
    }

    // transition tokens, only when the next message is an assistant/latest_reminder turn or this is the last
    if index + 1 < messages.len() && !matches!(role(&messages[index + 1]), Some("assistant") | Some("latest_reminder")) {
        return Ok(prompt);
    }
    let task = getv(msg, "task");
    if !task.is_null() {
        let t = py_str(task);
        let tok = match t.as_str() {
            "action" => "<｜action｜>",
            "query" => "<｜query｜>",
            "authority" => "<｜authority｜>",
            "domain" => "<｜domain｜>",
            "title" => "<｜title｜>",
            "read_url" => "<｜read_url｜>",
            other => return err(format!("Invalid task: '{other}'. Valid tasks are: action, query, authority, domain, title, read_url")),
        };
        if t != "action" {
            prompt.push_str(tok);
        } else {
            prompt.push_str(ASSISTANT);
            prompt.push_str(if thinking { THINK_START } else { THINK_END });
            prompt.push_str(tok);
        }
    } else if r == Some("user") || (r == Some("system") && index > 0) {
        prompt.push_str(ASSISTANT);
        let lu = last_user.map(|v| v as i64).unwrap_or(-1);
        if !drop_thinking && thinking {
            prompt.push_str(THINK_START);
        } else if drop_thinking && thinking && index as i64 >= lu {
            prompt.push_str(THINK_START);
        } else {
            prompt.push_str(THINK_END);
        }
    }
    Ok(prompt)
}

fn drop_thinking_messages(messages: &[Value]) -> Vec<Value> {
    let last_user = find_last_user_index(messages).map(|v| v as i64).unwrap_or(-1);
    let mut out = vec![];
    for (idx, msg) in messages.iter().enumerate() {
        let r = role(msg);
        let keep = matches!(r, Some("user") | Some("system") | Some("tool") | Some("latest_reminder") | Some("direct_search_results"));
        if keep || idx as i64 >= last_user {
            out.push(msg.clone());
        } else if r == Some("assistant") {
            let mut m = msg.clone();
            obj_mut(&mut m).shift_remove("reasoning_content");
            out.push(m);
        }
    }
    out
}

/// Render `messages` (OpenAI style JSON objects) into the prompt text, also returning image records.
///
/// Tools live on the first message under `"tools"` (as `encoding.py`'s `load_cases` does). Use
/// [`attach_tools`] to move an OpenAI request's top-level `tools` there.
pub fn encode(messages: &[Value], opts: &EncodeOptions) -> Result<Encoded> {
    for m in opts.context.iter().chain(messages) {
        if !m.is_object() {
            return err("every message must be a JSON object");
        }
        validate_no_image_tokens(m)?;
    }
    let budget = resolve_effort(&opts.reasoning_effort)?;
    let context = merge_tool_messages(&opts.context);
    let messages = merge_tool_messages(messages);
    let n_ctx = context.len();
    let mut all: Vec<Value> = context.into_iter().chain(messages).collect();
    sort_tool_results_by_call_order(&mut all);
    let (processed_ctx, _) = process_image_messages(&all[..n_ctx])?;
    let (processed_msgs, images) = process_image_messages(&all[n_ctx..])?;

    let mode = opts.thinking_mode;
    let mut full: Vec<Value> = processed_ctx.iter().chain(processed_msgs.iter()).cloned().collect();
    let mut prompt = if opts.add_bos && processed_ctx.is_empty() { BOS.to_string() } else { String::new() };
    let mut effective_drop = opts.drop_thinking;
    if full.iter().any(|m| truthy(getv(m, "tools"))) {
        effective_drop = false;
    }
    let (num_to_render, context_len);
    if mode == ThinkingMode::Thinking && effective_drop {
        full = drop_thinking_messages(&full);
        num_to_render = full.len() - drop_thinking_messages(&processed_ctx).len();
        context_len = full.len() - num_to_render;
    } else {
        num_to_render = processed_msgs.len();
        context_len = processed_ctx.len();
    }
    for idx in 0..num_to_render {
        prompt.push_str(&render_message(idx + context_len, &full, mode, effective_drop, budget)?);
    }
    Ok(Encoded { prompt, images })
}

/// Convenience: just the prompt string.
pub fn encode_messages(messages: &[Value], opts: &EncodeOptions) -> Result<String> {
    Ok(encode(messages, opts)?.prompt)
}

/// Put an OpenAI request's top-level `tools` (and optional `response_format`) on a leading system message,
/// creating an empty one if needed. This is what the model's own jinja template does.
pub fn attach_tools(messages: &mut Vec<Value>, tools: Option<&Value>, response_format: Option<&Value>) {
    let tools = tools.filter(|t| truthy(t));
    let rf = response_format.filter(|t| truthy(t));
    if tools.is_none() && rf.is_none() {
        return;
    }
    if messages.first().and_then(role) != Some("system") {
        let mut m = Map::new();
        m.insert("role".into(), "system".into());
        m.insert("content".into(), "".into());
        messages.insert(0, Value::Object(m));
    }
    let first = obj_mut(&mut messages[0]);
    if let Some(t) = tools {
        if !first.get("tools").map_or(false, truthy) {
            first.insert("tools".into(), t.clone());
        }
    }
    if let Some(r) = rf {
        if !first.get("response_format").map_or(false, truthy) {
            first.insert("response_format".into(), r.clone());
        }
    }
}

// ---------------------------------------------------------------- parsing model output

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub namespace: Option<String>,
    /// JSON text of the arguments object, formatted like the reference (`{"a": 1, "b": "x"}`).
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedMessage {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ParsedMessage {
    /// OpenAI-style assistant message.
    pub fn to_openai(&self) -> Value {
        let calls: Vec<Value> = self
            .tool_calls
            .iter()
            .map(|c| {
                let mut f = Map::new();
                f.insert("name".into(), c.name.clone().into());
                f.insert("arguments".into(), c.arguments.clone().into());
                let mut m = Map::new();
                m.insert("type".into(), "function".into());
                m.insert("function".into(), Value::Object(f));
                if let Some(ns) = &c.namespace {
                    m.insert("namespace".into(), ns.clone().into());
                }
                Value::Object(m)
            })
            .collect();
        let mut m = Map::new();
        m.insert("role".into(), "assistant".into());
        m.insert("content".into(), self.content.clone().into());
        m.insert("reasoning_content".into(), self.reasoning_content.clone().into());
        m.insert("tool_calls".into(), Value::Array(calls));
        Value::Object(m)
    }
}

/// Find the earliest of `stops` at or after `index`. Returns (new index, text before, which stop).
fn read_until_stop<'a>(index: usize, text: &str, stops: &[&'a str]) -> (usize, String, Option<&'a str>) {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if let Some(p) = text[index..].find(s) {
            let p = p + index;
            if best.map_or(true, |(bp, _)| p < bp) {
                best = Some((p, s));
            }
        }
    }
    match best {
        Some((p, s)) => (p + s.len(), text[index..p].to_string(), Some(s)),
        None => (text.len(), text[index..].to_string(), None),
    }
}

fn parse_tool_calls(mut index: usize, text: &str) -> Result<(usize, Option<String>, Vec<ToolCall>)> {
    let calls_end = format!("</{DSML}{CALLS}>");
    let call_start = format!("<{DSML}{INVOKE}");
    let call_end = format!("</{DSML}{INVOKE}");
    let param_start = format!("<{DSML}{PARAM}");
    let param_end = format!("/{DSML}{PARAM}");
    let mut calls = vec![];
    let mut stop: Option<String> = None;
    while index < text.len() {
        let (i, gap, s) = read_until_stop(index, text, &[&call_start, &calls_end]);
        index = i;
        stop = s.map(|x| x.to_string());
        if gap != ">\n" {
            return err(format!("Tool call format error: expected '>\\n' but got '{gap}'"));
        }
        if s == Some(calls_end.as_str()) {
            break;
        }
        if s.is_none() {
            return err("Missing special token in tool calls");
        }
        let (i, name_content, s) = read_until_stop(index, text, &[&param_start, &call_end]);
        index = i;
        let mut stop_tok = s;
        let trimmed = name_content.trim_start();
        let Some(rest) = trimmed.strip_prefix("name=\"") else { return err(format!("Tool name format error: '{name_content}'")) };
        let Some(tool_name) = rest.strip_suffix("\">\n") else { return err(format!("Tool name format error: '{name_content}'")) };
        let mut args: Vec<(String, String, String)> = vec![];
        while stop_tok == Some(param_start.as_str()) {
            let (i, param_content, s) = read_until_stop(index, text, &[&param_end]);
            index = i;
            let Some(rest) = param_content.strip_prefix(" name=\"") else { return err(format!("Parameter format error: '{param_content}'")) };
            let marker_true = "\" string=\"true\">";
            let marker_false = "\" string=\"false\">";
            let pt = rest.find(marker_true);
            let pf = rest.find(marker_false);
            let (pos, is_str, mlen) = match (pt, pf) {
                (Some(a), Some(b)) if a < b => (a, "true", marker_true.len()),
                (Some(a), None) => (a, "true", marker_true.len()),
                (_, Some(b)) => (b, "false", marker_false.len()),
                (None, None) => return err(format!("Parameter format error: '{param_content}'")),
            };
            let pname = &rest[..pos];
            let Some(value) = rest[pos + mlen..].strip_suffix('<') else { return err(format!("Parameter format error: '{param_content}'")) };
            if s.is_none() {
                return err(format!("Parameter format error: '{param_content}'"));
            }
            if args.iter().any(|(k, _, _)| k == pname) {
                return err(format!("Duplicate parameter name: '{pname}'"));
            }
            args.push((pname.to_string(), value.to_string(), is_str.to_string()));
            let (i, gap, s2) = read_until_stop(index, text, &[&param_start, &call_end]);
            index = i;
            stop_tok = s2;
            if gap != ">\n" {
                return err(format!("Parameter format error: expected '>\\n' but got '{gap}'"));
            }
        }
        let parts: Vec<String> = args
            .iter()
            .map(|(k, v, is_str)| {
                let val = if is_str == "true" { to_json(&Value::String(v.clone())) } else { v.clone() };
                format!("{}: {}", to_json(&Value::String(k.clone())), val)
            })
            .collect();
        let (ns, name) = split_tool_name(tool_name, None)?;
        calls.push(ToolCall { name, namespace: ns, arguments: format!("{{{}}}", parts.join(", ")) });
        stop = stop_tok.map(|x| x.to_string());
    }
    Ok((index, stop, calls))
}

/// Parse a complete model completion (including the final `<｜end▁of▁sentence｜>`) into reasoning,
/// answer text and tool calls. In thinking mode the text must contain `</think>`.
pub fn parse_completion(text: &str, mode: ThinkingMode) -> Result<ParsedMessage> {
    let tc_start = format!("\n\n<{DSML}{CALLS}");
    let mut index = 0usize;
    let mut reasoning = String::new();
    if mode == ThinkingMode::Thinking {
        let (i, delta, stop) = read_until_stop(index, text, &[THINK_END, &tc_start]);
        index = i;
        reasoning = delta;
        if stop != Some(THINK_END) {
            return err("Invalid thinking format: missing </think>");
        }
    }
    let (i, summary, stop) = read_until_stop(index, text, &[EOS, &tc_start]);
    index = i;
    let tool_calling = stop == Some(tc_start.as_str());
    if !tool_calling && stop != Some(EOS) {
        return err("Invalid format: missing EOS token");
    }
    let mut calls = vec![];
    let mut last_stop: Option<String> = stop.map(|s| s.to_string());
    if tool_calling {
        let (i, s, c) = parse_tool_calls(index, text)?;
        index = i;
        last_stop = s;
        calls = c;
        let (i, tail, s) = read_until_stop(index, text, &[EOS]);
        index = i;
        last_stop = s.map(|x| x.to_string()).or(last_stop);
        if !tail.is_empty() {
            return err("Unexpected content after tool calls");
        }
    }
    let _ = last_stop;
    if index != text.len() {
        return err("Unexpected content at end");
    }
    for sp in [BOS, EOS, THINK_START, THINK_END, DSML] {
        if summary.contains(sp) || reasoning.contains(sp) {
            return err(format!("Unexpected special token '{sp}' in content"));
        }
    }
    Ok(ParsedMessage { content: summary, reasoning_content: reasoning, tool_calls: calls })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn fixtures() -> Value {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/template_golden.json");
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    }

    fn opts_of(c: &Value) -> EncodeOptions {
        EncodeOptions {
            thinking_mode: ThinkingMode::parse(c["thinking_mode"].as_str().unwrap()).unwrap(),
            drop_thinking: c["drop_thinking"].as_bool().unwrap(),
            add_bos: true,
            reasoning_effort: match &c["reasoning_effort"] {
                Value::Null => None,
                v => Some(v.clone()),
            },
            context: c["context"].as_array().cloned().unwrap_or_default(),
        }
    }

    #[test]
    fn matches_official_python_encoder_on_all_golden_cases() {
        let f = fixtures();
        let cases = f["cases"].as_array().unwrap();
        assert!(cases.len() >= 39);
        let mut checked = 0;
        for c in cases {
            let name = c["name"].as_str().unwrap();
            let got = encode_messages(c["messages"].as_array().unwrap(), &opts_of(c));
            if c.get("error").is_some() {
                assert!(got.is_err(), "{name}: python errors, rust returned {:?}", got.map(|s| s.chars().take(80).collect::<String>()));
            } else {
                let want = c["expected"].as_str().unwrap();
                let got = got.unwrap_or_else(|e| panic!("{name}: {e}"));
                if got != want {
                    let at = got.chars().zip(want.chars()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                    panic!("{name}: differs at char {at}\n got : {:?}\n want: {:?}", got.chars().skip(at.saturating_sub(40)).take(120).collect::<String>(), want.chars().skip(at.saturating_sub(40)).take(120).collect::<String>());
                }
                checked += 1;
            }
        }
        assert!(checked >= 35, "{checked}");
    }

    #[test]
    fn parses_completions_like_the_python_parser() {
        let f = fixtures();
        for c in f["parses"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let got = parse_completion(c["text"].as_str().unwrap(), ThinkingMode::parse(c["thinking_mode"].as_str().unwrap()).unwrap());
            if c.get("error").is_some() {
                assert!(got.is_err(), "{name}: python errors, rust gave {got:?}");
            } else {
                let want = &c["parsed"];
                let got = got.unwrap_or_else(|e| panic!("{name}: {e}")).to_openai();
                assert_eq!(&got, want, "{name}");
            }
        }
    }

    #[test]
    fn small_hand_checked_prompts() {
        let m = vec![json!({"role": "user", "content": "Hi"})];
        let chat = EncodeOptions { thinking_mode: ThinkingMode::Chat, ..Default::default() };
        assert_eq!(encode_messages(&m, &chat).unwrap(), "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>");
        let think = EncodeOptions::default();
        assert_eq!(
            encode_messages(&m, &think).unwrap(),
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>"
        );
        let max = EncodeOptions { reasoning_effort: Some(json!("max")), ..Default::default() };
        assert!(encode_messages(&m, &max).unwrap().contains("Reasoning Effort: 100 "));
        let bad = EncodeOptions { reasoning_effort: Some(json!(101)), ..Default::default() };
        assert!(encode_messages(&m, &bad).is_err());
    }

    #[test]
    fn tool_call_roundtrip_through_template_and_parser() {
        let msgs = vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "get", "arguments": "{\"city\": \"Paris\", \"n\": 3, \"deep\": {\"a\": [1, 2]}}"}}]}),
        ];
        let o = EncodeOptions { thinking_mode: ThinkingMode::Thinking, ..Default::default() };
        let prompt = encode_messages(&msgs, &o).unwrap();
        assert!(prompt.contains("<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>"));
        assert!(prompt.contains("name=\"n\" string=\"false\">3<"));
        let completion = prompt.rsplit_once("<think>").map(|(_, t)| t).unwrap().to_string();
        let parsed = parse_completion(&completion, ThinkingMode::Thinking).unwrap();
        assert_eq!(parsed.tool_calls[0].name, "get");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args, json!({"city": "Paris", "n": 3, "deep": {"a": [1, 2]}}));
        assert_eq!(parsed.reasoning_content, "r");
    }

    #[test]
    fn attach_tools_follows_the_jinja_rules() {
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        let mut m = vec![json!({"role": "user", "content": "x"})];
        attach_tools(&mut m, Some(&tools), None);
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[0]["tools"], tools);
        assert_eq!(m.len(), 2);
        let mut m = vec![json!({"role": "system", "content": "s"}), json!({"role": "user", "content": "x"})];
        attach_tools(&mut m, Some(&tools), None);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["tools"], tools);
        let mut m = vec![json!({"role": "user", "content": "x"})];
        attach_tools(&mut m, None, None);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn python_json_formatting() {
        assert_eq!(to_json(&json!({"a": [1, 2.5, null, true], "b": "é\n\"", "c": 1e22, "d": 0.00001, "e": 100.0})), "{\"a\": [1, 2.5, null, true], \"b\": \"é\\n\\\"\", \"c\": 1e+22, \"d\": 1e-05, \"e\": 100.0}");
        assert_eq!(py_float(1234567890123456.0), "1234567890123456.0");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(0.0001), "0.0001");
        assert_eq!(py_float(1.5e-7), "1.5e-07");
    }

    #[test]
    fn token_ids_of_a_rendered_prompt_use_special_tokens() {
        use crate::gguf::{GgufFile, OpenOptions};
        let f = GgufFile::open_with(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/real/shard1.head.gguf"), OpenOptions { allow_truncated: true }).unwrap();
        let tk = crate::tokenizer::Tokenizer::from_metadata(&f.header.metadata).unwrap();
        let m = vec![json!({"role": "system", "content": "S"}), json!({"role": "user", "content": "Hi"})];
        let o = EncodeOptions { thinking_mode: ThinkingMode::Thinking, ..Default::default() };
        let ids = tk.encode(&encode_messages(&m, &o).unwrap());
        assert_eq!(ids[0], tk.bos.unwrap());
        assert_eq!(ids[1], tk.token_id(SYSTEM).unwrap());
        assert!(ids.contains(&tk.token_id(USER).unwrap()));
        assert_eq!(*ids.last().unwrap(), tk.token_id(THINK_START).unwrap());
        assert_eq!(ids[ids.len() - 2], tk.token_id(ASSISTANT).unwrap());
    }
}
