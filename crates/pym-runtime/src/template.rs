//! Chat template: messages and tools to the prompt text the model was trained on (DeepSeek V4.1 style).
//!
//! This is the runtime's own renderer, a Rust port of the structure of the V4.1 jinja template
//! (`deepseek-ai-DeepSeek-V4.1.jinja`, MIT/Apache family of the DeepSeek release), enough for the whole stack to run.
//! The golden-tested version (byte exact against recorded Hermes and Claude Code requests) belongs to pym-gguf and
//! plugs in through the `ChatRenderer` trait. Open point for that test: JSON spacing of the tool schema lines.
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None, tool_calls: Vec::new(), tool_call_id: None }
    }
}

#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Reasoning effort as the template understands it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// thinking off: the prompt ends with `</think>`
    Off,
    /// the model's own default (75)
    Default,
    Low,
    High,
    Max,
    Level(u8),
}

impl Effort {
    pub fn budget(&self) -> Option<u8> {
        match self {
            Effort::Off => None,
            Effort::Default | Effort::High => Some(75),
            Effort::Low => Some(50),
            Effort::Max => Some(100),
            Effort::Level(n) => Some(*n),
        }
    }
    pub fn name(&self) -> String {
        match self {
            Effort::Off => "none".into(),
            Effort::Default => "default".into(),
            Effort::Low => "low".into(),
            Effort::High => "high".into(),
            Effort::Max => "max".into(),
            Effort::Level(n) => n.to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PromptSpec {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDef>,
    pub effort: Effort,
}

#[derive(Clone, Debug)]
pub struct Rendered {
    pub text: String,
    pub ends_in_think: bool,
}

pub trait ChatRenderer: Send + Sync {
    fn render(&self, spec: &PromptSpec) -> Result<Rendered, String>;
}

/// JSON the way Python's json.dumps(ensure_ascii=False) writes it: ", " and ": " separators.
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    py_json_into(v, &mut s);
    s
}

fn py_json_into(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json_into(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_json_into(x, out);
            }
            out.push('}');
        }
    }
}

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
const DSML: &str = "｜DSML｜";

fn tools_header() -> String {
    let d = DSML;
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{d} calls>\" block like the following:\n\n<{d} calls>\n<{d} invoke name=\"$TOOL_NAME\">\n<{d} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{d} parameter>\n...\n</{d} invoke>\n<{d} invoke name=\"$TOOL_NAME2\">\n...\n</{d} invoke>\n</{d} calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n"
    )
}

pub struct DeepseekV41;

impl ChatRenderer for DeepseekV41 {
    fn render(&self, spec: &PromptSpec) -> Result<Rendered, String> {
        let thinking = spec.effort != Effort::Off;
        let has_tools = !spec.tools.is_empty();
        let msgs = &spec.messages;
        let first_is_system = msgs.first().map(|m| m.role == Role::System).unwrap_or(false);
        let mut o = String::with_capacity(4096);
        o.push_str(BOS);
        if thinking || first_is_system || has_tools {
            o.push_str("<｜System｜>");
            if let Some(b) = spec.effort.budget() {
                o.push_str(&format!("Reasoning Effort: {b} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
            }
            if first_is_system {
                o.push_str(&msgs[0].content);
            }
            if has_tools {
                o.push_str("\n\n");
                o.push_str(&tools_header());
                for t in &spec.tools {
                    let mut f = serde_json::Map::new();
                    f.insert("name".into(), Value::String(t.name.clone()));
                    f.insert("description".into(), Value::String(t.description.clone()));
                    f.insert("parameters".into(), t.parameters.clone());
                    o.push_str(&py_json(&Value::Object(f)));
                    o.push('\n');
                }
                o.push_str("\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
            }
        }
        let last_user = msgs.iter().enumerate().filter(|(i, m)| m.role == Role::User || (m.role == Role::System && *i > 0)).map(|(i, _)| i as i64).last().unwrap_or(-1);
        let has_tool_results = msgs.iter().any(|m| m.role == Role::Tool);
        let mut in_user = false;
        for (i, m) in msgs.iter().enumerate() {
            match m.role {
                Role::System if i == 0 => {}
                Role::System => {
                    in_user = false;
                    o.push_str("<｜System｜>");
                    o.push_str(&m.content);
                }
                Role::User => {
                    if in_user {
                        o.push_str("\n\n");
                    } else {
                        o.push_str("<｜User｜>");
                        in_user = true;
                    }
                    o.push_str(&m.content);
                }
                Role::Tool => {
                    if in_user {
                        o.push_str("\n\n");
                    } else {
                        o.push_str("<｜User｜>");
                        in_user = true;
                    }
                    o.push_str("<tool_result>");
                    o.push_str(&m.content);
                    o.push_str("</tool_result>");
                }
                Role::Assistant => {
                    in_user = false;
                    o.push_str("<｜Assistant｜>");
                    let after_last_user = (i as i64) > last_user;
                    let keep = thinking && (has_tools || after_last_user || has_tool_results);
                    if keep {
                        o.push_str("<think>");
                        if let Some(r) = &m.reasoning {
                            o.push_str(r);
                        }
                        o.push_str("</think>");
                    } else {
                        o.push_str("</think>");
                    }
                    o.push_str(&m.content);
                    if !m.tool_calls.is_empty() {
                        o.push_str(&format!("\n\n<{DSML} calls>\n"));
                        for tc in &m.tool_calls {
                            o.push_str(&format!("<{DSML} invoke name=\"{}\">\n", tc.name));
                            let empty = tc.arguments.as_object().map(|m| m.is_empty()).unwrap_or(true);
                            if let Some(obj) = tc.arguments.as_object() {
                                for (k, v) in obj {
                                    match v {
                                        Value::String(s) => o.push_str(&format!("<{DSML} parameter name=\"{k}\" string=\"true\">{s}</{DSML} parameter>\n")),
                                        other => o.push_str(&format!("<{DSML} parameter name=\"{k}\" string=\"false\">{}</{DSML} parameter>\n", py_json(other))),
                                    }
                                }
                            }
                            if empty {
                                o.push('\n');
                            }
                            o.push_str(&format!("</{DSML} invoke>\n"));
                        }
                        o.push_str(&format!("</{DSML} calls>"));
                    }
                    o.push_str(EOS);
                }
            }
        }
        o.push_str("<｜Assistant｜>");
        o.push_str(if thinking { "<think>" } else { "</think>" });
        Ok(Rendered { text: o, ends_in_think: thinking })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(msgs: Vec<Message>, tools: Vec<ToolDef>, effort: Effort) -> PromptSpec {
        PromptSpec { messages: msgs, tools, effort }
    }

    #[test]
    fn simple_thinking_prompt() {
        let r = DeepseekV41.render(&spec(vec![Message::new(Role::User, "hi")], vec![], Effort::High)).unwrap();
        assert!(r.text.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75"));
        assert!(r.text.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert!(r.ends_in_think);
    }

    #[test]
    fn non_thinking_prompt_has_no_system_block_without_system_or_tools() {
        let r = DeepseekV41.render(&spec(vec![Message::new(Role::User, "hi")], vec![], Effort::Off)).unwrap();
        assert_eq!(r.text, "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>");
        assert!(!r.ends_in_think);
    }

    #[test]
    fn earlier_reasoning_dropped_without_tools_kept_after_last_user() {
        let mut a1 = Message::new(Role::Assistant, "A1");
        a1.reasoning = Some("R1".into());
        let mut a2 = Message::new(Role::Assistant, "A2");
        a2.reasoning = Some("R2".into());
        let r = DeepseekV41
            .render(&spec(vec![Message::new(Role::User, "q1"), a1, Message::new(Role::User, "q2"), a2, Message::new(Role::User, "q3")], vec![], Effort::High))
            .unwrap();
        assert!(!r.text.contains("R1"));
        assert!(!r.text.contains("R2")); // a2 is before the last user too
        assert!(r.text.contains("<｜Assistant｜></think>A1"));
    }

    #[test]
    fn tools_and_tool_round_trip_render() {
        let tools = vec![ToolDef { name: "get_weather".into(), description: "Weather".into(), parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}) }];
        let mut a = Message::new(Role::Assistant, "");
        a.tool_calls = vec![ToolCallSpec { id: "c1".into(), name: "get_weather".into(), arguments: json!({"city": "Paris", "days": 2}) }];
        let msgs = vec![Message::new(Role::User, "weather?"), a, Message::new(Role::Tool, "{\"t\":1}")];
        let r = DeepseekV41.render(&spec(msgs, tools, Effort::Off)).unwrap();
        assert!(r.text.contains("### Available Tool Schemas\n\n{\"name\": \"get_weather\", \"description\": \"Weather\", \"parameters\": {\"type\": \"object\""));
        assert!(r.text.contains("<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>"));
        assert!(r.text.contains("<｜User｜><tool_result>{\"t\":1}</tool_result><｜Assistant｜></think>"));
    }

    #[test]
    fn py_json_spacing() {
        assert_eq!(py_json(&json!({"a": [1, 2], "b": {"c": "é"}})), "{\"a\": [1, 2], \"b\": {\"c\": \"é\"}}");
    }
}
