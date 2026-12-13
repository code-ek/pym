//! Adapters that plug pym-gguf's real tokenizer and DeepSeek V4.1 chat template into the runtime's two traits
//! (`pym_runtime::tokenizer::Tokenizer` and `pym_runtime::template::ChatRenderer`).
//! The runtime ships byte-level stand-ins, these replace them (they are golden tested in pym-gguf).

use pym_gguf::chat::{self, EncodeOptions, ThinkingMode};
use pym_gguf::tokenizer::Tokenizer as GgufTok;
use pym_runtime::template::{ChatRenderer, Effort, Message, PromptSpec, Rendered, Role};
use pym_runtime::tokenizer::Tokenizer;
use pym_runtime::TokenId;
use serde_json::{json, Value};

pub struct GgufTokenizer {
    pub tok: GgufTok,
}

impl GgufTokenizer {
    pub fn from_set(set: &pym_gguf::gguf::GgufSet) -> Result<GgufTokenizer, String> {
        Ok(GgufTokenizer { tok: GgufTok::from_metadata(set.metadata()).map_err(|e| format!("tokenizer: {e}"))? })
    }
}

impl Tokenizer for GgufTokenizer {
    fn vocab_size(&self) -> usize {
        self.tok.vocab_size()
    }
    fn encode(&self, text: &str) -> Vec<TokenId> {
        self.tok.encode(text)
    }
    fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        self.tok.decode_bytes(&[id])
    }
    fn bos(&self) -> Option<TokenId> {
        self.tok.bos
    }
    fn eos(&self) -> Vec<TokenId> {
        self.tok.eos.into_iter().collect()
    }
    fn think_start(&self) -> Option<TokenId> {
        self.tok.token_id(chat::THINK_START)
    }
    fn think_end(&self) -> Option<TokenId> {
        self.tok.token_id(chat::THINK_END)
    }
}

pub struct GgufRenderer;

fn message_json(m: &Message) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut v = json!({"role": role, "content": m.content});
    if let Some(r) = &m.reasoning {
        v["reasoning_content"] = json!(r);
    }
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = Value::Array(
            m.tool_calls.iter().map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}})).collect(),
        );
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    v
}

impl ChatRenderer for GgufRenderer {
    fn render(&self, spec: &PromptSpec) -> Result<Rendered, String> {
        let mut msgs: Vec<Value> = spec.messages.iter().map(message_json).collect();
        if !spec.tools.is_empty() {
            let tools = Value::Array(
                spec.tools.iter().map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}})).collect(),
            );
            chat::attach_tools(&mut msgs, Some(&tools), None);
        }
        let mut opts = EncodeOptions::default();
        opts.thinking_mode = if spec.effort == Effort::Off { ThinkingMode::Chat } else { ThinkingMode::Thinking };
        opts.reasoning_effort = match spec.effort {
            Effort::Off | Effort::Default => None,
            Effort::Low => Some(json!("low")),
            Effort::High => Some(json!("high")),
            Effort::Max => Some(json!("max")),
            Effort::Level(n) => Some(json!(n)),
        };
        let text = chat::encode_messages(&msgs, &opts).map_err(|e| format!("chat template: {e}"))?;
        let ends_in_think = text.ends_with(chat::THINK_START);
        Ok(Rendered { text, ends_in_think })
    }
}
