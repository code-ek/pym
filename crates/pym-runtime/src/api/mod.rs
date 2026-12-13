//! HTTP layer. Three dialects (OpenAI chat completions, OpenAI Responses, Anthropic messages) share one pipeline:
//! parse to a `Plan`, render and tokenize, run on the engine, turn the token stream into segments
//! (reasoning, text, tool calls), format as the dialect's JSON or SSE events.
pub mod anthropic;
pub mod common;
pub mod openai;
pub mod responses;
pub mod server;
pub mod stream;

pub use server::{build_router, AppState, ServerConfig};
