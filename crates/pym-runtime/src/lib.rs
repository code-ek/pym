//! pym-runtime: the host side of the Pym engine.
//!
//! Layers, bottom to top:
//! - `backend`   the `Backend` trait that the CUDA and CPU crates implement, plus `mock` and `synth` backends
//! - `kv`        prefix tree of KV blocks in host RAM, disk spill, per-conversation slots that survive restarts
//! - `engine`    the scheduler thread: chunked prefill, decode, draft and verify, thinking budget, cancellation
//! - `sampler`, `drafter`, `trace`, `metrics`
//! - `toolparse` text stream to reasoning / content / tool calls
//! - `api`       OpenAI chat, Responses and Anthropic messages over HTTP, with the resume protocol
//!
//! Plain summary for the owner: this crate is everything that is not a GPU or CPU kernel. It can run the whole stack
//! on a Mac with a fake model, so the server, the cache and the scheduler can be tested without any GPU.

pub mod api;
pub mod backend;
pub mod drafter;
pub mod engine;
pub mod kv;
pub mod metrics;
pub mod mock;
pub mod sampler;
pub mod synth;
pub mod template;
pub mod tokenizer;
pub mod toolparse;
pub mod trace;
pub mod types;
pub mod util;

pub use backend::{Backend, BackendError, ForwardOut, KvSegment, ModelInfo, Routing, SeqId};
pub use types::*;
