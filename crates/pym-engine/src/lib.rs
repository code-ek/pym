//! pym-engine: the integration crate of the Pym engine.
//!
//! Plain summary: the other crates are pieces (a GGUF reader, a CPU expert lane, GPU kernels, a runtime with a server).
//! This crate makes them one engine: it loads a model through pym-gguf, runs the DeepSeek V4.1 forward pass, and
//! implements the `Backend` trait of pym-runtime so that the HTTP server, the KV cache and the scheduler run on top of it.
//!
//! - `fmt`, `convert`  toy checkpoint (safetensors) to a GGUF with the real tensor names (tests and demos)
//! - `mat`             weight matrices of any GGUF quant type
//! - `weights`         the model as read from GGUF
//! - `forward`         the forward pass and layer dumps
//! - `experts`         routed experts: exact f32 or the pym-cpu lane (`cuda` feature: GPU)
//! - `backend`         `EngineBackend`
//! - `text`            real tokenizer and chat template for the runtime
//! - `traces`          routing traces to the pym-sim format
pub mod backend;
pub mod cs_head;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod dspark;
#[cfg(feature = "cuda")]
pub mod gpu_forward;
#[cfg(feature = "cuda")]
pub mod tp2;
pub mod convert;
pub mod experts;
pub mod fmt;
pub mod forward;
pub mod mat;
pub mod ops;
pub mod state;
pub mod text;
pub mod traces;
pub mod weights;

pub use backend::{BackendConfig, EngineBackend, ExpertMode, LaneSettingsCfg};
pub use weights::{LoadOptions, Model};

use pym_gguf::gguf::{GgufSet, OpenOptions};
use std::path::Path;
use std::sync::Arc;

/// Open a GGUF (a single file or the first shard of a set) and load the model.
pub fn load_model(path: &Path, opts: &LoadOptions) -> Result<Arc<Model>, String> {
    let set = GgufSet::open_shards(path, OpenOptions::default()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Arc::new(Model::load(Arc::new(set), opts)?))
}
