//! Shared plain types between the engine thread and the HTTP layer.
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

pub type TokenId = u32;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize, // 0 = off
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 1.0, top_k: 0, seed: None }
    }
}

/// What kind of call this is. The scheduler uses it for ordering and for the metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequestClass {
    /// the main agent turn
    Main,
    /// tiny cold calls (title, approval): short prompt, short answer, served first
    Tiny,
    /// long summary writing
    Compaction,
    /// forks that may be superseded
    Background,
}

impl RequestClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            RequestClass::Main => "main",
            RequestClass::Tiny => "tiny",
            RequestClass::Compaction => "compaction",
            RequestClass::Background => "background",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    Error,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
            FinishReason::Error => "error",
        }
    }
}

/// Per request numbers. Names follow the old Maya `timings` field that the gateway already reads.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub prompt_n: usize,       // prompt tokens that were actually computed
    pub cache_n: usize,        // prompt tokens served from the cache
    pub prompt_ms: f64,        // time from admission to the first sampled token
    pub predicted_n: usize,    // generated tokens
    pub predicted_ms: f64,     // time spent decoding
    pub draft_n: usize,        // draft tokens proposed
    pub draft_n_accepted: usize,
    pub queue_ms: f64,
    pub steps: usize,
    pub step_ms_mean: f64,
    pub step_ms_max: f64,
    pub accept_len_mean: f64,  // tokens committed per decode step
    pub think_tokens: usize,
    pub forced_think_end: bool,
    pub tree_hit_tokens: usize,
    pub tail_hit_tokens: usize,
    pub disk_loads: usize,
}

#[derive(Clone, Debug)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub timings: Timings,
    pub error: Option<String>,
}

#[derive(Debug)]
pub enum EngineEvent {
    /// the request left the queue: how much of the prompt came from the cache
    Started { cached_tokens: usize, prompt_tokens: usize },
    /// newly committed tokens (never rolled back)
    Tokens(Vec<TokenId>),
    Done(Finish),
}

pub struct GenRequest {
    pub id: u64,
    pub tokens: Vec<TokenId>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub stop_tokens: Vec<TokenId>,
    /// the prompt ends inside an open thinking block
    pub in_think: bool,
    pub thinking_budget: Option<usize>,
    pub conv: Option<String>,
    pub class: RequestClass,
    pub draft: bool,
    pub cancel: Arc<AtomicBool>,
    pub events: UnboundedSender<EngineEvent>,
    pub submitted: Instant,
}
