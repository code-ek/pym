//! The contract between the runtime (scheduler, cache, server) and whatever computes the model.
//!
//! The kernels crate (GPU) and the cpu crate will implement `Backend`. The runtime never looks inside a sequence:
//! it asks the backend to feed tokens, to roll back, and to export or import the KV state as opaque bytes.
//!
//! Sequence rules the implementer must keep:
//! - A sequence ("lane") holds the working state of ONE conversation: global KV, sliding window rings, compressor tails.
//! - `prefill` and `forward` append at position `seq_len`. They are the same math, `forward` also returns logits for
//!   every fed position (used to verify a draft window), `prefill` returns at most the last position.
//! - Feeding tokens one by one, in chunks, or as a verify window must give identical state (bit exact on the same path).
//! - `truncate(n)` rolls the state back to exactly `n` tokens, including ring and compressor state. Draft rejection
//!   and cancellation depend on it.
//! - `export_kv(a,b)` returns the GLOBAL KV records of tokens a..b, one record of `kv_bytes_per_token` bytes per token
//!   (backend may pad). Records must not depend on later tokens.
//! - `import_kv` appends records at `seq_len` (segment.start must equal seq_len). After the last import the runtime calls
//!   `rebuild_window` with the last `replay_window` tokens so that rings and compressor tails are valid again
//!   (the "bounded SWA replay": approximate by design, the backend documents its error).
use crate::types::TokenId;
use std::fmt;
use std::sync::Arc;

pub type SeqId = u32;

#[derive(Debug, Clone)]
pub struct BackendError {
    pub msg: String,
    pub kind: BackendErrorKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendErrorKind {
    /// no free lane or no memory: the scheduler keeps the request waiting
    OutOfLanes,
    Invalid,
    Other,
}

impl BackendError {
    pub fn new(kind: BackendErrorKind, msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), kind }
    }
    pub fn other(msg: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::Other, msg)
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.msg)
    }
}
impl std::error::Error for BackendError {}

/// Static facts about the loaded model. The geometry numbers are used for the trace header and the metrics.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub name: String,
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub kv_bytes_per_token: usize,
    /// tokens the runtime replays after an import (DESIGN section 5: 128)
    pub replay_window: usize,
    /// number of lanes (concurrent sequences) the backend can hold
    pub max_seqs: usize,
    /// largest token count accepted by one `forward` (draft window)
    pub max_window: usize,
    pub bos: Option<TokenId>,
    pub eos: Vec<TokenId>,
}

/// Expert routing chosen by the router for a range of fed tokens: [position][layer][k] flattened.
#[derive(Clone, Debug, Default)]
pub struct Routing {
    pub n_layers: usize,
    pub topk: usize,
    pub n_positions: usize,
    pub ids: Vec<u16>,
}

impl Routing {
    pub fn at(&self, pos: usize) -> &[u16] {
        let w = self.n_layers * self.topk;
        &self.ids[pos * w..(pos + 1) * w]
    }
}

#[derive(Clone, Debug, Default)]
pub struct ForwardOut {
    /// full vocabulary logits, one row per returned position (see trait docs)
    pub logits: Vec<Vec<f32>>,
    /// only when tracing was switched on with `set_routing_trace(true)`
    pub routing: Option<Routing>,
}

/// A run of per-token KV records. `data.len() == n * bpt`.
#[derive(Clone, Debug)]
pub struct KvSegment {
    pub start: usize,
    pub n: usize,
    pub bpt: usize,
    pub data: Arc<Vec<u8>>,
}

impl KvSegment {
    pub fn new(start: usize, n: usize, bpt: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), n * bpt, "kv segment size mismatch");
        Self { start, n, bpt, data: Arc::new(data) }
    }
    pub fn end(&self) -> usize {
        self.start + self.n
    }
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
    /// records of tokens [from, to) (absolute positions inside this segment)
    pub fn slice(&self, from: usize, to: usize) -> KvSegment {
        assert!(from >= self.start && to <= self.end() && from <= to);
        let a = (from - self.start) * self.bpt;
        let b = (to - self.start) * self.bpt;
        KvSegment { start: from, n: to - from, bpt: self.bpt, data: Arc::new(self.data[a..b].to_vec()) }
    }
}

pub trait Backend: Send {
    fn info(&self) -> &ModelInfo;

    fn open_seq(&mut self) -> Result<SeqId, BackendError>;
    fn close_seq(&mut self, seq: SeqId);
    fn seq_len(&self, seq: SeqId) -> usize;

    /// Append `tokens`. Returns logits of the LAST position only when `want_logits`.
    fn prefill(&mut self, seq: SeqId, tokens: &[TokenId], want_logits: bool) -> Result<ForwardOut, BackendError>;
    /// Append `tokens` (a verify window) and return logits for every one of them.
    fn forward(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<ForwardOut, BackendError>;
    /// Several sequences in one call. Default: one after another. A batching backend overrides it.
    fn forward_batch(&mut self, items: &[(SeqId, Vec<TokenId>)]) -> Vec<Result<ForwardOut, BackendError>> {
        items.iter().map(|(s, t)| self.forward(*s, t)).collect()
    }
    fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), BackendError>;

    fn export_kv(&mut self, seq: SeqId, start: usize, end: usize) -> Result<KvSegment, BackendError>;
    fn import_kv(&mut self, seq: SeqId, seg: &KvSegment) -> Result<(), BackendError>;
    /// `tail` = the tokens at positions seq_len - tail.len() .. seq_len
    fn rebuild_window(&mut self, seq: SeqId, tail: &[TokenId]) -> Result<(), BackendError>;

    /// Switch the expert routing record on or off (costs a little, so it is off by default).
    fn set_routing_trace(&mut self, _on: bool) {}

    /// Optional backend-native speculative drafter (e.g. DSpark 3-stage block drafter).
    /// Returns up to `max` speculative tokens following `pending`, or `None` to fall back to `Drafter`.
    fn draft_tokens(&mut self, _seq: SeqId, _pending: TokenId, _max: usize) -> Option<Vec<TokenId>> {
        None
    }
}
