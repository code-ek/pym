//! `EngineBackend`: the real `pym_runtime::Backend` on the CPU path.
//!
//! Plain summary: it holds one loaded `Model` (from GGUF through pym-gguf) and one state per lane. `prefill` and `forward`
//! run the V4.1 forward pass (forward.rs) with the routed experts computed by an `ExpertCompute` (exact f32 or the pym-cpu lane).
//! `truncate` rolls the state back exactly, `export_kv` and `import_kv` move the global KV (compressed latents and indexer
//! keys of the kv source layers) as per token records, `rebuild_window` replays the last tokens to make the sliding window and
//! the compressor tails valid again (bounded replay, DIFFERENCES.md section 9).
//!
//! KV record (one per token, constant size, little endian):
//!   u32 token id (so the Engram n-gram history survives an import)
//!   for each kv source layer, in layer order:  f32 present (1.0 when this token completes a group), head_dim f32 latent
//!   (after rotary), index_dim f32 indexer key (after rotary). Zeros when not present.
//! Records are f32 on purpose (lossless default). The official format is fp4 plus scales, 890 bytes per token, here a
//! record is 4 + sum(1 + 512 + 128) * 4 bytes for the real geometry.

use crate::experts::{ExactExperts, ExpertCompute, LaneExperts, LaneSettings};
use crate::forward::{FwdOpts, ROLLBACK_SLACK};
use crate::mat::Precision;
use crate::state::SeqState;
use crate::weights::Model;
use pym_runtime::backend::{Backend, BackendError, BackendErrorKind, ForwardOut, KvSegment, ModelInfo, Routing, SeqId};
use pym_runtime::TokenId;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum ExpertMode {
    /// dequantised f32 experts, f64 accumulation (toy and tests)
    Exact,
    /// pym-cpu thread team with quantised activations
    Lane(LaneSettingsCfg),
    /// GPU experts through pym-kernels (feature `cuda`, compile-checked only, never run on this Mac)
    #[cfg(feature = "cuda")]
    Cuda { device: i32 },
}

#[derive(Clone, Debug)]
pub struct LaneSettingsCfg {
    pub parts: usize,
    pub threads_per_part: usize,
    pub spin_iters: u32,
    pub pin: bool,
}

impl Default for LaneSettingsCfg {
    fn default() -> Self {
        LaneSettingsCfg { parts: 1, threads_per_part: 2, spin_iters: 2000, pin: false }
    }
}

#[derive(Clone, Debug)]
pub struct BackendConfig {
    pub max_seqs: usize,
    /// largest verify window one `forward` call accepts
    pub max_window: usize,
    /// tokens the runtime replays after an import
    pub replay_window: usize,
    pub ctx_len: Option<usize>,
    pub precision: Precision,
    pub threads: usize,
    pub experts: ExpertMode,
    /// write every computed token's routing to this file in the pym-sim format PYMTR001 (env PYM_ROUTE_TRACE)
    pub route_trace: Option<PathBuf>,
}

impl Default for BackendConfig {
    fn default() -> Self {
        BackendConfig {
            max_seqs: 4,
            max_window: 16,
            replay_window: 128,
            ctx_len: None,
            precision: Precision::Exact,
            threads: 4,
            experts: ExpertMode::Exact,
            route_trace: std::env::var("PYM_ROUTE_TRACE").ok().map(PathBuf::from),
        }
    }
}

/// PYMTR001 writer (format documented at the top of pym-sim/src/trace.rs, tested to be readable by pym_sim::trace::Trace)
struct SimTrace {
    f: std::io::BufWriter<std::fs::File>,
    n_layers: usize,
    k: usize,
    session_of: Vec<u32>,
    next_session: u32,
    pub tokens: u64,
}

impl SimTrace {
    fn create(path: &std::path::Path, label: &str, n_layers: usize, experts: usize, k: usize) -> std::io::Result<SimTrace> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"PYMTR001")?;
        for v in [n_layers as u32, experts as u32, k as u32, 0u32, label.len() as u32] {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(label.as_bytes())?;
        Ok(SimTrace { f, n_layers, k, session_of: vec![], next_session: 0, tokens: 0 })
    }
    fn open(&mut self, seq: usize) {
        if self.session_of.len() <= seq {
            self.session_of.resize(seq + 1, 0);
        }
        self.session_of[seq] = self.next_session;
        self.next_session += 1;
    }
    fn tokens_of(&mut self, seq: usize, decode: bool, r: &Routing) {
        let w = self.n_layers * self.k;
        for p in 0..r.n_positions {
            let mut b = Vec::with_capacity(5 + w * 2);
            b.extend_from_slice(&self.session_of.get(seq).copied().unwrap_or(0).to_le_bytes());
            b.push(decode as u8);
            for v in &r.ids[p * w..(p + 1) * w] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            let _ = self.f.write_all(&b);
            self.tokens += 1;
        }
        let _ = self.f.flush();
    }
}

pub struct EngineBackend {
    model: Arc<Model>,
    info: ModelInfo,
    seqs: Vec<Option<SeqState>>,
    experts: Box<dyn ExpertCompute>,
    cfg: BackendConfig,
    routing_on: bool,
    sim: Option<SimTrace>,
    src_layers: Vec<usize>,
}

fn invalid(m: impl Into<String>) -> BackendError {
    BackendError::new(BackendErrorKind::Invalid, m)
}

impl EngineBackend {
    pub fn new(model: Arc<Model>, cfg: BackendConfig) -> Result<EngineBackend, String> {
        let experts: Box<dyn ExpertCompute> = match &cfg.experts {
            ExpertMode::Exact => Box::new(ExactExperts::new(&model)),
            ExpertMode::Lane(s) => Box::new(LaneExperts::new(&model, &LaneSettings { parts: s.parts, threads_per_part: s.threads_per_part, spin_iters: s.spin_iters, pin: s.pin })?),
            #[cfg(feature = "cuda")]
            ExpertMode::Cuda { device } => Box::new(crate::cuda::CudaExperts::new(&model, *device)?),
        };
        Self::with_experts(model, cfg, experts)
    }

    pub fn with_experts(model: Arc<Model>, cfg: BackendConfig, experts: Box<dyn ExpertCompute>) -> Result<EngineBackend, String> {
        let src_layers = model.kv_source_list();
        let (hd, idim) = (model.head_dim(), model.cfg.indexer.key_length as usize);
        let kv_bytes = 4 + src_layers.len() * (1 + hd + idim) * 4;
        let t = &model.cfg.tokenizer;
        let info = ModelInfo {
            name: model.cfg.name.clone().unwrap_or_else(|| "pym".into()),
            vocab_size: model.vocab,
            ctx_len: cfg.ctx_len.unwrap_or(model.cfg.context_length as usize),
            n_layers: model.n_layers(),
            n_experts: model.cfg.moe.n_experts as usize,
            topk: model.cfg.moe.n_used as usize,
            kv_bytes_per_token: kv_bytes,
            replay_window: cfg.replay_window,
            max_seqs: cfg.max_seqs,
            max_window: cfg.max_window,
            bos: Some(t.bos),
            eos: vec![t.eos],
        };
        let sim = match &cfg.route_trace {
            Some(p) => Some(SimTrace::create(p, "pym-engine", info.n_layers, info.n_experts, info.topk).map_err(|e| format!("route trace {}: {e}", p.display()))?),
            None => None,
        };
        Ok(EngineBackend { model, info, seqs: (0..cfg.max_seqs).map(|_| None).collect(), experts, cfg, routing_on: false, sim, src_layers })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }
    pub fn experts_name(&self) -> &'static str {
        self.experts.name()
    }
    pub fn sim_tokens_written(&self) -> u64 {
        self.sim.as_ref().map(|s| s.tokens).unwrap_or(0)
    }

    fn st(&mut self, seq: SeqId) -> Result<&mut SeqState, BackendError> {
        self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or_else(|| invalid(format!("no such lane {seq}")))
    }

    /// run tokens in chunks the experts accept, return (logits per returned row, routing)
    fn run(&mut self, seq: SeqId, tokens: &[TokenId], all: bool, want_logits: bool, replay_from: Option<usize>) -> Result<ForwardOut, BackendError> {
        let chunk = self.experts.max_tokens().max(1);
        let want_routing = self.routing_on || self.sim.is_some();
        let (prec, threads) = (self.cfg.precision, self.cfg.threads);
        let model = self.model.clone();
        let nl = model.n_layers();
        let k = model.cfg.moe.n_used as usize;
        let mut st = self.seqs.get_mut(seq as usize).and_then(|s| s.take()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
        let start0 = replay_from.unwrap_or(st.len);
        if replay_from.is_none() && start0 + tokens.len() > self.info.ctx_len {
            self.seqs[seq as usize] = Some(st);
            return Err(invalid("context length exceeded"));
        }
        let mut out = ForwardOut::default();
        let mut routing_ids: Vec<u16> = vec![];
        let mut result: Result<(), BackendError> = Ok(());
        let mut off = 0;
        while off < tokens.len() {
            let n = chunk.min(tokens.len() - off);
            let last = off + n == tokens.len();
            let toks: Vec<u32> = tokens[off..off + n].iter().map(|t| *t as u32).collect();
            let mut o = FwdOpts {
                window_floor: if replay_from.is_some() { start0 } else { 0 },
                all_logits: all,
                want_logits: want_logits && (all || last),
                want_routing,
                prec,
                threads,
                dump: None,
            };
            match model.forward(&mut st, &toks, start0 + off, self.experts.as_mut(), &mut o) {
                Ok(f) => {
                    if replay_from.is_none() {
                        st.len += n;
                    }
                    if all {
                        for r in 0..f.rows {
                            out.logits.push(f.logits[r * model.vocab..(r + 1) * model.vocab].to_vec());
                        }
                    } else if last && want_logits && f.rows > 0 {
                        out.logits.push(f.logits[(f.rows - 1) * model.vocab..f.rows * model.vocab].to_vec());
                    }
                    routing_ids.extend_from_slice(&f.routing);
                }
                Err(e) => {
                    result = Err(BackendError::other(e));
                    break;
                }
            }
            off += n;
        }
        if want_routing && result.is_ok() && replay_from.is_none() {
            let r = Routing { n_layers: nl, topk: k, n_positions: tokens.len(), ids: routing_ids };
            if let Some(s) = self.sim.as_mut() {
                s.tokens_of(seq as usize, all, &r);
            }
            if self.routing_on {
                out.routing = Some(r);
            }
        }
        self.seqs[seq as usize] = Some(st);
        result.map(|_| out)
    }
}

impl Backend for EngineBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn open_seq(&mut self) -> Result<SeqId, BackendError> {
        match self.seqs.iter().position(|s| s.is_none()) {
            Some(i) => {
                self.seqs[i] = Some(self.model.new_state());
                if let Some(s) = self.sim.as_mut() {
                    s.open(i);
                }
                Ok(i as SeqId)
            }
            None => Err(BackendError::new(BackendErrorKind::OutOfLanes, "all lanes are in use")),
        }
    }

    fn close_seq(&mut self, seq: SeqId) {
        if let Some(s) = self.seqs.get_mut(seq as usize) {
            *s = None;
        }
    }

    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(seq as usize).and_then(|s| s.as_ref()).map(|s| s.len).unwrap_or(0)
    }

    fn prefill(&mut self, seq: SeqId, tokens: &[TokenId], want_logits: bool) -> Result<ForwardOut, BackendError> {
        if tokens.is_empty() {
            return Err(invalid("prefill of zero tokens"));
        }
        self.run(seq, tokens, false, want_logits, None)
    }

    fn forward(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<ForwardOut, BackendError> {
        if tokens.is_empty() || tokens.len() > self.info.max_window {
            return Err(invalid(format!("verify window of {} tokens (max {})", tokens.len(), self.info.max_window)));
        }
        self.run(seq, tokens, true, true, None)
    }

    fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), BackendError> {
        let window = self.model.cfg.sliding_window as usize;
        let st = self.st(seq)?;
        st.truncate(new_len, window).map_err(|e| invalid(e))
    }

    fn export_kv(&mut self, seq: SeqId, start: usize, end: usize) -> Result<KvSegment, BackendError> {
        let src = self.src_layers.clone();
        let bpt = self.info.kv_bytes_per_token;
        let (hd, idim) = (self.model.head_dim(), self.model.cfg.indexer.key_length as usize);
        let st = self.st(seq)?;
        if end > st.len || start > end {
            return Err(invalid(format!("export range {start}..{end} outside the sequence of {}", st.len)));
        }
        let mut data = Vec::with_capacity((end - start) * bpt);
        for p in start..end {
            data.extend_from_slice(&st.tokens[p].to_le_bytes());
            for &l in &src {
                let c = st.comp[l].as_ref().unwrap();
                let r = c.ratio;
                if (p + 1) % r == 0 {
                    let g = p / r;
                    if g >= c.n {
                        return Err(invalid(format!("layer {l}: group {g} is not finished")));
                    }
                    data.extend_from_slice(&1f32.to_le_bytes());
                    for v in &c.lat[g * hd..(g + 1) * hd] {
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                    for v in &c.idx[g * idim..(g + 1) * idim] {
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                } else {
                    data.extend(std::iter::repeat(0u8).take((1 + hd + idim) * 4));
                }
            }
        }
        Ok(KvSegment::new(start, end - start, bpt, data))
    }

    fn import_kv(&mut self, seq: SeqId, seg: &KvSegment) -> Result<(), BackendError> {
        let src = self.src_layers.clone();
        let bpt = self.info.kv_bytes_per_token;
        let (hd, idim) = (self.model.head_dim(), self.model.cfg.indexer.key_length as usize);
        let st = self.st(seq)?;
        if seg.start != st.len || seg.bpt != bpt {
            return Err(invalid("import not contiguous or wrong record size"));
        }
        let rd = |b: &[u8], o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        for i in 0..seg.n {
            let rec = &seg.data[i * bpt..(i + 1) * bpt];
            let p = seg.start + i;
            st.tokens.push(u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]));
            let mut o = 4;
            for &l in &src {
                let c = st.comp[l].as_mut().unwrap();
                let present = rd(rec, o) != 0.0;
                if present != ((p + 1) % c.ratio == 0) {
                    return Err(invalid(format!("record of position {p} has a wrong presence flag for layer {l}")));
                }
                if present {
                    if p / c.ratio != c.n {
                        return Err(invalid(format!("layer {l}: group {} arrives out of order (have {})", p / c.ratio, c.n)));
                    }
                    for j in 0..hd {
                        c.lat.push(rd(rec, o + 4 + j * 4));
                    }
                    for j in 0..idim {
                        c.idx.push(rd(rec, o + 4 + (hd + j) * 4));
                    }
                    c.n += 1;
                }
                o += (1 + hd + idim) * 4;
            }
        }
        st.len += seg.n;
        Ok(())
    }

    fn rebuild_window(&mut self, seq: SeqId, tail: &[TokenId]) -> Result<(), BackendError> {
        let n = self.st(seq)?.len;
        if tail.len() > n {
            return Err(invalid("tail longer than the sequence"));
        }
        if tail.is_empty() {
            return Ok(());
        }
        let s = n - tail.len();
        {
            let st = self.st(seq)?;
            for w in &mut st.win {
                w.clear_to(s);
            }
            for c in st.comp.iter_mut().flatten() {
                c.raw.clear_to(s);
            }
        }
        self.run(seq, tail, false, false, Some(s)).map(|_| ())
    }

    fn set_routing_trace(&mut self, on: bool) {
        self.routing_on = on;
    }
}

#[allow(dead_code)]
const _SLACK: usize = ROLLBACK_SLACK;
