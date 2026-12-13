//! The engine thread: scheduler, prefill, decode, draft and verify, thinking budget, cancellation, cache use.
//!
//! One thread owns the backend and the KV store. Requests arrive over a channel, tokens leave over per request
//! channels. Every loop iteration does, in this order:
//!   1. read commands (new requests, admin calls)
//!   2. cancel what was cancelled (checked here and between prefill chunks, so a cancel never waits for a long prompt)
//!   3. admit waiting requests while lanes are free: look up the cache, import KV, replay the window
//!   4. one decode step for every request that is decoding (decode has priority, a step is one forward window)
//!   5. one prefill chunk for one request that is still reading its prompt (small chunks while decoders wait)
//!
//! Speculative decoding is exact: see `sampler::verify_token`. A request keeps ONE "pending" token that is already
//! chosen and shown to the client but not yet fed to the model. Each step feeds [pending, drafts...], checks the
//! drafts against the model's own distributions and rolls the backend back (`truncate`) to the last kept token.
use crate::backend::*;
use crate::drafter::*;
use crate::kv::*;
use crate::metrics::Metrics;
use crate::sampler::*;
use crate::trace::*;
use crate::types::*;
use crate::util::Rng;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct EngineConfig {
    /// prompt chunk when nothing is decoding
    pub chunk_idle: usize,
    /// prompt chunk while another request is decoding (keeps the decode stream smooth)
    pub chunk_busy: usize,
    pub max_active: usize,
    pub max_waiting: usize,
    pub kv: KvConfig,
    pub draft_enabled: bool,
    pub draft_max: usize,
    pub think_end: Option<TokenId>,
    /// a reasoning block may not use the whole output: keep this share for the answer (old Maya rule)
    pub think_reserve_floor: usize,
    pub trace: Option<TraceConfig>,
    pub export_generated: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            chunk_idle: 8192,
            chunk_busy: 1024,
            max_active: 4,
            max_waiting: 256,
            kv: KvConfig::default(),
            draft_enabled: true,
            draft_max: 5,
            think_end: Some(crate::tokenizer::SP_THINK_END),
            think_reserve_floor: 1024,
            trace: None,
            export_generated: true,
        }
    }
}

pub enum Command {
    Submit(Box<GenRequest>),
    Park { conv: String, reply: Sender<usize> },
    SaveAll { reply: Sender<usize> },
    Status { reply: Sender<serde_json::Value> },
    Shutdown { reply: Sender<()> },
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: Sender<Command>,
    pub metrics: Arc<Metrics>,
    pub info: Arc<OnceLock<ModelInfo>>,
    pub ready: Arc<AtomicBool>,
    pub load_error: Arc<Mutex<Option<String>>>,
}

impl EngineHandle {
    pub fn submit(&self, req: GenRequest) -> bool {
        self.metrics.requests_waiting.fetch_add(1, Relaxed);
        self.metrics.touch();
        let ok = self.tx.send(Command::Submit(Box::new(req))).is_ok();
        if !ok {
            self.metrics.requests_waiting.fetch_sub(1, Relaxed);
        }
        ok
    }
    pub fn park(&self, conv: &str) -> usize {
        let (r, rx) = channel();
        if self.tx.send(Command::Park { conv: conv.to_string(), reply: r }).is_err() {
            return 0;
        }
        rx.recv_timeout(Duration::from_secs(120)).unwrap_or(0)
    }
    pub fn save_all(&self) -> usize {
        let (r, rx) = channel();
        if self.tx.send(Command::SaveAll { reply: r }).is_err() {
            return 0;
        }
        rx.recv_timeout(Duration::from_secs(600)).unwrap_or(0)
    }
    pub fn status(&self) -> serde_json::Value {
        let (r, rx) = channel();
        if self.tx.send(Command::Status { reply: r }).is_err() {
            return serde_json::json!({"error": "engine stopped"});
        }
        rx.recv_timeout(Duration::from_secs(5)).unwrap_or(serde_json::json!({"error": "engine busy"}))
    }
    /// Save everything and stop the thread.
    pub fn shutdown(&self) {
        let (r, rx) = channel();
        if self.tx.send(Command::Shutdown { reply: r }).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(600));
        }
    }
}

pub type Loader = Box<dyn FnOnce() -> Result<Box<dyn Backend>, String> + Send>;

/// Start the engine thread. The loader runs on that thread (model loading takes minutes), `handle.ready` flips when it is done.
pub fn spawn_engine(loader: Loader, cfg: EngineConfig, drafter: Option<DrafterFactory>, metrics: Arc<Metrics>) -> EngineHandle {
    let (tx, rx) = channel();
    let handle = EngineHandle { tx, metrics: metrics.clone(), info: Arc::new(OnceLock::new()), ready: Arc::new(AtomicBool::new(false)), load_error: Arc::new(Mutex::new(None)) };
    let h = handle.clone();
    std::thread::Builder::new()
        .name("pym-engine".into())
        .spawn(move || {
            match loader() {
                Ok(b) => {
                    let _ = h.info.set(b.info().clone());
                    let mut e = Engine::new(b, cfg, drafter, metrics);
                    h.ready.store(true, Relaxed);
                    e.run(rx);
                }
                Err(m) => {
                    *h.load_error.lock().unwrap() = Some(m);
                    // answer every command with an error so nothing waits forever
                    while let Ok(c) = rx.recv() {
                        if let Command::Submit(r) = c {
                            let _ = r.events.send(EngineEvent::Done(Finish { reason: FinishReason::Error, prompt_tokens: 0, completion_tokens: 0, timings: Timings::default(), error: Some("model failed to load".into()) }));
                        } else if let Command::Shutdown { reply } = c {
                            let _ = reply.send(());
                            break;
                        }
                    }
                }
            }
        })
        .expect("spawn engine thread");
    handle
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Phase {
    Prefill,
    Decode,
}

/// one request's part of a decode round
struct Prep {
    idx: usize,
    old_fed: usize,
    draft: Draft,
    window: Vec<TokenId>,
}

struct Active {
    req: GenRequest,
    seq: SeqId,
    phase: Phase,
    ctx: Vec<TokenId>, // prompt + committed output (the last one may be pending)
    fed: usize,        // tokens inside the backend sequence
    prompt_len: usize,
    restored: usize,
    out_count: usize,
    in_think: bool,
    think_count: usize,
    think_budget: Option<usize>,
    rng: Rng,
    drafter: Option<Box<dyn Drafter>>,
    policy: DraftPolicy,
    stops: HashSet<TokenId>,
    t_admit: Instant,
    t_first: Option<Instant>,
    decode_ms: f64,
    timings: Timings,
    step_sum_ms: f64,
    committed_sum: usize,
    finished: Option<(FinishReason, Option<String>)>,
    out_buf: Vec<TokenId>,
    need_prompt_export: bool,
}

pub struct Engine {
    backend: Box<dyn Backend>,
    info: ModelInfo,
    cfg: EngineConfig,
    kv: KvStore,
    drafter: Option<DrafterFactory>,
    metrics: Arc<Metrics>,
    trace: Option<TraceWriter>,
    waiting: Vec<GenRequest>,
    active: Vec<Active>,
    rr: usize,
}

fn prio(c: RequestClass) -> u8 {
    match c {
        RequestClass::Tiny => 0,
        RequestClass::Main => 1,
        RequestClass::Compaction => 2,
        RequestClass::Background => 3,
    }
}

impl Engine {
    pub fn new(mut backend: Box<dyn Backend>, cfg: EngineConfig, drafter: Option<DrafterFactory>, metrics: Arc<Metrics>) -> Self {
        let info = backend.info().clone();
        let kv = KvStore::new(cfg.kv.clone());
        let trace = cfg.trace.as_ref().and_then(|t| match TraceWriter::create(t, info.n_layers, info.topk, info.n_experts) {
            Ok(w) => {
                backend.set_routing_trace(true);
                Some(w)
            }
            Err(e) => {
                eprintln!("[pym] trace file could not be created: {e}");
                None
            }
        });
        Self { backend, info, cfg, kv, drafter, metrics, trace, waiting: Vec::new(), active: Vec::new(), rr: 0 }
    }

    pub fn kv_stats(&self) -> KvStats {
        self.kv.snapshot_stats()
    }

    fn run(&mut self, rx: Receiver<Command>) {
        let mut shutdown: Option<Sender<()>> = None;
        loop {
            // 1. commands
            let idle = self.active.is_empty() && self.waiting.is_empty();
            let first = if idle { rx.recv_timeout(Duration::from_millis(200)) } else { rx.try_recv().map_err(|e| match e {
                std::sync::mpsc::TryRecvError::Empty => RecvTimeoutError::Timeout,
                std::sync::mpsc::TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            }) };
            let mut cmds = Vec::new();
            match first {
                Ok(c) => cmds.push(c),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
            while let Ok(c) = rx.try_recv() {
                cmds.push(c);
            }
            for c in cmds {
                match c {
                    Command::Submit(r) => {
                        if self.waiting.len() >= self.cfg.max_waiting {
                            self.metrics.requests_waiting.fetch_sub(1, Relaxed);
                            let _ = r.events.send(EngineEvent::Done(Finish { reason: FinishReason::Error, prompt_tokens: r.tokens.len(), completion_tokens: 0, timings: Timings::default(), error: Some("server queue is full".into()) }));
                        } else {
                            self.waiting.push(*r);
                        }
                    }
                    Command::Park { conv, reply } => {
                        let _ = reply.send(self.kv.park(&conv));
                    }
                    Command::SaveAll { reply } => {
                        let _ = reply.send(self.kv.save_all());
                    }
                    Command::Status { reply } => {
                        let _ = reply.send(self.status_json());
                    }
                    Command::Shutdown { reply } => {
                        shutdown = Some(reply);
                    }
                }
            }
            if shutdown.is_some() {
                break;
            }
            // 2. cancellation of waiting requests
            let mut i = 0;
            while i < self.waiting.len() {
                if self.waiting[i].cancel.load(Relaxed) {
                    let r = self.waiting.remove(i);
                    self.metrics.requests_waiting.fetch_sub(1, Relaxed);
                    let prompt = r.tokens.len();
                    let _ = r.events.send(EngineEvent::Done(Finish { reason: FinishReason::Cancelled, prompt_tokens: prompt, completion_tokens: 0, timings: Timings::default(), error: None }));
                    self.metrics.record_finish(&Timings::default(), prompt, 0, true, false);
                } else {
                    i += 1;
                }
            }
            // 3. admission
            self.admit();
            // 4. decode round: one verify window per decoding request, sent to the backend in one batch call
            self.decode_round();
            self.flush_finished();
            // 5. one prefill chunk
            let decoding = self.active.iter().any(|a| a.phase == Phase::Decode && a.finished.is_none());
            let pick = self
                .active
                .iter()
                .enumerate()
                .filter(|(_, a)| a.phase == Phase::Prefill && a.finished.is_none())
                .min_by_key(|(_, a)| (prio(a.req.class), a.req.submitted))
                .map(|(i, _)| i);
            if let Some(i) = pick {
                if self.active[i].req.cancel.load(Relaxed) {
                    self.active[i].finished = Some((FinishReason::Cancelled, None));
                } else {
                    let chunk = if decoding { self.cfg.chunk_busy } else { self.cfg.chunk_idle };
                    self.prefill_chunk(i, chunk.max(1));
                }
                self.flush_finished();
            }
            if self.active.is_empty() && !self.waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(5)); // lanes are all taken by someone else: do not spin
            }
            self.metrics.requests_active.store(self.active.len() as u64, Relaxed);
            self.metrics.requests_waiting.store(self.waiting.len() as u64, Relaxed);
            *self.metrics.kv.lock().unwrap() = self.kv.snapshot_stats();
        }
        // shutdown: finish nobody gracefully, but persist the cache
        for a in self.active.drain(..) {
            let prompt = a.req.tokens.len();
            let _ = a.req.events.send(EngineEvent::Done(Finish { reason: FinishReason::Error, prompt_tokens: prompt, completion_tokens: a.out_count, timings: a.timings.clone(), error: Some("server is shutting down".into()) }));
        }
        let saved = self.kv.save_all();
        if let Some(t) = self.trace.as_mut() {
            t.flush();
        }
        if let Some(r) = shutdown {
            let _ = r.send(());
        }
        let _ = saved;
    }

    fn status_json(&self) -> serde_json::Value {
        let k = self.kv.snapshot_stats();
        serde_json::json!({
            "model": self.info.name,
            "active": self.active.iter().map(|a| serde_json::json!({"id": a.req.id, "class": a.req.class.as_str(), "phase": if a.phase == Phase::Prefill {"prefill"} else {"decode"}, "fed": a.fed, "prompt": a.prompt_len, "out": a.out_count})).collect::<Vec<_>>(),
            "waiting": self.waiting.len(),
            "kv": {"nodes": k.nodes, "slots": k.slots, "ram_bytes": k.ram_bytes, "disk_bytes": k.disk_bytes},
            "slots": self.kv.slot_names(),
        })
    }

    // ------------------------------------------------------------------ admission

    fn admit(&mut self) {
        while self.active.len() < self.cfg.max_active && !self.waiting.is_empty() {
            // best waiting: priority then arrival
            let bi = (0..self.waiting.len()).min_by_key(|i| (prio(self.waiting[*i].class), self.waiting[*i].submitted)).unwrap();
            if self.waiting[bi].cancel.load(Relaxed) {
                break; // handled by the sweep at the top of the loop
            }
            let seq = match self.backend.open_seq() {
                Ok(s) => s,
                Err(e) if e.kind == BackendErrorKind::OutOfLanes => break,
                Err(e) => {
                    let r = self.waiting.remove(bi);
                    self.fail_request(r, format!("backend: {e}"));
                    continue;
                }
            };
            let req = self.waiting.remove(bi);
            self.metrics.requests_waiting.fetch_sub(1, Relaxed);
            match self.start_request(req, seq) {
                Ok(a) => self.active.push(a),
                Err((r, msg)) => {
                    self.backend.close_seq(seq);
                    self.fail_request(r, msg);
                }
            }
        }
    }

    fn fail_request(&mut self, r: GenRequest, msg: String) {
        let t = Timings { queue_ms: r.submitted.elapsed().as_secs_f64() * 1000.0, ..Default::default() };
        self.metrics.record_finish(&t, r.tokens.len(), 0, false, true);
        let _ = r.events.send(EngineEvent::Done(Finish { reason: FinishReason::Error, prompt_tokens: r.tokens.len(), completion_tokens: 0, timings: t, error: Some(msg) }));
    }

    fn start_request(&mut self, req: GenRequest, seq: SeqId) -> Result<Active, (GenRequest, String)> {
        let mut seq = seq;
        let n = req.tokens.len();
        if n == 0 {
            return Err((req, "empty prompt".into()));
        }
        if n >= self.info.ctx_len {
            return Err((req, format!("prompt of {n} tokens does not fit the context of {}", self.info.ctx_len)));
        }
        let t_admit = Instant::now();
        let queue_ms = req.submitted.elapsed().as_secs_f64() * 1000.0;
        // cache lookup: at least one token must be computed to get logits for the first answer token
        let look = self.kv.lookup(&req.tokens, n - 1);
        let mut covered = 0usize;
        let mut tail_hit = 0usize;
        let mut disk_loads = 0usize;
        if look.covered > 0 {
            let mut ok = true;
            for s in &look.segments {
                if let Err(e) = self.backend.import_kv(seq, s) {
                    eprintln!("[pym] kv import failed, reading the prompt again: {e}");
                    ok = false;
                    break;
                }
            }
            if ok {
                let w = self.info.replay_window.min(look.covered);
                match self.backend.rebuild_window(seq, &req.tokens[look.covered - w..look.covered]) {
                    Ok(()) => {
                        covered = look.covered;
                        tail_hit = look.tail_tokens;
                        disk_loads = look.disk_loads;
                    }
                    Err(e) => {
                        eprintln!("[pym] window rebuild failed, reading the prompt again: {e}");
                        ok = false;
                    }
                }
            }
            if !ok {
                // start over with a clean lane
                self.backend.close_seq(seq);
                match self.backend.open_seq() {
                    Ok(s) => seq = s,
                    Err(e) => return Err((req, format!("backend: {e}"))),
                }
            }
        }
        let stops: HashSet<TokenId> = self.info.eos.iter().chain(req.stop_tokens.iter()).copied().collect();
        let mut drafter = None;
        if self.cfg.draft_enabled && req.draft {
            if let Some(f) = &self.drafter {
                let mut d = f();
                d.begin(&req.tokens);
                drafter = Some(d);
            }
        }
        // thinking budget with the reserve rule: never let reasoning take the whole output
        let think_budget = match (req.in_think, req.thinking_budget, self.cfg.think_end) {
            (true, Some(b), Some(_)) if b > 0 => {
                let maxn = req.max_tokens;
                let reserve = (maxn / 4).max(self.cfg.think_reserve_floor.min((maxn / 2).max(1)));
                Some(b.min(maxn.saturating_sub(reserve)).max(1))
            }
            _ => None,
        };
        let seed = req.sampling.seed.unwrap_or_else(|| crate::util::now_secs_f64().to_bits() ^ req.id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let _ = req.events.send(EngineEvent::Started { cached_tokens: covered, prompt_tokens: n });
        if let Some(t) = self.trace.as_mut() {
            t.begin(req.id, n, covered, req.class);
        }
        let timings = Timings { queue_ms, cache_n: covered, prompt_n: n - covered, tail_hit_tokens: tail_hit, tree_hit_tokens: covered - tail_hit, disk_loads, ..Default::default() };
        let policy = DraftPolicy::new(self.cfg.draft_max);
        Ok(Active {
            seq,
            phase: Phase::Prefill,
            ctx: req.tokens.clone(),
            fed: covered,
            prompt_len: n,
            restored: covered,
            out_count: 0,
            in_think: req.in_think,
            think_count: 0,
            think_budget,
            rng: Rng::new(seed),
            drafter,
            policy,
            stops,
            t_admit,
            t_first: None,
            decode_ms: 0.0,
            timings,
            step_sum_ms: 0.0,
            committed_sum: 0,
            finished: None,
            out_buf: Vec::new(),
            need_prompt_export: false,
            req,
        })
    }

    // ------------------------------------------------------------------ prefill

    fn prefill_chunk(&mut self, idx: usize, chunk: usize) {
        let (seq, from, to, last) = {
            let a = &self.active[idx];
            let to = (a.fed + chunk).min(a.prompt_len);
            (a.seq, a.fed, to, to == a.prompt_len)
        };
        let toks: Vec<TokenId> = self.active[idx].ctx[from..to].to_vec();
        match self.backend.prefill(seq, &toks, last) {
            Ok(out) => {
                if let (Some(tw), Some(r)) = (self.trace.as_mut(), out.routing.as_ref()) {
                    if tw.wants_prefill() {
                        for (i, t) in toks.iter().enumerate() {
                            tw.token(self.active[idx].req.id, from + i, PH_PREFILL, *t, r.at(i));
                        }
                    }
                }
                let a = &mut self.active[idx];
                a.fed = to;
                if last {
                    a.phase = Phase::Decode;
                    let lg = out.logits.into_iter().next();
                    match lg {
                        Some(l) => {
                            let t = self.pick_token(idx, &l);
                            self.commit(idx, t);
                            let a = &mut self.active[idx];
                            a.t_first = Some(Instant::now());
                            a.timings.prompt_ms = a.t_admit.elapsed().as_secs_f64() * 1000.0;
                            a.need_prompt_export = true;
                            self.metrics.ttft_ms.observe(a.req.submitted.elapsed().as_secs_f64() * 1000.0);
                            self.send_tokens(idx);
                            self.export_prompt(idx);
                        }
                        None => self.active[idx].finished = Some((FinishReason::Error, Some("backend returned no logits".into()))),
                    }
                }
            }
            Err(e) => self.active[idx].finished = Some((FinishReason::Error, Some(format!("backend: {e}")))),
        }
    }

    fn export_prompt(&mut self, idx: usize) {
        let a = &mut self.active[idx];
        if !a.need_prompt_export {
            return;
        }
        a.need_prompt_export = false;
        let (seq, plen) = (a.seq, a.prompt_len.min(a.fed));
        let toks: Vec<TokenId> = a.ctx[..plen].to_vec();
        let be = &mut self.backend;
        if let Err(e) = self.kv.insert(&toks, |s, e| be.export_kv(seq, s, e)) {
            eprintln!("[pym] kv export after prefill failed: {e}");
        }
    }

    // ------------------------------------------------------------------ decode

    /// Choose the next token from logits. A forced end of thinking replaces sampling.
    fn pick_token(&mut self, idx: usize, logits: &[f32]) -> TokenId {
        let a = &mut self.active[idx];
        if let (true, Some(b), Some(te)) = (a.in_think, a.think_budget, self.cfg.think_end) {
            if a.think_count >= b {
                a.timings.forced_think_end = true;
                return te;
            }
        }
        sample(logits, &a.req.sampling, &mut a.rng)
    }

    /// Record one chosen token. Returns true when the request is finished by it.
    fn commit(&mut self, idx: usize, t: TokenId) -> bool {
        let a = &mut self.active[idx];
        if a.stops.contains(&t) {
            a.finished = Some((FinishReason::Stop, None));
            return true;
        }
        a.ctx.push(t);
        a.out_buf.push(t);
        a.out_count += 1;
        if a.in_think {
            if Some(t) == self.cfg.think_end {
                a.in_think = false;
            } else {
                a.think_count += 1;
            }
        }
        if a.out_count >= a.req.max_tokens {
            a.finished = Some((FinishReason::Length, None));
            return true;
        }
        false
    }

    fn send_tokens(&mut self, idx: usize) {
        let a = &mut self.active[idx];
        if !a.out_buf.is_empty() {
            let v = std::mem::take(&mut a.out_buf);
            if a.req.events.send(EngineEvent::Tokens(v)).is_err() {
                // nobody listens any more
                a.req.cancel.store(true, Relaxed);
            }
        }
    }

    fn decode_round(&mut self) {
        let n = self.active.len();
        if n == 0 {
            return;
        }
        let t0 = Instant::now();
        let mut preps: Vec<Prep> = Vec::new();
        for k in 0..n {
            let idx = (self.rr + k) % n;
            if self.active[idx].phase != Phase::Decode || self.active[idx].finished.is_some() {
                continue;
            }
            if self.active[idx].req.cancel.load(Relaxed) {
                self.active[idx].finished = Some((FinishReason::Cancelled, None));
                continue;
            }
            preps.push(self.prepare_step(idx));
        }
        self.rr = self.rr.wrapping_add(1);
        if preps.is_empty() {
            return;
        }
        let items: Vec<(SeqId, Vec<TokenId>)> = preps.iter().map(|p| (self.active[p.idx].seq, p.window.clone())).collect();
        let results = if items.len() == 1 { vec![self.backend.forward(items[0].0, &items[0].1)] } else { self.backend.forward_batch(&items) };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        for (p, r) in preps.into_iter().zip(results) {
            self.apply_step(p, r, ms);
        }
        self.flush_finished();
    }

    /// Decide the draft window of one request.
    fn prepare_step(&mut self, idx: usize) -> Prep {
        let (seq, old_fed, pending, kmax, use_draft) = {
            let a = &mut self.active[idx];
            let old_fed = a.fed;
            debug_assert_eq!(a.ctx.len(), old_fed + 1, "decode needs exactly one pending token");
            let pending = *a.ctx.last().unwrap();
            let mut kmax = a.policy.next_k().min(self.info.max_window.saturating_sub(1));
            // output limit: a step may commit up to k+1 tokens
            kmax = kmax.min(a.req.max_tokens.saturating_sub(a.out_count + 1));
            // thinking budget: drafts may not pass the point where the end of thinking is forced
            if let (true, Some(b)) = (a.in_think, a.think_budget) {
                kmax = kmax.min(b.saturating_sub(a.think_count));
            }
            // context limit
            kmax = kmax.min(self.info.ctx_len.saturating_sub(a.fed + 2));
            (a.seq, old_fed, pending, kmax, self.cfg.draft_enabled && a.req.draft)
        };
        let mut draft = Draft::default();
        if use_draft && kmax > 0 {
            if let Some(toks) = self.backend.draft_tokens(seq, pending, kmax) {
                draft.tokens = toks;
                draft.tokens.truncate(kmax);
            } else {
                let a = &mut self.active[idx];
                if let Some(d) = a.drafter.as_mut() {
                    draft = d.propose(&a.ctx, kmax);
                    draft.tokens.truncate(kmax);
                }
            }
        }
        let mut window: Vec<TokenId> = Vec::with_capacity(draft.tokens.len() + 1);
        window.push(pending);
        window.extend_from_slice(&draft.tokens);
        Prep { idx, old_fed, draft, window }
    }

    /// Verify the drafts against the logits, commit tokens, roll the backend back to the last kept token.
    fn apply_step(&mut self, p: Prep, out: Result<ForwardOut, BackendError>, ms: f64) {
        let Prep { idx, old_fed, draft, window } = p;
        let seq = self.active[idx].seq;
        let k = draft.tokens.len();
        let out = match out {
            Ok(o) if o.logits.len() == window.len() => o,
            Ok(_) => {
                self.active[idx].finished = Some((FinishReason::Error, Some("backend returned the wrong number of logits".into())));
                return;
            }
            Err(e) => {
                self.active[idx].finished = Some((FinishReason::Error, Some(format!("backend: {e}"))));
                return;
            }
        };
        let mut acc = 0usize;
        let mut done = false;
        let mut broke = false;
        for j in 0..k {
            let sp = self.active[idx].req.sampling.clone();
            let pd = make_dist(&out.logits[j], &sp);
            let q = draft.probs.as_ref().and_then(|v| v.get(j));
            let (ok, tok) = verify_token(&pd, draft.tokens[j], q, &mut self.active[idx].rng);
            if ok {
                if self.commit(idx, tok) {
                    done = true;
                    break;
                }
                acc += 1;
            } else {
                // correction token: ends the window
                broke = true;
                if self.commit(idx, tok) {
                    done = true;
                }
                break;
            }
        }
        if !broke && !done {
            let t = self.pick_token(idx, &out.logits[k]);
            self.commit(idx, t);
        }
        let new_fed = old_fed + 1 + acc;
        // roll back the rejected part of the window
        if window.len() != 1 + acc {
            if let Err(e) = self.backend.truncate(seq, new_fed) {
                self.active[idx].finished = Some((FinishReason::Error, Some(format!("backend truncate: {e}"))));
                return;
            }
        }
        let id = self.active[idx].req.id;
        if let (Some(tw), Some(r)) = (self.trace.as_mut(), out.routing.as_ref()) {
            for (j, t) in window.iter().enumerate() {
                let phase = if k == 0 { PH_DECODE } else if j <= acc { PH_VERIFY_KEPT } else { PH_VERIFY_REJECTED };
                tw.token(id, old_fed + j, phase, *t, r.at(j));
            }
        }
        let a = &mut self.active[idx];
        a.fed = new_fed;
        if k > 0 {
            a.timings.draft_n += k;
            a.timings.draft_n_accepted += acc;
            a.policy.update(k, acc);
            if let Some(d) = a.drafter.as_mut() {
                d.observe(k, acc);
            }
        }
        a.timings.steps += 1;
        a.decode_ms += ms;
        a.step_sum_ms += ms;
        a.timings.step_ms_max = a.timings.step_ms_max.max(ms);
        a.committed_sum += 1 + acc;
        self.metrics.step_ms.observe(ms);
        self.metrics.accept_len.observe((1 + acc) as f64);
        self.metrics.decode_steps.fetch_add(1, Relaxed);
        self.send_tokens(idx);
    }

    // ------------------------------------------------------------------ finishing

    fn flush_finished(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].finished.is_some() {
                let a = self.active.remove(i);
                if self.rr > 0 {
                    self.rr = 0;
                }
                self.finish(a);
            } else {
                i += 1;
            }
        }
    }

    fn finish(&mut self, mut a: Active) {
        let (reason, err) = a.finished.clone().unwrap();
        // keep what was computed: the next turn of this conversation starts from it
        if reason != FinishReason::Error && a.fed > 0 && (self.cfg.export_generated || reason == FinishReason::Cancelled) {
            let seq = a.seq;
            let toks: Vec<TokenId> = a.ctx[..a.fed].to_vec();
            let be = &mut self.backend;
            match self.kv.insert(&toks, |s, e| be.export_kv(seq, s, e)) {
                Ok(Some(leaf)) => {
                    if let Some(c) = &a.req.conv {
                        self.kv.set_slot(c, leaf, a.fed);
                    }
                }
                Ok(None) => {}
                Err(e) => eprintln!("[pym] kv export at finish failed: {e}"),
            }
        }
        self.backend.close_seq(a.seq);
        // numbers
        a.timings.predicted_n = a.out_count;
        a.timings.predicted_ms = a.decode_ms;
        a.timings.think_tokens = a.think_count;
        if a.timings.steps > 0 {
            a.timings.step_ms_mean = a.step_sum_ms / a.timings.steps as f64;
            a.timings.accept_len_mean = a.committed_sum as f64 / a.timings.steps as f64;
        }
        if a.t_first.is_none() {
            a.timings.prompt_ms = a.t_admit.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(t) = self.trace.as_mut() {
            t.end(a.req.id, reason, a.out_count);
        }
        self.metrics.record_finish(&a.timings, a.prompt_len, a.out_count, reason == FinishReason::Cancelled, reason == FinishReason::Error);
        if !a.out_buf.is_empty() {
            let v = std::mem::take(&mut a.out_buf);
            let _ = a.req.events.send(EngineEvent::Tokens(v));
        }
        let _ = a.req.events.send(EngineEvent::Done(Finish { reason, prompt_tokens: a.prompt_len, completion_tokens: a.out_count, timings: a.timings.clone(), error: err }));
        let _ = a.restored;
    }
}
