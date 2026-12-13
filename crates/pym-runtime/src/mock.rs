//! MockBackend: a scripted "model" with real timing knobs. It exists so the server, the cache and the scheduler can
//! be tested end to end on a laptop. Its next token is a pure function of the context (one-hot logits), so draft and
//! verify, rollback and cache restore are all exactly checkable.
//!
//! Behaviour of the answer (mock only, not a real model):
//! - text mode: echoes the last user message, then deterministic filler, about `answer_bytes` bytes long
//! - thinking mode (prompt ends with `<think>`): short reasoning, `</think>`, then the answer. A prompt containing
//!   the word LONGTHINK gets 6000 bytes of reasoning (used to test the thinking budget)
//! - tools present and no tool result after the last user turn: emits one DSML tool call for the first tool
//! - tool result present: summarises it in one sentence
use crate::backend::*;
use crate::tokenizer::*;
use crate::types::TokenId;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Default)]
pub struct MockStats {
    pub forward_calls: AtomicU64,
    pub prefill_tokens: AtomicU64,
    pub forward_tokens: AtomicU64,
    pub imports: AtomicU64,
    pub imported_tokens: AtomicU64,
    pub rebuilds: AtomicU64,
    pub truncates: AtomicU64,
    pub exports: AtomicU64,
    pub open_seqs: AtomicU64,
}

#[derive(Clone)]
pub struct MockConfig {
    pub ctx_len: usize,
    pub max_seqs: usize,
    pub prefill_us_per_token: u64,
    pub step_ms: f64,
    pub extra_window_us: u64,
    pub answer_bytes: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub replay_window: usize,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            ctx_len: 262_144,
            max_seqs: 4,
            prefill_us_per_token: 0,
            step_ms: 0.0,
            extra_window_us: 0,
            answer_bytes: 700,
            n_layers: 4,
            n_experts: 16,
            topk: 2,
            replay_window: 128,
        }
    }
}

struct Seq {
    ctx: Vec<TokenId>,
    script: Option<(usize, Vec<TokenId>)>, // (generation start index, tokens of the scripted answer)
}

pub struct MockBackend {
    info: ModelInfo,
    cfg: MockConfig,
    seqs: Vec<Option<Seq>>,
    tok: ByteTokenizer,
    pub stats: Arc<MockStats>,
    trace: bool,
}

impl MockBackend {
    pub fn new(cfg: MockConfig) -> Self {
        let info = ModelInfo {
            name: "mock".into(),
            vocab_size: BYTE_VOCAB,
            ctx_len: cfg.ctx_len,
            n_layers: cfg.n_layers,
            n_experts: cfg.n_experts,
            topk: cfg.topk,
            kv_bytes_per_token: 8,
            replay_window: cfg.replay_window,
            max_seqs: cfg.max_seqs,
            max_window: 64,
            bos: Some(SP_BOS),
            eos: vec![SP_EOS],
        };
        Self { info, seqs: (0..cfg.max_seqs).map(|_| None).collect(), cfg, tok: ByteTokenizer::new(), stats: Arc::new(MockStats::default()), trace: false }
    }

    fn seq(&self, s: SeqId) -> &Seq {
        self.seqs[s as usize].as_ref().expect("closed seq")
    }

    /// next token after `ctx`
    fn next_token(&mut self, s: SeqId) -> TokenId {
        let cfg = self.cfg.clone();
        let sq = self.seqs[s as usize].as_mut().unwrap();
        // generation start: after the last assistant marker (and its think marker)
        let gen_start = sq.ctx.iter().rposition(|t| *t == SP_ASSISTANT).map(|i| i + 1);
        let Some(mut start) = gen_start else {
            return SP_EOS;
        };
        // the think marker right after the assistant marker belongs to the prompt
        if start < sq.ctx.len() && (sq.ctx[start] == SP_THINK || sq.ctx[start] == SP_THINK_END) {
            start += 1;
        }
        let need = match &sq.script {
            Some((st, _)) => *st != start,
            None => true,
        };
        if need {
            let in_think = start > 0 && sq.ctx[start - 1] == SP_THINK;
            let prompt_text = decode_all(&self.tok, &sq.ctx[..start]);
            let script = build_script(&self.tok, &prompt_text, in_think, &cfg);
            sq.script = Some((start, script));
        }
        let (st, script) = sq.script.as_ref().unwrap();
        let g = sq.ctx.len() - *st;
        // when the generation holds tokens that are not the script (forced `</think>`), follow the script by content:
        // the script position is the number of generated tokens that are not a forced think end
        let mut gi = g;
        if let Some(pos) = script.iter().position(|t| *t == SP_THINK_END) {
            // generation reached a think end earlier than the script's own: skip the remaining reasoning
            if let Some(gp) = sq.ctx[*st..].iter().position(|t| *t == SP_THINK_END) {
                gi = pos + (g - gp);
            }
        }
        script.get(gi).copied().unwrap_or(SP_EOS)
    }

    fn logits_for(&mut self, s: SeqId) -> Vec<f32> {
        let t = self.next_token(s);
        let mut l = vec![0.0f32; BYTE_VOCAB];
        l[t as usize] = 30.0;
        l
    }

    fn routing_for(&self, tokens: &[TokenId], first_pos: usize) -> Routing {
        let (nl, k, ne) = (self.cfg.n_layers, self.cfg.topk, self.cfg.n_experts);
        let mut ids = Vec::with_capacity(tokens.len() * nl * k);
        for (i, t) in tokens.iter().enumerate() {
            for l in 0..nl {
                let mut h = (*t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((l as u64 + 1) * 0xD6E8_FEB8_6659_FD93) ^ (first_pos as u64 + i as u64) / 64;
                for j in 0..k {
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(23) ^ (j as u64);
                    ids.push(((h >> 20) % ne as u64) as u16);
                }
            }
        }
        Routing { n_layers: nl, topk: k, n_positions: tokens.len(), ids }
    }

    fn feed(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<(), BackendError> {
        let len = self.seq(seq).ctx.len();
        if len + tokens.len() > self.cfg.ctx_len {
            return Err(BackendError::new(BackendErrorKind::Invalid, "context overflow"));
        }
        self.seqs[seq as usize].as_mut().unwrap().ctx.extend_from_slice(tokens);
        Ok(())
    }
}

fn decode_all(tok: &ByteTokenizer, ids: &[TokenId]) -> String {
    let mut b = Vec::new();
    for t in ids {
        b.extend(tok.token_bytes(*t));
    }
    String::from_utf8_lossy(&b).into_owned()
}

const FILLER: &str = " The quick brown fox jumps over the lazy dog while the lighthouse keeper writes another line of the long letter.";

fn build_script(tok: &ByteTokenizer, prompt: &str, in_think: bool, cfg: &MockConfig) -> Vec<TokenId> {
    let last_user = prompt.rsplit("<｜User｜>").next().unwrap_or("");
    // text after the last tool result marker
    let after_user_has_tool_result = last_user.contains("<tool_result>");
    let mut answer = String::new();
    if prompt.contains("### Available Tool Schemas") && !after_user_has_tool_result {
        if let Some(call) = mock_tool_call(prompt, last_user) {
            answer = call;
        }
    }
    if answer.is_empty() && after_user_has_tool_result {
        let r = last_user.rsplit("<tool_result>").next().unwrap_or("");
        let r = r.split("</tool_result>").next().unwrap_or("");
        let r: String = r.chars().take(80).collect();
        answer = format!("The tool returned: {}", r);
    }
    if answer.is_empty() {
        let mut echo: String = last_user.chars().take(240).collect();
        echo = echo.replace("<｜Assistant｜>", "");
        echo = echo.replace("<think>", "").replace("</think>", "");
        answer = format!("Echo: {}", echo);
        while answer.len() < cfg.answer_bytes {
            answer.push_str(FILLER);
        }
    }
    let mut out = Vec::new();
    if in_think {
        let n = if prompt.contains("LONGTHINK") { 6000 } else { 120 };
        let mut th = String::from("Let me think about this carefully.");
        while th.len() < n {
            th.push_str(" Considering the options one more time.");
        }
        out.extend(tok.encode(&th));
        out.push(SP_THINK_END);
    }
    out.extend(tok.encode(&answer));
    out.push(SP_EOS);
    out
}

/// A DSML call for the first tool of the schema block, with arguments guessed from the user text.
fn mock_tool_call(prompt: &str, user: &str) -> Option<String> {
    let schemas = prompt.split("### Available Tool Schemas").nth(1)?;
    let line = schemas.lines().map(|l| l.trim()).find(|l| l.starts_with('{'))?;
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let params = v.get("parameters").cloned().unwrap_or_default();
    let props = params.get("properties").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    let required: Vec<String> = params.get("required").and_then(|r| r.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let mut body = String::new();
    for (k, spec) in props.iter() {
        if !required.contains(k) {
            continue;
        }
        let ty = spec.get("type").and_then(|t| t.as_str()).unwrap_or("string");
        match ty {
            "string" => {
                let guess = user.split(" in ").nth(1).and_then(|r| r.split(|c: char| !c.is_alphanumeric()).next()).filter(|s| !s.is_empty()).unwrap_or("test");
                body.push_str(&format!("<｜DSML｜ parameter name=\"{}\" string=\"true\">{}</｜DSML｜ parameter>\n", k, guess));
            }
            "integer" | "number" => body.push_str(&format!("<｜DSML｜ parameter name=\"{}\" string=\"false\">3</｜DSML｜ parameter>\n", k)),
            "boolean" => body.push_str(&format!("<｜DSML｜ parameter name=\"{}\" string=\"false\">true</｜DSML｜ parameter>\n", k)),
            "array" => body.push_str(&format!("<｜DSML｜ parameter name=\"{}\" string=\"false\">[\"a\",\"b\"]</｜DSML｜ parameter>\n", k)),
            _ => body.push_str(&format!("<｜DSML｜ parameter name=\"{}\" string=\"false\">{{}}</｜DSML｜ parameter>\n", k)),
        }
    }
    Some(format!("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"{}\">\n{}</｜DSML｜ invoke>\n</｜DSML｜ calls>", name, body))
}

impl Backend for MockBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn open_seq(&mut self) -> Result<SeqId, BackendError> {
        for (i, s) in self.seqs.iter_mut().enumerate() {
            if s.is_none() {
                *s = Some(Seq { ctx: Vec::new(), script: None });
                self.stats.open_seqs.fetch_add(1, Ordering::Relaxed);
                return Ok(i as SeqId);
            }
        }
        Err(BackendError::new(BackendErrorKind::OutOfLanes, "no free lane"))
    }
    fn close_seq(&mut self, seq: SeqId) {
        if self.seqs[seq as usize].take().is_some() {
            self.stats.open_seqs.fetch_sub(1, Ordering::Relaxed);
        }
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.seq(seq).ctx.len()
    }
    fn prefill(&mut self, seq: SeqId, tokens: &[TokenId], want_logits: bool) -> Result<ForwardOut, BackendError> {
        let first = self.seq(seq).ctx.len();
        self.feed(seq, tokens)?;
        self.stats.prefill_tokens.fetch_add(tokens.len() as u64, Ordering::Relaxed);
        if self.cfg.prefill_us_per_token > 0 {
            std::thread::sleep(Duration::from_micros(self.cfg.prefill_us_per_token * tokens.len() as u64));
        }
        let routing = if self.trace { Some(self.routing_for(tokens, first)) } else { None };
        let logits = if want_logits { vec![self.logits_for(seq)] } else { vec![] };
        Ok(ForwardOut { logits, routing })
    }
    fn forward(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<ForwardOut, BackendError> {
        let first = self.seq(seq).ctx.len();
        self.stats.forward_calls.fetch_add(1, Ordering::Relaxed);
        self.stats.forward_tokens.fetch_add(tokens.len() as u64, Ordering::Relaxed);
        let ms = self.cfg.step_ms;
        let us = (ms * 1000.0) as u64 + self.cfg.extra_window_us * tokens.len().saturating_sub(1) as u64;
        if us > 0 {
            std::thread::sleep(Duration::from_micros(us));
        }
        let mut logits = Vec::with_capacity(tokens.len());
        for t in tokens {
            self.feed(seq, std::slice::from_ref(t))?;
            logits.push(self.logits_for(seq));
        }
        let routing = if self.trace { Some(self.routing_for(tokens, first)) } else { None };
        Ok(ForwardOut { logits, routing })
    }
    fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), BackendError> {
        self.stats.truncates.fetch_add(1, Ordering::Relaxed);
        let s = self.seqs[seq as usize].as_mut().unwrap();
        if new_len > s.ctx.len() {
            return Err(BackendError::new(BackendErrorKind::Invalid, "truncate beyond length"));
        }
        s.ctx.truncate(new_len);
        if let Some((st, _)) = &s.script {
            if *st > new_len {
                s.script = None;
            }
        }
        Ok(())
    }
    fn export_kv(&mut self, seq: SeqId, start: usize, end: usize) -> Result<KvSegment, BackendError> {
        self.stats.exports.fetch_add(1, Ordering::Relaxed);
        let s = self.seq(seq);
        if end > s.ctx.len() || start > end {
            return Err(BackendError::new(BackendErrorKind::Invalid, "export range"));
        }
        let mut d = Vec::with_capacity((end - start) * 8);
        for i in start..end {
            d.extend_from_slice(&s.ctx[i].to_le_bytes());
            d.extend_from_slice(&(i as u32).to_le_bytes());
        }
        Ok(KvSegment::new(start, end - start, 8, d))
    }
    fn import_kv(&mut self, seq: SeqId, seg: &KvSegment) -> Result<(), BackendError> {
        self.stats.imports.fetch_add(1, Ordering::Relaxed);
        self.stats.imported_tokens.fetch_add(seg.n as u64, Ordering::Relaxed);
        let s = self.seqs[seq as usize].as_mut().unwrap();
        if seg.start != s.ctx.len() || seg.bpt != 8 {
            return Err(BackendError::new(BackendErrorKind::Invalid, "import not contiguous"));
        }
        for i in 0..seg.n {
            let r = &seg.data[i * 8..i * 8 + 8];
            let t = u32::from_le_bytes(r[0..4].try_into().unwrap());
            let p = u32::from_le_bytes(r[4..8].try_into().unwrap());
            if p as usize != seg.start + i {
                return Err(BackendError::new(BackendErrorKind::Invalid, "kv record position mismatch"));
            }
            s.ctx.push(t);
        }
        s.script = None;
        Ok(())
    }
    fn rebuild_window(&mut self, _seq: SeqId, _tail: &[TokenId]) -> Result<(), BackendError> {
        self.stats.rebuilds.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn set_routing_trace(&mut self, on: bool) {
        self.trace = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::argmax;

    fn run(b: &mut MockBackend, prompt: &str, n: usize) -> String {
        let tok = ByteTokenizer::new();
        let s = b.open_seq().unwrap();
        let ids = tok.encode(prompt);
        let mut out = b.prefill(s, &ids, true).unwrap();
        let mut gen = Vec::new();
        for _ in 0..n {
            let t = argmax(&out.logits[0]);
            if t == SP_EOS {
                break;
            }
            gen.push(t);
            out = b.forward(s, &[t]).unwrap();
        }
        b.close_seq(s);
        decode_all(&tok, &gen)
    }

    #[test]
    fn echoes_user_text() {
        let mut b = MockBackend::new(MockConfig::default());
        let t = run(&mut b, "<｜begin▁of▁sentence｜><｜User｜>hello there<｜Assistant｜></think>", 200);
        assert!(t.starts_with("Echo: hello there"), "{t}");
    }

    #[test]
    fn window_forward_equals_one_by_one() {
        let tok = ByteTokenizer::new();
        let mut b = MockBackend::new(MockConfig::default());
        let ids = tok.encode("<｜User｜>abc<｜Assistant｜></think>");
        let s1 = b.open_seq().unwrap();
        b.prefill(s1, &ids, false).unwrap();
        let s2 = b.open_seq().unwrap();
        b.prefill(s2, &ids, false).unwrap();
        let w = [69u32, 99, 104, 111];
        let a = b.forward(s1, &w).unwrap();
        let mut c = Vec::new();
        for t in w {
            c.push(b.forward(s2, &[t]).unwrap().logits.remove(0));
        }
        assert_eq!(a.logits, c);
    }
}
