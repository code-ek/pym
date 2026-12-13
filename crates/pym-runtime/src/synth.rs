//! SynthBackend: a tiny real transformer on the CPU with random but fixed weights.
//! It has the same kinds of state as the real model, in miniature, so the runtime logic is tested against real
//! softmax distributions and a real router:
//! - per layer K/V for a sliding window (attention only reads the last `window` tokens)
//! - a per layer recurrent "compressor" state r = decay * r + h, which is NOT part of the exported KV, exactly like
//!   the compressor tail and the window rings of the real model. After an import it is rebuilt by replaying the last
//!   `replay_window` tokens. With decay 0.8 and 64 replayed tokens the leftover error is about 1e-6 (approximate by design).
//! - a mixture of experts FFN with a top-k router. The routing of every fed token can be recorded (trace logger input).
//! Math is plain sequential f32, so window forward, chunked prefill and one-by-one steps are bit identical.
use crate::backend::*;
use crate::tokenizer::{SP_BOS, SP_EOS, BYTE_VOCAB};
use crate::types::TokenId;
use crate::util::Rng;

#[derive(Clone, Debug)]
pub struct SynthConfig {
    pub d: usize,
    pub ff: usize,
    pub layers: usize,
    pub experts: usize,
    pub topk: usize,
    pub window: usize,
    pub decay: f32,
    pub replay_window: usize,
    pub max_seqs: usize,
    pub ctx_len: usize,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self { d: 32, ff: 48, layers: 4, experts: 8, topk: 2, window: 16, decay: 0.8, replay_window: 64, max_seqs: 4, ctx_len: 65_536, seed: 42 }
    }
}

struct Layer {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    router: Vec<f32>,
    w1: Vec<Vec<f32>>, // per expert ff x d
    w2: Vec<Vec<f32>>, // per expert d x ff
}

struct SeqState {
    /// per token: layers * 2 * d floats (k then v per layer)
    kv: Vec<f32>,
    /// per token: layers * d floats, the recurrent state AFTER the token (not exported)
    rs: Vec<f32>,
    n: usize,
}

pub struct SynthBackend {
    cfg: SynthConfig,
    info: ModelInfo,
    emb: Vec<f32>,
    out: Vec<f32>,
    layers: Vec<Layer>,
    seqs: Vec<Option<SeqState>>,
    trace: bool,
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f32;
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
}

fn rmsnorm(x: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + 1e-6).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn randn(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_gauss() * scale).collect()
}

impl SynthBackend {
    pub fn new(cfg: SynthConfig) -> Self {
        let mut rng = Rng::new(cfg.seed);
        let d = cfg.d;
        let sc = 1.0 / (d as f32).sqrt();
        let emb = randn(&mut rng, BYTE_VOCAB * d, 1.0);
        let out = randn(&mut rng, BYTE_VOCAB * d, 3.0 * sc);
        let layers = (0..cfg.layers)
            .map(|_| Layer {
                wq: randn(&mut rng, d * d, sc),
                wk: randn(&mut rng, d * d, sc),
                wv: randn(&mut rng, d * d, sc),
                wo: randn(&mut rng, d * d, sc),
                router: randn(&mut rng, cfg.experts * d, 1.0),
                w1: (0..cfg.experts).map(|_| randn(&mut rng, cfg.ff * d, sc)).collect(),
                w2: (0..cfg.experts).map(|_| randn(&mut rng, d * cfg.ff, 1.0 / (cfg.ff as f32).sqrt())).collect(),
            })
            .collect();
        let info = ModelInfo {
            name: "synth".into(),
            vocab_size: BYTE_VOCAB,
            ctx_len: cfg.ctx_len,
            n_layers: cfg.layers,
            n_experts: cfg.experts,
            topk: cfg.topk,
            kv_bytes_per_token: cfg.layers * 2 * d * 4,
            replay_window: cfg.replay_window,
            max_seqs: cfg.max_seqs,
            max_window: 64,
            bos: Some(SP_BOS),
            eos: vec![SP_EOS],
        };
        Self { seqs: (0..cfg.max_seqs).map(|_| None).collect(), cfg, info, emb, out, layers, trace: false }
    }

    /// Process one token at position `pos` of `st`. When `write_kv` the K/V rows are stored, otherwise only the
    /// recurrent state is rewritten (used by the window rebuild). Returns logits and the routing of this token.
    fn step(&self, st: &mut SeqState, pos: usize, tok: TokenId, write_kv: bool, want_logits: bool) -> (Option<Vec<f32>>, Vec<u16>) {
        let c = &self.cfg;
        let d = c.d;
        let mut h: Vec<f32> = self.emb[tok as usize * d..(tok as usize + 1) * d].to_vec();
        let mut routing = Vec::with_capacity(c.layers * c.topk);
        let kv_stride = c.layers * 2 * d;
        let rs_stride = c.layers * d;
        if write_kv {
            if st.kv.len() < (pos + 1) * kv_stride {
                st.kv.resize((pos + 1) * kv_stride, 0.0);
            }
        }
        if st.rs.len() < (pos + 1) * rs_stride {
            st.rs.resize((pos + 1) * rs_stride, 0.0);
        }
        let mut q = vec![0.0; d];
        let mut k = vec![0.0; d];
        let mut v = vec![0.0; d];
        let mut x = vec![0.0; d];
        for (li, l) in self.layers.iter().enumerate() {
            x.copy_from_slice(&h);
            rmsnorm(&mut x);
            matvec(&l.wq, &x, d, d, &mut q);
            matvec(&l.wk, &x, d, d, &mut k);
            matvec(&l.wv, &x, d, d, &mut v);
            let koff = pos * kv_stride + li * 2 * d;
            if write_kv {
                st.kv[koff..koff + d].copy_from_slice(&k);
                st.kv[koff + d..koff + 2 * d].copy_from_slice(&v);
            }
            // attention over the last `window` tokens (current one included). The current K/V come from this call
            // when rebuilding without writes, past ones from the cache.
            let lo = (pos + 1).saturating_sub(c.window);
            let mut scores = Vec::with_capacity(pos + 1 - lo);
            let scale = 1.0 / (d as f32).sqrt();
            for t in lo..=pos {
                let kt: &[f32] = if t == pos && !write_kv { &k } else { &st.kv[t * kv_stride + li * 2 * d..t * kv_stride + li * 2 * d + d] };
                let mut s = 0.0f32;
                for i in 0..d {
                    s += q[i] * kt[i];
                }
                scores.push(s * scale);
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            let mut ctxv = vec![0.0f32; d];
            for (j, t) in (lo..=pos).enumerate() {
                let vt: &[f32] = if t == pos && !write_kv { &v } else { &st.kv[t * kv_stride + li * 2 * d + d..t * kv_stride + li * 2 * d + 2 * d] };
                let w = scores[j] / sum;
                for i in 0..d {
                    ctxv[i] += w * vt[i];
                }
            }
            let mut o = vec![0.0f32; d];
            matvec(&l.wo, &ctxv, d, d, &mut o);
            for i in 0..d {
                h[i] += o[i];
            }
            // recurrent compressor state: r_t = decay * r_{t-1} + h
            let prev: Vec<f32> = if pos == 0 { vec![0.0; d] } else { st.rs[(pos - 1) * rs_stride + li * d..(pos - 1) * rs_stride + (li + 1) * d].to_vec() };
            for i in 0..d {
                st.rs[pos * rs_stride + li * d + i] = c.decay * prev[i] + h[i];
            }
            // FFN input mixes in the recurrent state
            for i in 0..d {
                x[i] = h[i] + 0.5 * st.rs[pos * rs_stride + li * d + i];
            }
            rmsnorm(&mut x);
            // router: top-k by score, ties to the lower expert id
            let mut sc: Vec<(f32, usize)> = (0..c.experts)
                .map(|e| {
                    let mut s = 0.0f32;
                    for i in 0..d {
                        s += l.router[e * d + i] * x[i];
                    }
                    (s, e)
                })
                .collect();
            sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            sc.truncate(c.topk);
            let mx = sc.iter().map(|a| a.0).fold(f32::NEG_INFINITY, f32::max);
            let mut gs: Vec<f32> = sc.iter().map(|a| (a.0 - mx).exp()).collect();
            let gsum: f32 = gs.iter().sum();
            for g in gs.iter_mut() {
                *g /= gsum;
            }
            let mut ffn = vec![0.0f32; d];
            for (gi, (_, e)) in sc.iter().enumerate() {
                routing.push(*e as u16);
                let mut hid = vec![0.0f32; c.ff];
                matvec(&l.w1[*e], &x, c.ff, d, &mut hid);
                for z in hid.iter_mut() {
                    if *z < 0.0 {
                        *z = 0.0;
                    }
                }
                let mut y = vec![0.0f32; d];
                matvec(&l.w2[*e], &hid, d, c.ff, &mut y);
                for i in 0..d {
                    ffn[i] += gs[gi] * y[i];
                }
            }
            for i in 0..d {
                h[i] += ffn[i];
            }
        }
        if write_kv {
            st.n = st.n.max(pos + 1);
        }
        let logits = if want_logits {
            let mut z = h.clone();
            rmsnorm(&mut z);
            let mut lg = vec![0.0f32; BYTE_VOCAB];
            matvec(&self.out, &z, BYTE_VOCAB, d, &mut lg);
            Some(lg)
        } else {
            None
        };
        (logits, routing)
    }

    fn st(&mut self, seq: SeqId) -> &mut SeqState {
        self.seqs[seq as usize].as_mut().expect("closed seq")
    }

    fn run(&mut self, seq: SeqId, tokens: &[TokenId], logits_mode: u8) -> Result<ForwardOut, BackendError> {
        // logits_mode: 0 none, 1 last, 2 all
        let mut st = self.seqs[seq as usize].take().expect("closed seq");
        if st.n + tokens.len() > self.cfg.ctx_len {
            self.seqs[seq as usize] = Some(st);
            return Err(BackendError::new(BackendErrorKind::Invalid, "context overflow"));
        }
        let mut logits = Vec::new();
        let mut rid: Vec<u16> = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let pos = st.n;
            let want = logits_mode == 2 || (logits_mode == 1 && i + 1 == tokens.len());
            let (lg, r) = self.step(&mut st, pos, *t, true, want);
            if let Some(l) = lg {
                logits.push(l);
            }
            if self.trace {
                rid.extend(r);
            }
        }
        self.seqs[seq as usize] = Some(st);
        let routing = if self.trace { Some(Routing { n_layers: self.cfg.layers, topk: self.cfg.topk, n_positions: tokens.len(), ids: rid }) } else { None };
        Ok(ForwardOut { logits, routing })
    }
}

impl Backend for SynthBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn open_seq(&mut self) -> Result<SeqId, BackendError> {
        for (i, s) in self.seqs.iter_mut().enumerate() {
            if s.is_none() {
                *s = Some(SeqState { kv: Vec::new(), rs: Vec::new(), n: 0 });
                return Ok(i as SeqId);
            }
        }
        Err(BackendError::new(BackendErrorKind::OutOfLanes, "no free lane"))
    }
    fn close_seq(&mut self, seq: SeqId) {
        self.seqs[seq as usize] = None;
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs[seq as usize].as_ref().map(|s| s.n).unwrap_or(0)
    }
    fn prefill(&mut self, seq: SeqId, tokens: &[TokenId], want_logits: bool) -> Result<ForwardOut, BackendError> {
        self.run(seq, tokens, if want_logits { 1 } else { 0 })
    }
    fn forward(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<ForwardOut, BackendError> {
        self.run(seq, tokens, 2)
    }
    fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), BackendError> {
        let kv_stride = self.cfg.layers * 2 * self.cfg.d;
        let rs_stride = self.cfg.layers * self.cfg.d;
        let s = self.st(seq);
        if new_len > s.n {
            return Err(BackendError::new(BackendErrorKind::Invalid, "truncate beyond length"));
        }
        s.n = new_len;
        s.kv.truncate(new_len * kv_stride);
        s.rs.truncate(new_len * rs_stride);
        Ok(())
    }
    fn export_kv(&mut self, seq: SeqId, start: usize, end: usize) -> Result<KvSegment, BackendError> {
        let stride = self.cfg.layers * 2 * self.cfg.d;
        let s = self.st(seq);
        if end > s.n || start > end {
            return Err(BackendError::new(BackendErrorKind::Invalid, "export range"));
        }
        let mut d = Vec::with_capacity((end - start) * stride * 4);
        for f in &s.kv[start * stride..end * stride] {
            d.extend_from_slice(&f.to_le_bytes());
        }
        Ok(KvSegment::new(start, end - start, stride * 4, d))
    }
    fn import_kv(&mut self, seq: SeqId, seg: &KvSegment) -> Result<(), BackendError> {
        let stride = self.cfg.layers * 2 * self.cfg.d;
        let rs_stride = self.cfg.layers * self.cfg.d;
        let s = self.st(seq);
        if seg.start != s.n || seg.bpt != stride * 4 {
            return Err(BackendError::new(BackendErrorKind::Invalid, "import not contiguous or wrong record size"));
        }
        for ch in seg.data.chunks_exact(4) {
            s.kv.push(f32::from_le_bytes(ch.try_into().unwrap()));
        }
        s.n += seg.n;
        // recurrent state of imported tokens is unknown until rebuild_window
        s.rs.resize(s.n * rs_stride, 0.0);
        Ok(())
    }
    fn rebuild_window(&mut self, seq: SeqId, tail: &[TokenId]) -> Result<(), BackendError> {
        let n = self.seqs[seq as usize].as_ref().map(|s| s.n).unwrap_or(0);
        if tail.len() > n {
            return Err(BackendError::new(BackendErrorKind::Invalid, "tail longer than sequence"));
        }
        let mut st = self.seqs[seq as usize].take().unwrap();
        let first = n - tail.len();
        let rs_stride = self.cfg.layers * self.cfg.d;
        // the state before the replay is unknown: start from zero (error decays with decay^len)
        if first > 0 {
            for x in &mut st.rs[(first - 1) * rs_stride..first * rs_stride] {
                *x = 0.0;
            }
        }
        for (i, t) in tail.iter().enumerate() {
            let _ = self.step(&mut st, first + i, *t, false, false);
        }
        self.seqs[seq as usize] = Some(st);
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

    fn toks(n: usize, salt: u32) -> Vec<TokenId> {
        (0..n).map(|i| ((i as u32 * 31 + salt * 7) % 200) + 20).collect()
    }

    #[test]
    fn chunking_and_window_are_bit_identical() {
        let mut b = SynthBackend::new(SynthConfig::default());
        let t = toks(100, 1);
        let a = b.open_seq().unwrap();
        let o1 = b.prefill(a, &t, true).unwrap();
        let c = b.open_seq().unwrap();
        for ch in t.chunks(7) {
            b.prefill(c, ch, false).unwrap();
        }
        let o2 = b.forward(c, &[]).unwrap();
        assert!(o2.logits.is_empty());
        // compare via a further token
        let x1 = b.forward(a, &[33]).unwrap();
        let x2 = b.forward(c, &[33]).unwrap();
        assert_eq!(x1.logits, x2.logits);
        assert_eq!(o1.logits.len(), 1);
    }

    #[test]
    fn truncate_restores_exact_state() {
        let mut b = SynthBackend::new(SynthConfig::default());
        let t = toks(60, 2);
        let a = b.open_seq().unwrap();
        b.prefill(a, &t, false).unwrap();
        let ref_out = b.forward(a, &[40, 41]).unwrap();
        b.truncate(a, 60).unwrap();
        let again = b.forward(a, &[40, 41]).unwrap();
        assert_eq!(ref_out.logits, again.logits);
        b.truncate(a, 60).unwrap();
        b.forward(a, &[99, 98, 97]).unwrap();
        b.truncate(a, 60).unwrap();
        assert_eq!(b.forward(a, &[40, 41]).unwrap().logits, ref_out.logits);
    }

    #[test]
    fn export_import_with_bounded_replay_is_close_to_exact() {
        let mut b = SynthBackend::new(SynthConfig::default());
        let t = toks(300, 3);
        let a = b.open_seq().unwrap();
        b.prefill(a, &t, false).unwrap();
        let seg = b.export_kv(a, 0, 300).unwrap();
        let r = b.open_seq().unwrap();
        b.import_kv(r, &seg).unwrap();
        b.rebuild_window(r, &t[300 - 64..]).unwrap();
        let ex = b.forward(a, &[50, 51, 52]).unwrap();
        let ap = b.forward(r, &[50, 51, 52]).unwrap();
        let mut maxd = 0.0f32;
        for (x, y) in ex.logits.iter().zip(ap.logits.iter()) {
            assert_eq!(argmax(x), argmax(y));
            for (p, q) in x.iter().zip(y.iter()) {
                maxd = maxd.max((p - q).abs());
            }
        }
        assert!(maxd < 1e-3, "replay error too large: {maxd}");
    }

    #[test]
    fn routing_trace_has_right_shape_and_ids_in_range() {
        let mut b = SynthBackend::new(SynthConfig::default());
        b.set_routing_trace(true);
        let a = b.open_seq().unwrap();
        let o = b.prefill(a, &toks(10, 4), false).unwrap();
        let r = o.routing.unwrap();
        assert_eq!(r.n_positions, 10);
        assert_eq!(r.ids.len(), 10 * 4 * 2);
        assert!(r.ids.iter().all(|e| *e < 8));
    }
}
