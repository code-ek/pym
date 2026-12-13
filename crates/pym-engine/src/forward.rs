//! The V4.1 forward pass on the CPU, following reference/DIFFERENCES.md and the Python oracle (pymref/model.py).
//!
//! Plain summary: embed, repeat into 4 residual copies, [Engram], then per block: hyper-connection mixes, window plus
//! compressed sparse attention over ONE shared K=V head, hyper-connection post, mixes again, MoE (router, routed experts,
//! shared expert), post; at the end collapse, RMSNorm, head. Everything that is not an expert runs here with plain Rust
//! loops over `Mat`, the routed experts go through the `ExpertCompute` trait (exact f32 or the pym-cpu lane).
//!
//! Numerics: the oracle profile FP32 (no fp8 activation fake quantisation, no bf16 rounding points). The model was
//! trained with those roundings (OFFICIAL profile of the oracle), they are not emulated here.

use crate::experts::{ExpertCompute, Pick};
use crate::mat::Precision;
use crate::ops::*;
use crate::state::{CompState, SeqState};
use crate::weights::{LayerW, Model};
use std::io::Write;

/// Writes `L<layer>_<stage>.f32` raw float32 files in the format of testbench/tools/compare_logits.py tensors.
pub struct Dumper {
    pub dir: std::path::PathBuf,
    pub files: Vec<(String, Vec<usize>)>,
}

impl Dumper {
    pub fn new(dir: &std::path::Path) -> std::io::Result<Dumper> {
        std::fs::create_dir_all(dir)?;
        Ok(Dumper { dir: dir.to_path_buf(), files: vec![] })
    }
    pub fn put(&mut self, layer: usize, stage: &str, shape: &[usize], data: &[f32]) {
        let name = format!("L{layer}_{stage}.f32");
        let mut f = std::fs::File::create(self.dir.join(&name)).expect("dump file");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&bytes).expect("dump write");
        self.files.push((name, shape.to_vec()));
    }
    pub fn finish(&self) {
        let mut s = String::from("{\n");
        for (i, (n, sh)) in self.files.iter().enumerate() {
            s.push_str(&format!(" \"{n}\": {{\"dtype\": \"float32\", \"shape\": {:?}}}{}\n", sh, if i + 1 < self.files.len() { "," } else { "" }));
        }
        s.push('}');
        std::fs::write(self.dir.join("manifest.json"), s).expect("manifest");
    }
}

pub struct FwdOpts<'a> {
    /// bounded replay after a cache import: window attention only sees keys at positions >= this (0 = off)
    pub window_floor: usize,
    pub all_logits: bool,
    pub want_logits: bool,
    pub want_routing: bool,
    pub prec: Precision,
    pub threads: usize,
    pub dump: Option<&'a mut Dumper>,
}

impl Default for FwdOpts<'_> {
    fn default() -> Self {
        FwdOpts { window_floor: 0, all_logits: false, want_logits: true, want_routing: false, prec: Precision::Exact, threads: 4, dump: None }
    }
}

#[derive(Default)]
pub struct FwdOut {
    /// rows * vocab (rows = T when all_logits, 1 otherwise, 0 when logits were not wanted)
    pub logits: Vec<f32>,
    pub rows: usize,
    /// T * n_layers * topk router order
    pub routing: Vec<u16>,
}

/// what layers hand down to later layers inside one forward call
#[derive(Default)]
struct Shared {
    comp_layer: Option<usize>,
    topk: Vec<Vec<i32>>,
    candidates: Option<Vec<Vec<bool>>>,
}

impl Model {
    /// Fresh per-conversation state.
    pub fn new_state(&self) -> SeqState {
        let hd = self.head_dim();
        let idim = self.cfg.indexer.key_length as usize;
        let comp = (0..self.n_layers()).map(|l| if self.is_kv_source(l) { Some(CompState::new(self.ratio(l).max(1), hd, idim)) } else { None }).collect();
        SeqState::new(self.n_layers(), hd, comp)
    }

    /// Run `tokens` at absolute positions start..start+T. State grows by T rows (or is rebuilt in replay mode).
    pub fn forward(&self, st: &mut SeqState, tokens: &[u32], start: usize, ex: &mut dyn ExpertCompute, o: &mut FwdOpts) -> Result<FwdOut, String> {
        let t = tokens.len();
        if t == 0 {
            return Err("empty token list".into());
        }
        let d = self.dim();
        let hc = self.hc();
        let pos: Vec<usize> = (start..start + t).collect();
        // token history (Engram looks back, and export writes it)
        for (i, tk) in tokens.iter().enumerate() {
            if start + i < st.tokens.len() {
                st.tokens[start + i] = *tk;
            } else if start + i == st.tokens.len() {
                st.tokens.push(*tk);
            } else {
                return Err(format!("position {} is beyond the token history of {}", start + i, st.tokens.len()));
            }
        }
        // embedding, repeated into hc copies
        let mut emb = vec![0f32; t * d];
        for (i, tk) in tokens.iter().enumerate() {
            if *tk as usize >= self.vocab {
                return Err(format!("token {tk} is outside the vocabulary of {}", self.vocab));
            }
            emb[i * d..(i + 1) * d].copy_from_slice(&self.embed.row(*tk as usize));
        }
        if let Some(dp) = o.dump.as_mut() {
            dp.put(0, "embed", &[t, d], &emb);
        }
        let mut h = vec![0f32; t * hc * d];
        for i in 0..t {
            for c in 0..hc {
                h[(i * hc + c) * d..(i * hc + c + 1) * d].copy_from_slice(&emb[i * d..(i + 1) * d]);
            }
        }
        let mut pre_mix = vec![0f64; t * hc];
        for i in 0..t {
            pre_mix[i * hc] = 1.0;
        }
        let mut shared = Shared::default();
        let mut routing = if o.want_routing { vec![0u16; t * self.n_layers() * self.cfg.moe.n_used as usize] } else { vec![] };
        for l in 0..self.n_layers() {
            if self.engram.as_ref().map(|e| e.layers.contains(&(l as u32))).unwrap_or(false) {
                self.engram_layer(st, l, &mut h, &pos)?;
            }
            self.block(st, l, &mut h, &mut pre_mix, &pos, &mut shared, ex, o, &mut routing)?;
        }
        // collapse, norm, head
        let eps = self.cfg.rms_eps as f64;
        let mut hf = vec![0f32; t * d];
        for i in 0..t {
            for dd in 0..d {
                let mut s = 0f64;
                for c in 0..hc {
                    s += pre_mix[i * hc + c] * h[(i * hc + c) * d + dd] as f64;
                }
                hf[i * d + dd] = s as f32;
            }
        }
        let hn = rmsnorm(&hf, t, &self.out_norm, eps);
        let need_all = o.all_logits || o.dump.is_some();
        let mut out = FwdOut { logits: vec![], rows: 0, routing };
        if o.want_logits || o.dump.is_some() {
            let (rows_x, rows) = if need_all { (&hn[..], t) } else { (&hn[(t - 1) * d..], 1) };
            let logits = self.head.matmul(rows_x, rows, o.prec, o.threads);
            if let Some(dp) = o.dump.as_mut() {
                dp.put(self.n_layers(), "final_norm", &[t, d], &hn);
                dp.put(self.n_layers(), "logits", &[t, self.vocab], &logits);
            }
            if o.all_logits {
                out.logits = logits;
                out.rows = t;
            } else if o.want_logits {
                out.logits = logits[(rows - 1) * self.vocab..].to_vec();
                out.rows = 1;
            }
        }
        // drop rows nobody can read again
        self.trim_state(st);
        Ok(out)
    }

    /// keep the newest `window + slack` window rows and enough raw compressor rows for a rollback
    pub fn trim_state(&self, st: &mut SeqState) {
        let keep = self.cfg.sliding_window as usize + ROLLBACK_SLACK;
        let n = st.len.max(st.tokens.len());
        for w in &mut st.win {
            w.trim_front(n.saturating_sub(keep));
        }
        for c in st.comp.iter_mut().flatten() {
            c.raw.trim_front(n.saturating_sub(ROLLBACK_SLACK + c.ratio));
        }
    }

    // ------------------------------------------------------------------ engram

    fn engram_layer(&self, st: &SeqState, l: usize, h: &mut [f32], pos: &[usize]) -> Result<(), String> {
        let eg = self.engram.as_ref().unwrap();
        let ew = self.layers[l].engram.as_ref().ok_or_else(|| format!("layer {l} is an Engram layer but has no engram tensors"))?;
        let li = eg.layers.iter().position(|x| *x as usize == l).unwrap();
        let (d, hc, t) = (self.dim(), self.hc(), pos.len());
        let cols = (eg.ngram - 1) * eg.heads;
        let pad = eg.token_map[eg.pad_id as usize] as i64;
        let eps = self.cfg.rms_eps as f64;
        // hash ids -> rows
        let mut rows = vec![0f32; t * cols * eg.head_dim];
        for (i, &p) in pos.iter().enumerate() {
            let mut toks = vec![0i64; eg.ngram];
            let mut blocked = false;
            for (shift, tk) in toks.iter_mut().enumerate() {
                blocked |= p < shift;
                *tk = if blocked { pad } else { eg.token_map[*st.tokens.get(p - shift).ok_or("engram history is missing")? as usize] as i64 };
            }
            let mut rolling = toks[0].wrapping_mul(eg.multipliers[li * eg.ngram]);
            for k in 1..eg.ngram {
                rolling ^= toks[k].wrapping_mul(eg.multipliers[li * eg.ngram + k]);
                for hh in 0..eg.heads {
                    let col = (k - 1) * eg.heads + hh;
                    let id = rolling.rem_euclid(eg.primes[li * cols + col]) + eg.offsets[li * cols + col];
                    let r = eg.table.row(id as usize);
                    rows[(i * cols + col) * eg.head_dim..(i * cols + col + 1) * eg.head_dim].copy_from_slice(&r);
                }
            }
        }
        let kv = ew.kv.matmul(&rows, t, Precision::Exact, 1);
        let kvw = ew.kv.rows; // d*(hc+1)
        for i in 0..t {
            let value = &kv[i * kvw + hc * d..(i + 1) * kvw];
            for c in 0..hc {
                let key = &kv[i * kvw + c * d..i * kvw + (c + 1) * d];
                let hv = &mut h[(i * hc + c) * d..(i * hc + c + 1) * d];
                let (mut mh, mut mk, mut dot) = (0f64, 0f64, 0f64);
                for dd in 0..d {
                    mh += hv[dd] as f64 * hv[dd] as f64;
                    mk += key[dd] as f64 * key[dd] as f64;
                    dot += hv[dd] as f64 * ew.gate[c * d + dd] as f64 * key[dd] as f64;
                }
                let rstd = 1.0 / (mh / d as f64 + eps).sqrt() / (mk / d as f64 + eps).sqrt();
                let dt = dot * rstd * (d as f64).powf(-0.5);
                let gate = sigmoid(dt.signum() * dt.abs().max(1e-6).sqrt());
                for dd in 0..d {
                    hv[dd] += (gate * value[dd] as f64) as f32;
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ block

    fn hc_mixes(&self, hcw: &crate::weights::Hc, h: &[f32], t: usize, o: &FwdOpts) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (d, hc) = (self.dim(), self.hc());
        let mix = (2 + hc) * hc;
        let raw = hcw.fnm.matmul(h, t, o.prec, o.threads);
        let norm_eps = self.cfg.rms_eps as f64;
        let (mut pre, mut post, mut comb) = (vec![0f64; t * hc], vec![0f64; t * hc], vec![0f64; t * hc * hc]);
        for i in 0..t {
            let mut ss = 0f64;
            for v in &h[i * hc * d..(i + 1) * hc * d] {
                ss += *v as f64 * *v as f64;
            }
            let rstd = 1.0 / (ss / (hc * d) as f64 + norm_eps).sqrt();
            let m: Vec<f32> = raw[i * mix..(i + 1) * mix].iter().map(|v| (*v as f64 * rstd) as f32).collect();
            let (p, q, c) = hc_split_sinkhorn(&m, &hcw.scale, &hcw.base, hc, self.cfg.hyper.sinkhorn_iterations as usize, self.cfg.hyper.epsilon as f64);
            pre[i * hc..(i + 1) * hc].copy_from_slice(&p);
            post[i * hc..(i + 1) * hc].copy_from_slice(&q);
            comb[i * hc * hc..(i + 1) * hc * hc].copy_from_slice(&c);
        }
        (pre, post, comb)
    }

    fn hc_pre(&self, h: &[f32], pre: &[f64], t: usize) -> Vec<f32> {
        let (d, hc) = (self.dim(), self.hc());
        let mut x = vec![0f32; t * d];
        for i in 0..t {
            for dd in 0..d {
                let mut s = 0f64;
                for c in 0..hc {
                    s += pre[i * hc + c] * h[(i * hc + c) * d + dd] as f64;
                }
                x[i * d + dd] = s as f32;
            }
        }
        x
    }

    fn hc_post(&self, y: &[f32], res: &[f32], post: &[f64], comb: &[f64], t: usize) -> Vec<f32> {
        let (d, hc) = (self.dim(), self.hc());
        let mut out = vec![0f32; t * hc * d];
        for i in 0..t {
            for j in 0..hc {
                for dd in 0..d {
                    let mut s = post[i * hc + j] * y[i * d + dd] as f64;
                    for a in 0..hc {
                        s += comb[(i * hc + a) * hc + j] * res[(i * hc + a) * d + dd] as f64;
                    }
                    out[(i * hc + j) * d + dd] = s as f32;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &self, st: &mut SeqState, l: usize, h: &mut Vec<f32>, pre_mix: &mut Vec<f64>, pos: &[usize], shared: &mut Shared, ex: &mut dyn ExpertCompute, o: &mut FwdOpts,
        routing: &mut [u16],
    ) -> Result<(), String> {
        let lw = &self.layers[l];
        let (d, t) = (self.dim(), pos.len());
        let eps = self.cfg.rms_eps as f64;
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "hc_in", &[t, self.hc(), d], h);
        }
        let (a_pre, a_post, a_comb) = self.hc_mixes(&lw.hc_attn, h, t, o);
        let x = self.hc_pre(h, pre_mix, t);
        let xn = rmsnorm(&x, t, &lw.attn_norm, eps);
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "attn_norm", &[t, d], &xn);
        }
        let y = self.attention(st, l, &xn, pos, shared, o)?;
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "attn_out", &[t, d], &y);
        }
        let h2 = self.hc_post(&y, h, &a_post, &a_comb, t);
        let (f_pre, f_post, f_comb) = self.hc_mixes(&lw.hc_ffn, &h2, t, o);
        let x = self.hc_pre(&h2, &a_pre, t);
        let xn = rmsnorm(&x, t, &lw.ffn_norm, eps);
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "ffn_norm", &[t, d], &xn);
        }
        let y = self.moe(l, &xn, t, ex, o, routing)?;
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "moe_out", &[t, d], &y);
        }
        let h3 = self.hc_post(&y, &h2, &f_post, &f_comb, t);
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "layer_out", &[t, self.hc(), d], &h3);
        }
        *h = h3;
        *pre_mix = f_pre;
        Ok(())
    }

    // ------------------------------------------------------------------ moe

    fn moe(&self, l: usize, xn: &[f32], t: usize, ex: &mut dyn ExpertCompute, o: &mut FwdOpts, routing: &mut [u16]) -> Result<Vec<f32>, String> {
        let lw = &self.layers[l];
        let d = self.dim();
        let ne = lw.gate.rows;
        let k = self.cfg.moe.n_used as usize;
        let logits = lw.gate.matmul(xn, t, o.prec, o.threads);
        let mut picks: Vec<Pick> = vec![];
        let mut ids_f32 = vec![0f32; t * k];
        for i in 0..t {
            let scores: Vec<f64> = logits[i * ne..(i + 1) * ne].iter().map(|v| softplus(*v as f64).sqrt()).collect();
            let sel: Vec<f64> = scores.iter().zip(&lw.gate_bias).map(|(s, b)| s + *b as f64).collect();
            let idx = topk_desc(&sel, k);
            let mut w: Vec<f64> = idx.iter().map(|&e| scores[e]).collect();
            if self.cfg.moe.weights_norm && k > 1 {
                let s: f64 = w.iter().sum::<f64>() + 1e-20;
                w.iter_mut().for_each(|v| *v /= s);
            }
            for (j, &e) in idx.iter().enumerate() {
                picks.push(Pick { token: i, expert: e, weight: (w[j] * self.cfg.moe.weights_scale as f64) as f32 });
                ids_f32[i * k + j] = e as f32;
                if !routing.is_empty() {
                    routing[(i * self.n_layers() + l) * k + j] = e as u16;
                }
            }
        }
        let mut routed = vec![0f32; t * d];
        let mut per_pick: Option<Vec<Vec<f32>>> = if o.dump.is_some() { Some(vec![]) } else { None };
        ex.run(l, xn, t, &picks, lw.exp_limit, &mut routed, per_pick.as_mut())?;
        // shared expert
        let g = lw.shared[0].matmul(xn, t, o.prec, o.threads);
        let u = lw.shared[1].matmul(xn, t, o.prec, o.threads);
        let hh: Vec<f32> = g.iter().zip(&u).map(|(g, u)| swiglu(*g, *u, lw.shared_limit)).collect();
        let sh = lw.shared[2].matmul(&hh, t, o.prec, o.threads);
        let y: Vec<f32> = routed.iter().zip(&sh).map(|(a, b)| a + b).collect();
        if let Some(dp) = o.dump.as_mut() {
            dp.put(l, "router_logits", &[t, ne], &logits);
            dp.put(l, "router_topk_ids", &[t, k], &ids_f32);
            if let Some(pp) = per_pick {
                if pp.len() == picks.len() {
                    let mut experts: Vec<usize> = picks.iter().map(|p| p.expert).collect();
                    experts.sort_unstable();
                    experts.dedup();
                    for e in experts {
                        let mut rows: Vec<f32> = vec![];
                        let mut n = 0;
                        for (pi, p) in picks.iter().enumerate() {
                            if p.expert == e {
                                rows.extend_from_slice(&pp[pi]);
                                n += 1;
                            }
                        }
                        // rows must be in ascending token order (picks are generated token by token, so they are)
                        dp.put(l, &format!("expert_{e}_out"), &[n, d], &rows);
                    }
                }
            }
        }
        Ok(y)
    }

    // ------------------------------------------------------------------ attention

    fn attention(&self, st: &mut SeqState, l: usize, xn: &[f32], pos: &[usize], shared: &mut Shared, o: &FwdOpts) -> Result<Vec<f32>, String> {
        let lw = &self.layers[l];
        let (t, hd, rd) = (pos.len(), self.head_dim(), self.rope_dim());
        let nh = self.cfg.n_heads as usize;
        let eps = self.cfg.rms_eps as f64;
        let inv = self.inv_freq(l);
        let ratio = self.ratio(l);
        let win = self.cfg.sliding_window as usize;
        let end = pos[t - 1] + 1;

        let qr = rmsnorm(&lw.wq_a.matmul(xn, t, o.prec, o.threads), t, &lw.q_norm, eps);
        let mut q = lw.wq_b.matmul(&qr, t, o.prec, o.threads);
        for i in 0..t {
            for hh in 0..nh {
                rope_tail(&mut q[(i * nh + hh) * hd..(i * nh + hh + 1) * hd], rd, pos[i], inv, false);
            }
        }
        let mut kv = rmsnorm(&lw.wkv.matmul(xn, t, o.prec, o.threads), t, &lw.kv_norm, eps);
        for i in 0..t {
            rope_tail(&mut kv[i * hd..(i + 1) * hd], rd, pos[i], inv, false);
            st.win[l].push_at(pos[i], &kv[i * hd..(i + 1) * hd]);
        }

        // ---- compressor (kv source layers)
        if ratio > 0 && self.is_kv_source(l) {
            self.compress_feed(st, l, xn, pos, o)?;
            shared.comp_layer = Some(l);
        }
        // ---- indexer (index source layers)
        if ratio > 0 {
            if self.is_index_source(l) {
                shared.topk = self.indexer(st, l, xn, &qr, pos, shared, o)?;
            } else if shared.topk.is_empty() {
                shared.topk = vec![vec![]; t];
            }
        }
        // ---- sparse attention
        let comp_st = if ratio > 0 { shared.comp_layer.and_then(|cl| st.comp[cl].as_ref()) } else { None };
        let winstore = &st.win[l];
        let topk = &shared.topk;
        let rows: Vec<Result<Vec<f32>, String>> = par_map(t, o.threads, |i| {
            let p = pos[i];
            let lo = (p + 1).saturating_sub(win).max(o.window_floor);
            let mut keys: Vec<&[f32]> = Vec::with_capacity(win + 8);
            for kp in lo..=p {
                keys.push(winstore.get(kp).ok_or_else(|| format!("layer {l}: window row {kp} is missing"))?);
            }
            if let Some(c) = comp_st {
                for &g in &topk[i] {
                    if g >= 0 {
                        let g = g as usize;
                        if g >= c.n {
                            return Err(format!("layer {l}: compressed row {g} requested but only {} exist", c.n));
                        }
                        keys.push(&c.lat[g * hd..(g + 1) * hd]);
                    }
                }
            }
            let mut row = vec![0f32; nh * hd];
            sparse_attn_row(&q[i * nh * hd..(i + 1) * nh * hd], nh, hd, &keys, &lw.sinks, (hd as f64).powf(-0.5), &mut row);
            for hh in 0..nh {
                rope_tail(&mut row[hh * hd..(hh + 1) * hd], rd, p, inv, true);
            }
            Ok(row)
        });
        let mut attn = vec![0f32; t * nh * hd];
        for (i, r) in rows.into_iter().enumerate() {
            attn[i * nh * hd..(i + 1) * nh * hd].copy_from_slice(&r?);
        }
        // ---- grouped output projection
        let groups = self.cfg.o_groups as usize;
        let olora = self.cfg.o_lora_rank as usize;
        let chunk = nh * hd / groups;
        let mut oa = vec![0f32; t * groups * olora];
        for g in 0..groups {
            let mut xg = vec![0f32; t * chunk];
            for i in 0..t {
                xg[i * chunk..(i + 1) * chunk].copy_from_slice(&attn[i * nh * hd + g * chunk..i * nh * hd + (g + 1) * chunk]);
            }
            let yg = lw.wo_a.matmul_range(&xg, t, g * olora, (g + 1) * olora, o.prec, o.threads);
            for i in 0..t {
                oa[i * groups * olora + g * olora..i * groups * olora + (g + 1) * olora].copy_from_slice(&yg[i * olora..(i + 1) * olora]);
            }
        }
        let _ = end;
        Ok(lw.wo_b.matmul(&oa, t, o.prec, o.threads))
    }

    /// Feed the rows of a kv source layer to its compressor and write every group that became complete.
    fn compress_feed(&self, st: &mut SeqState, l: usize, xn: &[f32], pos: &[usize], o: &FwdOpts) -> Result<(), String> {
        let lw = &self.layers[l];
        let cw = lw.comp.as_ref().ok_or("kv source layer without compressor tensors")?;
        let (t, hd) = (pos.len(), self.head_dim());
        let r = self.ratio(l);
        let eps = self.cfg.rms_eps as f64;
        let rd = self.rope_dim();
        let inv = self.inv_freq(l);
        let kvp = cw.wkv.matmul(xn, t, Precision::Exact, o.threads);
        let c = st.comp[l].as_mut().unwrap();
        let mut new_lat: Vec<(usize, Vec<f32>)> = vec![];
        if r == 1 {
            for i in 0..t {
                if pos[i] == c.n + new_lat.len() {
                    let mut lat = vec![0f32; hd];
                    rmsnorm_row(&kvp[i * hd..(i + 1) * hd], &cw.norm, eps, &mut lat);
                    new_lat.push((pos[i], lat));
                }
            }
        } else {
            let sc = cw.wgate.as_ref().ok_or("ratio > 1 needs the compressor gate tensor")?.matmul(xn, t, Precision::Exact, o.threads);
            for i in 0..t {
                let mut row = Vec::with_capacity(2 * hd);
                row.extend_from_slice(&kvp[i * hd..(i + 1) * hd]);
                row.extend_from_slice(&sc[i * hd..(i + 1) * hd]);
                c.raw.push_at(pos[i], &row);
            }
            let mut g = c.n;
            while (g + 1) * r <= c.raw.end() {
                // softmax pooling over the r tokens of group g, per channel
                let mut lat_pre = vec![0f32; hd];
                for ch in 0..hd {
                    let mut m = f64::NEG_INFINITY;
                    for k in 0..r {
                        let row = c.raw.get(g * r + k).ok_or_else(|| format!("layer {l}: raw compressor row {} is missing", g * r + k))?;
                        m = m.max(row[hd + ch] as f64);
                    }
                    let (mut den, mut acc) = (0f64, 0f64);
                    for k in 0..r {
                        let row = c.raw.get(g * r + k).unwrap();
                        let e = (row[hd + ch] as f64 - m).exp();
                        den += e;
                        acc += e * row[ch] as f64;
                    }
                    lat_pre[ch] = (acc / den) as f32;
                }
                let mut lat = vec![0f32; hd];
                rmsnorm_row(&lat_pre, &cw.norm, eps, &mut lat);
                new_lat.push((g, lat));
                g += 1;
            }
        }
        // finished groups: indexer key from the latent BEFORE rotary, then rotate and store
        let idim = c.idim;
        for (_, lat) in new_lat {
            let g = c.n;
            let gp = g * r;
            if let Some(iw) = lw.idx.as_ref().filter(|iw| iw.wk.is_some()) {
                let kraw = iw.wk.as_ref().unwrap().matmul(&lat, 1, Precision::Exact, 1);
                let mut k = vec![0f32; idim];
                rmsnorm_row(&kraw, iw.k_norm.as_ref().unwrap(), eps, &mut k);
                rope_tail(&mut k, rd, gp, inv, false);
                c.idx.extend_from_slice(&k);
            } else {
                c.idx.extend(std::iter::repeat(0f32).take(idim));
            }
            let mut lr = lat;
            rope_tail(&mut lr, rd, gp, inv, false);
            c.lat.extend_from_slice(&lr);
            c.n += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, st: &SeqState, l: usize, xn: &[f32], qr: &[f32], pos: &[usize], shared: &mut Shared, o: &FwdOpts) -> Result<Vec<Vec<i32>>, String> {
        let lw = &self.layers[l];
        let iw = lw.idx.as_ref().ok_or("index source layer without indexer tensors")?;
        let (t, rd) = (pos.len(), self.rope_dim());
        let (nhi, di) = (self.cfg.indexer.head_count as usize, self.cfg.indexer.key_length as usize);
        let r = self.ratio(l);
        let end = pos[t - 1] + 1;
        let nk = end / r;
        let cl = shared.comp_layer.ok_or("indexer before any kv source layer")?;
        let c = st.comp[cl].as_ref().unwrap();
        if nk > c.n {
            return Err(format!("layer {l}: indexer needs {nk} keys but only {} exist", c.n));
        }
        if nk == 0 {
            return Ok(vec![vec![]; t]);
        }
        let inv = self.inv_freq(l);
        let mut q = iw.wq_b.matmul(qr, t, o.prec, o.threads);
        for i in 0..t {
            for hh in 0..nhi {
                rope_tail(&mut q[(i * nhi + hh) * di..(i * nhi + hh + 1) * di], rd, pos[i], inv, false);
            }
        }
        let wp = iw.proj.matmul(xn, t, Precision::Exact, 1);
        let wscale = (di as f64).powf(-0.5) * (nhi as f64).powf(-0.5);
        let topk = self.cfg.indexer.top_k as usize;
        let cand_src = self.cfg.indexer.candidate_source_layer as usize;
        let prev_cands = shared.candidates.as_ref();
        if cand_src < l && prev_cands.is_none() {
            return Err("candidate pool missing".into());
        }
        let (ctb, cbs) = (self.cfg.indexer.candidate_top_k_blocks as usize, self.cfg.indexer.candidate_block_size as usize);
        let exact = o.prec == Precision::Exact;
        let res: Vec<(Vec<i32>, Option<Vec<bool>>)> = par_map(t, o.threads, |i| {
            let clen = (pos[i] + 1) / r;
            let mut score = vec![f64::NEG_INFINITY; nk];
            for (n, sc) in score.iter_mut().enumerate().take(clen.min(nk)) {
                let key = &c.idx[n * di..(n + 1) * di];
                let mut s = 0f64;
                for hh in 0..nhi {
                    let qh = &q[(i * nhi + hh) * di..(i * nhi + hh + 1) * di];
                    let dd = if exact { crate::mat::dot_exact(qh, key) } else { crate::mat::dot_fast(qh, key) } as f64;
                    s += dd.max(0.0) * (wp[i * nhi + hh] as f64 * wscale);
                }
                *sc = s;
            }
            let mut cand = None;
            if l == cand_src {
                cand = Some(candidate_blocks(&score, clen, ctb, cbs));
            } else if cand_src < l {
                let m = &prev_cands.unwrap()[i];
                for (n, sc) in score.iter_mut().enumerate() {
                    if !m[n] {
                        *sc = f64::NEG_INFINITY;
                    }
                }
            }
            (topk_positions(&score, clen, topk), cand)
        });
        let mut out = vec![];
        let mut cands: Vec<Vec<bool>> = vec![];
        for (ids, cand) in res {
            out.push(ids);
            if let Some(cd) = cand {
                cands.push(cd);
            }
        }
        if l == cand_src {
            shared.candidates = Some(cands);
        }
        Ok(out)
    }
}

/// run `f(0..n)` on up to `threads` threads, results in order. Sequential for small n.
pub fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let th = threads.max(1).min(n / 4).max(1);
    if th == 1 {
        return (0..n).map(&f).collect();
    }
    let chunk = n.div_ceil(th);
    let mut parts: Vec<Vec<T>> = vec![];
    std::thread::scope(|sc| {
        let f = &f;
        let hs: Vec<_> = (0..th)
            .map(|c| {
                let (a, b) = (c * chunk, ((c + 1) * chunk).min(n));
                sc.spawn(move || (a..b).map(f).collect::<Vec<T>>())
            })
            .collect();
        for h in hs {
            parts.push(h.join().expect("worker thread"));
        }
    });
    parts.into_iter().flatten().collect()
}

/// tokens of rollback depth (and replay start margin) that stay available
pub const ROLLBACK_SLACK: usize = 256;

#[allow(dead_code)]
fn _unused(_: &LayerW) {}
