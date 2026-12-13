//! Routed expert compute behind one trait, so the forward pass does not care who runs the experts.
//!
//! - `ExactExperts`: dequantise the expert matrices to f32 (cached), f64 accumulation. The quality profile and the
//!   test oracle. Only for models whose experts fit in RAM as f32 (the toy), never for the 319 GB model.
//! - `LaneExperts`: the production CPU path, the pym-cpu thread team with quantised activations (Q8_0 or Q8_K, like
//!   llama.cpp). Experts are copied once into node local arenas. Needs hidden and inter to be multiples of 256, so the toy
//!   model is zero padded (exact: zero weights add nothing).
//! - `cuda` feature: `crate::cuda::CudaExperts` (compile-checked only on this Mac).

use crate::mat::dot_exact;
use crate::ops::swiglu;
use pym_cpu::gguf_adapter::format_from_ggml;
use pym_cpu::lane::{CpuLane, LaneConfig, Pick as LanePick, MAX_TOKENS};
use pym_cpu::numa::Topology;
use pym_cpu::quant::Format;
use pym_cpu::store::{ExpertSource, ExpertStore, Mat as CpuMat, Split};
use pym_gguf::gguf::GgufSet;
use pym_gguf::quant::dequantize;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub token: usize,
    pub expert: usize,
    /// routing weight (normalised and scaled), multiplies h BEFORE the down projection like the official code
    pub weight: f32,
}

pub trait ExpertCompute: Send {
    /// largest number of tokens one call may carry (the forward pass is chunked by the backend)
    fn max_tokens(&self) -> usize {
        usize::MAX
    }
    /// `x` is t rows of `hidden`. `out` (t rows) receives the sum of the weighted expert outputs per token.
    /// `per_pick`, when asked for, receives one weighted output vector per pick in pick order (dumps only).
    fn run(&mut self, layer: usize, x: &[f32], t: usize, picks: &[Pick], limit: f32, out: &mut [f32], per_pick: Option<&mut Vec<Vec<f32>>>) -> Result<(), String>;
    fn name(&self) -> &'static str;
}

// ---------------------------------------------------------------- exact f32

pub struct ExactExperts {
    set: Arc<GgufSet>,
    layers: Vec<crate::weights::ExpertRefs>,
    hidden: usize,
    inter: usize,
    cache: HashMap<(usize, usize), Arc<[Vec<f32>; 3]>>,
    pub max_cached: usize,
}

impl ExactExperts {
    pub fn new(model: &crate::weights::Model) -> ExactExperts {
        let layers = model
            .layers
            .iter()
            .map(|l| crate::weights::ExpertRefs { refs: l.experts.refs, types: l.experts.types })
            .collect();
        ExactExperts { set: model.set.clone(), layers, hidden: model.dim(), inter: model.cfg.moe.ffn_dim as usize, cache: HashMap::new(), max_cached: 4096 }
    }

    fn weights(&mut self, layer: usize, e: usize) -> Arc<[Vec<f32>; 3]> {
        if let Some(w) = self.cache.get(&(layer, e)) {
            return w.clone();
        }
        if self.cache.len() >= self.max_cached {
            self.cache.clear();
        }
        let lw = &self.layers[layer];
        let mut mats: Vec<Vec<f32>> = vec![];
        for m in 0..3 {
            let (rows, cols) = if m == 2 { (self.hidden, self.inter) } else { (self.inter, self.hidden) };
            let bytes = self.set.expert_data(lw.refs[m], e as u64).expect("expert data");
            let mut v = vec![0f32; rows * cols];
            dequantize(lw.types[m], bytes, &mut v).expect("dequantize expert");
            mats.push(v);
        }
        let w = Arc::new([mats.remove(0), mats.remove(0), mats.remove(0)]);
        self.cache.insert((layer, e), w.clone());
        w
    }
}

impl ExpertCompute for ExactExperts {
    fn name(&self) -> &'static str {
        "exact-f32"
    }
    fn run(&mut self, layer: usize, x: &[f32], t: usize, picks: &[Pick], limit: f32, out: &mut [f32], per_pick: Option<&mut Vec<Vec<f32>>>) -> Result<(), String> {
        let (d, f) = (self.hidden, self.inter);
        let mut acc = vec![0f64; t * d];
        let mut pp: Vec<Vec<f32>> = vec![];
        for p in picks {
            let w = self.weights(layer, p.expert);
            let xr = &x[p.token * d..(p.token + 1) * d];
            let mut h = vec![0f32; f];
            for j in 0..f {
                let g = dot_exact(&w[0][j * d..(j + 1) * d], xr);
                let u = dot_exact(&w[1][j * d..(j + 1) * d], xr);
                h[j] = p.weight * swiglu(g, u, limit);
            }
            let mut y = vec![0f32; d];
            for i in 0..d {
                y[i] = dot_exact(&w[2][i * f..(i + 1) * f], &h);
                acc[p.token * d + i] += y[i] as f64;
            }
            pp.push(y);
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            *o = *a as f32;
        }
        if let Some(dst) = per_pick {
            *dst = pp;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- pym-cpu lane

fn ceil256(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// pad rows and columns of one expert matrix with zero blocks
fn pad_matrix(bytes: &[u8], fmt: Format, rows: usize, cols: usize, rows_p: usize, cols_p: usize) -> Vec<u8> {
    let rb = fmt.row_bytes(cols);
    let rbp = fmt.row_bytes(cols_p);
    let mut out = vec![0u8; rows_p * rbp];
    for r in 0..rows {
        out[r * rbp..r * rbp + rb].copy_from_slice(&bytes[r * rb..(r + 1) * rb]);
    }
    out
}

/// Expert bytes in the layout the lane wants: owns padded copies when the dims are not multiples of 256.
struct PaddedSource {
    n_layers: usize,
    n_experts: usize,
    hidden_p: usize,
    inter_p: usize,
    fmts: Vec<[Format; 3]>,
    data: Vec<Vec<u8>>, // [(layer*ne + e)*3 + mat]
}

impl ExpertSource for PaddedSource {
    fn n_layers(&self) -> usize {
        self.n_layers
    }
    fn n_experts(&self) -> usize {
        self.n_experts
    }
    fn hidden(&self) -> usize {
        self.hidden_p
    }
    fn inter(&self) -> usize {
        self.inter_p
    }
    fn format(&self, layer: usize, mat: CpuMat) -> Format {
        self.fmts[layer][mat as usize]
    }
    fn tensor(&self, layer: usize, expert: usize, mat: CpuMat) -> &[u8] {
        &self.data[(layer * self.n_experts + expert) * 3 + mat as usize]
    }
}

pub struct LaneExperts {
    lane: CpuLane,
    hidden: usize,
    hidden_p: usize,
    n_layers: usize,
    next: usize,
    limit: f32,
    pub padded: bool,
}

pub struct LaneSettings {
    pub parts: usize,
    pub threads_per_part: usize,
    pub spin_iters: u32,
    pub pin: bool,
}

impl Default for LaneSettings {
    fn default() -> Self {
        LaneSettings { parts: 1, threads_per_part: 2, spin_iters: 2000, pin: false }
    }
}

impl LaneExperts {
    pub fn new(model: &crate::weights::Model, s: &LaneSettings) -> Result<LaneExperts, String> {
        let nl = model.n_layers();
        let ne = model.cfg.moe.n_experts as usize;
        let (hidden, inter) = (model.dim(), model.cfg.moe.ffn_dim as usize);
        let (hidden_p, inter_p) = (ceil256(hidden), ceil256(inter));
        let limits: Vec<f32> = model.layers.iter().map(|l| l.exp_limit).collect();
        if limits.iter().any(|v| *v != limits[0]) {
            return Err("the pym-cpu lane takes one swiglu limit for all layers, but this model has different ones".into());
        }
        let mut fmts = vec![];
        for l in &model.layers {
            let mut f = [Format::Mxfp4; 3];
            for m in 0..3 {
                f[m] = format_from_ggml(l.experts.types[m]).ok_or_else(|| format!("expert type {} has no CPU lane kernel", l.experts.types[m]))?;
            }
            fmts.push(f);
        }
        let padded = hidden_p != hidden || inter_p != inter;
        let mut data = Vec::with_capacity(nl * ne * 3);
        for (l, lw) in model.layers.iter().enumerate() {
            for e in 0..ne {
                for m in 0..3 {
                    let bytes = model.set.expert_data(lw.experts.refs[m], e as u64).map_err(|e| e.to_string())?;
                    let (rows, cols, rows_p, cols_p) = if m == 2 { (hidden, inter, hidden_p, inter_p) } else { (inter, hidden, inter_p, hidden_p) };
                    data.push(if padded { pad_matrix(bytes, fmts[l][m], rows, cols, rows_p, cols_p) } else { bytes.to_vec() });
                }
            }
        }
        let src = PaddedSource { n_layers: nl, n_experts: ne, hidden_p, inter_p, fmts, data };
        let topo = Topology::mock(1, s.threads_per_part * s.parts);
        let store = Arc::new(ExpertStore::build(&src, &topo, s.parts, Split::Rows));
        let k = model.cfg.moe.n_used as usize;
        let cfg = LaneConfig { threads_per_part: s.threads_per_part, spin_iters: s.spin_iters, pin: s.pin, max_picks: k * MAX_TOKENS, swiglu_limit: Some(limits[0]), force_scalar: false };
        let lane = CpuLane::new(store, &topo, cfg);
        Ok(LaneExperts { lane, hidden, hidden_p, n_layers: nl, next: 0, limit: limits[0], padded })
    }
}

impl ExpertCompute for LaneExperts {
    fn name(&self) -> &'static str {
        "pym-cpu-lane"
    }
    fn max_tokens(&self) -> usize {
        MAX_TOKENS
    }
    fn run(&mut self, layer: usize, x: &[f32], t: usize, picks: &[Pick], limit: f32, out: &mut [f32], _per_pick: Option<&mut Vec<Vec<f32>>>) -> Result<(), String> {
        if t > MAX_TOKENS {
            return Err(format!("the lane takes at most {MAX_TOKENS} tokens per job, got {t}"));
        }
        if limit != self.limit {
            return Err("swiglu limit differs from the one the lane was built with".into());
        }
        // the lane wants the layers in cyclic order: catch up with empty jobs if an earlier forward stopped half way
        let zeros = vec![0f32; self.hidden_p];
        while self.next != layer {
            let tk = self.lane.submit(self.next, 1, &zeros, &[]);
            let mut sink = vec![0f32; self.hidden_p];
            self.lane.wait(&tk, &mut sink);
            self.next = (self.next + 1) % self.n_layers;
        }
        let mut xp = vec![0f32; t * self.hidden_p];
        for i in 0..t {
            xp[i * self.hidden_p..i * self.hidden_p + self.hidden].copy_from_slice(&x[i * self.hidden..(i + 1) * self.hidden]);
        }
        let lp: Vec<LanePick> = picks.iter().map(|p| LanePick { expert: p.expert as u32, token: p.token as u16, weight: p.weight }).collect();
        let tk = self.lane.submit(layer, t, &xp, &lp);
        let mut o = vec![0f32; t * self.hidden_p];
        self.lane.wait(&tk, &mut o);
        self.next = (layer + 1) % self.n_layers;
        for i in 0..t {
            out[i * self.hidden..(i + 1) * self.hidden].copy_from_slice(&o[i * self.hidden_p..i * self.hidden_p + self.hidden]);
        }
        Ok(())
    }
}
