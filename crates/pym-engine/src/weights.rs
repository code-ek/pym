//! The model as read from GGUF: config (pym-gguf) plus every tensor of every layer as `Mat` or small f32 vectors.
//! Tensor names are the ones of the real AtomicChat file (see convert.rs for the mapping from the official names).

use crate::mat::Mat;
use pym_gguf::config::ModelConfig;
use pym_gguf::gguf::{GgufSet, TensorRef};
use pym_gguf::GgmlType;
use std::sync::Arc;

pub struct Hc {
    pub fnm: Mat, // [(2+hc)*hc rows][hc*D cols]
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
}

pub struct CompW {
    pub wkv: Mat,
    pub wgate: Option<Mat>,
    pub norm: Vec<f32>,
}

pub struct IdxW {
    pub wq_b: Mat,
    pub proj: Mat,
    pub wk: Option<Mat>,
    pub k_norm: Option<Vec<f32>>,
}

pub struct EngramW {
    pub kv: Mat,
    /// q_weight * k_weight, [hc][D]
    pub gate: Vec<f32>,
}

pub struct ExpertRefs {
    pub refs: [TensorRef; 3],
    pub types: [GgmlType; 3],
}

pub struct LayerW {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq_a: Mat,
    pub q_norm: Vec<f32>,
    pub wq_b: Mat,
    pub wkv: Mat,
    pub kv_norm: Vec<f32>,
    pub wo_a: Mat,
    pub wo_b: Mat,
    pub sinks: Vec<f32>,
    pub comp: Option<CompW>,
    pub idx: Option<IdxW>,
    pub hc_attn: Hc,
    pub hc_ffn: Hc,
    pub gate: Mat,
    pub gate_bias: Vec<f32>,
    pub shared: [Mat; 3], // gate, up, down
    pub exp_limit: f32,
    pub shared_limit: f32,
    pub experts: ExpertRefs,
    pub engram: Option<EngramW>,
}

pub struct EngramGlobal {
    pub table: Mat,
    pub layers: Vec<u32>,
    pub ngram: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub multipliers: Vec<i64>,
    pub offsets: Vec<i64>,
    pub primes: Vec<i64>,
    pub token_map: Vec<u32>,
    pub pad_id: u32,
}

pub struct Model {
    pub set: Arc<GgufSet>,
    pub cfg: ModelConfig,
    pub layers: Vec<LayerW>,
    pub embed: Mat,
    pub head: Mat,
    pub out_norm: Vec<f32>,
    pub engram: Option<EngramGlobal>,
    pub inv_freq_swa: Vec<f64>,
    pub inv_freq_comp: Vec<f64>,
    pub vocab: usize,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// matrices up to this many elements keep an f32 copy (speed for small models)
    pub cache_dense_max_elems: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { cache_dense_max_elems: 1 << 24 }
    }
}

fn vecf(set: &Arc<GgufSet>, name: &str) -> Result<Vec<f32>, String> {
    Mat::load(set, name).map(|m| m.to_f32())
}

fn mat(set: &Arc<GgufSet>, name: &str, o: &LoadOptions) -> Result<Mat, String> {
    let mut m = Mat::load(set, name)?;
    if m.rows * m.cols <= o.cache_dense_max_elems {
        m.cache_dense();
    }
    Ok(m)
}

impl Model {
    pub fn load(set: Arc<GgufSet>, o: &LoadOptions) -> Result<Model, String> {
        let cfg = ModelConfig::from_set(&set).map_err(|e| format!("config: {e}"))?;
        if cfg.moe.gating_func != 4 {
            return Err(format!("gating function id {} is not supported (only 4 = sqrt softplus)", cfg.moe.gating_func));
        }
        if let Some(r) = &cfg.expert_rot {
            if r.iter().any(|x| *x != 0) {
                return Err("dsx.expert_rot says the experts are Hadamard rotated, this engine does not undo a rotation".into());
            }
        }
        let nl = cfg.n_layers as usize;
        let hc = cfg.hyper.count as usize;
        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let t = |role: &str| format!("blk.{l}.{role}");
            let m = |role: &str| mat(&set, &t(role), o);
            let v = |role: &str| vecf(&set, &t(role));
            let hcw = |sub: &str| -> Result<Hc, String> {
                Ok(Hc { fnm: m(&format!("hc_{sub}_fn.weight"))?, base: v(&format!("hc_{sub}_base.weight"))?, scale: v(&format!("hc_{sub}_scale.weight"))? })
            };
            let ratio = cfg.compress_ratio(l as u32);
            let comp = if cfg.kv_source_layers.contains(&(l as u32)) {
                Some(CompW {
                    wkv: m("attn_compressor_kv.weight")?,
                    wgate: if ratio > 1 { Some(m("attn_compressor_gate.weight")?) } else { None },
                    norm: v("attn_compressor_norm.weight")?,
                })
            } else {
                None
            };
            let idx = if cfg.layer_has_indexer(l as u32) {
                let src = cfg.kv_source_layers.contains(&(l as u32));
                Some(IdxW {
                    wq_b: m("indexer.attn_q_b.weight")?,
                    proj: m("indexer.proj.weight")?,
                    wk: if src { Some(m("indexer.attn_k.weight")?) } else { None },
                    k_norm: if src { Some(v("indexer.k_norm.weight")?) } else { None },
                })
            } else {
                None
            };
            let engram = if set.tensor_ref(&t("engram_kv.weight")).is_some() {
                Some(EngramW { kv: m("engram_kv.weight")?, gate: v("engram_gate.weight")? })
            } else {
                None
            };
            let mut refs = vec![];
            let mut types = vec![];
            for role in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                let r = set.tensor_ref(&t(role)).ok_or_else(|| format!("{} missing", t(role)))?;
                types.push(set.info(r).ty);
                refs.push(r);
            }
            layers.push(LayerW {
                attn_norm: v("attn_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                wq_a: m("attn_q_a.weight")?,
                q_norm: v("attn_q_a_norm.weight")?,
                wq_b: m("attn_q_b.weight")?,
                wkv: m("attn_kv.weight")?,
                kv_norm: v("attn_kv_a_norm.weight")?,
                wo_a: m("attn_output_a.weight")?,
                wo_b: m("attn_output_b.weight")?,
                sinks: v("attn_sinks.weight")?,
                comp,
                idx,
                hc_attn: hcw("attn")?,
                hc_ffn: hcw("ffn")?,
                gate: m("ffn_gate_inp.weight")?,
                gate_bias: v("exp_probs_b.bias")?,
                shared: [m("ffn_gate_shexp.weight")?, m("ffn_up_shexp.weight")?, m("ffn_down_shexp.weight")?],
                exp_limit: cfg.moe.swiglu_clamp_exp[l],
                shared_limit: cfg.moe.swiglu_clamp_shexp[l],
                experts: ExpertRefs { refs: [refs[0], refs[1], refs[2]], types: [types[0], types[1], types[2]] },
                engram,
            });
        }
        let embed = mat(&set, "token_embd.weight", o)?;
        let head = mat(&set, "output.weight", o)?;
        let out_norm = vecf(&set, "output_norm.weight")?;
        let vocab = head.rows;

        let engram = if !cfg.ple.layers.is_empty() && set.tensor_ref("per_layer_token_embd.weight").is_some() {
            let md = set.metadata();
            let tm = md.array("deepseek41.engram.token_map").map_err(|e| format!("engram.token_map: {e}"))?;
            let token_map: Vec<u32> = tm.to_u64s().ok_or("engram.token_map is not an integer array")?.into_iter().map(|x| x as u32).collect();
            let ngram = cfg.ple.ngram_size as usize;
            let heads = cfg.ple.heads_per_ngram as usize;
            let cols = (ngram - 1) * heads;
            let nle = cfg.ple.layers.len();
            if cfg.ple.layer_multipliers.len() != nle * ngram || cfg.ple.head_offsets.len() != nle * cols || cfg.ple.head_vocab_sizes.len() != nle * cols {
                return Err("ple arrays do not match layers x ngram x heads".into());
            }
            Some(EngramGlobal {
                table: Mat::load(&set, "per_layer_token_embd.weight")?,
                layers: cfg.ple.layers.clone(),
                ngram,
                heads,
                head_dim: cfg.ple.embedding_length_per_layer_input as usize,
                multipliers: cfg.ple.layer_multipliers.iter().map(|x| *x as i64).collect(),
                offsets: cfg.ple.head_offsets.iter().map(|x| *x as i64).collect(),
                primes: cfg.ple.head_vocab_sizes.iter().map(|x| *x as i64).collect(),
                token_map,
                pad_id: cfg.engram.pad_token_id,
            })
        } else {
            None
        };
        let rd = cfg.rope.dim as usize;
        let inv_freq_swa = crate::ops::rope_inv_freq(rd, cfg.rope.freq_base as f64, 0.0, 1.0, 0.0, 0.0);
        let inv_freq_comp = crate::ops::rope_inv_freq(
            rd,
            cfg.rope.compress_freq_base as f64,
            cfg.rope.original_context as f64,
            cfg.rope.factor as f64,
            cfg.rope.beta_fast as f64,
            cfg.rope.beta_slow as f64,
        );
        let _ = hc;
        Ok(Model { set, cfg, layers, embed, head, out_norm, engram, inv_freq_swa, inv_freq_comp, vocab })
    }

    pub fn n_layers(&self) -> usize {
        self.cfg.n_layers as usize
    }
    pub fn hc(&self) -> usize {
        self.cfg.hyper.count as usize
    }
    pub fn dim(&self) -> usize {
        self.cfg.hidden as usize
    }
    pub fn head_dim(&self) -> usize {
        self.cfg.key_length as usize
    }
    pub fn rope_dim(&self) -> usize {
        self.cfg.rope.dim as usize
    }
    pub fn ratio(&self, l: usize) -> usize {
        self.cfg.compress_ratio(l as u32) as usize
    }
    pub fn is_kv_source(&self, l: usize) -> bool {
        self.cfg.kv_source_layers.contains(&(l as u32))
    }
    pub fn is_index_source(&self, l: usize) -> bool {
        self.cfg.indexer.source_layers.contains(&(l as u32))
    }
    pub fn inv_freq(&self, l: usize) -> &[f64] {
        if self.ratio(l) > 0 {
            &self.inv_freq_comp
        } else {
            &self.inv_freq_swa
        }
    }
    pub fn kv_source_list(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.cfg.kv_source_layers.iter().map(|x| *x as usize).collect();
        v.sort_unstable();
        v
    }
    pub fn tensor_bytes_loaded(&self) -> u64 {
        self.set.tensors().map(|(_, t)| t.n_bytes()).sum()
    }
}
