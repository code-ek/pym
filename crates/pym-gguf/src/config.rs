//! Typed model configuration read from GGUF metadata, and the per-layer tensor layout.
//!
//! Key names are the ones found in the AtomicChat / Unsloth DeepSeek-V4.1-Flash-1017 files
//! (architecture string `deepseek41`). Required keys fail loudly with their name, optional ones are `Option`.

use crate::error::{invalid, Error, Result};
use crate::gguf::{GgufSet, Metadata, TensorRef};
use crate::types::GgmlType;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct RopeConfig {
    pub scaling_type: String,
    pub factor: f32,
    pub original_context: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub freq_base: f32,
    /// Base used by the compressed-KV attention layers.
    pub compress_freq_base: f32,
    pub dim: u32,
}

#[derive(Clone, Debug)]
pub struct MoeConfig {
    pub n_experts: u32,
    pub n_used: u32,
    pub ffn_dim: u32,
    pub n_shared: u32,
    pub weights_scale: f32,
    pub weights_norm: bool,
    /// Gating function id as stored (4 = sqrt-softplus in this model family).
    pub gating_func: u32,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub hash_layer_count: u32,
}

#[derive(Clone, Debug)]
pub struct IndexerConfig {
    pub head_count: u32,
    pub key_length: u32,
    pub top_k: u32,
    pub source_layers: Vec<u32>,
    pub candidate_source_layer: u32,
    pub candidate_top_k_blocks: u32,
    pub candidate_block_size: u32,
}

#[derive(Clone, Debug)]
pub struct HyperConnConfig {
    pub count: u32,
    pub sinkhorn_iterations: u32,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub struct PleConfig {
    pub layers: Vec<u32>,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub embedding_length_per_layer_input: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct EngramConfig {
    pub vocab_size: u32,
    pub pad_token_id: u32,
    pub compressed_vocab_size: u32,
}

#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub block_size: u32,
    pub noise_token_id: u32,
    pub target_layers: Vec<u32>,
    pub markov_rank: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
}

#[derive(Clone, Debug)]
pub struct TokenizerMeta {
    pub model: String,
    pub pre: Option<String>,
    pub vocab_size: usize,
    pub bos: u32,
    pub eos: u32,
    pub pad: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub n_layers: u32,
    pub context_length: u64,
    pub hidden: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    /// Per-head key size (one shared K=V head of this width).
    pub key_length: u32,
    pub value_length: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub o_groups: u32,
    pub sliding_window: u32,
    pub rms_eps: f32,
    pub embedding_length_out: u32,
    pub rope: RopeConfig,
    pub moe: MoeConfig,
    /// One entry per layer plus the trailing entries for the extra (draft) layers: 0 = window only,
    /// otherwise the compression ratio of the long-range KV.
    pub compress_ratios: Vec<u32>,
    pub kv_source_layers: Vec<u32>,
    pub indexer: IndexerConfig,
    pub hyper: HyperConnConfig,
    pub ple: PleConfig,
    pub engram: EngramConfig,
    pub dspark: Option<DsparkConfig>,
    pub tokenizer: TokenizerMeta,
    /// `dsx.expert_rot`: per-layer Hadamard block size if the routed experts are stored in a rotated
    /// basis (xs-engine's convention). `None` means the key is absent, which xs-engine treats as "not rotated".
    pub expert_rot: Option<Vec<u32>>,
}

fn opt<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::MissingKey(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

impl ModelConfig {
    pub fn from_metadata(m: &Metadata) -> Result<ModelConfig> {
        let arch = m.str("general.architecture")?.to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let n_layers = m.u32(&k("block_count"))?;
        let rope = RopeConfig {
            scaling_type: m.str(&k("rope.scaling.type"))?.to_string(),
            factor: m.f32(&k("rope.scaling.factor"))?,
            original_context: m.u32(&k("rope.scaling.original_context_length"))?,
            beta_fast: m.f32(&k("rope.scaling.yarn_beta_fast"))?,
            beta_slow: m.f32(&k("rope.scaling.yarn_beta_slow"))?,
            freq_base: m.f32(&k("rope.freq_base"))?,
            compress_freq_base: m.f32(&k("attention.compress_rope_freq_base"))?,
            dim: m.u32(&k("rope.dimension_count"))?,
        };
        let moe = MoeConfig {
            n_experts: m.u32(&k("expert_count"))?,
            n_used: m.u32(&k("expert_used_count"))?,
            ffn_dim: m.u32(&k("expert_feed_forward_length"))?,
            n_shared: m.u32(&k("expert_shared_count"))?,
            weights_scale: m.f32(&k("expert_weights_scale"))?,
            weights_norm: m.bool(&k("expert_weights_norm"))?,
            gating_func: m.u32(&k("expert_gating_func"))?,
            swiglu_clamp_exp: m.f32_array(&k("swiglu_clamp_exp"))?,
            swiglu_clamp_shexp: m.f32_array(&k("swiglu_clamp_shexp"))?,
            hash_layer_count: m.u32(&k("hash_layer_count")).unwrap_or(0),
        };
        let indexer = IndexerConfig {
            head_count: m.u32(&k("attention.indexer.head_count"))?,
            key_length: m.u32(&k("attention.indexer.key_length"))?,
            top_k: m.u32(&k("attention.indexer.top_k"))?,
            source_layers: m.u32_array(&k("attention.indexer.source_layers"))?,
            candidate_source_layer: m.u32(&k("attention.indexer.candidate_source_layer"))?,
            candidate_top_k_blocks: m.u32(&k("attention.indexer.candidate_top_k_blocks"))?,
            candidate_block_size: m.u32(&k("attention.indexer.candidate_block_size"))?,
        };
        let hyper = HyperConnConfig {
            count: m.u32(&k("hyper_connection.count"))?,
            sinkhorn_iterations: m.u32(&k("hyper_connection.sinkhorn_iterations"))?,
            epsilon: m.f32(&k("hyper_connection.epsilon"))?,
        };
        let ple = PleConfig {
            layers: m.u32_array(&k("ple.layers"))?,
            ngram_size: m.u32(&k("ple.ngram_size"))?,
            heads_per_ngram: m.u32(&k("ple.heads_per_ngram"))?,
            embedding_length_per_layer_input: m.u32(&k("embedding_length_per_layer_input"))?,
            layer_multipliers: m.u64_array(&k("ple.layer_multipliers"))?,
            head_offsets: m.u64_array(&k("ple.head_offsets"))?,
            head_vocab_sizes: m.u64_array(&k("ple.head_vocab_sizes"))?,
        };
        let engram = EngramConfig {
            vocab_size: m.u32(&k("engram.vocab_size"))?,
            pad_token_id: m.u32(&k("engram.pad_token_id"))?,
            compressed_vocab_size: m.u32(&k("engram.compressed_vocab_size"))?,
        };
        let dspark = match opt(m.u32(&k("dspark.block_size")))? {
            None => None,
            Some(block_size) => Some(DsparkConfig {
                block_size,
                noise_token_id: m.u32(&k("dspark.noise_token_id"))?,
                target_layers: m.u32_array(&k("dspark.target_layers"))?,
                markov_rank: m.u32(&k("dspark.markov_rank"))?,
                expert_count: m.u32(&k("dspark.expert_count"))?,
                expert_used_count: m.u32(&k("dspark.expert_used_count"))?,
            }),
        };
        let tokens = m.array("tokenizer.ggml.tokens")?;
        let tokenizer = TokenizerMeta {
            model: m.str("tokenizer.ggml.model")?.to_string(),
            pre: m.str("tokenizer.ggml.pre").ok().map(str::to_string),
            vocab_size: tokens.len(),
            bos: m.u32("tokenizer.ggml.bos_token_id")?,
            eos: m.u32("tokenizer.ggml.eos_token_id")?,
            pad: opt(m.u32("tokenizer.ggml.padding_token_id"))?,
        };
        let expert_rot = opt(m.u32_array("dsx.expert_rot"))?;
        let cfg = ModelConfig {
            name: m.str("general.name").ok().map(str::to_string),
            file_type: opt(m.u32("general.file_type"))?,
            n_layers,
            context_length: m.u64(&k("context_length"))?,
            hidden: m.u32(&k("embedding_length"))?,
            n_heads: m.u32(&k("attention.head_count"))?,
            n_kv_heads: m.u32(&k("attention.head_count_kv"))?,
            key_length: m.u32(&k("attention.key_length"))?,
            value_length: m.u32(&k("attention.value_length"))?,
            q_lora_rank: m.u32(&k("attention.q_lora_rank"))?,
            o_lora_rank: m.u32(&k("attention.output_lora_rank"))?,
            o_groups: m.u32(&k("attention.output_group_count"))?,
            sliding_window: m.u32(&k("attention.sliding_window"))?,
            rms_eps: m.f32(&k("attention.layer_norm_rms_epsilon"))?,
            embedding_length_out: m.u32(&k("embedding_length_out"))?,
            rope,
            moe,
            compress_ratios: m.u32_array(&k("attention.compress_ratios"))?,
            kv_source_layers: m.u32_array(&k("attention.kv_source_layers"))?,
            indexer,
            hyper,
            ple,
            engram,
            dspark,
            tokenizer,
            expert_rot,
            arch,
        };
        cfg.check_sane()?;
        Ok(cfg)
    }

    pub fn from_set(set: &GgufSet) -> Result<ModelConfig> {
        Self::from_metadata(set.metadata())
    }

    fn check_sane(&self) -> Result<()> {
        if self.compress_ratios.len() < self.n_layers as usize {
            return invalid(format!("compress_ratios has {} entries for {} layers", self.compress_ratios.len(), self.n_layers));
        }
        if self.moe.swiglu_clamp_exp.len() != self.n_layers as usize {
            return invalid("swiglu_clamp_exp must have one entry per layer");
        }
        if self.moe.n_used > self.moe.n_experts {
            return invalid("expert_used_count is larger than expert_count");
        }
        if let Some(r) = &self.expert_rot {
            if r.len() != self.n_layers as usize {
                return invalid(format!("dsx.expert_rot has {} entries for {} layers", r.len(), self.n_layers));
            }
        }
        Ok(())
    }

    /// Compression ratio of layer `l` (0 means sliding window only).
    pub fn compress_ratio(&self, layer: u32) -> u32 {
        self.compress_ratios.get(layer as usize).copied().unwrap_or(0)
    }

    /// Does layer `l` carry its own indexer tensors in the files?
    pub fn layer_has_indexer(&self, layer: u32) -> bool {
        self.indexer.source_layers.contains(&layer)
    }

    /// The answer to the open question about the Hadamard rotation flag, as a sentence.
    pub fn expert_rot_verdict(&self) -> String {
        match &self.expert_rot {
            None => "dsx.expert_rot key is ABSENT: xs-engine would treat every layer as not rotated. \
                     Only a numeric test against the reference can prove the weights are unrotated."
                .to_string(),
            Some(v) if v.iter().all(|x| *x == 0) => "dsx.expert_rot present and all zero: no layer is rotated.".to_string(),
            Some(v) => {
                let on: Vec<usize> = v.iter().enumerate().filter(|(_, x)| **x != 0).map(|(i, _)| i).collect();
                format!("dsx.expert_rot present: layers {:?} are stored in a rotated basis (block size {}).", on, v[on[0]])
            }
        }
    }
}

// ---------------------------------------------------------------- layout

/// Tensors of one transformer layer, keyed by role (`ffn_gate_exps.weight`, `attn_q_a.weight`, ...).
#[derive(Clone, Debug, Default)]
pub struct LayerLayout {
    pub layer: u32,
    pub tensors: BTreeMap<String, TensorRef>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertTypes {
    pub gate: GgmlType,
    pub up: GgmlType,
    pub down: GgmlType,
}

/// All tensors of the model grouped by layer.
#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<LayerLayout>,
    /// Tensors that are not in a layer (`token_embd.weight`, `output.weight`, the Engram table, ...).
    pub global: BTreeMap<String, TensorRef>,
}

impl Layout {
    pub fn build(set: &GgufSet, cfg: &ModelConfig) -> Layout {
        let mut layers: Vec<LayerLayout> = (0..cfg.n_layers).map(|l| LayerLayout { layer: l, ..Default::default() }).collect();
        let mut global = BTreeMap::new();
        for (r, t) in set.tensors() {
            match t.layer_and_role() {
                (Some(l), role) if (l as usize) < layers.len() => {
                    layers[l as usize].tensors.insert(role.to_string(), r);
                }
                _ => {
                    global.insert(t.name.clone(), r);
                }
            }
        }
        Layout { layers, global }
    }

    pub fn expert_types(&self, set: &GgufSet, layer: u32) -> Option<ExpertTypes> {
        let l = self.layers.get(layer as usize)?;
        let ty = |role: &str| l.tensors.get(role).map(|r| set.info(*r).ty);
        Some(ExpertTypes { gate: ty("ffn_gate_exps.weight")?, up: ty("ffn_up_exps.weight")?, down: ty("ffn_down_exps.weight")? })
    }

    /// Check the files against the geometry in the config. Returns every problem found (empty = good).
    /// Tensors that live in a missing shard are reported as missing, which is expected when only some shards are present.
    pub fn validate(&self, set: &GgufSet, cfg: &ModelConfig) -> Vec<String> {
        let mut problems = vec![];
        let h = cfg.hidden as u64;
        let ne = cfg.moe.n_experts as u64;
        let ff = cfg.moe.ffn_dim as u64;
        let expect = |l: &LayerLayout, role: &str, dims: &[u64], problems: &mut Vec<String>| match l.tensors.get(role) {
            None => problems.push(format!("blk.{}.{role} is missing", l.layer)),
            Some(r) => {
                let t = set.info(*r);
                if t.dims != dims {
                    problems.push(format!("blk.{}.{role} has dims {:?}, expected {:?}", l.layer, t.dims, dims));
                }
            }
        };
        for l in &self.layers {
            expect(l, "ffn_gate_exps.weight", &[h, ff, ne], &mut problems);
            expect(l, "ffn_up_exps.weight", &[h, ff, ne], &mut problems);
            expect(l, "ffn_down_exps.weight", &[ff, h, ne], &mut problems);
            expect(l, "ffn_gate_inp.weight", &[h, ne], &mut problems);
            expect(l, "ffn_gate_shexp.weight", &[h, ff], &mut problems);
            expect(l, "ffn_up_shexp.weight", &[h, ff], &mut problems);
            expect(l, "ffn_down_shexp.weight", &[ff, h], &mut problems);
            expect(l, "attn_norm.weight", &[h], &mut problems);
            expect(l, "ffn_norm.weight", &[h], &mut problems);
            expect(l, "attn_q_a.weight", &[h, cfg.q_lora_rank as u64], &mut problems);
            expect(l, "attn_kv.weight", &[h, cfg.key_length as u64], &mut problems);
            if cfg.kv_source_layers.contains(&l.layer) {
                expect(l, "attn_compressor_kv.weight", &[h, cfg.key_length as u64], &mut problems);
            }
        }
        for g in ["token_embd.weight", "output.weight", "output_norm.weight"] {
            if !self.global.contains_key(g) {
                problems.push(format!("{g} is missing"));
            }
        }
        problems
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufFile, OpenOptions};
    use std::path::PathBuf;

    pub fn real(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/real").join(name)
    }

    fn real_set() -> GgufSet {
        let names = ["shard1", "shard2", "shard4", "shard5", "shard6", "shard7", "shard8", "engram"];
        let paths: Vec<PathBuf> = names.iter().map(|n| real(&format!("{n}.head.gguf"))).collect();
        GgufSet::open_paths(&paths, OpenOptions { allow_truncated: true }).unwrap()
    }

    #[test]
    fn reads_real_deepseek_v41_config() {
        let set = real_set();
        let cfg = ModelConfig::from_set(&set).unwrap();
        assert_eq!(cfg.arch, "deepseek41");
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.hidden, 5120);
        assert_eq!(cfg.n_heads, 64);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.key_length, 512);
        assert_eq!(cfg.moe.n_experts, 384);
        assert_eq!(cfg.moe.n_used, 6);
        assert_eq!(cfg.moe.ffn_dim, 2304);
        assert_eq!(cfg.sliding_window, 128);
        assert_eq!(cfg.q_lora_rank, 1280);
        assert_eq!(cfg.compress_ratios.len(), 43);
        assert_eq!(&cfg.compress_ratios[..4], &[0, 0, 2, 2]);
        assert_eq!(cfg.tokenizer.vocab_size, 129280);
        assert_eq!(cfg.tokenizer.bos, 0);
        assert_eq!(cfg.tokenizer.eos, 1);
        assert_eq!(cfg.tokenizer.pre.as_deref(), Some("joyai-llm"));
        assert_eq!(cfg.hyper.count, 4);
        assert_eq!(cfg.dspark.as_ref().unwrap().block_size, 5);
        assert_eq!(cfg.indexer.source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(cfg.moe.hash_layer_count, 0);
        // the open question from the architect REPORT: the key is not in our files
        assert!(cfg.expert_rot.is_none());
        assert!(cfg.expert_rot_verdict().contains("ABSENT"));
        assert_eq!(set.missing_shards, vec![3]);
    }

    #[test]
    fn real_layout_matches_geometry_and_expert_types() {
        let set = real_set();
        let cfg = ModelConfig::from_set(&set).unwrap();
        let lay = Layout::build(&set, &cfg);
        let problems = lay.validate(&set, &cfg);
        assert!(problems.is_empty(), "{problems:#?}");
        assert_eq!(set.n_tensors(), 1043, "1042 in shards 2,4-8 plus the Engram table, which the files' own split.tensors.count of 1043 also expects");
        // per layer expert types found in the real headers
        let t = |l| lay.expert_types(&set, l).unwrap();
        assert_eq!((t(0).gate, t(0).up, t(0).down), (GgmlType::Iq2Xs, GgmlType::Iq2Xs, GgmlType::Mxfp4));
        assert_eq!((t(2).gate, t(2).down), (GgmlType::Iq2Xxs, GgmlType::Iq2Xxs));
        assert_eq!(t(5).down, GgmlType::Iq3Xxs);
        assert_eq!((t(15).gate, t(15).down), (GgmlType::Iq2S, GgmlType::Mxfp4));
        assert_eq!((t(20).gate, t(20).down), (GgmlType::Iq2S, GgmlType::Iq3S));
        assert_eq!((t(25).gate, t(25).down), (GgmlType::Iq3Xxs, GgmlType::Iq3S));
        assert_eq!((t(39).gate, t(39).down), (GgmlType::Iq3Xxs, GgmlType::Iq3Xxs));
        // every type in the files has a reference kernel
        for (_, ti) in set.tensors() {
            assert!(ti.ty.is_supported(), "{} has unsupported type {}", ti.name, ti.ty);
        }
        // the Engram table is IQ4_NL and sits in its own file
        let e = set.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(e.ty, GgmlType::Iq4Nl);
        assert_eq!(e.dims, vec![256, 768_022_850]);
    }

    #[test]
    fn total_bytes_match_published_model_size() {
        let set = real_set();
        let total: u64 = set.tensors().map(|(_, t)| t.n_bytes()).sum();
        // ENGINE_STATE says 319.2 GB for 48,795 tensors including shard 3 which is replaced by the Engram file
        let gb = total as f64 / 1e9;
        assert!(gb > 300.0 && gb < 330.0, "{gb} GB");
    }

    #[test]
    fn single_header_file_opens() {
        let f = GgufFile::open_with(real("shard4.head.gguf"), OpenOptions { allow_truncated: true }).unwrap();
        assert_eq!(f.header.tensors.len(), 299);
        assert!(f.tensor("token_embd.weight").is_some());
        // the data is not there, and asking for it is an error, not UB
        assert!(f.tensor_data(f.tensor("token_embd.weight").unwrap()).is_err());
    }
}
