//! Toy checkpoint (official HF style safetensors, written by the reference agent) to a GGUF file with the SAME tensor names
//! and layout conventions as the real AtomicChat file (`blk.N.attn_q_a.weight`, `ffn_gate_exps`, `hc_attn_fn`, ...).
//!
//! Conversion is lossless on purpose:
//! - fp4 experts (e2m1 plus e8m0 per 32) become MXFP4 blocks (same numbers, ggml nibble order),
//! - fp8 dense weights become F32 (exact) or, with `DenseType::Q8_0`, Q8_0 (lossy, tests the generic quant path),
//! - bf16 tensors that the real file also keeps in bf16 stay BF16, norms and the router become F32 like in the real file.
//! Not converted: the DSpark stages (`mtp.*`) and the vision tower, because the real GGUF does not carry them either
//! (no `blk.40+` tensors in the 8 real headers.

use crate::fmt::{self, StSet};
use pym_gguf::gguf::{Array, Builder, Value};
use pym_gguf::quant::f32_to_f16;
use pym_gguf::GgmlType;
use serde_json::Value as J;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseType {
    F32,
    Q8_0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertType {
    /// same numbers as the official fp4 checkpoint (4.25 bits per weight), lossless
    Mxfp4,
    /// a HIGHER bit stand in (8.5 bits per weight) to show that another quant type drops in without code changes
    Q8_0,
}

#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub dense: DenseType,
    pub experts: ExpertType,
    /// folder with out_primes.bin, out_offsets.bin, out_multipliers.bin (reference/fixtures/toy/raw/toy_engram_layout)
    pub layout_dir: Option<PathBuf>,
    pub context_length: u64,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions { dense: DenseType::F32, experts: ExpertType::Mxfp4, layout_dir: None, context_length: 16384 }
    }
}

/// toy geometry read from the checkpoint's config.json (official key names)
#[derive(Clone, Debug)]
pub struct ToyCfg {
    pub j: J,
}

impl ToyCfg {
    pub fn load(path: &Path) -> Result<ToyCfg, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(ToyCfg { j: serde_json::from_str(&s).map_err(|e| e.to_string())? })
    }
    pub fn u(&self, k: &str) -> usize {
        self.j[k].as_u64().unwrap_or_else(|| panic!("config key {k}")) as usize
    }
    pub fn f(&self, k: &str) -> f64 {
        self.j[k].as_f64().unwrap_or_else(|| panic!("config key {k}"))
    }
    pub fn list(&self, k: &str) -> Vec<usize> {
        self.j[k].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------- byte level helpers

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Q8_0 blocks (f16 scale plus 32 i8) of a row-major matrix whose rows are multiples of 32
pub fn q8_0_bytes(x: &[f32]) -> Vec<u8> {
    assert!(x.len() % 32 == 0);
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend(f32_to_f16(d).to_le_bytes());
        for v in blk {
            out.push((v * id).round() as i8 as u8);
        }
    }
    out
}

/// ggml MXFP4: 17 bytes per 32 values, e8m0 byte first, then 16 bytes where byte j holds value j (low) and value j+16 (high).
/// `nib` are the official nibbles (row major, o*i), `scales` the official e8m0 bytes (o*i/32).
pub fn mxfp4_bytes(nib: &[u8], scales: &[u8]) -> Vec<u8> {
    assert!(nib.len() % 32 == 0 && scales.len() == nib.len() / 32);
    let mut out = Vec::with_capacity(scales.len() * 17);
    for (b, blk) in nib.chunks_exact(32).enumerate() {
        out.push(scales[b]);
        for j in 0..16 {
            out.push(blk[j] | (blk[j + 16] << 4));
        }
    }
    out
}

// ---------------------------------------------------------------- toy tokenizer

/// GPT-2 style byte to printable unicode map
fn bytes_to_unicode() -> Vec<char> {
    let mut keep: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut map = vec!['\0'; 256];
    for b in &keep {
        map[*b as usize] = char::from_u32(*b).unwrap();
    }
    let mut n = 0;
    for b in 0..256u32 {
        if !keep.contains(&b) {
            map[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    keep.clear();
    map
}

/// 512 tokens: bos, eos, pad, the 256 byte tokens, the chat markers, then filler. No merges (every token is one byte).
pub fn toy_vocab(n: usize) -> (Vec<String>, Vec<i32>) {
    let mut toks: Vec<String> = vec![pym_gguf::chat::BOS.into(), pym_gguf::chat::EOS.into(), "<｜pad｜>".into()];
    let mut types = vec![3, 3, 3];
    for c in bytes_to_unicode() {
        toks.push(c.to_string());
        types.push(1);
    }
    for s in [
        pym_gguf::chat::THINK_START,
        pym_gguf::chat::THINK_END,
        pym_gguf::chat::USER,
        pym_gguf::chat::ASSISTANT,
        pym_gguf::chat::SYSTEM,
        pym_gguf::chat::LATEST_REMINDER,
        pym_gguf::chat::IMAGE,
    ] {
        toks.push(s.into());
        types.push(3);
    }
    let mut i = 0;
    while toks.len() < n {
        toks.push(format!("<unused_{i}>"));
        types.push(1);
        i += 1;
    }
    toks.truncate(n);
    types.truncate(n);
    (toks, types)
}

fn read_i64s(p: &Path) -> Result<Vec<i64>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

// ---------------------------------------------------------------- the converter

pub struct Converted {
    pub bytes: Vec<u8>,
    pub n_tensors: usize,
}

fn tname(l: usize, role: &str) -> String {
    format!("blk.{l}.{role}")
}

/// Convert the toy checkpoint folder into GGUF bytes.
pub fn convert_toy(ckpt_dir: &Path, opts: &ConvertOptions) -> Result<Converted, String> {
    let st = StSet::open_dir(ckpt_dir)?;
    let cfg = ToyCfg::load(&ckpt_dir.join("config.json"))?;
    let (nl, d, hd, nh) = (cfg.u("n_layers"), cfg.u("dim"), cfg.u("head_dim"), cfg.u("n_heads"));
    let (ne, ff, vocab) = (cfg.u("n_routed_experts"), cfg.u("moe_inter_dim"), cfg.u("vocab_size"));
    let hc = cfg.u("hc_mult");
    let ratios = cfg.list("compress_ratios");
    let kv_src = cfg.list("kv_source_layers");
    let idx_src = cfg.list("index_source_layers");
    let eng_layers = cfg.list("engram_layer_ids");
    let o_groups = cfg.u("o_groups");
    let o_lora = cfg.u("o_lora_rank");
    let u = |x: usize| x as u64;

    let mut b = Builder::new();
    let mut count = 0usize;
    macro_rules! add {
        ($name:expr, $dims:expr, $ty:expr, $data:expr) => {{
            b = std::mem::take(&mut b).tensor(&$name, &$dims, $ty, $data);
            count += 1;
        }};
    }
    // dense fp8 matrix [o, i] -> dims [i, o]
    let dense = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> { st.fp8_block(name) };
    let put_dense = |b: &mut Builder, count: &mut usize, tn: String, src: &str, q8: bool| -> Result<(), String> {
        let (shape, v) = dense(src)?;
        let (o, i) = (shape[0], shape[1]);
        let (ty, data) = if q8 && opts.dense == DenseType::Q8_0 && i % 32 == 0 { (GgmlType::Q8_0, q8_0_bytes(&v)) } else { (GgmlType::F32, f32_bytes(&v)) };
        *b = std::mem::take(b).tensor(&tn, &[u(i), u(o)], ty, data);
        *count += 1;
        Ok(())
    };
    let put_f32 = |b: &mut Builder, count: &mut usize, tn: String, src: &str, dims: Vec<u64>| -> Result<(), String> {
        let (_, v) = st.f32s(src)?;
        *b = std::mem::take(b).tensor(&tn, &dims, GgmlType::F32, f32_bytes(&v));
        *count += 1;
        Ok(())
    };
    let put_bf16 = |b: &mut Builder, count: &mut usize, tn: String, src: &str, dims: Vec<u64>| -> Result<(), String> {
        let (_, v) = st.bf16_bits(src)?;
        *b = std::mem::take(b).tensor(&tn, &dims, GgmlType::Bf16, bf16_bytes(&v));
        *count += 1;
        Ok(())
    };

    // global tensors
    {
        let (shape, v) = st.f32s("embed.weight")?;
        let (ty, data) = if opts.dense == DenseType::Q8_0 { (GgmlType::Q8_0, q8_0_bytes(&v)) } else { (GgmlType::F32, f32_bytes(&v)) };
        add!("token_embd.weight".to_string(), [u(shape[1]), u(shape[0])], ty, data);
        put_bf16(&mut b, &mut count, "output.weight".into(), "head.weight", vec![u(d), u(vocab)])?;
        put_f32(&mut b, &mut count, "output_norm.weight".into(), "norm.weight", vec![u(d)])?;
    }

    let mut eng_rows: Vec<f32> = vec![];
    let mut eng_row_counts: Vec<usize> = vec![];
    for l in 0..nl {
        let a = format!("layers.{l}.attn");
        let p = format!("layers.{l}");
        put_dense(&mut b, &mut count, tname(l, "attn_q_a.weight"), &format!("{a}.wq_a.weight"), true)?;
        put_f32(&mut b, &mut count, tname(l, "attn_q_a_norm.weight"), &format!("{a}.q_norm.weight"), vec![u(cfg.u("q_lora_rank"))])?;
        put_dense(&mut b, &mut count, tname(l, "attn_q_b.weight"), &format!("{a}.wq_b.weight"), true)?;
        put_dense(&mut b, &mut count, tname(l, "attn_kv.weight"), &format!("{a}.wkv.weight"), true)?;
        put_f32(&mut b, &mut count, tname(l, "attn_kv_a_norm.weight"), &format!("{a}.kv_norm.weight"), vec![u(hd)])?;
        put_dense(&mut b, &mut count, tname(l, "attn_output_a.weight"), &format!("{a}.wo_a.weight"), true)?;
        put_dense(&mut b, &mut count, tname(l, "attn_output_b.weight"), &format!("{a}.wo_b.weight"), true)?;
        put_f32(&mut b, &mut count, tname(l, "attn_sinks.weight"), &format!("{a}.attn_sink"), vec![u(nh)])?;
        put_f32(&mut b, &mut count, tname(l, "attn_norm.weight"), &format!("{p}.attn_norm.weight"), vec![u(d)])?;
        put_f32(&mut b, &mut count, tname(l, "ffn_norm.weight"), &format!("{p}.ffn_norm.weight"), vec![u(d)])?;
        if kv_src.contains(&l) {
            put_bf16(&mut b, &mut count, tname(l, "attn_compressor_kv.weight"), &format!("{a}.compressor.wkv.weight"), vec![u(d), u(hd)])?;
            put_f32(&mut b, &mut count, tname(l, "attn_compressor_norm.weight"), &format!("{a}.compressor.norm.weight"), vec![u(hd)])?;
            if ratios[l] > 1 {
                put_bf16(&mut b, &mut count, tname(l, "attn_compressor_gate.weight"), &format!("{a}.compressor.wgate.weight"), vec![u(d), u(hd)])?;
            }
        }
        if idx_src.contains(&l) {
            let q = format!("{a}.indexer.wq_b.weight");
            put_dense(&mut b, &mut count, tname(l, "indexer.attn_q_b.weight"), &q, false)?;
            put_bf16(&mut b, &mut count, tname(l, "indexer.proj.weight"), &format!("{a}.indexer.weights_proj.weight"), vec![u(d), u(cfg.u("index_n_heads"))])?;
            if kv_src.contains(&l) {
                put_bf16(&mut b, &mut count, tname(l, "indexer.attn_k.weight"), &format!("{a}.indexer.wk.weight"), vec![u(hd), u(cfg.u("index_head_dim"))])?;
                put_f32(&mut b, &mut count, tname(l, "indexer.k_norm.weight"), &format!("{a}.indexer.k_norm.weight"), vec![u(cfg.u("index_head_dim"))])?;
            }
        }
        // hyper connections
        for sub in ["attn", "ffn"] {
            put_f32(&mut b, &mut count, tname(l, &format!("hc_{sub}_fn.weight")), &format!("{p}.hc_{sub}_fn"), vec![u(hc * d), u((2 + hc) * hc)])?;
            put_f32(&mut b, &mut count, tname(l, &format!("hc_{sub}_base.weight")), &format!("{p}.hc_{sub}_base"), vec![u((2 + hc) * hc)])?;
            put_f32(&mut b, &mut count, tname(l, &format!("hc_{sub}_scale.weight")), &format!("{p}.hc_{sub}_scale"), vec![3])?;
        }
        // router
        put_f32(&mut b, &mut count, tname(l, "ffn_gate_inp.weight"), &format!("{p}.ffn.gate.weight"), vec![u(d), u(ne)])?;
        put_f32(&mut b, &mut count, tname(l, "exp_probs_b.bias"), &format!("{p}.ffn.gate.bias"), vec![u(ne)])?;
        if st.has(&format!("{p}.ffn.gate.bias_vl")) {
            put_f32(&mut b, &mut count, tname(l, "exp_probs_b_vl.bias"), &format!("{p}.ffn.gate.bias_vl"), vec![u(ne)])?;
        }
        // routed experts: gate = w1, up = w3, down = w2, stacked [in, out, n_experts]
        for (role, w, in_dim, out_dim) in [("ffn_gate_exps", "w1", d, ff), ("ffn_up_exps", "w3", d, ff), ("ffn_down_exps", "w2", ff, d)] {
            let mut data = vec![];
            for e in 0..ne {
                let (o, i, nib, sc) = st.fp4(&format!("{p}.ffn.experts.{e}.{w}.weight"))?;
                if (o, i) != (out_dim, in_dim) {
                    return Err(format!("{p} expert {e} {w}: shape {o}x{i}, expected {out_dim}x{in_dim}"));
                }
                match opts.experts {
                    ExpertType::Mxfp4 => data.extend(mxfp4_bytes(&nib, &sc)),
                    ExpertType::Q8_0 => {
                        let v: Vec<f32> = (0..nib.len()).map(|k| fmt::FP4_VALUES[nib[k] as usize] * fmt::e8m0_value(sc[k / 32])).collect();
                        data.extend(q8_0_bytes(&v));
                    }
                }
            }
            let ety = if opts.experts == ExpertType::Q8_0 { GgmlType::Q8_0 } else { GgmlType::Mxfp4 };
            add!(tname(l, &format!("{role}.weight")), [u(in_dim), u(out_dim), u(ne)], ety, data);
        }
        for (role, w) in [("ffn_gate_shexp", "w1"), ("ffn_up_shexp", "w3"), ("ffn_down_shexp", "w2")] {
            put_dense(&mut b, &mut count, tname(l, &format!("{role}.weight")), &format!("{p}.ffn.shared_experts.{w}.weight"), true)?;
        }
        // engram
        if eng_layers.contains(&l) {
            let e = format!("{p}.engram");
            let (shape, rows) = st.fp8_rows(&format!("{e}.embed.weight"))?;
            eng_row_counts.push(shape[0]);
            eng_rows.extend(rows);
            let (s2, wkv) = st.fp8_block(&format!("{e}.wkv.weight"))?;
            add!(tname(l, "engram_kv.weight"), [u(s2[1]), u(s2[0])], GgmlType::F32, f32_bytes(&wkv));
            let (_, q) = st.f32s(&format!("{e}.q_weight"))?;
            let (_, k) = st.f32s(&format!("{e}.k_weight"))?;
            let g: Vec<f32> = q.iter().zip(&k).map(|(a, b)| a * b).collect();
            add!(tname(l, "engram_gate.weight"), [u(d), u(hc)], GgmlType::F32, f32_bytes(&g));
        }
    }
    let head_dim_e = cfg.u("engram_head_dim");
    let total_rows: usize = eng_row_counts.iter().sum();
    if !eng_layers.is_empty() {
        add!("per_layer_token_embd.weight".to_string(), [u(head_dim_e), u(total_rows)], GgmlType::F32, f32_bytes(&eng_rows));
    }

    // ---------------- metadata
    let a = "deepseek41";
    let k = |s: &str| format!("{a}.{s}");
    let mut kv: Vec<(String, Value)> = vec![];
    let mut s = |key: &str, v: Value| kv.push((key.to_string(), v));
    s("general.architecture", Value::Str(a.into()));
    s("general.name", Value::Str(format!("pym-toy-{}", cfg.j["name"].as_str().unwrap_or("toy"))));
    s("general.file_type", Value::U32(0));
    s(&k("block_count"), Value::U32(nl as u32));
    s(&k("context_length"), Value::U64(opts.context_length));
    s(&k("embedding_length"), Value::U32(d as u32));
    s(&k("attention.head_count"), Value::U32(nh as u32));
    s(&k("attention.head_count_kv"), Value::U32(1));
    s(&k("rope.scaling.type"), Value::Str("yarn".into()));
    s(&k("rope.scaling.factor"), Value::F32(cfg.f("rope_factor") as f32));
    s(&k("rope.scaling.original_context_length"), Value::U32(cfg.u("original_seq_len") as u32));
    s(&k("rope.scaling.yarn_beta_fast"), Value::F32(cfg.f("beta_fast") as f32));
    s(&k("rope.scaling.yarn_beta_slow"), Value::F32(cfg.f("beta_slow") as f32));
    s(&k("rope.freq_base"), Value::F32(cfg.f("rope_theta") as f32));
    s(&k("attention.layer_norm_rms_epsilon"), Value::F32(cfg.f("norm_eps") as f32));
    s(&k("expert_count"), Value::U32(ne as u32));
    s(&k("expert_used_count"), Value::U32(cfg.u("n_activated_experts") as u32));
    s(&k("expert_gating_func"), Value::U32(4));
    s(&k("attention.key_length"), Value::U32(hd as u32));
    s(&k("attention.value_length"), Value::U32(hd as u32));
    s(&k("rope.dimension_count"), Value::U32(cfg.u("rope_head_dim") as u32));
    s(&k("attention.q_lora_rank"), Value::U32(cfg.u("q_lora_rank") as u32));
    s(&k("attention.sliding_window"), Value::U32(cfg.u("window_size") as u32));
    s(&k("expert_feed_forward_length"), Value::U32(ff as u32));
    s(&k("expert_shared_count"), Value::U32(cfg.u("n_shared_experts") as u32));
    s(&k("expert_weights_scale"), Value::F32(cfg.f("route_scale") as f32));
    s(&k("expert_weights_norm"), Value::Bool(cfg.j["norm_topk_prob"].as_bool().unwrap_or(true)));
    let lim = cfg.f("swiglu_limit") as f32;
    s(&k("swiglu_clamp_exp"), Value::Array(Array::F32(vec![lim; nl])));
    s(&k("swiglu_clamp_shexp"), Value::Array(Array::F32(vec![lim; nl])));
    s(&k("attention.indexer.head_count"), Value::U32(cfg.u("index_n_heads") as u32));
    s(&k("attention.indexer.key_length"), Value::U32(cfg.u("index_head_dim") as u32));
    s(&k("attention.indexer.top_k"), Value::U32(cfg.u("index_topk") as u32));
    s(&k("attention.output_group_count"), Value::U32(o_groups as u32));
    s(&k("attention.output_lora_rank"), Value::U32(o_lora as u32));
    s(&k("attention.compress_ratios"), Value::Array(Array::I32(ratios.iter().map(|x| *x as i32).collect())));
    s(&k("attention.compress_rope_freq_base"), Value::F32(cfg.f("compress_rope_theta") as f32));
    s(&k("hyper_connection.count"), Value::U32(hc as u32));
    s(&k("hyper_connection.sinkhorn_iterations"), Value::U32(cfg.u("hc_sinkhorn_iters") as u32));
    s(&k("hyper_connection.epsilon"), Value::F32(cfg.f("hc_eps") as f32));
    s(&k("embedding_length_out"), Value::U32((hc * d) as u32));
    s(&k("attention.kv_source_layers"), Value::Array(Array::U32(kv_src.iter().map(|x| *x as u32).collect())));
    s(&k("attention.indexer.source_layers"), Value::Array(Array::U32(idx_src.iter().map(|x| *x as u32).collect())));
    s(&k("attention.indexer.candidate_source_layer"), Value::U32(cfg.u("candidate_source_layer") as u32));
    s(&k("attention.indexer.candidate_top_k_blocks"), Value::U32(cfg.u("candidate_topk_blocks") as u32));
    s(&k("attention.indexer.candidate_block_size"), Value::U32(cfg.u("candidate_block_size") as u32));
    s(&k("hash_layer_count"), Value::U32(0));
    // engram / per layer embedding: hash parameters come from the reference fixtures (numpy PCG64 stream, must be read)
    if !eng_layers.is_empty() {
        let ld = opts.layout_dir.clone().ok_or("the toy engram needs --layout-dir (reference/fixtures/toy/raw/toy_engram_layout)")?;
        let primes = read_i64s(&ld.join("out_primes.bin"))?;
        let offs = read_i64s(&ld.join("out_offsets.bin"))?;
        let mults = read_i64s(&ld.join("out_multipliers.bin"))?;
        let ngram = cfg.u("engram_max_ngram_size");
        let heads = cfg.u("engram_n_heads");
        let cols = (ngram - 1) * heads;
        if primes.len() != eng_layers.len() * cols || offs.len() != eng_layers.len() * cols || mults.len() != eng_layers.len() * ngram {
            return Err("engram layout fixture does not match the config".into());
        }
        // the real file stores offsets GLOBALLY inside per_layer_token_embd (layer 1 starts at 384006168), the fixture per layer
        let mut base = 0i64;
        let mut goffs = vec![];
        for (li, rows) in eng_row_counts.iter().enumerate() {
            for c in 0..cols {
                goffs.push((offs[li * cols + c] + base) as u64);
            }
            base += *rows as i64;
        }
        s(&k("ple.layers"), Value::Array(Array::U32(eng_layers.iter().map(|x| *x as u32).collect())));
        s(&k("ple.ngram_size"), Value::U32(ngram as u32));
        s(&k("ple.heads_per_ngram"), Value::U32(heads as u32));
        s(&k("embedding_length_per_layer_input"), Value::U32(head_dim_e as u32));
        s(&k("ple.layer_multipliers"), Value::Array(Array::U64(mults.iter().map(|x| *x as u64).collect())));
        s(&k("ple.head_offsets"), Value::Array(Array::U64(goffs)));
        s(&k("ple.head_vocab_sizes"), Value::Array(Array::U64(primes.iter().map(|x| *x as u64).collect())));
        s(&k("engram.vocab_size"), Value::U32(cfg.u("engram_vocab_size") as u32));
        s(&k("engram.pad_token_id"), Value::U32(cfg.u("engram_pad_id") as u32));
        let cv = cfg.u("engram_compressed_vocab_size");
        s(&k("engram.compressed_vocab_size"), Value::U32(cv as u32));
        // the toy token map of the reference (id * 7 + 3) mod compressed
        let map: Vec<i32> = (0..vocab).map(|i| ((i * 7 + 3) % cv) as i32).collect();
        s(&k("engram.token_map"), Value::Array(Array::I32(map)));
    }
    let (toks, types) = toy_vocab(vocab);
    s("tokenizer.ggml.model", Value::Str("gpt2".into()));
    s("tokenizer.ggml.pre", Value::Str("joyai-llm".into()));
    s("tokenizer.ggml.tokens", Value::Array(Array::Str(toks)));
    s("tokenizer.ggml.token_type", Value::Array(Array::I32(types)));
    s("tokenizer.ggml.merges", Value::Array(Array::Str(vec![])));
    s("tokenizer.ggml.bos_token_id", Value::U32(0));
    s("tokenizer.ggml.eos_token_id", Value::U32(1));
    s("tokenizer.ggml.padding_token_id", Value::U32(2));
    s("tokenizer.ggml.add_bos_token", Value::Bool(false));
    s("tokenizer.ggml.add_eos_token", Value::Bool(false));
    for (key, v) in kv {
        b = std::mem::take(&mut b).kv(&key, v);
    }
    Ok(Converted { bytes: b.build(), n_tensors: count })
}

pub fn dequant_check_value(ty: GgmlType, data: &[u8], n: usize) -> Vec<f32> {
    pym_gguf::quant::dequantize_vec(ty, data, n).expect("dequantize")
}
