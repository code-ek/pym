//! Shared helpers of the integration tests: build the toy GGUF once per test process, small numeric helpers.
#![allow(dead_code)]
use pym_engine::convert::{convert_toy, ConvertOptions, DenseType, ExpertType};
use pym_engine::{load_model, Model};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

pub fn engine_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
pub fn ckpt_dir() -> PathBuf {
    engine_root().join("reference/fixtures/toy_model/hf_style_checkpoint")
}
pub fn ref_dump_dir() -> PathBuf {
    engine_root().join("reference/fixtures/toy_model/dump_core_full")
}
pub fn compare_tool() -> PathBuf {
    engine_root().join("../testbench/tools/compare_logits.py")
}

/// the 24 token golden prompt of the reference (golden/toy_v1_golden.npz, key `prompt`)
pub const GOLDEN: [u32; 24] = [11, 400, 37, 2, 129, 73, 300, 5, 5, 218, 9, 460, 31, 31, 88, 140, 7, 360, 12, 99, 250, 18, 3, 477];

pub fn out_dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("pym-engine-tests-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn convert_to(name: &str, dense: DenseType, experts: ExpertType) -> PathBuf {
    let o = ConvertOptions { dense, experts, layout_dir: Some(engine_root().join("reference/fixtures/toy/raw/toy_engram_layout")), context_length: 16384 };
    let c = convert_toy(&ckpt_dir(), &o).expect("convert toy checkpoint");
    let p = out_dir().join(name);
    std::fs::write(&p, &c.bytes).unwrap();
    p
}

pub fn toy_gguf() -> &'static PathBuf {
    static P: OnceLock<PathBuf> = OnceLock::new();
    P.get_or_init(|| convert_to("toy_f32.gguf", DenseType::F32, ExpertType::Mxfp4))
}
pub fn toy_gguf_q8() -> &'static PathBuf {
    static P: OnceLock<PathBuf> = OnceLock::new();
    P.get_or_init(|| convert_to("toy_q8.gguf", DenseType::Q8_0, ExpertType::Mxfp4))
}
/// everything F32 except the routed experts, which are Q8_0 (a higher-bit stand in for the 2-bit mix)
pub fn toy_gguf_hi_experts() -> &'static PathBuf {
    static P: OnceLock<PathBuf> = OnceLock::new();
    P.get_or_init(|| convert_to("toy_hi_experts.gguf", DenseType::F32, ExpertType::Q8_0))
}
pub fn toy_model() -> Arc<Model> {
    load_model(toy_gguf(), &Default::default()).expect("load toy model")
}

pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut n, mut d) = (0f64, 0f64);
    for i in 0..a.len() {
        n += (a[i] as f64 - b[i] as f64).powi(2);
        d += (a[i] as f64).powi(2);
    }
    (n / (d + 1e-60)).sqrt()
}
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for i in 0..a.len() {
        ab += a[i] as f64 * b[i] as f64;
        aa += (a[i] as f64).powi(2);
        bb += (b[i] as f64).powi(2);
    }
    ab / (aa.sqrt() * bb.sqrt() + 1e-60)
}
pub fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
pub fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, x)| if *x > a.1 { (i, *x) } else { a }).0
}
/// a deterministic token stream (splitmix style), ids below 500
pub fn stream(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            ((z ^ (z >> 31)) % 500) as u32
        })
        .collect()
}
