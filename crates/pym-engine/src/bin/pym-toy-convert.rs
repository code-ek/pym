//! pym-toy-convert --ckpt DIR --out FILE.gguf [--dense f32|q8_0] [--experts mxfp4|q8_0] [--layout-dir DIR] [--ctx N]
//! Converts the reference agent's toy checkpoint (HF style safetensors) to a GGUF with the real tensor names.
use pym_engine::convert::{convert_toy, ConvertOptions, DenseType, ExpertType};
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let (Some(ckpt), Some(out)) = (get("--ckpt"), get("--out")) else {
        eprintln!("usage: pym-toy-convert --ckpt DIR --out FILE.gguf [--dense f32|q8_0] [--experts mxfp4|q8_0] [--layout-dir DIR] [--ctx N]");
        std::process::exit(2);
    };
    let ckpt = PathBuf::from(ckpt);
    let mut o = ConvertOptions::default();
    o.dense = match get("--dense").as_deref() {
        Some("q8_0") => DenseType::Q8_0,
        _ => DenseType::F32,
    };
    o.experts = if get("--experts").as_deref() == Some("q8_0") { ExpertType::Q8_0 } else { ExpertType::Mxfp4 };
    o.layout_dir = Some(get("--layout-dir").map(PathBuf::from).unwrap_or_else(|| ckpt.join("../../toy/raw/toy_engram_layout")));
    if let Some(c) = get("--ctx").and_then(|v| v.parse().ok()) {
        o.context_length = c;
    }
    match convert_toy(&ckpt, &o) {
        Ok(c) => {
            std::fs::write(&out, &c.bytes).expect("write gguf");
            println!("wrote {} ({} tensors, {} bytes)", out, c.n_tensors, c.bytes.len());
        }
        Err(e) => {
            eprintln!("convert failed: {e}");
            std::process::exit(1);
        }
    }
}
