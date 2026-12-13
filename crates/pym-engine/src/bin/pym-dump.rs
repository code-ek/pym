//! pym-dump --gguf FILE --out DIR [--tokens 1,2,3] [--experts exact|lane] [--prec exact|fast|actquant]
//! Runs the forward pass over a token list and writes the layer tensors in the format of
//! `testbench/tools/compare_logits.py tensors` (exact mode: every stage, lane mode: logits only because the lane
//! cannot return per expert outputs and works in 16 token jobs).
use pym_engine::backend::{BackendConfig, EngineBackend, ExpertMode, LaneSettingsCfg};
use pym_engine::experts::ExactExperts;
use pym_engine::forward::{Dumper, FwdOpts};
use pym_engine::mat::Precision;
use pym_runtime::Backend;
use std::path::{Path, PathBuf};

const GOLDEN: [u32; 24] = [11, 400, 37, 2, 129, 73, 300, 5, 5, 218, 9, 460, 31, 31, 88, 140, 7, 360, 12, 99, 250, 18, 3, 477];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let (Some(gguf), Some(out)) = (get("--gguf"), get("--out")) else {
        eprintln!("usage: pym-dump --gguf FILE --out DIR [--tokens 1,2,3] [--experts exact|lane] [--prec exact|fast|actquant]");
        std::process::exit(2);
    };
    let toks: Vec<u32> = get("--tokens").map(|s| s.split(',').map(|x| x.trim().parse().expect("token id")).collect()).unwrap_or_else(|| GOLDEN.to_vec());
    let prec = match get("--prec").as_deref() {
        Some("fast") => Precision::Fast,
        Some("actquant") => Precision::ActQuant,
        _ => Precision::Exact,
    };
    let model = pym_engine::load_model(Path::new(&gguf), &Default::default()).expect("load model");
    let out = PathBuf::from(out);
    if get("--experts").as_deref() == Some("lane") {
        let cfg = BackendConfig { experts: ExpertMode::Lane(LaneSettingsCfg::default()), precision: prec, route_trace: None, ..Default::default() };
        let mut be = EngineBackend::new(model.clone(), cfg).expect("backend");
        let seq = be.open_seq().unwrap();
        std::fs::create_dir_all(&out).unwrap();
        let mut bytes = vec![];
        for ch in toks.chunks(16) {
            let ids: Vec<u32> = ch.to_vec();
            let r = be.forward(seq, &ids).expect("forward");
            for row in r.logits {
                bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        std::fs::write(out.join(format!("L{}_logits.f32", model.n_layers())), bytes).unwrap();
        println!("wrote lane logits for {} tokens to {}", toks.len(), out.display());
    } else {
        let mut st = model.new_state();
        let mut ex = ExactExperts::new(&model);
        let mut d = Dumper::new(&out).expect("dump dir");
        let mut o = FwdOpts { prec, all_logits: true, dump: Some(&mut d), ..Default::default() };
        model.forward(&mut st, &toks, 0, &mut ex, &mut o).expect("forward");
        d.finish();
        println!("wrote {} tensors to {}", d.files.len(), out.display());
    }
}
