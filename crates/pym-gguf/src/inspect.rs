//! Facts about a set of GGUF files, as a plain report that `pym-inspect` prints as text or JSON.

use crate::config::{Layout, ModelConfig};
use crate::error::Result;
use crate::gguf::GgufSet;
use crate::types::GgmlType;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write;

pub struct Report {
    pub json: Value,
    pub text: String,
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

pub fn build(set: &GgufSet, list_tensors: bool) -> Result<Report> {
    let mut text = String::new();
    let mut files = vec![];
    let mut findings: Vec<String> = vec![];

    writeln!(text, "== files").unwrap();
    for f in &set.files {
        let h = &f.header;
        let tb = h.tensor_bytes();
        let split = match (h.metadata.u32("split.no"), h.metadata.u32("split.count")) {
            (Ok(n), Ok(c)) => format!("shard {} of {}", n + 1, c),
            _ => "single file".into(),
        };
        writeln!(
            text,
            "{}\n   GGUF v{}  {}  {} tensors  {} kv  data starts at byte {}  tensor bytes {:.3} GB  file size {:.3} GB",
            f.path.display(),
            h.version,
            split,
            h.tensors.len(),
            h.metadata.len(),
            h.data_offset,
            gb(tb),
            gb(f.len())
        )
        .unwrap();
        files.push(json!({
            "path": f.path.display().to_string(), "version": h.version, "split": split, "tensors": h.tensors.len(),
            "metadata_keys": h.metadata.len(), "data_offset": h.data_offset, "tensor_bytes": tb, "file_bytes": f.len(),
        }));
    }
    if !set.missing_shards.is_empty() {
        let m = format!("shards {:?} promised by split.count are not in this set", set.missing_shards);
        writeln!(text, "NOTE {m}").unwrap();
        findings.push(m);
    }

    // ---- metadata
    writeln!(text, "\n== metadata (long arrays shown as length only)").unwrap();
    let mut meta = vec![];
    for (k, v) in set.metadata().iter() {
        if k == "tokenizer.chat_template" {
            writeln!(text, "{k} = <{} chars>", v.as_str().map_or(0, |s| s.chars().count())).unwrap();
        } else {
            writeln!(text, "{k} = {}", v.summary(80)).unwrap();
        }
        meta.push(json!({"key": k, "type": v.type_name(), "value": v.summary(80)}));
    }

    // ---- config and layers
    let mut layers_json = vec![];
    let mut config_json = Value::Null;
    let mut by_type: BTreeMap<String, (u64, u64, f64)> = BTreeMap::new();
    for (_, t) in set.tensors() {
        let e = by_type.entry(t.ty.name()).or_insert((0, 0, t.ty.bits_per_weight()));
        e.0 += 1;
        e.1 += t.n_bytes();
    }
    let total: u64 = by_type.values().map(|v| v.1).sum();

    match ModelConfig::from_set(set) {
        Ok(cfg) => {
            writeln!(text, "\n== model").unwrap();
            writeln!(
                text,
                "{} ({})  {} layers  hidden {}  heads {} (kv {})  head dim {}  window {}  context {}",
                cfg.name.as_deref().unwrap_or("?"),
                cfg.arch,
                cfg.n_layers,
                cfg.hidden,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.key_length,
                cfg.sliding_window,
                cfg.context_length
            )
            .unwrap();
            writeln!(
                text,
                "experts {} (top {}, ffn {}, shared {})  gating {}  vocab {}  rope {} x{}",
                cfg.moe.n_experts, cfg.moe.n_used, cfg.moe.ffn_dim, cfg.moe.n_shared, cfg.moe.gating_func, cfg.tokenizer.vocab_size, cfg.rope.scaling_type, cfg.rope.factor
            )
            .unwrap();
            writeln!(text, "compress_ratios {:?}", cfg.compress_ratios).unwrap();
            writeln!(text, "kv_source_layers {:?}  indexer_source_layers {:?}", cfg.kv_source_layers, cfg.indexer.source_layers).unwrap();
            let verdict = cfg.expert_rot_verdict();
            writeln!(text, "\n== expert_rot / Hadamard flag\n{verdict}").unwrap();
            findings.push(verdict.clone());
            config_json = json!({
                "arch": cfg.arch, "name": cfg.name, "layers": cfg.n_layers, "hidden": cfg.hidden, "heads": cfg.n_heads, "kv_heads": cfg.n_kv_heads,
                "key_length": cfg.key_length, "sliding_window": cfg.sliding_window, "context_length": cfg.context_length,
                "experts": cfg.moe.n_experts, "experts_used": cfg.moe.n_used, "expert_ffn": cfg.moe.ffn_dim, "shared_experts": cfg.moe.n_shared,
                "gating_func": cfg.moe.gating_func, "hash_layer_count": cfg.moe.hash_layer_count, "vocab": cfg.tokenizer.vocab_size,
                "compress_ratios": cfg.compress_ratios, "kv_source_layers": cfg.kv_source_layers, "indexer_source_layers": cfg.indexer.source_layers,
                "expert_rot_key_present": cfg.expert_rot.is_some(), "expert_rot": cfg.expert_rot, "expert_rot_verdict": verdict,
                "tokenizer_pre": cfg.tokenizer.pre, "file_type": cfg.file_type,
            });

            let layout = Layout::build(set, &cfg);
            let problems = layout.validate(set, &cfg);
            writeln!(text, "\n== per layer (expert tensors and totals)").unwrap();
            writeln!(text, "layer  ratio  gate      up        down      experts GB  other GB  notes").unwrap();
            for l in &layout.layers {
                let mut exp_b = 0u64;
                let mut other_b = 0u64;
                for (role, r) in &l.tensors {
                    let b = set.info(*r).n_bytes();
                    if role.ends_with("_exps.weight") {
                        exp_b += b;
                    } else {
                        other_b += b;
                    }
                }
                let et = layout.expert_types(set, l.layer);
                let ty = |f: fn(&crate::config::ExpertTypes) -> GgmlType| et.as_ref().map_or("-".to_string(), |e| f(e).name());
                let mut notes = vec![];
                if cfg.kv_source_layers.contains(&l.layer) {
                    notes.push("kv-src");
                }
                if cfg.layer_has_indexer(l.layer) {
                    notes.push("indexer");
                }
                if l.tensors.contains_key("engram_kv.weight") {
                    notes.push("engram");
                }
                if cfg.expert_rot.as_ref().map_or(false, |r| r[l.layer as usize] != 0) {
                    notes.push("ROTATED");
                }
                writeln!(
                    text,
                    "{:>5}  {:>5}  {:<8}  {:<8}  {:<8}  {:>10.3}  {:>8.3}  {}",
                    l.layer,
                    cfg.compress_ratio(l.layer),
                    ty(|e| e.gate),
                    ty(|e| e.up),
                    ty(|e| e.down),
                    gb(exp_b),
                    gb(other_b),
                    notes.join(",")
                )
                .unwrap();
                layers_json.push(json!({
                    "layer": l.layer, "compress_ratio": cfg.compress_ratio(l.layer),
                    "gate": et.map(|e| e.gate.name()), "up": et.map(|e| e.up.name()), "down": et.map(|e| e.down.name()),
                    "expert_bytes": exp_b, "other_bytes": other_b, "tensors": l.tensors.len(),
                    "has_indexer": cfg.layer_has_indexer(l.layer), "is_kv_source": cfg.kv_source_layers.contains(&l.layer),
                }));
            }
            if !problems.is_empty() {
                writeln!(text, "\nlayout check: {} problem(s)", problems.len()).unwrap();
                for p in problems.iter().take(20) {
                    writeln!(text, "  {p}").unwrap();
                }
                findings.push(format!("layout check found {} problem(s), first: {}", problems.len(), problems[0]));
            } else {
                writeln!(text, "\nlayout check: every expected tensor present with the expected shape").unwrap();
            }
            writeln!(text, "\n== non-layer tensors").unwrap();
            for (n, r) in &layout.global {
                let t = set.info(*r);
                writeln!(text, "{n}  {:?}  {}  {:.3} GB", t.dims, t.ty, gb(t.n_bytes())).unwrap();
            }
        }
        Err(e) => {
            writeln!(text, "\n(model config not readable from this set: {e})").unwrap();
            findings.push(format!("model config not readable: {e}"));
        }
    }

    writeln!(text, "\n== bytes by type").unwrap();
    writeln!(text, "type       tensors      GB      bits/weight  share").unwrap();
    let mut types_json = vec![];
    for (name, (n, b, bpw)) in &by_type {
        writeln!(text, "{:<9}  {:>7}  {:>8.3}  {:>10.4}  {:>5.1}%", name, n, gb(*b), bpw, 100.0 * *b as f64 / total.max(1) as f64).unwrap();
        types_json.push(json!({"type": name, "tensors": n, "bytes": b, "bits_per_weight": bpw}));
    }
    writeln!(text, "total      {:>7}  {:>8.3} GB", set.n_tensors(), gb(total)).unwrap();

    if list_tensors {
        writeln!(text, "\n== all tensors").unwrap();
        for (_, t) in set.tensors() {
            writeln!(text, "{}  {:?}  {}  offset {}  {} bytes", t.name, t.dims, t.ty, t.offset, t.n_bytes()).unwrap();
        }
    }

    let json = json!({
        "files": files, "missing_shards": set.missing_shards, "config": config_json, "layers": layers_json,
        "bytes_by_type": types_json, "total_tensors": set.n_tensors(), "total_bytes": total, "findings": findings,
        "metadata": meta,
    });
    Ok(Report { json, text })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::OpenOptions;
    use std::path::PathBuf;

    #[test]
    fn report_on_real_headers_contains_the_key_facts() {
        let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/real");
        let names = ["shard1", "shard2", "shard4", "shard5", "shard6", "shard7", "shard8", "engram"];
        let paths: Vec<PathBuf> = names.iter().map(|n| d.join(format!("{n}.head.gguf"))).collect();
        let set = GgufSet::open_paths(&paths, OpenOptions { allow_truncated: true }).unwrap();
        let r = build(&set, false).unwrap();
        assert!(r.text.contains("dsx.expert_rot key is ABSENT"));
        assert!(r.text.contains("IQ3_XXS"));
        assert!(r.text.contains("MXFP4"));
        assert_eq!(r.json["config"]["expert_rot_key_present"], false);
        assert_eq!(r.json["layers"].as_array().unwrap().len(), 40);
        assert_eq!(r.json["layers"][0]["down"], "MXFP4");
        assert_eq!(r.json["missing_shards"][0], 3);
        assert_eq!(r.json["total_tensors"], 1043);
    }
}
