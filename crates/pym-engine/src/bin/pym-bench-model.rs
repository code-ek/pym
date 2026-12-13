//! pym-bench-model: direct GPU (Design B) + CPU parity & real-model benchmark runner.
//! Usage:
//!   pym-bench-model --gguf MODEL.gguf [--prompt "Hello"] [--tokens 64] [--ctx 8192] [--parity]
use pym_engine::text::GgufTokenizer;
use pym_engine::weights::{LoadOptions, Model};
use pym_gguf::gguf::{GgufSet, OpenOptions};
use pym_runtime::backend::Backend;
use pym_runtime::drafter::{Drafter, NgramDrafter};
use pym_runtime::template::{ChatRenderer, DeepseekV41, Effort, Message, PromptSpec, Role};
use pym_runtime::tokenizer::Tokenizer;
use std::sync::Arc;
use std::time::Instant;

fn argmax(v: &[f32]) -> (usize, f32) {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    (bi, bv)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut gguf = String::new();
    let mut prompt = String::from("Write a fast, idiomatic Rust function to compute the nth Fibonacci number using iteration, plus a unit test.");
    let mut n_tokens: usize = 64;
    let mut ctx_len: usize = 8192;
    let mut cpu_parts: usize = 4;
    let mut cpu_threads: usize = 16;
    let mut parity = false;
    let mut prefill_bench: usize = 1024;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => { i += 1; gguf = args[i].clone(); }
            "--prompt" => { i += 1; prompt = args[i].clone(); }
            "--tokens" => { i += 1; n_tokens = args[i].parse().unwrap(); }
            "--ctx" => { i += 1; ctx_len = args[i].parse().unwrap(); }
            "--cpu-parts" => { i += 1; cpu_parts = args[i].parse().unwrap(); }
            "--cpu-threads" => { i += 1; cpu_threads = args[i].parse().unwrap(); }
            "--parity" => { parity = true; }
            "--prefill-bench" => { i += 1; prefill_bench = args[i].parse().unwrap(); }
            other => { eprintln!("unknown arg: {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    if gguf.is_empty() {
        eprintln!("--gguf is required");
        std::process::exit(2);
    }

    let t_open = Instant::now();
    let set = Arc::new(GgufSet::open_shards(&gguf, OpenOptions::default()).expect("open_shards"));
    let tok = GgufTokenizer::from_set(&set).expect("tokenizer");
    let model = Arc::new(Model::load(set, &LoadOptions { cache_dense_max_elems: 0 }).expect("model load"));
    eprintln!(
        "[bench] Model opened in {:.2}s: {} layers, D={}, heads={}, experts={} top {}, vocab={}, files={}, engram={}",
        t_open.elapsed().as_secs_f64(),
        model.n_layers(),
        model.dim(),
        model.cfg.n_heads,
        model.cfg.moe.n_experts,
        model.cfg.moe.n_used,
        model.vocab,
        model.set.files.len(),
        match &model.engram {
            Some(eg) => format!("ENABLED(layers={:?})", eg.layers),
            None => "DISABLED".into(),
        }
    );

    let rendered = DeepseekV41
        .render(&PromptSpec {
            messages: vec![Message::new(Role::User, &prompt)],
            tools: vec![],
            effort: Effort::Off,
        })
        .expect("render chat template");
    let prompt_ids: Vec<u32> = tok.encode(&rendered.text);
    eprintln!("[bench] Chat prompt ({} tokens): {:?}", prompt_ids.len(), &prompt_ids[..prompt_ids.len().min(16)]);

    #[cfg(feature = "cuda")]
    {
        let t_gpu = Instant::now();
        let max_window = std::env::var("PYM_MAX_WINDOW").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
        let max_seqs = std::env::var("PYM_MAX_SEQS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let gcfg = pym_engine::gpu_forward::GpuConfig {
            max_seqs,
            max_window,
            ctx_len,
            cpu_parts,
            cpu_threads_per_part: cpu_threads,
            ..Default::default()
        };
        let mut gpu = pym_engine::gpu_forward::GpuBackend::new(model.clone(), gcfg).expect("GpuBackend::new");
        eprintln!("[bench] GpuBackend initialized in {:.2}s", t_gpu.elapsed().as_secs_f64());

        let seq = gpu.open_seq().expect("open_seq");
        let t_prefill = Instant::now();
        let pf = gpu.prefill(seq, &prompt_ids, true).expect("gpu prefill");
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let gpu_logits = &pf.logits[0];
        let (first_tok, first_val) = argmax(gpu_logits);
        eprintln!(
            "[bench] Prefill {} tokens in {:.3}s ({:.1} tok/s) | top1={} ({:.4})",
            prompt_ids.len(),
            prefill_s,
            prompt_ids.len() as f64 / prefill_s,
            first_tok,
            first_val
        );

        if parity {
            let mut cpu = pym_engine::backend::EngineBackend::new(
                model.clone(),
                pym_engine::backend::BackendConfig::default(),
            )
            .expect("cpu backend");
            let cseq = cpu.open_seq().expect("cpu open_seq");
            let cpf = cpu.prefill(cseq, &prompt_ids, true).expect("cpu prefill");
            let cpu_logits = &cpf.logits[0];
            let (ctok, cval) = argmax(cpu_logits);
            let mut max_diff = 0f32;
            let mut sum_sq = 0f64;
            let mut sum_c2 = 0f64;
            for (&g, &c) in gpu_logits.iter().zip(cpu_logits.iter()) {
                let d = (g - c).abs();
                if d > max_diff {
                    max_diff = d;
                }
                sum_sq += (d as f64) * (d as f64);
                sum_c2 += (c as f64) * (c as f64);
            }
            let rel_l2 = (sum_sq / sum_c2.max(1e-12)).sqrt();
            eprintln!(
                "[parity] GPU top1={first_tok} ({first_val:.4}) vs CPU top1={ctok} ({cval:.4}) | max_abs_diff={max_diff:.5} | rel_l2={rel_l2:.5}"
            );
            if first_tok != ctok {
                eprintln!("[parity] WARNING: top1 mismatch (expected on ActQuant vs Exact if close)");
            }
        }

        // Greedy decode benchmark
        let mut generated = vec![first_tok as u32];
        let mut step_ms = Vec::with_capacity(n_tokens);
        let t_dec = Instant::now();
        let mut cur = first_tok as u32;
        for step in 0..n_tokens {
            let ts = Instant::now();
            let out = gpu.forward(seq, &[cur]).expect("gpu decode");
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            step_ms.push(ms);
            let (nxt, _) = argmax(&out.logits[0]);
            cur = nxt as u32;
            generated.push(cur);
            if step == 0 || step + 1 == n_tokens || (step + 1) % 16 == 0 {
                let (h, m) = gpu.cache_stats();
                let hr = if h + m > 0 { 100.0 * h as f64 / (h + m) as f64 } else { 0.0 };
                eprintln!("[bench] step {:3}/{n_tokens}: {:.2} ms ({:.1} tok/s) | vram_hit={:.1}% ({h}/{})", step + 1, ms, 1000.0 / ms, hr, h + m);
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let avg_tps = n_tokens as f64 / dec_s;
        let mut sorted = step_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = sorted[sorted.len() / 2];
        let (h, m) = gpu.cache_stats();
        let hr = if h + m > 0 { 100.0 * h as f64 / (h + m) as f64 } else { 0.0 };
        eprintln!(
            "[bench] DECODE SUMMARY: {n_tokens} tokens in {:.3}s | avg={avg_tps:.2} tok/s | p50={p50:.2} ms ({:.2} tok/s) | vram_hit={hr:.1}%",
            dec_s,
            1000.0 / p50
        );
        let p = &gpu.profile;
        if p.steps > 0 {
            let s = p.steps as f64 * 1000.0; // convert total us -> ms/token
            eprintln!(
                "[profile] per-token avg ({} steps): attn_launch={:.2}ms | route_sync={:.2}ms | gpu_moe_launch={:.2}ms | cpu_miss={:.2}ms | combine_post={:.2}ms | promote={:.2}ms ({} promos) | handoff={:.2}ms",
                p.steps,
                p.attn_us as f64 / s,
                p.route_sync_us as f64 / s,
                p.gpu_moe_us as f64 / s,
                p.cpu_miss_us as f64 / s,
                p.combine_post_us as f64 / s,
                p.promote_us as f64 / s,
                p.promotions,
                p.handoff_us as f64 / s,
            );
        }
        let text = tok.tok.decode(&generated);
        println!("=== GENERATED TEXT ===\n{text}\n======================");
        gpu.close_seq(seq);

        // ---- Steady-state Warm Plain Decode Pass (freeze promotions so warm-plain, spec-dspark, and spec-ngram are 100% bit-exact)
        gpu.set_freeze_promotions(true);
        gpu.profile = Default::default();
        let (h0, m0) = gpu.cache_stats();
        let seq_w = gpu.open_seq().expect("open_seq warm");
        let pf_w = gpu.prefill(seq_w, &prompt_ids, true).expect("warm prefill");
        let (w_first, _) = argmax(&pf_w.logits[0]);
        let mut warm_gen = vec![w_first as u32];
        let mut w_step_ms = Vec::with_capacity(n_tokens);
        let t_w = Instant::now();
        let mut w_cur = w_first as u32;
        for _ in 0..n_tokens {
            let ts = Instant::now();
            let out = gpu.forward(seq_w, &[w_cur]).expect("warm decode");
            w_step_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            let (nxt, _) = argmax(&out.logits[0]);
            w_cur = nxt as u32;
            warm_gen.push(w_cur);
        }
        let w_s = t_w.elapsed().as_secs_f64();
        let w_tps = n_tokens as f64 / w_s;
        w_step_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let w_p50 = w_step_ms[w_step_ms.len() / 2];
        let (h1, m1) = gpu.cache_stats();
        let dh = h1 - h0;
        let dm = m1 - m0;
        let w_hr = if dh + dm > 0 { 100.0 * dh as f64 / (dh + dm) as f64 } else { 0.0 };
        eprintln!(
            "[warm-plain] {n_tokens} tokens in {:.3}s | avg={w_tps:.2} tok/s | p50={w_p50:.2} ms ({:.2} tok/s) | vram_hit={w_hr:.1}% ({dh}/{})",
            w_s,
            1000.0 / w_p50,
            dh + dm
        );
        let pw = &gpu.profile;
        if pw.steps > 0 {
            let s = pw.steps as f64 * 1000.0;
            eprintln!(
                "[profile-warm] per-token avg ({} steps): attn_launch={:.2}ms | route_sync={:.2}ms | gpu_moe_launch={:.2}ms | cpu_miss={:.2}ms | combine_post={:.2}ms | promote={:.2}ms ({} promos) | handoff={:.2}ms",
                pw.steps,
                pw.attn_us as f64 / s,
                pw.route_sync_us as f64 / s,
                pw.gpu_moe_us as f64 / s,
                pw.cpu_miss_us as f64 / s,
                pw.combine_post_us as f64 / s,
                pw.promote_us as f64 / s,
                pw.promotions,
                pw.handoff_us as f64 / s,
            );
        }
        gpu.close_seq(seq_w);

        // ---- 100% Lossless DSpark Block Drafter Benchmark on Warm Cache
        let mut ds_gen_saved: Option<Vec<u32>> = None;
        if gpu.has_dspark() {
            gpu.profile = Default::default();
            let (dh0, dm0) = gpu.cache_stats();
            let seq_ds = gpu.open_seq().expect("open_seq dspark");
            let pf_ds = gpu.prefill(seq_ds, &prompt_ids, true).expect("dspark prefill");
            let (ds_first, _) = argmax(&pf_ds.logits[0]);
            let mut ds_gen = vec![ds_first as u32];
            let mut total_proposed = 0usize;
            let mut total_accepted = 0usize;
            let mut ds_steps = 0usize;
            let t_ds = Instant::now();
            while ds_gen.len() <= n_tokens {
                let cur_tok = *ds_gen.last().unwrap();
                let max_k = 5usize.min(n_tokens + 1 - ds_gen.len());
                let draft = if max_k > 0 {
                    gpu.draft_dspark(seq_ds, cur_tok).expect("draft_dspark").unwrap_or([0; 5])
                } else {
                    [0; 5]
                };
                let mut win = Vec::with_capacity(1 + max_k);
                win.push(cur_tok);
                win.extend_from_slice(&draft[..max_k]);
                let out = gpu.forward(seq_ds, &win).expect("dspark verify");
                ds_steps += 1;
                total_proposed += max_k;
                let mut n_acc = 0usize;
                for j in 0..max_k {
                    let (pred, _) = argmax(&out.logits[j]);
                    if pred as u32 == draft[j] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                total_accepted += n_acc;
                let (bonus, _) = argmax(&out.logits[n_acc]);
                if n_acc < max_k {
                    let keep_len = gpu.seq_len(seq_ds) - (max_k - n_acc);
                    gpu.truncate(seq_ds, keep_len).expect("dspark truncate");
                }
                for &tk in &draft[..n_acc] {
                    ds_gen.push(tk);
                }
                if ds_gen.len() <= n_tokens {
                    ds_gen.push(bonus as u32);
                }
            }
            let ds_s = t_ds.elapsed().as_secs_f64();
            let ds_tps = (ds_gen.len() - 1) as f64 / ds_s;
            let (dh1, dm1) = gpu.cache_stats();
            let ds_hr = if (dh1 - dh0) + (dm1 - dm0) > 0 {
                100.0 * (dh1 - dh0) as f64 / ((dh1 - dh0) + (dm1 - dm0)) as f64
            } else {
                0.0
            };
            let cmp_len = warm_gen.len().min(ds_gen.len());
            let exact_match = ds_gen[..cmp_len] == warm_gen[..cmp_len];
            let (dcalls, dus) = gpu.dspark_stats();
            let avg_draft_ms = if dcalls > 0 { dus as f64 / (dcalls as f64 * 1000.0) } else { 0.0 };
            eprintln!(
                "[spec-dspark] {} tokens in {:.3}s | {:.2} tok/s ({:.2}x vs warm-plain) | steps={ds_steps} | accepted={total_accepted}/{total_proposed} ({:.1}%) | vram_hit={ds_hr:.1}% | avg_draft={avg_draft_ms:.2}ms | EXACT_VS_WARM={exact_match}",
                ds_gen.len() - 1,
                ds_s,
                ds_tps,
                ds_tps / w_tps.max(1e-6),
                if total_proposed > 0 { 100.0 * total_accepted as f64 / total_proposed as f64 } else { 0.0 }
            );
            let pv = &gpu.profile;
            if pv.v_steps > 0 {
                let sv = pv.v_steps as f64 * 1000.0;
                eprintln!(
                    "[profile-verify] per-step avg ({} verify steps): attn_launch={:.2}ms | route_sync={:.2}ms | gpu_moe_launch={:.2}ms | cpu_miss={:.2}ms | combine_post={:.2}ms | handoff={:.2}ms",
                    pv.v_steps,
                    pv.v_attn_us as f64 / sv,
                    pv.v_route_sync_us as f64 / sv,
                    pv.v_gpu_moe_us as f64 / sv,
                    pv.v_cpu_miss_us as f64 / sv,
                    pv.v_combine_post_us as f64 / sv,
                    pv.v_handoff_us as f64 / sv,
                );
            }
            if let Some(dp) = gpu.dspark_profile() {
                if dp.calls > 0 {
                    let sd = dp.calls as f64 * 1000.0;
                    eprintln!(
                        "[profile-dspark] per-call avg ({} calls): embed={:.2}ms | attn={:.2}ms | route_sync={:.2}ms | gpu_moe={:.2}ms | cpu_miss={:.2}ms | combine_post={:.2}ms | head_markov={:.2}ms | total={:.2}ms",
                        dp.calls,
                        dp.embed_us as f64 / sd,
                        dp.attn_us as f64 / sd,
                        dp.route_sync_us as f64 / sd,
                        dp.gpu_moe_us as f64 / sd,
                        dp.cpu_miss_us as f64 / sd,
                        dp.combine_post_us as f64 / sd,
                        dp.head_markov_us as f64 / sd,
                        dp.total_us as f64 / sd,
                    );
                }
            }
            if !exact_match {
                if let Some(mi) = (0..cmp_len).find(|&k| ds_gen[k] != warm_gen[k]) {
                    eprintln!("[spec-dspark] first mismatch vs warm-plain at idx {mi}: warm={} vs dspark={}", warm_gen[mi], ds_gen[mi]);
                }
            }
            ds_gen_saved = Some(ds_gen);
            gpu.close_seq(seq_ds);
        }

        // ---- 100% Lossless N-gram Speculative Decode Benchmark (token-for-token exact verification)
        let seq2 = gpu.open_seq().expect("open_seq spec");
        let pf2 = gpu.prefill(seq2, &prompt_ids, true).expect("spec prefill");
        let (spec_first, _) = argmax(&pf2.logits[0]);
        let mut drafter = NgramDrafter::new();
        drafter.begin(&prompt_ids);
        let mut ctx_all = prompt_ids.clone();
        ctx_all.push(spec_first as u32);
        let mut spec_gen = vec![spec_first as u32];
        let mut total_proposed = 0usize;
        let mut total_accepted = 0usize;
        let mut spec_steps = 0usize;
        let t_spec = Instant::now();
        while spec_gen.len() <= n_tokens {
            let max_k = 4usize.min(n_tokens + 1 - spec_gen.len());
            let draft = if max_k > 0 { drafter.propose(&ctx_all, max_k) } else { Default::default() };
            let k_draft = draft.tokens.len();
            let mut win = Vec::with_capacity(1 + k_draft);
            win.push(*ctx_all.last().unwrap());
            win.extend_from_slice(&draft.tokens);
            let out = gpu.forward(seq2, &win).expect("spec verify");
            spec_steps += 1;
            total_proposed += k_draft;
            let mut n_acc = 0usize;
            for j in 0..k_draft {
                let (pred, _) = argmax(&out.logits[j]);
                if pred as u32 == draft.tokens[j] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            total_accepted += n_acc;
            let (bonus, _) = argmax(&out.logits[n_acc]);
            // Truncate rejected draft KV entries if any
            if n_acc < k_draft {
                let keep_len = gpu.seq_len(seq2) - (k_draft - n_acc);
                gpu.truncate(seq2, keep_len).expect("spec truncate");
            }
            for &tk in &draft.tokens[..n_acc] {
                ctx_all.push(tk);
                spec_gen.push(tk);
            }
            if spec_gen.len() <= n_tokens {
                ctx_all.push(bonus as u32);
                spec_gen.push(bonus as u32);
            }
        }
        let spec_s = t_spec.elapsed().as_secs_f64();
        let spec_tps = (spec_gen.len() - 1) as f64 / spec_s;
        let cmp_len = warm_gen.len().min(spec_gen.len());
        let exact_match = spec_gen[..cmp_len] == warm_gen[..cmp_len];
        eprintln!(
            "[spec-ngram] {} tokens in {:.3}s | {:.2} tok/s ({:.2}x vs warm-plain) | steps={spec_steps} | accepted={total_accepted}/{total_proposed} ({:.1}%) | EXACT_VS_WARM={exact_match}",
            spec_gen.len() - 1,
            spec_s,
            spec_tps,
            spec_tps / w_tps.max(1e-6),
            if total_proposed > 0 { 100.0 * total_accepted as f64 / total_proposed as f64 } else { 0.0 }
        );
        if !exact_match {
            if let Some(mi) = (0..cmp_len).find(|&k| spec_gen[k] != warm_gen[k]) {
                eprintln!("[spec-ngram] first mismatch vs warm-plain at idx {mi}: warm={} vs ngram={}", warm_gen[mi], spec_gen[mi]);
            }
        }
        gpu.close_seq(seq2);

        let w_cmp_ng = warm_gen.len().min(spec_gen.len());
        let ng_match_warm = spec_gen[..w_cmp_ng] == warm_gen[..w_cmp_ng];
        let ds_match_warm = ds_gen_saved.as_ref().map(|d| d[..d.len().min(warm_gen.len())] == warm_gen[..d.len().min(warm_gen.len())]).unwrap_or(true);
        let ds_match_ng = ds_gen_saved.as_ref().map(|d| d[..d.len().min(spec_gen.len())] == spec_gen[..d.len().min(spec_gen.len())]).unwrap_or(true);
        eprintln!(
            "[lossless-verify] dspark==warm_plain: {ds_match_warm} | ngram==warm_plain: {ng_match_warm} | dspark==ngram: {ds_match_ng} | EXACT_LOSSLESS_MATCH={}",
            ds_match_warm && ng_match_warm
        );

        if prefill_bench > 0 {
            let vocab_cap = (model.vocab as u32).min(32_000).max(2);
            let synth_ids: Vec<u32> = (0..prefill_bench)
                .map(|idx| 1 + ((idx as u32).wrapping_mul(2654435761) % (vocab_cap - 1)))
                .collect();
            let seq_pf = gpu.open_seq().expect("open_seq prefill_bench");
            let t_pf = Instant::now();
            let _ = gpu.prefill(seq_pf, &synth_ids, true).expect("prefill_bench");
            let pf_s = t_pf.elapsed().as_secs_f64();
            let pf_tps = prefill_bench as f64 / pf_s;
            eprintln!("[prefill-bench] {prefill_bench} tokens in {:.3}s | avg={pf_tps:.1} tok/s", pf_s);
            gpu.close_seq(seq_pf);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx_len, cpu_parts, cpu_threads, parity, n_tokens, prefill_bench);
        eprintln!("Built without --features cuda!");
        std::process::exit(1);
    }
}
