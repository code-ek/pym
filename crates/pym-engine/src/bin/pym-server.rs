//! pym-server: the Pym HTTP server on top of the real engine backend.
//!   pym-server --gguf MODEL.gguf [--listen 127.0.0.1:8080] [--experts exact|lane] [--state-dir D] [--trace F] [--route-trace F]
//! OpenAI chat, Responses and Anthropic routes come from pym-runtime. This binary only builds the backend, the real
//! tokenizer and the real chat template and hands them over. Run `--help` for all flags.
use pym_engine::backend::{BackendConfig, EngineBackend, ExpertMode, LaneSettingsCfg};
use pym_engine::mat::Precision;
use pym_engine::text::{GgufRenderer, GgufTokenizer};
use pym_gguf::gguf::{GgufSet, OpenOptions};
use pym_runtime::api::{build_router, AppState, ServerConfig};
use pym_runtime::drafter::{Drafter, NgramDrafter};
use pym_runtime::engine::{spawn_engine, EngineConfig};
use pym_runtime::kv::KvConfig;
use pym_runtime::metrics::Metrics;
use pym_runtime::tokenizer::Tokenizer;
use pym_runtime::trace::TraceConfig;
use pym_runtime::Backend;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

const HELP: &str = "pym-server flags
  --gguf FILE              model (single file or first shard)          REQUIRED
  --listen ADDR            default 127.0.0.1:8080
  --experts exact|lane|cuda routed expert compute, default exact (lane = pym-cpu thread team, quantised activations,
                           cuda = GPU through pym-kernels, requires --features cuda)
  --precision exact|fast|actquant   dense matmul profile, default exact
  --threads N              matmul threads, default 4
  --model-name NAME        name reported by the API, default pym
  --api-key-file FILE      bearer / x-api-key secret read from a file (env PYM_API_KEY_FILE), never printed
  --state-dir DIR          KV spill, slots and block files (survive restarts)
  --block-tokens N         KV block size, default 64 (the real model uses 256)
  --kv-ram-gb F            host RAM for KV blocks, default 2
  --chunk-idle N --chunk-busy N   prefill chunk sizes, default 512 / 128
  --max-active N           lanes, default 4
  --draft-max N / --no-draft      speculative window (prompt lookup drafter), default 4
  --trace FILE             runtime routing trace PYMTRC01 (pym-trace2sim converts it for pymsim)
  --route-trace FILE       backend routing trace directly in the pymsim format PYMTR001 (env PYM_ROUTE_TRACE)
  --reqlog FILE            one JSON line per request
  --temperature F          default sampling temperature, default 0.6
  --ctx N                  context length override
";

fn main() {
    let mut a: HashMap<String, String> = HashMap::new();
    let mut flags: Vec<String> = vec![];
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        if x == "--help" || x == "-h" {
            print!("{HELP}");
            return;
        }
        if let Some(k) = x.strip_prefix("--") {
            if k == "no-draft" {
                flags.push(k.into());
            } else if let Some(v) = it.next() {
                a.insert(k.into(), v);
            } else {
                eprintln!("flag --{k} needs a value");
                std::process::exit(2);
            }
        } else {
            eprintln!("unexpected argument {x}\n{HELP}");
            std::process::exit(2);
        }
    }
    let num = |k: &str, d: f64| a.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
    let Some(gguf) = a.get("gguf").cloned() else {
        eprint!("--gguf is required\n{HELP}");
        std::process::exit(2);
    };
    let key_file = a.get("api-key-file").cloned().or_else(|| std::env::var("PYM_API_KEY_FILE").ok());
    let api_key = key_file.and_then(|f| match std::fs::read_to_string(&f) {
        Ok(s) => Some(s.trim().to_string()).filter(|s| !s.is_empty()),
        Err(e) => {
            eprintln!("cannot read the api key file: {e}");
            std::process::exit(2);
        }
    });

    // open the files once: metadata gives the tokenizer now, the weights load in the background
    let set = match GgufSet::open_shards(&gguf, OpenOptions::default()) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("cannot open {gguf}: {e}");
            std::process::exit(1);
        }
    };
    let tokenizer = match GgufTokenizer::from_set(&set) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let think_end = tokenizer.think_end();
    let tok: Arc<dyn Tokenizer> = Arc::new(tokenizer);

    let metrics = Arc::new(Metrics::new());
    let kv = KvConfig {
        block_tokens: num("block-tokens", 64.0) as usize,
        ram_bytes: (num("kv-ram-gb", 2.0) * 1e9) as usize,
        disk_bytes: (num("kv-disk-gb", 16.0) * 1e9) as usize,
        dir: a.get("state-dir").map(std::path::PathBuf::from),
        max_slots: 512,
    };
    let ecfg = EngineConfig {
        chunk_idle: num("chunk-idle", 512.0) as usize,
        chunk_busy: num("chunk-busy", 128.0) as usize,
        max_active: num("max-active", 4.0) as usize,
        kv,
        draft_enabled: !flags.iter().any(|f| f == "no-draft"),
        draft_max: num("draft-max", 4.0) as usize,
        think_end,
        trace: a.get("trace").map(|p| TraceConfig { path: p.into(), prefill_stride: num("trace-prefill-stride", 1.0) as usize }),
        ..Default::default()
    };
    let prec = match a.get("precision").map(|s| s.as_str()) {
        Some("fast") => Precision::Fast,
        Some("actquant") => Precision::ActQuant,
        _ => Precision::Exact,
    };
    let experts = match a.get("experts").map(|s| s.as_str()) {
        Some("lane") => ExpertMode::Lane(LaneSettingsCfg::default()),
        #[cfg(feature = "cuda")]
        Some("cuda") => ExpertMode::Cuda { device: 0 },
        _ => ExpertMode::Exact,
    };
    let bcfg = BackendConfig {
        max_seqs: num("max-active", 4.0) as usize,
        precision: prec,
        threads: num("threads", 4.0) as usize,
        experts,
        ctx_len: a.get("ctx").and_then(|v| v.parse().ok()),
        route_trace: a.get("route-trace").map(std::path::PathBuf::from).or_else(|| std::env::var("PYM_ROUTE_TRACE").ok().map(Into::into)),
        replay_window: num("replay-window", 128.0) as usize,
        ..Default::default()
    };
    let use_gpu = a.get("experts").map(|s| s.as_str()) == Some("gpu");
    let gpu_ctx = a.get("ctx").and_then(|v| v.parse::<usize>().ok()).unwrap_or(16384);
    let gpu_max_active = num("max-active", 4.0) as usize;
    let gpu_cpu_parts = num("cpu-parts", 4.0) as usize;
    let gpu_cpu_threads = num("cpu-threads", 9.0) as usize;
    let set2 = set.clone();
    let loader: pym_runtime::engine::Loader = Box::new(move || {
        let t0 = std::time::Instant::now();
        #[cfg(feature = "cuda")]
        if use_gpu {
            let model = pym_engine::weights::Model::load(set2, &pym_engine::weights::LoadOptions { cache_dense_max_elems: 0 })?;
            eprintln!("[pym] model metadata loaded in {:.2}s ({} layers)", t0.elapsed().as_secs_f64(), model.n_layers());
            let gcfg = pym_engine::gpu_forward::GpuConfig {
                max_seqs: gpu_max_active,
                max_window: 16,
                ctx_len: gpu_ctx,
                cpu_parts: gpu_cpu_parts,
                cpu_threads_per_part: gpu_cpu_threads,
                ..Default::default()
            };
            let be = pym_engine::gpu_forward::GpuBackend::new(Arc::new(model), gcfg)?;
            eprintln!("[pym] GPU Design-B backend ready in {:.2}s", t0.elapsed().as_secs_f64());
            return Ok(Box::new(be) as Box<dyn Backend>);
        }
        let _ = (use_gpu, gpu_ctx, gpu_max_active, gpu_cpu_parts, gpu_cpu_threads);
        let model = pym_engine::weights::Model::load(set2, &Default::default())?;
        eprintln!("[pym] model loaded in {:.2}s ({} layers)", t0.elapsed().as_secs_f64(), model.n_layers());
        let be = EngineBackend::new(Arc::new(model), bcfg)?;
        eprintln!("[pym] experts: {}", be.experts_name());
        Ok(Box::new(be) as Box<dyn Backend>)
    });
    let drafter: Option<pym_runtime::drafter::DrafterFactory> = Some(Box::new(|| Box::new(NgramDrafter::new()) as Box<dyn Drafter>));
    let engine = spawn_engine(loader, ecfg, drafter, metrics);
    let scfg = ServerConfig {
        model_name: a.get("model-name").cloned().unwrap_or_else(|| "pym".into()),
        api_key,
        heartbeat: Duration::from_secs_f64(num("heartbeat-s", 10.0)),
        default_temperature: num("temperature", 0.6) as f32,
        reqlog: a.get("reqlog").map(std::path::PathBuf::from),
        ..Default::default()
    };
    let state = AppState::new(scfg, engine.clone(), tok, Arc::new(GgufRenderer));
    let listen = a.get("listen").cloned().unwrap_or_else(|| "127.0.0.1:8080".into());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime");
    rt.block_on(async move {
        let listener = match tokio::net::TcpListener::bind(&listen).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("cannot listen on {listen}: {e}");
                std::process::exit(1);
            }
        };
        eprintln!("[pym] listening on {} (model loading in the background, /readyz tells when it is up)", listener.local_addr().unwrap());
        let app = build_router(state);
        let eng = engine.clone();
        let shutdown = async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("sigterm handler");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            eprintln!("[pym] shutting down, saving the cache");
            let e2 = eng.clone();
            let _ = tokio::task::spawn_blocking(move || e2.shutdown()).await;
        };
        if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
            eprintln!("[pym] server error: {e}");
        }
    });
}
