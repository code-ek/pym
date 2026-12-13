//! pym-serve: the Pym server with a mock or synthetic backend (the real GPU backend plugs in through `Backend`).
//! Run: cargo run -p pym-runtime --bin pym-serve -- --backend mock --listen 127.0.0.1:8080
//! Flags are listed by --help. The API key is read from a FILE (--api-key-file or PYM_API_KEY_FILE) and never printed.
use pym_runtime::api::{build_router, AppState, ServerConfig};
use pym_runtime::drafter::{Drafter, NgramDrafter};
use pym_runtime::engine::{spawn_engine, EngineConfig};
use pym_runtime::kv::KvConfig;
use pym_runtime::metrics::Metrics;
use pym_runtime::mock::{MockBackend, MockConfig};
use pym_runtime::synth::{SynthBackend, SynthConfig};
use pym_runtime::template::DeepseekV41;
use pym_runtime::tokenizer::ByteTokenizer;
use pym_runtime::trace::TraceConfig;
use pym_runtime::Backend;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

const HELP: &str = "pym-serve flags (all optional)
  --listen ADDR            default 127.0.0.1:8080
  --backend mock|synth     default mock
  --model-name NAME        default pym
  --api-key-file FILE      bearer / x-api-key secret read from a file (env PYM_API_KEY_FILE)
  --state-dir DIR          KV spill, slots and block files live here (survive restarts)
  --block-tokens N         KV block size, default 256
  --kv-ram-gb F            host RAM budget for KV blocks, default 8
  --kv-disk-gb F           disk budget for spilled blocks, default 64
  --chunk-idle N           prefill chunk when nothing decodes, default 8192
  --chunk-busy N           prefill chunk while another request decodes, default 1024
  --max-active N           lanes in use at once, default 4
  --draft-max N            longest draft window, default 4
  --no-draft               switch drafting off
  --trace FILE             expert routing trace (PYMTRC01)
  --trace-prefill-stride N 0 = no prefill rows, 1 = all, n = every n-th, default 8
  --reqlog FILE            one JSON line per request
  --heartbeat-s F          SSE keep-alive period, default 10
  --ctx N                  context length of the mock / synth model
  --load-delay-ms N        pretend the model takes this long to load (tests /readyz)
  --mock-step-ms F --mock-prefill-us N --mock-window-us N   mock timing knobs
  --temperature F          default sampling temperature, default 0.6
";

fn main() {
    let mut a: HashMap<String, String> = HashMap::new();
    let mut flags: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1).peekable();
    while let Some(x) = it.next() {
        if x == "--help" || x == "-h" {
            print!("{HELP}");
            return;
        }
        if let Some(k) = x.strip_prefix("--") {
            if matches!(k, "no-draft") {
                flags.push(k.to_string());
            } else if let Some(v) = it.next() {
                a.insert(k.to_string(), v);
            } else {
                eprintln!("flag --{k} needs a value");
                std::process::exit(2);
            }
        } else {
            eprintln!("unexpected argument {x}\n{HELP}");
            std::process::exit(2);
        }
    }
    let get = |k: &str, d: &str| a.get(k).cloned().unwrap_or_else(|| d.to_string());
    let num = |k: &str, d: f64| a.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);

    let key_file = a.get("api-key-file").cloned().or_else(|| std::env::var("PYM_API_KEY_FILE").ok());
    let api_key = key_file.and_then(|f| match std::fs::read_to_string(&f) {
        Ok(s) => Some(s.trim().to_string()).filter(|s| !s.is_empty()),
        Err(e) => {
            eprintln!("cannot read the api key file: {e}");
            std::process::exit(2);
        }
    });

    let metrics = Arc::new(Metrics::new());
    let kv = KvConfig {
        block_tokens: num("block-tokens", 256.0) as usize,
        ram_bytes: (num("kv-ram-gb", 8.0) * 1e9) as usize,
        disk_bytes: (num("kv-disk-gb", 64.0) * 1e9) as usize,
        dir: a.get("state-dir").map(std::path::PathBuf::from),
        max_slots: 512,
    };
    let ecfg = EngineConfig {
        chunk_idle: num("chunk-idle", 8192.0) as usize,
        chunk_busy: num("chunk-busy", 1024.0) as usize,
        max_active: num("max-active", 4.0) as usize,
        kv,
        draft_enabled: !flags.iter().any(|f| f == "no-draft"),
        draft_max: num("draft-max", 4.0) as usize,
        trace: a.get("trace").map(|p| TraceConfig { path: p.into(), prefill_stride: num("trace-prefill-stride", 8.0) as usize }),
        ..Default::default()
    };
    let backend_name = get("backend", "mock");
    let ctx = a.get("ctx").and_then(|v| v.parse::<usize>().ok());
    let load_delay = num("load-delay-ms", 0.0) as u64;
    let (mstep, mpre, mwin) = (num("mock-step-ms", 3.0), num("mock-prefill-us", 5.0) as u64, num("mock-window-us", 300.0) as u64);
    let loader: pym_runtime::engine::Loader = Box::new(move || {
        std::thread::sleep(Duration::from_millis(load_delay));
        let b: Box<dyn Backend> = match backend_name.as_str() {
            "mock" => {
                let mut c = MockConfig { step_ms: mstep, prefill_us_per_token: mpre, extra_window_us: mwin, ..Default::default() };
                if let Some(x) = ctx {
                    c.ctx_len = x;
                }
                Box::new(MockBackend::new(c))
            }
            "synth" => {
                let mut c = SynthConfig::default();
                if let Some(x) = ctx {
                    c.ctx_len = x;
                }
                Box::new(SynthBackend::new(c))
            }
            other => return Err(format!("unknown backend {other}: use mock or synth")),
        };
        Ok(b)
    });
    let drafter: Option<pym_runtime::drafter::DrafterFactory> = Some(Box::new(|| Box::new(NgramDrafter::new()) as Box<dyn Drafter>));
    let engine = spawn_engine(loader, ecfg, drafter, metrics);
    let scfg = ServerConfig {
        model_name: get("model-name", "pym"),
        api_key,
        heartbeat: Duration::from_secs_f64(num("heartbeat-s", 10.0)),
        default_temperature: num("temperature", 0.6) as f32,
        reqlog: a.get("reqlog").map(std::path::PathBuf::from),
        ..Default::default()
    };
    let state = AppState::new(scfg, engine.clone(), Arc::new(ByteTokenizer::new()), Arc::new(DeepseekV41));
    let listen = get("listen", "127.0.0.1:8080");
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime");
    rt.block_on(async move {
        let listener = match tokio::net::TcpListener::bind(&listen).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("cannot listen on {listen}: {e}");
                std::process::exit(1);
            }
        };
        eprintln!("[pym] listening on {} (backend loading in the background, /readyz tells when it is up)", listener.local_addr().unwrap());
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
