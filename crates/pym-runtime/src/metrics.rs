//! Metrics and the request log.
//! - `Metrics`: counters and small histograms, printed as Prometheus text on /metrics and as JSON on /admin/status
//! - `ReqLog`: one JSON line per request, metadata only (never message text). Field names follow the old gateway
//!   REQLOG so the same analysis scripts work.
use crate::kv::KvStats;
use crate::types::Timings;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

pub struct Hist {
    bounds: Vec<f64>,
    counts: Vec<AtomicU64>,
    sum_milli: AtomicU64,
    n: AtomicU64,
    max_milli: AtomicU64,
}

impl Hist {
    pub fn new(bounds: &[f64]) -> Self {
        Self { bounds: bounds.to_vec(), counts: (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect(), sum_milli: AtomicU64::new(0), n: AtomicU64::new(0), max_milli: AtomicU64::new(0) }
    }
    pub fn observe(&self, v: f64) {
        let i = self.bounds.iter().position(|b| v <= *b).unwrap_or(self.bounds.len());
        self.counts[i].fetch_add(1, Relaxed);
        let m = (v * 1000.0) as u64;
        self.sum_milli.fetch_add(m, Relaxed);
        self.n.fetch_add(1, Relaxed);
        self.max_milli.fetch_max(m, Relaxed);
    }
    pub fn count(&self) -> u64 {
        self.n.load(Relaxed)
    }
    pub fn mean(&self) -> f64 {
        let n = self.count();
        if n == 0 {
            0.0
        } else {
            self.sum_milli.load(Relaxed) as f64 / 1000.0 / n as f64
        }
    }
    pub fn max(&self) -> f64 {
        self.max_milli.load(Relaxed) as f64 / 1000.0
    }
    fn prom(&self, name: &str, out: &mut String) {
        let mut acc = 0u64;
        for (i, b) in self.bounds.iter().enumerate() {
            acc += self.counts[i].load(Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{b}\"}} {acc}\n"));
        }
        acc += self.counts[self.bounds.len()].load(Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {acc}\n{name}_sum {}\n{name}_count {}\n", self.sum_milli.load(Relaxed) as f64 / 1000.0, self.count()));
    }
}

pub struct Metrics {
    pub started: Instant,
    pub requests: AtomicU64,
    pub requests_active: AtomicU64,
    pub requests_waiting: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub requests_failed: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub draft_proposed: AtomicU64,
    pub draft_accepted: AtomicU64,
    pub decode_steps: AtomicU64,
    pub forced_think_end: AtomicU64,
    pub resume_reconnects: AtomicU64,
    pub http_errors: AtomicU64,
    pub last_activity_ms: AtomicU64,
    pub step_ms: Hist,
    pub accept_len: Hist,
    pub prefill_tok_s: Hist,
    pub queue_ms: Hist,
    pub ttft_ms: Hist,
    pub kv: Mutex<KvStats>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            requests: AtomicU64::new(0),
            requests_active: AtomicU64::new(0),
            requests_waiting: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            draft_proposed: AtomicU64::new(0),
            draft_accepted: AtomicU64::new(0),
            decode_steps: AtomicU64::new(0),
            forced_think_end: AtomicU64::new(0),
            resume_reconnects: AtomicU64::new(0),
            http_errors: AtomicU64::new(0),
            last_activity_ms: AtomicU64::new(0),
            step_ms: Hist::new(&[1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 250.0, 1000.0]),
            accept_len: Hist::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]),
            prefill_tok_s: Hist::new(&[100.0, 500.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 10000.0]),
            queue_ms: Hist::new(&[1.0, 10.0, 100.0, 1000.0, 10000.0]),
            ttft_ms: Hist::new(&[50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 20000.0, 90000.0]),
            kv: Mutex::new(KvStats::default()),
        }
    }

    pub fn touch(&self) {
        self.last_activity_ms.store(self.started.elapsed().as_millis() as u64, Relaxed);
    }

    pub fn idle_seconds(&self) -> f64 {
        let now = self.started.elapsed().as_millis() as u64;
        if self.requests_active.load(Relaxed) > 0 || self.requests_waiting.load(Relaxed) > 0 {
            return 0.0;
        }
        (now.saturating_sub(self.last_activity_ms.load(Relaxed))) as f64 / 1000.0
    }

    pub fn record_finish(&self, t: &Timings, prompt_tokens: usize, completion: usize, cancelled: bool, failed: bool) {
        self.requests.fetch_add(1, Relaxed);
        self.prompt_tokens.fetch_add(prompt_tokens as u64, Relaxed);
        self.cached_tokens.fetch_add(t.cache_n as u64, Relaxed);
        self.completion_tokens.fetch_add(completion as u64, Relaxed);
        self.draft_proposed.fetch_add(t.draft_n as u64, Relaxed);
        self.draft_accepted.fetch_add(t.draft_n_accepted as u64, Relaxed);
        if cancelled {
            self.requests_cancelled.fetch_add(1, Relaxed);
        }
        if failed {
            self.requests_failed.fetch_add(1, Relaxed);
        }
        if t.forced_think_end {
            self.forced_think_end.fetch_add(1, Relaxed);
        }
        self.queue_ms.observe(t.queue_ms);
        if t.prompt_ms > 0.0 && t.prompt_n > 0 {
            self.prefill_tok_s.observe(t.prompt_n as f64 / (t.prompt_ms / 1000.0));
        }
        self.touch();
    }

    pub fn prometheus(&self) -> String {
        let mut o = String::new();
        let c = |o: &mut String, n: &str, v: u64| o.push_str(&format!("# TYPE {n} counter\n{n} {v}\n"));
        let g = |o: &mut String, n: &str, v: f64| o.push_str(&format!("# TYPE {n} gauge\n{n} {v}\n"));
        c(&mut o, "pym_requests_total", self.requests.load(Relaxed));
        c(&mut o, "pym_requests_cancelled_total", self.requests_cancelled.load(Relaxed));
        c(&mut o, "pym_requests_failed_total", self.requests_failed.load(Relaxed));
        c(&mut o, "pym_prompt_tokens_total", self.prompt_tokens.load(Relaxed));
        c(&mut o, "pym_cached_prompt_tokens_total", self.cached_tokens.load(Relaxed));
        c(&mut o, "pym_completion_tokens_total", self.completion_tokens.load(Relaxed));
        c(&mut o, "pym_draft_tokens_proposed_total", self.draft_proposed.load(Relaxed));
        c(&mut o, "pym_draft_tokens_accepted_total", self.draft_accepted.load(Relaxed));
        c(&mut o, "pym_decode_steps_total", self.decode_steps.load(Relaxed));
        c(&mut o, "pym_forced_think_end_total", self.forced_think_end.load(Relaxed));
        c(&mut o, "pym_stream_reconnects_total", self.resume_reconnects.load(Relaxed));
        c(&mut o, "pym_http_errors_total", self.http_errors.load(Relaxed));
        g(&mut o, "pym_requests_active", self.requests_active.load(Relaxed) as f64);
        g(&mut o, "pym_requests_waiting", self.requests_waiting.load(Relaxed) as f64);
        g(&mut o, "pym_idle_seconds", self.idle_seconds());
        g(&mut o, "pym_uptime_seconds", self.started.elapsed().as_secs_f64());
        let kv = self.kv.lock().unwrap().clone();
        g(&mut o, "pym_kv_ram_bytes", kv.ram_bytes as f64);
        g(&mut o, "pym_kv_disk_bytes", kv.disk_bytes as f64);
        g(&mut o, "pym_kv_nodes", kv.nodes as f64);
        g(&mut o, "pym_kv_slots", kv.slots as f64);
        c(&mut o, "pym_kv_lookup_tokens_total", kv.lookup_tokens);
        c(&mut o, "pym_kv_hit_tokens_total", kv.hit_tokens);
        c(&mut o, "pym_kv_tail_hit_tokens_total", kv.tail_hit_tokens);
        c(&mut o, "pym_kv_spills_total", kv.spills);
        c(&mut o, "pym_kv_drops_total", kv.drops);
        c(&mut o, "pym_kv_disk_loads_total", kv.disk_loads);
        c(&mut o, "pym_kv_disk_load_failures_total", kv.disk_load_failures);
        self.step_ms.prom("pym_step_ms", &mut o);
        self.accept_len.prom("pym_accept_len", &mut o);
        self.prefill_tok_s.prom("pym_prefill_tok_s", &mut o);
        self.queue_ms.prom("pym_queue_ms", &mut o);
        self.ttft_ms.prom("pym_ttft_ms", &mut o);
        o
    }

    pub fn json(&self) -> serde_json::Value {
        let kv = self.kv.lock().unwrap().clone();
        let prop = self.draft_proposed.load(Relaxed);
        serde_json::json!({
            "uptime_s": self.started.elapsed().as_secs_f64(),
            "idle_s": self.idle_seconds(),
            "requests": self.requests.load(Relaxed),
            "active": self.requests_active.load(Relaxed),
            "waiting": self.requests_waiting.load(Relaxed),
            "cancelled": self.requests_cancelled.load(Relaxed),
            "failed": self.requests_failed.load(Relaxed),
            "prompt_tokens": self.prompt_tokens.load(Relaxed),
            "cached_tokens": self.cached_tokens.load(Relaxed),
            "completion_tokens": self.completion_tokens.load(Relaxed),
            "decode_steps": self.decode_steps.load(Relaxed),
            "step_ms_mean": self.step_ms.mean(),
            "step_ms_max": self.step_ms.max(),
            "accept_len_mean": self.accept_len.mean(),
            "draft_proposed": prop,
            "draft_accepted": self.draft_accepted.load(Relaxed),
            "draft_accept_rate": if prop > 0 { self.draft_accepted.load(Relaxed) as f64 / prop as f64 } else { 0.0 },
            "kv": {
                "nodes": kv.nodes, "slots": kv.slots, "ram_bytes": kv.ram_bytes, "disk_bytes": kv.disk_bytes,
                "lookup_tokens": kv.lookup_tokens, "hit_tokens": kv.hit_tokens, "tail_hit_tokens": kv.tail_hit_tokens,
                "hit_rate": if kv.lookup_tokens > 0 { kv.hit_tokens as f64 / kv.lookup_tokens as f64 } else { 0.0 },
                "spills": kv.spills, "drops": kv.drops, "disk_loads": kv.disk_loads, "disk_load_failures": kv.disk_load_failures,
                "over_budget_events": kv.over_budget_events, "restored_nodes": kv.restored_nodes,
            }
        })
    }
}

pub struct ReqLog {
    path: Option<PathBuf>,
    lock: Mutex<()>,
}

impl ReqLog {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self { path, lock: Mutex::new(()) }
    }
    pub fn write(&self, rec: &serde_json::Value) {
        let Some(p) = &self.path else { return };
        let _g = self.lock.lock().unwrap();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "{}", rec);
        }
    }
}
