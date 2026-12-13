//! Print a PYMTRC01 expert routing trace as JSON lines (one header line, then one line per record).
//! Usage: pym-trace-cat FILE [--no-tokens]   (--no-tokens prints only request begin and end lines)
use pym_runtime::trace::{read_trace, TraceRecord};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: pym-trace-cat FILE [--no-tokens]");
        std::process::exit(2);
    };
    let no_tokens = args.iter().any(|a| a == "--no-tokens");
    let t = match read_trace(std::path::Path::new(path)) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read trace: {e}");
            std::process::exit(1);
        }
    };
    println!("{}", serde_json::json!({"kind": "header", "n_layers": t.n_layers, "topk": t.topk, "n_experts": t.n_experts, "flags": t.flags, "records": t.records.len()}));
    for r in &t.records {
        let j = match r {
            TraceRecord::Begin { req, prompt, cached, class } => serde_json::json!({"kind": "begin", "req": req, "prompt": prompt, "cached": cached, "class": class}),
            TraceRecord::End { req, finish, completion } => serde_json::json!({"kind": "end", "req": req, "finish": finish, "completion": completion}),
            TraceRecord::Token { req, pos, phase, token, experts } => {
                if no_tokens {
                    continue;
                }
                serde_json::json!({"kind": "token", "req": req, "pos": pos, "phase": phase, "token": token, "experts": experts})
            }
        };
        println!("{j}");
    }
}
