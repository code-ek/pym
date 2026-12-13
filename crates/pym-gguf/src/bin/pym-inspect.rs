//! pym-inspect: print what is inside GGUF files without reading the weights.
//!
//!   pym-inspect <first-shard.gguf | file.gguf ...> [--json] [--tensors] [--allow-truncated]
//!
//! One path that looks like `name-00001-of-00008.gguf` opens every sibling shard that exists.
//! Several paths open exactly those files (for example the shards plus the separate Engram file).
//! `--allow-truncated` accepts header-only copies of files. Only the header pages of each file are touched.

use pym_gguf::gguf::{GgufSet, OpenOptions};
use pym_gguf::inspect;
use std::path::PathBuf;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: pym-inspect <first-shard.gguf | files...> [--json] [--tensors] [--allow-truncated]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut paths: Vec<PathBuf> = vec![];
    let (mut json, mut tensors, mut trunc) = (false, false, false);
    for a in std::env::args().skip(1) {
        match a.as_str() {
            "--json" => json = true,
            "--tensors" => tensors = true,
            "--allow-truncated" => trunc = true,
            "-h" | "--help" => return usage(),
            s if s.starts_with("--") => {
                eprintln!("unknown option {s}");
                return usage();
            }
            _ => paths.push(PathBuf::from(a)),
        }
    }
    if paths.is_empty() {
        return usage();
    }
    let opts = OpenOptions { allow_truncated: trunc };
    let set = if paths.len() == 1 { GgufSet::open_shards(&paths[0], opts) } else { GgufSet::open_paths(&paths, opts) };
    let set = match set {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match inspect::build(&set, tensors) {
        Ok(r) => {
            if json {
                println!("{}", serde_json::to_string_pretty(&r.json).unwrap());
            } else {
                print!("{}", r.text);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
