//! Expert routing trace: which experts the router picked for every token and layer.
//!
//! Plain summary: this file is the real data the expert cache simulator (pym-sim) will replay. One binary file per
//! run, written while serving. `pym-trace-cat` prints it as JSON lines.
//!
//! Format PYMTRC01 (little endian)
//!   header 16 bytes: "PYMTRC01", n_layers u16, topk u16, n_experts u16, flags u16 (bit0: prefill sampled)
//!   record kind 1 REQ_BEGIN : u8 1, u64 req, u32 prompt_tokens, u32 cached_tokens, u8 class
//!   record kind 2 TOKEN     : u8 2, u64 req, u32 pos, u8 phase, u32 token, then n_layers*topk u16 expert ids
//!   record kind 3 REQ_END   : u8 3, u64 req, u8 finish (0 stop,1 length,2 cancelled,3 error), u32 completion_tokens
//! phase: 0 prefill, 1 decode, 2 verify window token that was kept, 3 verify window token that was rolled back
//! (rejected draft: it still cost expert reads, so the simulator needs it), 4 window replay after a cache restore.
use crate::types::{FinishReason, RequestClass, TokenId};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const PH_PREFILL: u8 = 0;
pub const PH_DECODE: u8 = 1;
pub const PH_VERIFY_KEPT: u8 = 2;
pub const PH_VERIFY_REJECTED: u8 = 3;
pub const PH_REPLAY: u8 = 4;

#[derive(Clone, Debug)]
pub struct TraceConfig {
    pub path: PathBuf,
    /// 0 = do not record prefill tokens, 1 = all, n = every n-th prefill token
    pub prefill_stride: usize,
}

pub struct TraceWriter {
    w: BufWriter<File>,
    n_layers: usize,
    topk: usize,
    prefill_stride: usize,
    last_flush: Instant,
    pub records: u64,
    pub errors: u64,
}

impl TraceWriter {
    pub fn create(cfg: &TraceConfig, n_layers: usize, topk: usize, n_experts: usize) -> std::io::Result<Self> {
        let mut w = BufWriter::new(File::create(&cfg.path)?);
        w.write_all(b"PYMTRC01")?;
        w.write_all(&(n_layers as u16).to_le_bytes())?;
        w.write_all(&(topk as u16).to_le_bytes())?;
        w.write_all(&(n_experts as u16).to_le_bytes())?;
        let flags: u16 = if cfg.prefill_stride > 1 { 1 } else { 0 };
        w.write_all(&flags.to_le_bytes())?;
        Ok(Self { w, n_layers, topk, prefill_stride: cfg.prefill_stride, last_flush: Instant::now(), records: 0, errors: 0 })
    }

    pub fn wants_prefill(&self) -> bool {
        self.prefill_stride > 0
    }

    pub fn begin(&mut self, req: u64, prompt: usize, cached: usize, class: RequestClass) {
        let mut b = Vec::with_capacity(18);
        b.push(1u8);
        b.extend_from_slice(&req.to_le_bytes());
        b.extend_from_slice(&(prompt as u32).to_le_bytes());
        b.extend_from_slice(&(cached as u32).to_le_bytes());
        b.push(class as u8);
        self.put(&b);
    }

    /// `experts` has n_layers*topk ids
    pub fn token(&mut self, req: u64, pos: usize, phase: u8, token: TokenId, experts: &[u16]) {
        if phase == PH_PREFILL {
            if self.prefill_stride == 0 || pos % self.prefill_stride != 0 {
                return;
            }
        }
        debug_assert_eq!(experts.len(), self.n_layers * self.topk);
        let mut b = Vec::with_capacity(18 + experts.len() * 2);
        b.push(2u8);
        b.extend_from_slice(&req.to_le_bytes());
        b.extend_from_slice(&(pos as u32).to_le_bytes());
        b.push(phase);
        b.extend_from_slice(&token.to_le_bytes());
        for e in experts {
            b.extend_from_slice(&e.to_le_bytes());
        }
        self.put(&b);
    }

    pub fn end(&mut self, req: u64, reason: FinishReason, completion: usize) {
        let mut b = Vec::with_capacity(14);
        b.push(3u8);
        b.extend_from_slice(&req.to_le_bytes());
        b.push(match reason {
            FinishReason::Stop => 0,
            FinishReason::Length => 1,
            FinishReason::Cancelled => 2,
            FinishReason::Error => 3,
        });
        b.extend_from_slice(&(completion as u32).to_le_bytes());
        self.put(&b);
        let _ = self.w.flush();
    }

    fn put(&mut self, b: &[u8]) {
        if self.w.write_all(b).is_err() {
            self.errors += 1;
        }
        self.records += 1;
        if self.last_flush.elapsed() > Duration::from_secs(1) {
            let _ = self.w.flush();
            self.last_flush = Instant::now();
        }
    }

    pub fn flush(&mut self) {
        let _ = self.w.flush();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TraceRecord {
    Begin { req: u64, prompt: u32, cached: u32, class: u8 },
    Token { req: u64, pos: u32, phase: u8, token: u32, experts: Vec<u16> },
    End { req: u64, finish: u8, completion: u32 },
}

#[derive(Clone, Debug)]
pub struct TraceFile {
    pub n_layers: usize,
    pub topk: usize,
    pub n_experts: usize,
    pub flags: u16,
    pub records: Vec<TraceRecord>,
}

pub fn read_trace(path: &Path) -> std::io::Result<TraceFile> {
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let mut buf = Vec::new();
    File::open(path)?.read_to_end(&mut buf)?;
    if buf.len() < 16 || &buf[..8] != b"PYMTRC01" {
        return Err(bad("not a PYMTRC01 file"));
    }
    let n_layers = u16::from_le_bytes([buf[8], buf[9]]) as usize;
    let topk = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    let n_experts = u16::from_le_bytes([buf[12], buf[13]]) as usize;
    let flags = u16::from_le_bytes([buf[14], buf[15]]);
    let mut i = 16;
    let mut records = Vec::new();
    let w = n_layers * topk;
    while i < buf.len() {
        match buf[i] {
            1 => {
                if i + 18 > buf.len() {
                    break; // truncated tail of a crashed run
                }
                records.push(TraceRecord::Begin {
                    req: u64::from_le_bytes(buf[i + 1..i + 9].try_into().unwrap()),
                    prompt: u32::from_le_bytes(buf[i + 9..i + 13].try_into().unwrap()),
                    cached: u32::from_le_bytes(buf[i + 13..i + 17].try_into().unwrap()),
                    class: buf[i + 17],
                });
                i += 18;
            }
            2 => {
                let len = 18 + w * 2;
                if i + len > buf.len() {
                    break;
                }
                let experts = buf[i + 18..i + len].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                records.push(TraceRecord::Token {
                    req: u64::from_le_bytes(buf[i + 1..i + 9].try_into().unwrap()),
                    pos: u32::from_le_bytes(buf[i + 9..i + 13].try_into().unwrap()),
                    phase: buf[i + 13],
                    token: u32::from_le_bytes(buf[i + 14..i + 18].try_into().unwrap()),
                    experts,
                });
                i += len;
            }
            3 => {
                if i + 14 > buf.len() {
                    break;
                }
                records.push(TraceRecord::End {
                    req: u64::from_le_bytes(buf[i + 1..i + 9].try_into().unwrap()),
                    finish: buf[i + 9],
                    completion: u32::from_le_bytes(buf[i + 10..i + 14].try_into().unwrap()),
                });
                i += 14;
            }
            _ => return Err(bad("unknown record kind")),
        }
    }
    Ok(TraceFile { n_layers, topk, n_experts, flags, records })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_read_roundtrip() {
        let p = std::env::temp_dir().join(format!("pym-trace-test-{}.trc", std::process::id()));
        let cfg = TraceConfig { path: p.clone(), prefill_stride: 1 };
        let mut w = TraceWriter::create(&cfg, 2, 3, 16).unwrap();
        w.begin(7, 10, 4, RequestClass::Main);
        w.token(7, 4, PH_PREFILL, 65, &[1, 2, 3, 4, 5, 6]);
        w.token(7, 10, PH_VERIFY_REJECTED, 66, &[7, 8, 9, 10, 11, 12]);
        w.end(7, FinishReason::Length, 2);
        w.flush();
        let t = read_trace(&p).unwrap();
        assert_eq!((t.n_layers, t.topk, t.n_experts), (2, 3, 16));
        assert_eq!(t.records.len(), 4);
        assert_eq!(t.records[2], TraceRecord::Token { req: 7, pos: 10, phase: 3, token: 66, experts: vec![7, 8, 9, 10, 11, 12] });
        let _ = std::fs::remove_file(p);
    }
    #[test]
    fn prefill_stride_samples() {
        let p = std::env::temp_dir().join(format!("pym-trace-test2-{}.trc", std::process::id()));
        let cfg = TraceConfig { path: p.clone(), prefill_stride: 4 };
        let mut w = TraceWriter::create(&cfg, 1, 1, 8).unwrap();
        for pos in 0..16 {
            w.token(1, pos, PH_PREFILL, 0, &[1]);
        }
        w.flush();
        assert_eq!(read_trace(&p).unwrap().records.len(), 4);
        let _ = std::fs::remove_file(p);
    }
}
