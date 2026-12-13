//! Routing traces: the runtime writes PYMTRC01 (pym-runtime/src/trace.rs), the cache simulator reads PYMTR001
//! (pym-sim/src/trace.rs). This module converts one into the other, so a real run produces real input for `pymsim`.
//! The backend can also write PYMTR001 directly (BackendConfig.route_trace / env PYM_ROUTE_TRACE), see backend.rs.

use pym_runtime::trace::{read_trace, TraceRecord, PH_PREFILL};
use pym_sim::trace::{Kind, Trace};
use std::path::Path;

/// One runtime request becomes one simulator session. Prefill rows (phase 0 and the cache restore replay, phase 4)
/// are `Kind::Prefill`, decode and both kinds of verify rows (kept and rejected, which still cost expert reads) are `Kind::Decode`.
pub fn runtime_trace_to_sim(path: &Path, label: &str) -> Result<Trace, String> {
    let f = read_trace(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut tr = Trace::new(label, false, f.n_layers, f.n_experts, f.topk);
    let mut session_of: std::collections::HashMap<u64, u32> = Default::default();
    for r in &f.records {
        match r {
            TraceRecord::Begin { req, .. } => {
                let n = session_of.len() as u32;
                session_of.entry(*req).or_insert(n);
            }
            TraceRecord::Token { req, phase, experts, .. } => {
                let n = session_of.len() as u32;
                let s = *session_of.entry(*req).or_insert(n);
                let kind = if *phase == PH_PREFILL || *phase == pym_runtime::trace::PH_REPLAY { Kind::Prefill } else { Kind::Decode };
                tr.push(s, kind, experts);
            }
            TraceRecord::End { .. } => {}
        }
    }
    Ok(tr)
}
