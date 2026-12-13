//! Expert-routing trace: for every token and every layer, the k routed expert ids.
//!
//! Two on-disk formats are understood:
//! 1. `PYMTR001`, our own format (written by `TraceWriter`, meant to be emitted by the Pym runtime).
//! 2. The old Maya engine's `DS4_ROUTE_TRACE` binary ('P' and 'R' records, see `from_maya_rtrace`).
//!
//! PYMTR001 layout, all little endian:
//!   magic[8] = "PYMTR001", u32 layers, u32 experts_per_layer, u32 k, u32 flags (bit0 = synthetic),
//!   u32 label_len, label bytes (utf8), then repeated token records until EOF:
//!     u32 session_id, u8 kind (0 = prefill token, 1 = decode token), then layers*k u16 expert ids
//!     (0xFFFF = no pick in that slot).

use std::io::{self, Read, Write};

pub const NONE: u16 = 0xFFFF;
pub const MAGIC: &[u8; 8] = b"PYMTR001";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Prefill = 0,
    Decode = 1,
}

#[derive(Clone, Debug)]
pub struct TokenMeta {
    pub session: u32,
    pub kind: Kind,
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub label: String,
    pub synthetic: bool,
    pub layers: usize,
    pub experts: usize,
    pub k: usize,
    pub meta: Vec<TokenMeta>,
    /// flat: token-major, then layer, then k
    pub picks: Vec<u16>,
}

impl Trace {
    pub fn new(label: &str, synthetic: bool, layers: usize, experts: usize, k: usize) -> Self {
        Trace { label: label.to_string(), synthetic, layers, experts, k, meta: vec![], picks: vec![] }
    }
    pub fn n_tokens(&self) -> usize {
        self.meta.len()
    }
    pub fn picks_at(&self, tok: usize, layer: usize) -> &[u16] {
        let o = (tok * self.layers + layer) * self.k;
        &self.picks[o..o + self.k]
    }
    /// Push one token. `ids` is layers*k long.
    pub fn push(&mut self, session: u32, kind: Kind, ids: &[u16]) {
        assert_eq!(ids.len(), self.layers * self.k);
        self.meta.push(TokenMeta { session, kind });
        self.picks.extend_from_slice(ids);
    }
    pub fn n_decode(&self) -> usize {
        self.meta.iter().filter(|m| m.kind == Kind::Decode).count()
    }
    pub fn n_sessions(&self) -> usize {
        let mut v: Vec<u32> = self.meta.iter().map(|m| m.session).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    }

    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let mut tw = TraceWriter::new(w, &self.label, self.synthetic, self.layers, self.experts, self.k)?;
        for t in 0..self.n_tokens() {
            let o = t * self.layers * self.k;
            tw.token(self.meta[t].session, self.meta[t].kind, &self.picks[o..o + self.layers * self.k])?;
        }
        Ok(())
    }

    pub fn read<R: Read>(r: &mut R) -> io::Result<Trace> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a PYMTR001 file"));
        }
        let rd32 = |r: &mut R| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let layers = rd32(r)? as usize;
        let experts = rd32(r)? as usize;
        let k = rd32(r)? as usize;
        let flags = rd32(r)?;
        let ll = rd32(r)? as usize;
        if layers == 0 || k == 0 || ll > 1 << 20 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad header"));
        }
        let mut lb = vec![0u8; ll];
        r.read_exact(&mut lb)?;
        let mut t = Trace::new(&String::from_utf8_lossy(&lb), flags & 1 != 0, layers, experts, k);
        let rec = 5 + layers * k * 2;
        let mut buf = vec![0u8; rec];
        loop {
            match r.read_exact(&mut buf) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
            let session = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            let kind = if buf[4] == 0 { Kind::Prefill } else { Kind::Decode };
            t.meta.push(TokenMeta { session, kind });
            for i in 0..layers * k {
                t.picks.push(u16::from_le_bytes([buf[5 + 2 * i], buf[6 + 2 * i]]));
            }
        }
        Ok(t)
    }

    /// Parse the old engine's DS4_ROUTE_TRACE file (see bp_test/ds_build/btw/bt_trace.py for the format):
    /// 'P' layer n e[n]  (i32 each, experts resident in VRAM at start, ignored here),
    /// 'R' layer T k, then T*k i32 ids, then T*k u8 in-VRAM flags (flags ignored here).
    /// Records of one layer arrive in request order, and request j has the same T for every layer.
    /// Requests with T >= `prefill_min_t` are marked as prefill tokens, others as decode.
    /// Optional 'S' records (i32 'S', i32 session_id, i32 kind), one per request before its first 'R', give session ids,
    /// otherwise everything is session 0 (see FINDINGS.md for the tiny patch that writes them).
    pub fn from_maya_rtrace(data: &[u8], prefill_min_t: usize) -> io::Result<Trace> {
        let mut off = 0usize;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        let i32at = |o: usize| -> io::Result<i32> {
            data.get(o..o + 4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| bad("truncated"))
        };
        // per layer: list of requests (T, ids)
        let mut per_layer: Vec<Vec<(usize, Vec<i32>)>> = vec![];
        let mut k_seen = 0usize;
        let mut sess_of_req: Vec<i32> = vec![];
        while off + 12 <= data.len() {
            let tag = i32at(off)?;
            if tag == b'S' as i32 {
                // optional marker written by the proposed logging patch: 'S' session_id request_kind(unused here), one per request
                sess_of_req.push(i32at(off + 4)?);
                off += 12;
            } else if tag == b'P' as i32 {
                let n = i32at(off + 8)? as usize;
                off += 12 + 4 * n;
            } else if tag == b'R' as i32 {
                let l = i32at(off + 4)? as usize;
                let t = i32at(off + 8)? as usize;
                let k = i32at(off + 12)? as usize;
                off += 16;
                if l > 1024 || k == 0 || k > 64 {
                    return Err(bad("implausible R header"));
                }
                let mut ids = Vec::with_capacity(t * k);
                for i in 0..t * k {
                    ids.push(i32at(off + 4 * i)?);
                }
                off += 4 * t * k + t * k;
                if per_layer.len() <= l {
                    per_layer.resize(l + 1, vec![]);
                }
                per_layer[l].push((t, ids));
                k_seen = k;
            } else {
                return Err(bad("bad record tag"));
            }
        }
        if per_layer.is_empty() || k_seen == 0 {
            return Err(bad("no R records"));
        }
        let layers = per_layer.len();
        let nreq = per_layer.iter().map(|v| v.len()).min().unwrap();
        let mut maxid = 0i32;
        for v in &per_layer {
            for (_, ids) in v {
                maxid = maxid.max(ids.iter().copied().max().unwrap_or(0));
            }
        }
        let mut tr = Trace::new("maya DS4_ROUTE_TRACE import", false, layers, (maxid as usize + 1).max(256), k_seen);
        for j in 0..nreq {
            let t = per_layer[0][j].0;
            let kind = if t >= prefill_min_t { Kind::Prefill } else { Kind::Decode };
            for tok in 0..t {
                let mut row = Vec::with_capacity(layers * k_seen);
                for l in 0..layers {
                    let (tl, ids) = &per_layer[l][j];
                    if *tl != t {
                        return Err(bad("request length differs between layers"));
                    }
                    for q in 0..k_seen {
                        let id = ids[tok * k_seen + q];
                        row.push(if id < 0 { NONE } else { id as u16 });
                    }
                }
                let sess = sess_of_req.get(j).copied().unwrap_or(0).max(0) as u32;
                tr.push(sess, kind, &row);
            }
        }
        Ok(tr)
    }
}

/// Streaming writer, this is what the runtime can embed (about 40 lines to port into pym-runtime).
pub struct TraceWriter<'a, W: Write> {
    w: &'a mut W,
    layers: usize,
    k: usize,
    buf: Vec<u8>,
}

impl<'a, W: Write> TraceWriter<'a, W> {
    pub fn new(w: &'a mut W, label: &str, synthetic: bool, layers: usize, experts: usize, k: usize) -> io::Result<Self> {
        w.write_all(MAGIC)?;
        for v in [layers as u32, experts as u32, k as u32, synthetic as u32, label.len() as u32] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(label.as_bytes())?;
        Ok(TraceWriter { w, layers, k, buf: vec![] })
    }
    pub fn token(&mut self, session: u32, kind: Kind, ids: &[u16]) -> io::Result<()> {
        assert_eq!(ids.len(), self.layers * self.k);
        self.buf.clear();
        self.buf.extend_from_slice(&session.to_le_bytes());
        self.buf.push(kind as u8);
        for v in ids {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        self.w.write_all(&self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Trace {
        let mut t = Trace::new("tiny", true, 3, 16, 2);
        t.push(0, Kind::Prefill, &[1, 2, 3, 4, 5, 6]);
        t.push(0, Kind::Decode, &[1, 2, 3, NONE, 5, 6]);
        t.push(4, Kind::Decode, &[7, 8, 9, 10, 11, 12]);
        t
    }

    #[test]
    fn roundtrip() {
        let t = tiny();
        let mut buf = vec![];
        t.write(&mut buf).unwrap();
        let r = Trace::read(&mut &buf[..]).unwrap();
        assert_eq!(r.layers, 3);
        assert_eq!(r.n_tokens(), 3);
        assert_eq!(r.picks, t.picks);
        assert_eq!(r.meta[2].session, 4);
        assert_eq!(r.meta[0].kind, Kind::Prefill);
        assert!(r.synthetic);
        assert_eq!(r.label, "tiny");
        assert_eq!(r.picks_at(1, 1), &[3, NONE]);
    }

    #[test]
    fn bad_magic_rejected() {
        assert!(Trace::read(&mut &b"XXXXXXXX00000000000000000000"[..]).is_err());
    }

    fn maya_blob() -> Vec<u8> {
        // 2 layers, k=2, one request with T=3 (prefill when threshold 3), one request T=1 (decode)
        let mut d: Vec<u8> = vec![];
        let w = |d: &mut Vec<u8>, v: i32| d.extend_from_slice(&v.to_le_bytes());
        for l in 0..2 {
            w(&mut d, b'P' as i32);
            w(&mut d, l);
            w(&mut d, 1);
            w(&mut d, 5);
        }
        for (t, base) in [(3usize, 10i32), (1, 30)] {
            for l in 0..2i32 {
                w(&mut d, b'R' as i32);
                w(&mut d, l);
                w(&mut d, t as i32);
                w(&mut d, 2);
                for i in 0..(t * 2) as i32 {
                    w(&mut d, base + l * 100 + i);
                }
                d.extend(std::iter::repeat(0u8).take(t * 2));
            }
        }
        d
    }

    #[test]
    fn maya_import_with_session_markers() {
        let mut d: Vec<u8> = vec![];
        let w = |d: &mut Vec<u8>, v: i32| d.extend_from_slice(&v.to_le_bytes());
        for (sess, base) in [(7, 10), (9, 50)] {
            w(&mut d, b'S' as i32);
            w(&mut d, sess);
            w(&mut d, 1);
            for l in 0..2i32 {
                w(&mut d, b'R' as i32);
                w(&mut d, l);
                w(&mut d, 1);
                w(&mut d, 2);
                w(&mut d, base + l);
                w(&mut d, base + l + 1);
                d.extend([0u8, 0u8]);
            }
        }
        let t = Trace::from_maya_rtrace(&d, 16).unwrap();
        assert_eq!(t.n_tokens(), 2);
        assert_eq!(t.meta[0].session, 7);
        assert_eq!(t.meta[1].session, 9);
        assert_eq!(t.n_sessions(), 2);
    }

    #[test]
    fn maya_import() {
        let t = Trace::from_maya_rtrace(&maya_blob(), 3).unwrap();
        assert_eq!(t.layers, 2);
        assert_eq!(t.k, 2);
        assert_eq!(t.n_tokens(), 4);
        assert_eq!(t.meta[0].kind, Kind::Prefill);
        assert_eq!(t.meta[3].kind, Kind::Decode);
        assert_eq!(t.picks_at(0, 0), &[10, 11]);
        assert_eq!(t.picks_at(0, 1), &[110, 111]);
        assert_eq!(t.picks_at(3, 1), &[130, 131]);
    }
}
