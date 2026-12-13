//! Per conversation working state (one "lane" of the runtime).
//!
//! - window KV of every layer: one row of `head_dim` floats per position, only the newest positions are kept
//! - for every kv source layer: the compressed latents (post rotary), the indexer keys, and (ratio > 1) the raw
//!   compressor rows (kv and gate score of each token) that wait for their group to complete
//! - the token history (Engram hashes look back up to 3 tokens)
//!
//! `truncate(n)` is exact as long as the rollback is not deeper than `slack` tokens: rows are only dropped from
//! the front, never from the newest `slack` positions.

pub struct PosStore {
    pub width: usize,
    /// absolute position of the first stored row
    pub base: usize,
    pub data: Vec<f32>,
}

impl PosStore {
    pub fn new(width: usize) -> PosStore {
        PosStore { width, base: 0, data: vec![] }
    }
    /// position one past the newest stored row
    pub fn end(&self) -> usize {
        self.base + self.data.len() / self.width
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    /// append the row of position `pos`. An empty store starts at `pos`.
    pub fn push_at(&mut self, pos: usize, row: &[f32]) {
        assert_eq!(row.len(), self.width);
        if self.data.is_empty() {
            self.base = pos;
        }
        assert_eq!(pos, self.end(), "rows must be appended in position order");
        self.data.extend_from_slice(row);
    }
    pub fn get(&self, pos: usize) -> Option<&[f32]> {
        if pos < self.base || pos >= self.end() {
            return None;
        }
        let o = (pos - self.base) * self.width;
        Some(&self.data[o..o + self.width])
    }
    /// drop every row at or after `n`
    pub fn truncate(&mut self, n: usize) {
        if n <= self.base {
            self.data.clear();
            self.base = n;
        } else if n < self.end() {
            self.data.truncate((n - self.base) * self.width);
        }
    }
    /// drop rows before `keep_from` (only when it frees a useful amount)
    pub fn trim_front(&mut self, keep_from: usize) {
        if keep_from > self.base && keep_from <= self.end() {
            let n = keep_from - self.base;
            if n * self.width >= 4096 || n * 2 >= self.data.len() / self.width {
                self.data.drain(..n * self.width);
                self.base = keep_from;
            }
        }
    }
    pub fn clear_to(&mut self, base: usize) {
        self.data.clear();
        self.base = base;
    }
}

pub struct CompState {
    pub ratio: usize,
    pub hd: usize,
    pub idim: usize,
    /// number of finished groups (rows in `lat` and `idx`)
    pub n: usize,
    pub lat: Vec<f32>, // n * hd, post rotary
    pub idx: Vec<f32>, // n * idim
    /// ratio > 1: raw (kv, score) rows per position, width 2*hd
    pub raw: PosStore,
}

impl CompState {
    pub fn new(ratio: usize, hd: usize, idim: usize) -> CompState {
        CompState { ratio, hd, idim, n: 0, lat: vec![], idx: vec![], raw: PosStore::new(2 * hd) }
    }
}

pub struct SeqState {
    pub len: usize,
    pub win: Vec<PosStore>,
    /// indexed by layer, Some for kv source layers
    pub comp: Vec<Option<CompState>>,
    pub tokens: Vec<u32>,
}

impl SeqState {
    pub fn new(n_layers: usize, head_dim: usize, comp: Vec<Option<CompState>>) -> SeqState {
        SeqState { len: 0, win: (0..n_layers).map(|_| PosStore::new(head_dim)).collect(), comp, tokens: vec![] }
    }

    /// Roll back to exactly `n` tokens. Errors (and changes nothing) when the rows that the rolled back state needs
    /// were already dropped from the front (rollback deeper than the retained slack, or below a replay start).
    pub fn truncate(&mut self, n: usize, window: usize) -> Result<(), String> {
        if n > self.len {
            return Err(format!("truncate({n}) beyond the sequence length {}", self.len));
        }
        for (l, w) in self.win.iter().enumerate() {
            if !w.is_empty() && w.base > n.saturating_sub(window) && n > 0 && w.base > 0 && w.end() > n {
                return Err(format!("layer {l}: window rows before position {} are gone, cannot roll back to {n}", w.base));
            }
        }
        for c in self.comp.iter().flatten() {
            let first_needed = (n / c.ratio) * c.ratio;
            if c.ratio > 1 && c.raw.end() > n && !c.raw.is_empty() && c.raw.base > first_needed {
                return Err(format!("compressor rows before position {} are gone, cannot roll back to {n}", c.raw.base));
            }
        }
        for w in &mut self.win {
            w.truncate(n);
        }
        for c in self.comp.iter_mut().flatten() {
            let g = n / c.ratio;
            if g < c.n {
                c.n = g;
                c.lat.truncate(g * c.hd);
                c.idx.truncate(g * c.idim);
            }
            c.raw.truncate(n);
        }
        self.tokens.truncate(n);
        self.len = n;
        Ok(())
    }
}
