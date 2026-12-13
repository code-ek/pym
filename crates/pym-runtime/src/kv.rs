//! KV and conversation state in host RAM, with disk spill and slots that survive a restart.
//!
//! Plain summary: every conversation prefix is stored as a chain of fixed size token blocks. Two requests that share a
//! prefix share the blocks. A block that is not fully filled (the tail of a turn) is kept as a "partial" leaf, so a
//! strict extension of the last turn reuses everything. When RAM is over budget the least recently used blocks are
//! written to disk (spill) and loaded again on demand. When there is no disk, only leaves may be dropped, so the tree
//! can never point at a missing parent.
//!
//! Safety rules:
//! - a node is identified by a 128 bit chained hash of all tokens up to and including its block, and the tokens are
//!   compared again on a hit, so a hash clash cannot return wrong KV
//! - every block file ends with a CRC32 and is written to a temp name then renamed, a damaged file is a miss and
//!   the node and everything under it is removed
//! - nodes pinned by a slot are never dropped (they can still be spilled)
//! - the engine thread owns the store, so no locks are needed
use crate::backend::{BackendError, KvSegment};
use crate::types::TokenId;
use crate::util::{chain_hash, crc32, hash_str};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub type NodeId = u64;
const ROOT: NodeId = 0;
const MAGIC: &[u8; 8] = b"PYMKV001";
const HEADER_LEN: usize = 8 + 16 + 16 + 8 + 4 + 4;

#[derive(Clone, Debug)]
pub struct KvConfig {
    pub block_tokens: usize,
    pub ram_bytes: usize,
    pub disk_bytes: usize,
    pub dir: Option<PathBuf>,
    pub max_slots: usize,
}

impl Default for KvConfig {
    fn default() -> Self {
        Self { block_tokens: 256, ram_bytes: 8 << 30, disk_bytes: 64 << 30, dir: None, max_slots: 512 }
    }
}

struct Node {
    parent: NodeId,
    parent_key: u128,
    key: u128,
    tokens: Vec<TokenId>,
    start: usize,
    bpt: usize,
    ram: Option<KvSegment>,
    on_disk: bool,
    children: Vec<NodeId>,
    last_used: u64,
    slot_refs: u32,
}

impl Node {
    fn is_full(&self, block: usize) -> bool {
        self.tokens.len() == block
    }
}

#[derive(Clone, Debug)]
pub struct Slot {
    pub node: NodeId,
    pub len: usize,
    pub updated: f64,
}

#[derive(Clone, Debug, Default)]
pub struct KvStats {
    pub nodes: usize,
    pub slots: usize,
    pub ram_bytes: usize,
    pub disk_bytes: usize,
    pub lookups: u64,
    pub lookup_tokens: u64,
    pub hit_tokens: u64,
    pub tail_hit_tokens: u64,
    pub inserted_tokens: u64,
    pub spills: u64,
    pub drops: u64,
    pub disk_loads: u64,
    pub disk_load_failures: u64,
    pub over_budget_events: u64,
    pub restored_nodes: u64,
    pub orphan_files: u64,
}

#[derive(Debug, Default)]
pub struct Lookup {
    /// contiguous segments from position 0
    pub segments: Vec<KvSegment>,
    pub covered: usize,
    /// part of `covered` that came from a partial block
    pub tail_tokens: usize,
    pub disk_loads: usize,
    pub path: Vec<NodeId>,
}

pub struct KvStore {
    cfg: KvConfig,
    nodes: HashMap<NodeId, Node>,
    by_key: HashMap<u128, NodeId>,
    root_children: Vec<NodeId>,
    next_id: NodeId,
    tick: u64,
    ram_used: usize,
    disk_used: usize,
    slots: HashMap<String, Slot>,
    pub stats: KvStats,
}

fn lcp(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

impl KvStore {
    pub fn new(cfg: KvConfig) -> Self {
        let mut s = Self {
            cfg,
            nodes: HashMap::new(),
            by_key: HashMap::new(),
            root_children: Vec::new(),
            next_id: 1,
            tick: 1,
            ram_used: 0,
            disk_used: 0,
            slots: HashMap::new(),
            stats: KvStats::default(),
        };
        if let Some(d) = s.cfg.dir.clone() {
            let _ = fs::create_dir_all(d.join("blocks"));
            let _ = fs::create_dir_all(d.join("slots"));
            s.load_index(&d);
        }
        s
    }

    pub fn block_tokens(&self) -> usize {
        self.cfg.block_tokens
    }

    pub fn snapshot_stats(&self) -> KvStats {
        let mut s = self.stats.clone();
        s.nodes = self.nodes.len();
        s.slots = self.slots.len();
        s.ram_bytes = self.ram_used;
        s.disk_bytes = self.disk_used;
        s
    }

    fn block_path(&self, key: u128) -> Option<PathBuf> {
        self.cfg.dir.as_ref().map(|d| d.join("blocks").join(format!("{:032x}.kvb", key)))
    }

    // ---------------------------------------------------------------- lookup

    /// Find the longest cached prefix of `tokens`, using at most `max_use` tokens of it.
    pub fn lookup(&mut self, tokens: &[TokenId], max_use: usize) -> Lookup {
        self.tick += 1;
        let tick = self.tick;
        self.stats.lookups += 1;
        self.stats.lookup_tokens += tokens.len() as u64;
        let b = self.cfg.block_tokens;
        let mut out = Lookup::default();
        let mut cur = ROOT;
        let mut cur_key: u128 = 0;
        let limit = max_use.min(tokens.len());
        // 1. full blocks
        loop {
            if out.covered + b > limit {
                break;
            }
            let blk = &tokens[out.covered..out.covered + b];
            let key = chain_hash(cur_key, blk);
            let Some(&id) = self.by_key.get(&key) else { break };
            let ok = self.nodes.get(&id).map(|n| n.parent == cur && n.tokens == blk).unwrap_or(false);
            if !ok {
                break;
            }
            match self.ensure_ram(id) {
                Some(loaded) => {
                    if loaded {
                        out.disk_loads += 1;
                    }
                }
                None => break, // damaged: node removed, stop here
            }
            let n = self.nodes.get_mut(&id).unwrap();
            n.last_used = tick;
            out.segments.push(n.ram.clone().unwrap());
            out.covered += b;
            out.path.push(id);
            cur = id;
            cur_key = key;
        }
        // 2. best partial use of a child block (partial leaf, or a full block matched only in part)
        if out.covered < limit {
            let rest = &tokens[out.covered..limit];
            let cands: Vec<NodeId> = if cur == ROOT { self.root_children.clone() } else { self.nodes[&cur].children.clone() };
            let mut best: Option<(usize, NodeId)> = None;
            for c in cands {
                let n = &self.nodes[&c];
                let l = lcp(&n.tokens, rest);
                if l > 0 && best.map(|(bl, _)| l > bl).unwrap_or(true) {
                    best = Some((l, c));
                }
            }
            if let Some((l, c)) = best {
                if let Some(loaded) = self.ensure_ram(c) {
                    if loaded {
                        out.disk_loads += 1;
                    }
                    let n = self.nodes.get_mut(&c).unwrap();
                    n.last_used = tick;
                    let seg = n.ram.clone().unwrap();
                    out.segments.push(seg.slice(out.covered, out.covered + l));
                    out.covered += l;
                    out.tail_tokens = l;
                    out.path.push(c);
                }
            }
        }
        for id in &out.path {
            if let Some(n) = self.nodes.get_mut(id) {
                n.last_used = tick;
            }
        }
        self.stats.hit_tokens += out.covered as u64;
        self.stats.tail_hit_tokens += out.tail_tokens as u64;
        let protect: HashSet<NodeId> = out.path.iter().copied().collect();
        self.evict(&protect);
        out
    }

    // ---------------------------------------------------------------- insert

    /// Store the KV of `tokens[..]` (the whole sequence). `export(a, b)` must return the records of positions a..b.
    /// Returns the leaf node id, or None when nothing could be stored.
    pub fn insert<F>(&mut self, tokens: &[TokenId], mut export: F) -> Result<Option<NodeId>, BackendError>
    where
        F: FnMut(usize, usize) -> Result<KvSegment, BackendError>,
    {
        self.tick += 1;
        let tick = self.tick;
        let b = self.cfg.block_tokens;
        let mut cur = ROOT;
        let mut cur_key: u128 = 0;
        let mut pos = 0usize;
        let mut protect: HashSet<NodeId> = HashSet::new();
        // full blocks
        while pos + b <= tokens.len() {
            let blk = &tokens[pos..pos + b];
            let key = chain_hash(cur_key, blk);
            let existing = self.by_key.get(&key).copied().filter(|id| self.nodes.get(id).map(|n| n.parent == cur && n.tokens == blk).unwrap_or(false));
            let id = match existing {
                Some(id) => id,
                None => {
                    let seg = export(pos, pos + b)?;
                    self.stats.inserted_tokens += b as u64;
                    self.add_node(cur, cur_key, key, blk.to_vec(), pos, seg)
                }
            };
            self.nodes.get_mut(&id).unwrap().last_used = tick;
            protect.insert(id);
            cur = id;
            cur_key = key;
            pos += b;
        }
        // partial tail
        let mut leaf = if cur == ROOT { None } else { Some(cur) };
        if pos < tokens.len() {
            let tail = &tokens[pos..];
            let kids: Vec<NodeId> = if cur == ROOT { self.root_children.clone() } else { self.nodes[&cur].children.clone() };
            // is the tail already covered by an existing child?
            let mut covered_by: Option<NodeId> = None;
            let mut stale: Vec<NodeId> = Vec::new();
            for k in &kids {
                let n = &self.nodes[k];
                if n.tokens.len() >= tail.len() && n.tokens[..tail.len()] == *tail {
                    covered_by = Some(*k);
                } else if !n.is_full(b) && n.children.is_empty() && tail.len() > n.tokens.len() && tail[..n.tokens.len()] == n.tokens[..] {
                    stale.push(*k); // an older, shorter tail of the same conversation
                }
            }
            match covered_by {
                Some(k) => {
                    self.nodes.get_mut(&k).unwrap().last_used = tick;
                    protect.insert(k);
                    if self.nodes[&k].tokens.len() == tail.len() {
                        leaf = Some(k);
                    }
                }
                None => {
                    let seg = export(pos, tokens.len())?;
                    self.stats.inserted_tokens += tail.len() as u64;
                    let key = chain_hash(cur_key, tail);
                    let id = self.add_node(cur, cur_key, key, tail.to_vec(), pos, seg);
                    self.nodes.get_mut(&id).unwrap().last_used = tick;
                    protect.insert(id);
                    leaf = Some(id);
                    for s in stale {
                        if self.nodes.get(&s).map(|n| n.slot_refs == 0).unwrap_or(false) {
                            self.drop_node(s);
                        }
                    }
                }
            }
        }
        self.evict(&protect);
        Ok(leaf)
    }

    fn add_node(&mut self, parent: NodeId, parent_key: u128, key: u128, tokens: Vec<TokenId>, start: usize, seg: KvSegment) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.ram_used += seg.bytes();
        let bpt = seg.bpt;
        self.nodes.insert(id, Node { parent, parent_key, key, tokens, start, bpt, ram: Some(seg), on_disk: false, children: Vec::new(), last_used: self.tick, slot_refs: 0 });
        self.by_key.insert(key, id);
        if parent == ROOT {
            self.root_children.push(id);
        } else {
            self.nodes.get_mut(&parent).unwrap().children.push(id);
        }
        id
    }

    // ---------------------------------------------------------------- slots

    /// Name a conversation's latest state. Pins the leaf against dropping.
    pub fn set_slot(&mut self, conv: &str, leaf: NodeId, len: usize) {
        if !self.nodes.contains_key(&leaf) {
            return;
        }
        if let Some(old) = self.slots.get(conv) {
            if let Some(n) = self.nodes.get_mut(&old.node) {
                n.slot_refs = n.slot_refs.saturating_sub(1);
            }
        }
        self.nodes.get_mut(&leaf).unwrap().slot_refs += 1;
        let slot = Slot { node: leaf, len, updated: crate::util::now_secs_f64() };
        self.slots.insert(conv.to_string(), slot);
        self.write_slot_manifest(conv);
        // slot cap: forget the oldest slots (state stays in the tree until evicted)
        while self.slots.len() > self.cfg.max_slots {
            let oldest = self.slots.iter().min_by(|a, b| a.1.updated.partial_cmp(&b.1.updated).unwrap()).map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.remove_slot(&k);
            } else {
                break;
            }
        }
    }

    pub fn slot(&self, conv: &str) -> Option<&Slot> {
        self.slots.get(conv)
    }

    pub fn remove_slot(&mut self, conv: &str) {
        if let Some(s) = self.slots.remove(conv) {
            if let Some(n) = self.nodes.get_mut(&s.node) {
                n.slot_refs = n.slot_refs.saturating_sub(1);
            }
            if let Some(p) = self.slot_path(conv) {
                let _ = fs::remove_file(p);
            }
        }
    }

    /// The token ids a slot covers, rebuilt from the tree path.
    pub fn slot_tokens(&self, conv: &str) -> Option<Vec<TokenId>> {
        let s = self.slots.get(conv)?;
        let mut parts: Vec<&Vec<TokenId>> = Vec::new();
        let mut cur = s.node;
        while cur != ROOT {
            let n = self.nodes.get(&cur)?;
            parts.push(&n.tokens);
            cur = n.parent;
        }
        parts.reverse();
        Some(parts.into_iter().flatten().copied().collect())
    }

    pub fn slot_names(&self) -> Vec<String> {
        self.slots.keys().cloned().collect()
    }

    fn slot_path(&self, conv: &str) -> Option<PathBuf> {
        self.cfg.dir.as_ref().map(|d| d.join("slots").join(format!("{:016x}.json", hash_str(conv))))
    }

    fn write_slot_manifest(&self, conv: &str) {
        let (Some(p), Some(s)) = (self.slot_path(conv), self.slots.get(conv)) else { return };
        let Some(n) = self.nodes.get(&s.node) else { return };
        let j = serde_json::json!({"conv": conv, "key": format!("{:032x}", n.key), "len": s.len, "t": s.updated});
        let _ = atomic_write(&p, j.to_string().as_bytes());
    }

    // ---------------------------------------------------------------- eviction and disk

    fn ensure_ram(&mut self, id: NodeId) -> Option<bool> {
        if self.nodes[&id].ram.is_some() {
            return Some(false);
        }
        let key = self.nodes[&id].key;
        let loaded = self.block_path(key).and_then(|p| read_block_file(&p, key).ok());
        match loaded {
            Some(blk) if blk.tokens == self.nodes[&id].tokens => {
                let seg = KvSegment::new(blk.start, blk.n, blk.bpt, blk.data);
                self.ram_used += seg.bytes();
                self.stats.disk_loads += 1;
                self.nodes.get_mut(&id).unwrap().ram = Some(seg);
                Some(true)
            }
            _ => {
                self.stats.disk_load_failures += 1;
                self.drop_subtree(id);
                None
            }
        }
    }

    /// Bring RAM and disk use back under budget. `protect` nodes are never touched.
    pub fn evict(&mut self, protect: &HashSet<NodeId>) {
        // RAM
        while self.ram_used > self.cfg.ram_bytes {
            let can_spill = self.cfg.dir.is_some();
            let cand = self
                .nodes
                .iter()
                .filter(|(id, n)| n.ram.is_some() && !protect.contains(id) && (can_spill || (n.children.is_empty() && n.slot_refs == 0)))
                .min_by_key(|(id, n)| (n.last_used, **id))
                .map(|(id, _)| *id);
            let Some(id) = cand else {
                self.stats.over_budget_events += 1;
                break;
            };
            if can_spill {
                if !self.spill(id) {
                    // writing failed: fall back to dropping a leaf if possible, else give up
                    let n = &self.nodes[&id];
                    if n.children.is_empty() && n.slot_refs == 0 {
                        self.drop_node(id);
                    } else {
                        self.stats.over_budget_events += 1;
                        break;
                    }
                }
            } else {
                self.drop_node(id);
            }
        }
        // disk
        while self.disk_used > self.cfg.disk_bytes {
            let cand = self
                .nodes
                .iter()
                .filter(|(id, n)| n.on_disk && n.children.is_empty() && n.slot_refs == 0 && !protect.contains(id))
                .min_by_key(|(id, n)| (n.last_used, **id))
                .map(|(id, _)| *id);
            let Some(id) = cand else {
                self.stats.over_budget_events += 1;
                break;
            };
            self.drop_node(id);
        }
    }

    /// write one node to disk and free its RAM copy. Returns false when the write failed.
    fn spill(&mut self, id: NodeId) -> bool {
        if !self.nodes[&id].on_disk && !self.write_node_file(id) {
            return false;
        }
        let n = self.nodes.get_mut(&id).unwrap();
        if let Some(seg) = n.ram.take() {
            self.ram_used -= seg.bytes();
            self.stats.spills += 1;
        }
        true
    }

    fn write_node_file(&mut self, id: NodeId) -> bool {
        let n = &self.nodes[&id];
        let (Some(p), Some(seg)) = (self.block_path(n.key), n.ram.as_ref()) else { return false };
        let mut buf = Vec::with_capacity(HEADER_LEN + n.tokens.len() * 4 + seg.data.len() + 4);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&n.key.to_le_bytes());
        buf.extend_from_slice(&n.parent_key.to_le_bytes());
        buf.extend_from_slice(&(n.start as u64).to_le_bytes());
        buf.extend_from_slice(&(n.tokens.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(n.bpt as u32).to_le_bytes());
        for t in &n.tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf.extend_from_slice(&seg.data);
        let c = crc32(&buf);
        buf.extend_from_slice(&c.to_le_bytes());
        if atomic_write(&p, &buf).is_err() {
            return false;
        }
        let size = buf.len();
        let n = self.nodes.get_mut(&id).unwrap();
        n.on_disk = true;
        self.disk_used += size;
        true
    }

    fn drop_node(&mut self, id: NodeId) {
        let Some(n) = self.nodes.remove(&id) else { return };
        if let Some(seg) = &n.ram {
            self.ram_used -= seg.bytes();
        }
        if n.on_disk {
            if let Some(p) = self.block_path(n.key) {
                let sz = fs::metadata(&p).map(|m| m.len() as usize).unwrap_or(0);
                self.disk_used = self.disk_used.saturating_sub(sz);
                let _ = fs::remove_file(p);
            }
        }
        self.by_key.remove(&n.key);
        if n.parent == ROOT {
            self.root_children.retain(|c| *c != id);
        } else if let Some(p) = self.nodes.get_mut(&n.parent) {
            p.children.retain(|c| *c != id);
        }
        self.stats.drops += 1;
        let dead: Vec<String> = self.slots.iter().filter(|(_, s)| s.node == id).map(|(k, _)| k.clone()).collect();
        for k in dead {
            self.slots.remove(&k);
            if let Some(p) = self.slot_path(&k) {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn drop_subtree(&mut self, id: NodeId) {
        let kids = self.nodes.get(&id).map(|n| n.children.clone()).unwrap_or_default();
        for k in kids {
            self.drop_subtree(k);
        }
        self.drop_node(id);
    }

    // ---------------------------------------------------------------- persistence

    /// Write every RAM only node and all slot manifests (shutdown, or the admin save call).
    pub fn save_all(&mut self) -> usize {
        if self.cfg.dir.is_none() {
            return 0;
        }
        let ids: Vec<NodeId> = self.nodes.iter().filter(|(_, n)| !n.on_disk && n.ram.is_some()).map(|(i, _)| *i).collect();
        let mut n = 0;
        for id in ids {
            if self.write_node_file(id) {
                n += 1;
            }
        }
        let convs: Vec<String> = self.slots.keys().cloned().collect();
        for c in convs {
            self.write_slot_manifest(&c);
        }
        n
    }

    /// Read block headers from disk and rebuild the tree. Data stays on disk until a hit needs it.
    fn load_index(&mut self, dir: &Path) {
        let mut entries: Vec<(u128, u128, usize, Vec<TokenId>, usize, usize)> = Vec::new(); // key,parent,start,tokens,bpt,filesize
        if let Ok(rd) = fs::read_dir(dir.join("blocks")) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("kvb") {
                    if p.to_string_lossy().contains(".tmp") {
                        let _ = fs::remove_file(&p); // leftover of a crash during a write
                    }
                    continue;
                }
                if let Ok(h) = read_block_header(&p) {
                    entries.push(h);
                }
            }
        }
        entries.sort_by_key(|e| e.2);
        let mut known: HashMap<u128, NodeId> = HashMap::new();
        for (key, parent_key, start, tokens, bpt, size) in entries {
            let parent = if parent_key == 0 {
                ROOT
            } else if let Some(p) = known.get(&parent_key) {
                *p
            } else {
                self.stats.orphan_files += 1;
                continue;
            };
            if start % self.cfg.block_tokens != 0 || tokens.len() > self.cfg.block_tokens {
                self.stats.orphan_files += 1; // written with another block size: not usable
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.nodes.insert(id, Node { parent, parent_key, key, tokens, start, bpt, ram: None, on_disk: true, children: Vec::new(), last_used: 0, slot_refs: 0 });
            self.by_key.insert(key, id);
            if parent == ROOT {
                self.root_children.push(id);
            } else {
                self.nodes.get_mut(&parent).unwrap().children.push(id);
            }
            known.insert(key, id);
            self.disk_used += size;
            self.stats.restored_nodes += 1;
        }
        if let Ok(rd) = fs::read_dir(dir.join("slots")) {
            for e in rd.flatten() {
                let Ok(txt) = fs::read_to_string(e.path()) else { continue };
                let Ok(j) = serde_json::from_str::<serde_json::Value>(&txt) else { continue };
                let (Some(conv), Some(key), Some(len)) = (j["conv"].as_str(), j["key"].as_str(), j["len"].as_u64()) else { continue };
                let Ok(k) = u128::from_str_radix(key, 16) else { continue };
                if let Some(&id) = self.by_key.get(&k) {
                    self.nodes.get_mut(&id).unwrap().slot_refs += 1;
                    self.slots.insert(conv.to_string(), Slot { node: id, len: len as usize, updated: j["t"].as_f64().unwrap_or(0.0) });
                }
            }
        }
    }
}

struct BlockFile {
    start: usize,
    n: usize,
    bpt: usize,
    tokens: Vec<TokenId>,
    data: Vec<u8>,
}

fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.flush()?;
    }
    fs::rename(tmp, path)
}

fn rd_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn rd_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn rd_u128(b: &[u8]) -> u128 {
    u128::from_le_bytes(b[..16].try_into().unwrap())
}

fn read_block_header(p: &Path) -> std::io::Result<(u128, u128, usize, Vec<TokenId>, usize, usize)> {
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let mut f = fs::File::open(p)?;
    let size = f.metadata()?.len() as usize;
    let mut h = [0u8; HEADER_LEN];
    f.read_exact(&mut h)?;
    if &h[..8] != MAGIC {
        return Err(bad("magic"));
    }
    let key = rd_u128(&h[8..]);
    let pk = rd_u128(&h[24..]);
    let start = rd_u64(&h[40..]) as usize;
    let n = rd_u32(&h[48..]) as usize;
    let bpt = rd_u32(&h[52..]) as usize;
    if size != HEADER_LEN + n * 4 + n * bpt + 4 {
        return Err(bad("size"));
    }
    let mut tb = vec![0u8; n * 4];
    f.read_exact(&mut tb)?;
    let tokens = tb.chunks_exact(4).map(rd_u32).collect();
    Ok((key, pk, start, tokens, bpt, size))
}

fn read_block_file(p: &Path, want_key: u128) -> std::io::Result<BlockFile> {
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let buf = fs::read(p)?;
    if buf.len() < HEADER_LEN + 4 || &buf[..8] != MAGIC {
        return Err(bad("magic"));
    }
    let body = &buf[..buf.len() - 4];
    if crc32(body) != rd_u32(&buf[buf.len() - 4..]) {
        return Err(bad("crc"));
    }
    if rd_u128(&buf[8..]) != want_key {
        return Err(bad("key"));
    }
    let start = rd_u64(&buf[40..]) as usize;
    let n = rd_u32(&buf[48..]) as usize;
    let bpt = rd_u32(&buf[52..]) as usize;
    if buf.len() != HEADER_LEN + n * 4 + n * bpt + 4 {
        return Err(bad("size"));
    }
    let tokens = buf[HEADER_LEN..HEADER_LEN + n * 4].chunks_exact(4).map(rd_u32).collect();
    let data = buf[HEADER_LEN + n * 4..HEADER_LEN + n * 4 + n * bpt].to_vec();
    Ok(BlockFile { start, n, bpt, tokens, data })
}

impl KvStore {
    /// Move a conversation's blocks out of RAM onto disk (admin "park"). Returns the number of blocks spilled.
    pub fn park(&mut self, conv: &str) -> usize {
        if self.cfg.dir.is_none() {
            return 0;
        }
        let Some(s) = self.slots.get(conv) else { return 0 };
        let mut cur = s.node;
        let mut ids = Vec::new();
        while cur != ROOT {
            ids.push(cur);
            cur = match self.nodes.get(&cur) {
                Some(n) => n.parent,
                None => break,
            };
        }
        let mut n = 0;
        for id in ids {
            if self.nodes.get(&id).map(|x| x.ram.is_some()).unwrap_or(false) && self.spill(id) {
                n += 1;
            }
        }
        self.write_slot_manifest(conv);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exporter(tokens: &[TokenId]) -> impl FnMut(usize, usize) -> Result<KvSegment, BackendError> + '_ {
        move |a, b| {
            let mut d = Vec::new();
            for i in a..b {
                d.extend_from_slice(&tokens[i].to_le_bytes());
                d.extend_from_slice(&(i as u32).to_le_bytes());
            }
            Ok(KvSegment::new(a, b - a, 8, d))
        }
    }

    fn cfg(block: usize, ram: usize, dir: Option<PathBuf>) -> KvConfig {
        KvConfig { block_tokens: block, ram_bytes: ram, disk_bytes: 1 << 30, dir, max_slots: 8 }
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pym-kv-test-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn seq(n: usize, salt: u32) -> Vec<TokenId> {
        (0..n as u32).map(|i| i * 3 + salt).collect()
    }

    /// concatenated records must describe exactly tokens[..covered]
    fn check(l: &Lookup, tokens: &[TokenId]) {
        let mut pos = 0;
        for s in &l.segments {
            assert_eq!(s.start, pos);
            for i in 0..s.n {
                let r = &s.data[i * 8..i * 8 + 8];
                assert_eq!(u32::from_le_bytes(r[0..4].try_into().unwrap()), tokens[pos + i]);
                assert_eq!(u32::from_le_bytes(r[4..8].try_into().unwrap()) as usize, pos + i);
            }
            pos += s.n;
        }
        assert_eq!(pos, l.covered);
    }

    #[test]
    fn insert_then_lookup_full_and_tail() {
        let mut kv = KvStore::new(cfg(8, 1 << 20, None));
        let t = seq(21, 1); // 2 full blocks + tail 5
        kv.insert(&t, exporter(&t)).unwrap();
        let l = kv.lookup(&t, t.len());
        assert_eq!(l.covered, 21);
        assert_eq!(l.tail_tokens, 5);
        check(&l, &t);
        // strict extension reuses everything
        let mut t2 = t.clone();
        t2.extend([9001, 9002, 9003]);
        let l = kv.lookup(&t2, t2.len() - 1);
        assert_eq!(l.covered, 21);
        // divergence inside the second block: first block + partial use of the second
        let mut t3 = t[..12].to_vec();
        t3.push(77777);
        t3.extend(seq(10, 5));
        let l = kv.lookup(&t3, t3.len());
        assert_eq!(l.covered, 12);
        check(&l, &t3);
        // nothing in common
        let other = seq(30, 100000);
        assert_eq!(kv.lookup(&other, 30).covered, 0);
    }

    #[test]
    fn shared_prefix_is_stored_once() {
        let mut kv = KvStore::new(cfg(8, 1 << 20, None));
        let a = seq(16, 1);
        let mut b = a.clone();
        b.extend(seq(16, 500));
        kv.insert(&a, exporter(&a)).unwrap();
        let n1 = kv.snapshot_stats().nodes;
        kv.insert(&b, exporter(&b)).unwrap();
        assert_eq!(kv.snapshot_stats().nodes, n1 + 2);
        assert_eq!(kv.stats.inserted_tokens, 32);
    }

    #[test]
    fn longer_tail_replaces_shorter_tail() {
        let mut kv = KvStore::new(cfg(8, 1 << 20, None));
        let a = seq(11, 1);
        kv.insert(&a, exporter(&a)).unwrap();
        let before = kv.snapshot_stats().nodes;
        let b = seq(14, 1);
        kv.insert(&b, exporter(&b)).unwrap();
        assert_eq!(kv.snapshot_stats().nodes, before);
        assert_eq!(kv.lookup(&b, 14).covered, 14);
    }

    #[test]
    fn eviction_without_disk_drops_only_leaves_and_never_dangles() {
        let mut kv = KvStore::new(cfg(8, 8 * 8 * 5, None)); // room for 5 blocks
        let mut keep = Vec::new();
        for s in 0..10u32 {
            let t = seq(24, s * 1000);
            let leaf = kv.insert(&t, exporter(&t)).unwrap().unwrap();
            if s == 0 {
                kv.set_slot("pinned", leaf, 24);
                keep.push(t);
            }
        }
        let st = kv.snapshot_stats();
        assert!(st.ram_bytes <= 8 * 8 * 5 + 8 * 8 * 3, "ram {}", st.ram_bytes);
        // the pinned slot is intact
        let l = kv.lookup(&keep[0], 24);
        assert_eq!(l.covered, 24);
        check(&l, &keep[0]);
        // every node's parent exists
        for n in kv.nodes.values() {
            assert!(n.parent == ROOT || kv.nodes.contains_key(&n.parent));
        }
    }

    #[test]
    fn spill_to_disk_and_reload_gives_identical_records() {
        let d = tmpdir("spill");
        let mut kv = KvStore::new(cfg(8, 8 * 8 * 2, Some(d.clone())));
        let a = seq(32, 1);
        kv.insert(&a, exporter(&a)).unwrap();
        for s in 1..6u32 {
            let t = seq(32, s * 5000);
            kv.insert(&t, exporter(&t)).unwrap();
        }
        assert!(kv.stats.spills > 0);
        assert!(kv.snapshot_stats().ram_bytes <= 8 * 8 * 2 + 8 * 8 * 4);
        let l = kv.lookup(&a, 32);
        assert_eq!(l.covered, 32);
        assert!(l.disk_loads > 0);
        check(&l, &a);
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn restart_restores_tree_and_slots() {
        let d = tmpdir("restart");
        let a = seq(37, 7);
        {
            let mut kv = KvStore::new(cfg(8, 1 << 20, Some(d.clone())));
            let leaf = kv.insert(&a, exporter(&a)).unwrap().unwrap();
            kv.set_slot("conv-1", leaf, 37);
            assert!(kv.save_all() > 0);
        }
        let mut kv = KvStore::new(cfg(8, 1 << 20, Some(d.clone())));
        assert!(kv.stats.restored_nodes >= 5);
        let s = kv.slot("conv-1").expect("slot survives restart").clone();
        assert_eq!(s.len, 37);
        assert_eq!(kv.slot_tokens("conv-1").unwrap(), a);
        let l = kv.lookup(&a, 37);
        assert_eq!(l.covered, 37);
        assert!(l.disk_loads >= 5);
        check(&l, &a);
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn corrupted_block_is_a_miss_and_removes_subtree() {
        let d = tmpdir("corrupt");
        let a = seq(32, 3);
        {
            let mut kv = KvStore::new(cfg(8, 1 << 20, Some(d.clone())));
            kv.insert(&a, exporter(&a)).unwrap();
            kv.save_all();
        }
        // flip a byte in the second block file
        let mut files: Vec<_> = fs::read_dir(d.join("blocks")).unwrap().flatten().map(|e| e.path()).collect();
        files.sort();
        let victim = files
            .iter()
            .find(|p| read_block_header(p).map(|h| h.2 == 8).unwrap_or(false))
            .unwrap()
            .clone();
        let mut bytes = fs::read(&victim).unwrap();
        let n = bytes.len();
        bytes[n / 2] ^= 0xFF;
        fs::write(&victim, bytes).unwrap();
        let mut kv = KvStore::new(cfg(8, 1 << 20, Some(d.clone())));
        let l = kv.lookup(&a, 32);
        assert_eq!(l.covered, 8, "only the intact first block may be used");
        check(&l, &a);
        assert_eq!(kv.stats.disk_load_failures, 1);
        let _ = fs::remove_dir_all(d);
    }
}

