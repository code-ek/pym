//! Expert weight store: where the CPU lane reads its weights from.
//!
//! Two ways to split every expert FFN over the parts (one part per NUMA node), chosen when the store is built:
//!
//! `Split::Rows` (default, the layout the old engine used): part p owns an even share of the ROWS of gate and up
//! and an even share of the output ROWS of down. Perfectly balanced for any shape (576 + 1280 rows per node for
//! our 2304 x 5120 experts). The price: the whole intermediate vector must be exchanged between the two matrix
//! products, so the lane needs two team-wide barriers per layer (about 1-2 microseconds each, ESTIMATED).
//!
//! `Split::InterBlocks`: the intermediate dimension is cut in blocks of 256. Part p owns a range of those blocks:
//! the matching rows of gate and up and the matching COLUMNS of down, so a part never needs another part's data and
//! only the final 5120 float partial sums are added. No team-wide barrier. The price: 2304 = 9 blocks cannot be
//! shared evenly by 4 parts (3 + 2 + 2 + 2), the slowest part has 33 percent more bytes than the average, which
//! costs more than the barriers whenever the lane is bandwidth bound. Kept as an option to measure on the node.

use crate::numa::{NumaBuf, Topology};
use crate::quant::{recode_iq3_s_row_to_x4, recode_iq3_xxs_row_to_x4, Format, QK_K};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mat {
    Gate = 0,
    Up = 1,
    Down = 2,
}

/// What the lane needs from the model loader. pym-gguf can implement this over its mmapped tensors.
/// Row major: gate and up are [inter rows][hidden cols], down is [hidden rows][inter cols], blocks along the columns.
pub trait ExpertSource: Sync {
    fn n_layers(&self) -> usize;
    fn n_experts(&self) -> usize;
    fn hidden(&self) -> usize;
    fn inter(&self) -> usize;
    fn format(&self, layer: usize, mat: Mat) -> Format;
    /// the full tensor bytes of one expert matrix
    fn tensor(&self, layer: usize, expert: usize, mat: Mat) -> &[u8];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Rows,
    InterBlocks,
}

#[derive(Clone, Copy, Debug, Default)]
struct Loc {
    gate: usize,
    up: usize,
    down: usize,
}

pub struct ExpertStore {
    pub n_layers: usize,
    pub n_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub split: Split,
    /// gate/up rows (= intermediate elements) owned by each part. Multiples of 256 for Split::InterBlocks
    pub part_ranges: Vec<(usize, usize)>,
    /// output rows of down owned by each part (all rows for Split::InterBlocks)
    pub down_ranges: Vec<(usize, usize)>,
    pub node_of_part: Vec<usize>,
    fmts: Vec<[Format; 3]>,
    arenas: Vec<NumaBuf>,
    loc: Vec<Loc>,
}

/// Split `nblocks` 256-blocks over `parts` parts as evenly as possible (earlier parts get the remainder).
pub fn split_blocks(nblocks: usize, parts: usize) -> Vec<(usize, usize)> {
    let mut v = vec![];
    let mut at = 0;
    for p in 0..parts {
        let n = nblocks / parts + usize::from(p < nblocks % parts);
        v.push((at * QK_K, (at + n) * QK_K));
        at += n;
    }
    v
}

/// Split `n` items over `parts` parts as evenly as possible (earlier parts get the remainder).
pub fn split_even(n: usize, parts: usize) -> Vec<(usize, usize)> {
    let mut v = vec![];
    let mut at = 0;
    for p in 0..parts {
        let k = n / parts + usize::from(p < n % parts);
        v.push((at, at + k));
        at += k;
    }
    v
}

fn align64(x: usize) -> usize {
    (x + 63) & !63
}

#[inline]
fn map_dst_fmt(f: Format, recode_iq3_to_x4: bool) -> Format {
    if !recode_iq3_to_x4 {
        return f;
    }
    match f {
        Format::Iq3Xxs => Format::X4Xxs,
        Format::Iq3S => Format::X4,
        _ => f,
    }
}

#[inline]
fn recode_iq3_row(src_f: Format, src_row: &[u8], dst_row: &mut [u8]) {
    match src_f {
        Format::Iq3Xxs => recode_iq3_xxs_row_to_x4(src_row, dst_row),
        Format::Iq3S => recode_iq3_s_row_to_x4(src_row, dst_row),
        _ => unreachable!("unexpected source format for X4 recode: {:?}", src_f),
    }
}

impl ExpertStore {
    /// Copy all experts of `src` into node-local arenas verbatim (preserves raw bytes).
    pub fn build(src: &dyn ExpertSource, topo: &Topology, parts: usize, split: Split) -> ExpertStore {
        Self::build_with_x4(src, topo, parts, split, false)
    }

    /// Losslessly recodes `IQ3_XXS` and `IQ3_S` tensors into `Format::X4` for fast AVX2 dot products.
    pub fn build_fast(src: &dyn ExpertSource, topo: &Topology, parts: usize, split: Split) -> ExpertStore {
        Self::build_with_x4(src, topo, parts, split, true)
    }

    /// Copy all experts of `src` into node-local arenas, optionally recoding IQ3 weights to lossless `Format::X4`.
    pub fn build_with_x4(src: &dyn ExpertSource, topo: &Topology, parts: usize, split: Split, recode_iq3_to_x4: bool) -> ExpertStore {
        let (hidden, inter) = (src.hidden(), src.inter());
        assert!(inter % QK_K == 0 && hidden % QK_K == 0, "hidden and inter must be multiples of 256");
        let (part_ranges, down_ranges) = match split {
            Split::InterBlocks => (split_blocks(inter / QK_K, parts), vec![(0, hidden); parts]),
            Split::Rows => (split_even(inter, parts), split_even(hidden, parts)),
        };
        let node_of_part: Vec<usize> = (0..parts).map(|p| topo.nodes[p % topo.nodes.len()].id).collect();
        let (nl, ne) = (src.n_layers(), src.n_experts());
        let src_fmts: Vec<[Format; 3]> = (0..nl).map(|l| [src.format(l, Mat::Gate), src.format(l, Mat::Up), src.format(l, Mat::Down)]).collect();
        let fmts: Vec<[Format; 3]> = src_fmts
            .iter()
            .map(|f| [map_dst_fmt(f[0], recode_iq3_to_x4), map_dst_fmt(f[1], recode_iq3_to_x4), map_dst_fmt(f[2], recode_iq3_to_x4)])
            .collect();
        // sizes
        let mut sizes = vec![0usize; parts];
        let mut loc = vec![Loc::default(); nl * ne * parts];
        for l in 0..nl {
            for e in 0..ne {
                for p in 0..parts {
                    let (a, b) = part_ranges[p];
                    let rows = b - a;
                    let g = align64(rows * fmts[l][0].row_bytes(hidden));
                    let u = align64(rows * fmts[l][1].row_bytes(hidden));
                    let d = align64(match split {
                        Split::InterBlocks => hidden * fmts[l][2].row_bytes(rows),
                        Split::Rows => (down_ranges[p].1 - down_ranges[p].0) * fmts[l][2].row_bytes(inter),
                    });
                    let at = sizes[p];
                    loc[(l * ne + e) * parts + p] = Loc { gate: at, up: at + g, down: at + g + u };
                    sizes[p] += g + u + d;
                }
            }
        }
        // Allocate and populate each NUMA part's arena in parallel across all physical cores per NUMA node
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut u8);
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let arenas: Vec<NumaBuf> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..parts)
                .map(|p| {
                    let sz = sizes[p].max(64);
                    let node_id = node_of_part[p];
                    let node_cpus: Vec<usize> = if !topo.mocked {
                        topo.nodes.iter().find(|n| n.id == node_id).map(|n| n.cpus.clone()).unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    let (a, b) = part_ranges[p];
                    let (r0, r1) = down_ranges[p];
                    let src_fmts_ref = &src_fmts;
                    let fmts_ref = &fmts;
                    let loc_ref = &loc;
                    sc.spawn(move || {
                        if let Some(&cpu0) = node_cpus.first() {
                            crate::numa::pin_current_thread(cpu0);
                        }
                        let mut arena = NumaBuf::alloc_unfaulted(sz, Some(node_id));
                        let rows = b - a;
                        let total_items = nl * ne;
                        if rows > 0 && total_items > 0 {
                            let nw = if node_cpus.is_empty() {
                                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).div_ceil(parts).clamp(1, 18)
                            } else {
                                node_cpus.len().clamp(1, 18)
                            }
                            .min(total_items)
                            .max(1);
                            let base_ptr = SendMutPtr(arena.as_mut_slice().as_mut_ptr());
                            std::thread::scope(|wsc| {
                                for wi in 0..nw {
                                    let i0 = wi * total_items / nw;
                                    let i1 = (wi + 1) * total_items / nw;
                                    let pin_cpu = node_cpus.get(wi).copied();
                                    let base = base_ptr;
                                    wsc.spawn(move || {
                                        if let Some(cpu) = pin_cpu {
                                            crate::numa::pin_current_thread(cpu);
                                        }
                                        let buf = unsafe { std::slice::from_raw_parts_mut({ let b = base; b.0 }, sz) };
                                        for item in i0..i1 {
                                            let l = item / ne;
                                            let e = item % ne;
                                            let (src_fg, dst_fg) = (src_fmts_ref[l][0], fmts_ref[l][0]);
                                            let (src_fu, dst_fu) = (src_fmts_ref[l][1], fmts_ref[l][1]);
                                            let (src_fd, dst_fd) = (src_fmts_ref[l][2], fmts_ref[l][2]);
                                            let (src_rbg, dst_rbg) = (src_fg.row_bytes(hidden), dst_fg.row_bytes(hidden));
                                            let (src_rbu, dst_rbu) = (src_fu.row_bytes(hidden), dst_fu.row_bytes(hidden));
                                            let (src_full_rb, dst_full_rb) = (src_fd.row_bytes(inter), dst_fd.row_bytes(inter));
                                            let lc = loc_ref[item * parts + p];
                                            let tg = src.tensor(l, e, Mat::Gate);
                                            assert_eq!(tg.len(), inter * src_rbg, "tensor size mismatch for layer {l} expert {e} Gate");
                                            if src_fg != dst_fg {
                                                recode_iq3_row(src_fg, &tg[a * src_rbg..b * src_rbg], &mut buf[lc.gate..lc.gate + rows * dst_rbg]);
                                            } else {
                                                buf[lc.gate..lc.gate + rows * dst_rbg].copy_from_slice(&tg[a * src_rbg..b * src_rbg]);
                                            }
                                            let tu = src.tensor(l, e, Mat::Up);
                                            assert_eq!(tu.len(), inter * src_rbu, "tensor size mismatch for layer {l} expert {e} Up");
                                            if src_fu != dst_fu {
                                                recode_iq3_row(src_fu, &tu[a * src_rbu..b * src_rbu], &mut buf[lc.up..lc.up + rows * dst_rbu]);
                                            } else {
                                                buf[lc.up..lc.up + rows * dst_rbu].copy_from_slice(&tu[a * src_rbu..b * src_rbu]);
                                            }
                                            let td = src.tensor(l, e, Mat::Down);
                                            assert_eq!(td.len(), hidden * src_full_rb, "down size mismatch for layer {l} expert {e}");
                                            match split {
                                                Split::InterBlocks => {
                                                    let src_part_rb = src_fd.row_bytes(rows);
                                                    let dst_part_rb = dst_fd.row_bytes(rows);
                                                    let src_col0 = a / src_fd.block_elems() * src_fd.block_bytes();
                                                    for r in 0..hidden {
                                                        let s_slice = &td[r * src_full_rb + src_col0..r * src_full_rb + src_col0 + src_part_rb];
                                                        let d_slice = &mut buf[lc.down + r * dst_part_rb..lc.down + (r + 1) * dst_part_rb];
                                                        if src_fd != dst_fd {
                                                            recode_iq3_row(src_fd, s_slice, d_slice);
                                                        } else {
                                                            d_slice.copy_from_slice(s_slice);
                                                        }
                                                    }
                                                }
                                                Split::Rows => {
                                                    if src_fd != dst_fd {
                                                        recode_iq3_row(src_fd, &td[r0 * src_full_rb..r1 * src_full_rb], &mut buf[lc.down..lc.down + (r1 - r0) * dst_full_rb]);
                                                    } else {
                                                        buf[lc.down..lc.down + (r1 - r0) * dst_full_rb].copy_from_slice(&td[r0 * src_full_rb..r1 * src_full_rb]);
                                                    }
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                        }
                        arena
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("ExpertStore::build part thread")).collect()
        });
        ExpertStore { n_layers: nl, n_experts: ne, hidden, inter, split, part_ranges, down_ranges, node_of_part, fmts, arenas, loc }
    }

    pub fn parts(&self) -> usize {
        self.part_ranges.len()
    }
    pub fn format(&self, layer: usize, mat: Mat) -> Format {
        self.fmts[layer][mat as usize]
    }
    pub fn part_inter(&self, p: usize) -> usize {
        self.part_ranges[p].1 - self.part_ranges[p].0
    }
    fn loc(&self, layer: usize, expert: usize, p: usize) -> Loc {
        self.loc[(layer * self.n_experts + expert) * self.parts() + p]
    }
    /// gate rows of part p: part_inter(p) rows of row_bytes(hidden)
    pub fn gate(&self, layer: usize, expert: usize, p: usize) -> &[u8] {
        let n = self.part_inter(p) * self.format(layer, Mat::Gate).row_bytes(self.hidden);
        let o = self.loc(layer, expert, p).gate;
        &self.arenas[p].as_slice()[o..o + n]
    }
    pub fn up(&self, layer: usize, expert: usize, p: usize) -> &[u8] {
        let n = self.part_inter(p) * self.format(layer, Mat::Up).row_bytes(self.hidden);
        let o = self.loc(layer, expert, p).up;
        &self.arenas[p].as_slice()[o..o + n]
    }
    /// output rows of down computed by part p: (first row, end row)
    pub fn down_rows(&self, p: usize) -> (usize, usize) {
        self.down_ranges[p]
    }
    /// bytes per row of part p's down slice (full row for Split::Rows, the part's columns for Split::InterBlocks)
    pub fn down_row_bytes(&self, layer: usize, p: usize) -> usize {
        match self.split {
            Split::Rows => self.format(layer, Mat::Down).row_bytes(self.inter),
            Split::InterBlocks => self.format(layer, Mat::Down).row_bytes(self.part_inter(p)),
        }
    }
    /// down weights of part p: rows down_rows(p) of `down_row_bytes` each
    pub fn down(&self, layer: usize, expert: usize, p: usize) -> &[u8] {
        let (r0, r1) = self.down_ranges[p];
        let n = (r1 - r0) * self.down_row_bytes(layer, p);
        let o = self.loc(layer, expert, p).down;
        &self.arenas[p].as_slice()[o..o + n]
    }
    /// bytes one expert reads from DRAM in total (all parts)
    pub fn expert_bytes(&self, layer: usize) -> usize {
        [Mat::Gate, Mat::Up].iter().map(|&m| self.inter * self.format(layer, m).row_bytes(self.hidden)).sum::<usize>() + self.hidden * self.format(layer, Mat::Down).row_bytes(self.inter)
    }
    pub fn arena_bytes(&self) -> usize {
        self.arenas.iter().map(|a| a.len()).sum()
    }
    pub fn placements(&self) -> Vec<crate::numa::Placement> {
        self.arenas.iter().map(|a| a.placement).collect()
    }
}

/// Deterministic random expert weights in the real block layouts, for tests and benchmarks.
pub struct SyntheticSource {
    pub layers: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub fmts: [Format; 3],
    data: Vec<Vec<u8>>, // [(layer*experts+expert)*3 + mat]
}

impl SyntheticSource {
    pub fn new(layers: usize, experts: usize, hidden: usize, inter: usize, fmts: [Format; 3], seed: u64) -> SyntheticSource {
        let mut s = seed | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut data = vec![];
        for _l in 0..layers {
            for _e in 0..experts {
                for (mi, f) in fmts.iter().enumerate() {
                    let (rows, cols) = if mi == 2 { (hidden, inter) } else { (inter, hidden) };
                    let rb = f.row_bytes(cols);
                    let mut v = vec![0u8; rows * rb];
                    for b in v.iter_mut() {
                        *b = (next() >> 24) as u8;
                    }
                    // make every block scale a small finite number so dot products stay in a sane range
                    let (be, bb) = (f.block_elems(), f.block_bytes());
                    for blk in v.chunks_mut(bb) {
                        if *f == Format::Mxfp4 {
                            blk[0] = 112 + (next() % 8) as u8;
                        } else {
                            let h = crate::quant::f32_to_f16(0.02 + (next() % 1000) as f32 * 1e-5);
                            blk[..2].copy_from_slice(&h.to_le_bytes());
                        }
                        let _ = be;
                    }
                    data.push(v);
                }
            }
        }
        SyntheticSource { layers, experts, hidden, inter, fmts, data }
    }
}

impl ExpertSource for SyntheticSource {
    fn n_layers(&self) -> usize {
        self.layers
    }
    fn n_experts(&self) -> usize {
        self.experts
    }
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn format(&self, _layer: usize, mat: Mat) -> Format {
        self.fmts[mat as usize]
    }
    fn tensor(&self, layer: usize, expert: usize, mat: Mat) -> &[u8] {
        &self.data[(layer * self.experts + expert) * 3 + mat as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covers_everything() {
        assert_eq!(split_blocks(9, 4), vec![(0, 768), (768, 1280), (1280, 1792), (1792, 2304)]);
        assert_eq!(split_blocks(2, 4).iter().filter(|r| r.1 > r.0).count(), 2);
        assert_eq!(split_blocks(3, 1), vec![(0, 768)]);
    }

    #[test]
    fn store_slices_match_source() {
        let src = SyntheticSource::new(2, 3, 512, 768, [Format::Iq2Xxs, Format::Iq2Xxs, Format::Iq3Xxs], 5);
        let topo = Topology::mock(2, 2);
        let st = ExpertStore::build(&src, &topo, 2, Split::InterBlocks);
        assert_eq!(st.parts(), 2);
        let (hidden, inter) = (512, 768);
        for (l, e) in [(0, 0), (1, 2)] {
            let full_g = src.tensor(l, e, Mat::Gate);
            let rb = Format::Iq2Xxs.row_bytes(hidden);
            let mut got = vec![];
            for p in 0..2 {
                got.extend_from_slice(st.gate(l, e, p));
            }
            assert_eq!(got, full_g);
            assert_eq!(got.len(), inter * rb);
            // down: reassemble row 5 from both parts
            let full_d = src.tensor(l, e, Mat::Down);
            let frb = Format::Iq3Xxs.row_bytes(inter);
            let mut row = vec![];
            for p in 0..2 {
                let prb = Format::Iq3Xxs.row_bytes(st.part_inter(p));
                row.extend_from_slice(&st.down(l, e, p)[5 * prb..6 * prb]);
            }
            assert_eq!(row, &full_d[5 * frb..6 * frb]);
        }
        assert_eq!(st.expert_bytes(0), 2 * 768 * Format::Iq2Xxs.row_bytes(512) + 512 * Format::Iq3Xxs.row_bytes(768));
    }

    #[test]
    fn row_split_slices_match_source() {
        let src = SyntheticSource::new(1, 2, 512, 768, [Format::Iq2Xs, Format::Iq2Xs, Format::Iq3S], 8);
        let topo = Topology::mock(4, 2);
        let st = ExpertStore::build(&src, &topo, 4, Split::Rows);
        assert_eq!(st.part_ranges, vec![(0, 192), (192, 384), (384, 576), (576, 768)]);
        assert_eq!(st.down_ranges, vec![(0, 128), (128, 256), (256, 384), (384, 512)]);
        for e in 0..2 {
            let mut g = vec![];
            let mut d = vec![];
            for p in 0..4 {
                g.extend_from_slice(st.gate(0, e, p));
                d.extend_from_slice(st.down(0, e, p));
            }
            assert_eq!(g, src.tensor(0, e, Mat::Gate));
            assert_eq!(d, src.tensor(0, e, Mat::Down));
        }
        assert_eq!(split_even(10, 4), vec![(0, 3), (3, 6), (6, 8), (8, 10)]);
    }

    #[test]
    fn x4_store_matches_iq3_reference() {
        use crate::ffn::expert_ffn_reference;
        use crate::lane::{CpuLane, LaneConfig, Pick};
        let (hidden, inter, parts) = (512, 512, 2);
        let topo = Topology::mock(parts, 2);
        for fmt in [Format::Iq3Xxs, Format::Iq3S] {
            let src = SyntheticSource::new(1, 4, hidden, inter, [fmt, fmt, fmt], 17);
            for split in [Split::Rows, Split::InterBlocks] {
                let store = std::sync::Arc::new(ExpertStore::build_fast(&src, &topo, parts, split));
                let exp_fmt = if fmt == Format::Iq3Xxs { Format::X4Xxs } else { Format::X4 };
                assert_eq!(store.format(0, Mat::Gate), exp_fmt);
                assert_eq!(store.format(0, Mat::Up), exp_fmt);
                assert_eq!(store.format(0, Mat::Down), exp_fmt);
                let mut lane = CpuLane::new(store, &topo, LaneConfig { threads_per_part: 2, spin_iters: 500, pin: false, ..Default::default() });
                let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.137).sin() * 0.5).collect();
                let picks = [Pick { expert: 0, token: 0, weight: 0.6 }, Pick { expert: 2, token: 0, weight: 0.4 }];
                let mut got = vec![0.0f32; hidden];
                lane.run(0, 1, &x, &picks, &mut got);
                let mut want = vec![0.0f32; hidden];
                for pk in &picks {
                    let r = expert_ffn_reference(&src, 0, pk.expert as usize, &x, pk.weight, Some(10.0), true);
                    for (dst, &v) in want.iter_mut().zip(&r) {
                        *dst += v;
                    }
                }
                let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err <= 2e-4 * scale, "X4 store mismatch for {fmt:?} / {split:?}: max_err={max_err} scale={scale}");
            }
        }
    }
}
