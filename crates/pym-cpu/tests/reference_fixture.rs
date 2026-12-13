//! Checks the lane's expert FFN against the reference agent's fixture (engine/reference/fixtures/toy/toy_expert_ffn.npz,
//! exported to tests/fixtures/ref_expert_ffn.bin). The fixture's fp4 weights with e8m0 scales per 32 are the MXFP4 layout
//! (nibble order differs, repacked here). Limit 1.5, routing weight applied before w2. Dims are zero padded to 256.
//! The reference is float64 with unquantised activations, the lane quantises activations to Q8, so we allow 3 percent L2.

use pym_cpu::lane::{CpuLane, LaneConfig, Pick};
use pym_cpu::numa::Topology;
use pym_cpu::quant::Format;
use pym_cpu::store::{ExpertSource, ExpertStore, Mat, Split};
use std::sync::Arc;

struct Src {
    t: [Vec<u8>; 3],
    hidden: usize,
    inter: usize,
}
impl ExpertSource for Src {
    fn n_layers(&self) -> usize { 1 }
    fn n_experts(&self) -> usize { 1 }
    fn hidden(&self) -> usize { self.hidden }
    fn inter(&self) -> usize { self.inter }
    fn format(&self, _: usize, _: Mat) -> Format { Format::Mxfp4 }
    fn tensor(&self, _: usize, _: usize, m: Mat) -> &[u8] { &self.t[m as usize] }
}

/// fixture rows: packed [rows][cols/2] (low nibble = even element), scale [rows][cols/32]. Output MXFP4 blocks of 32,
/// padded to rows_pad x cols_pad with zero weights (nibble 0 = value 0).
fn to_mxfp4(packed: &[u8], scale: &[u8], rows: usize, cols: usize, rows_pad: usize, cols_pad: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows_pad * (cols_pad / 32) * 17];
    for r in 0..rows_pad {
        for b in 0..cols_pad / 32 {
            let o = (r * (cols_pad / 32) + b) * 17;
            out[o] = 127;
            if r < rows && b < cols / 32 {
                out[o] = scale[r * (cols / 32) + b];
                for j in 0..16 {
                    let nib = |e: usize| -> u8 {
                        let idx = r * cols + b * 32 + e;
                        let by = packed[idx / 2];
                        if idx % 2 == 0 { by & 0xF } else { by >> 4 }
                    };
                    out[o + 1 + j] = nib(j) | (nib(j + 16) << 4);
                }
            }
        }
    }
    out
}

#[test]
fn lane_matches_reference_expert_ffn_fixture() {
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ref_expert_ffn.bin")).unwrap();
    let mut o = 0;
    let mut arrs: Vec<Vec<u8>> = vec![];
    while o < data.len() {
        let n = u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize;
        arrs.push(data[o + 4..o + 4 + n].to_vec());
        o += 4 + n;
    }
    let f32s = |b: &Vec<u8>| -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let (x, rw, y) = (f32s(&arrs[0]), f32s(&arrs[1]), f32s(&arrs[8]));
    let (hidden, inter, tokens) = (128usize, 64usize, 3usize);
    let (hp, ip) = (256usize, 256usize);
    // w1,w3: [inter rows][hidden cols], w2: [hidden rows][inter cols]
    let src = Src {
        t: [
            to_mxfp4(&arrs[2], &arrs[3], inter, hidden, ip, hp),
            to_mxfp4(&arrs[4], &arrs[5], inter, hidden, ip, hp),
            to_mxfp4(&arrs[6], &arrs[7], hidden, inter, hp, ip),
        ],
        hidden: hp,
        inter: ip,
    };
    for split in [Split::Rows, Split::InterBlocks] {
        let topo = Topology::mock(1, 2);
        let store = Arc::new(ExpertStore::build(&src, &topo, 1, split));
        let cfg = LaneConfig { threads_per_part: 2, spin_iters: 1000, pin: false, swiglu_limit: Some(1.5), force_scalar: true, ..Default::default() };
        let mut lane = CpuLane::new(store, &topo, cfg);
        let mut xp = vec![0f32; tokens * hp];
        for t in 0..tokens {
            xp[t * hp..t * hp + hidden].copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
        }
        let picks: Vec<Pick> = (0..tokens).map(|t| Pick { expert: 0, token: t as u16, weight: rw[t] }).collect();
        let mut out = vec![0f32; tokens * hp];
        lane.run(0, tokens, &xp, &picks, &mut out);
        let (mut num, mut den) = (0f64, 0f64);
        for t in 0..tokens {
            for i in 0..hidden {
                let (g, w) = (out[t * hp + i] as f64, y[t * hidden + i] as f64);
                num += (g - w) * (g - w);
                den += w * w;
            }
            for i in hidden..hp {
                assert!(out[t * hp + i].abs() < 1e-6, "padded output rows must be zero");
            }
        }
        let rel = (num / den).sqrt();
        assert!(rel < 0.03, "{split:?}: relative L2 error {rel}");
        eprintln!("{split:?} rel L2 vs reference {rel:.4}");
    }
}
