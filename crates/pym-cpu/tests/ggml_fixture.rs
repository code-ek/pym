//! Compares our quantisers and dot kernels with vectors produced by ggml's own C code
//! (tools/make_fixture.sh, tests/fixtures/ggml_dots.bin). Scalar must match bit for bit,
//! AVX2 (when the CPU has it) must agree to 1e-5 relative.

use pym_cpu::dot::{dot_scalar, row_dot, ActRef, RowDot};
use pym_cpu::quant::*;

struct Case {
    fmt: Format,
    k: usize,
    rows: usize,
    weights: Vec<u8>,
    act_bytes: Vec<u8>,
    x: Vec<f32>,
    expect: Vec<f32>,
}

fn load() -> Vec<Case> {
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ggml_dots.bin")).expect("fixture");
    assert_eq!(&data[..8], b"PYMFIX01");
    let rd = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    let n = rd(8);
    let mut o = 12;
    let mut out = vec![];
    for _ in 0..n {
        let id = rd(o);
        let k = rd(o + 4);
        let rows = rd(o + 8);
        let wlen = rd(o + 12);
        let actlen = rd(o + 20);
        o += 24;
        let weights = data[o..o + wlen].to_vec();
        o += wlen;
        let act_bytes = data[o..o + actlen].to_vec();
        o += actlen;
        let x: Vec<f32> = (0..k).map(|i| f32::from_le_bytes([data[o + 4 * i], data[o + 4 * i + 1], data[o + 4 * i + 2], data[o + 4 * i + 3]])).collect();
        o += 4 * k;
        let expect: Vec<f32> = (0..rows).map(|i| f32::from_le_bytes([data[o + 4 * i], data[o + 4 * i + 1], data[o + 4 * i + 2], data[o + 4 * i + 3]])).collect();
        o += 4 * rows;
        out.push(Case { fmt: Format::from_id(id as u8).unwrap(), k, rows, weights, act_bytes, x, expect });
    }
    out
}

#[test]
fn quantisers_match_ggml_bit_for_bit() {
    for c in load() {
        match c.fmt.act_kind() {
            ActKind::Q8K => {
                let mut q = ActQ8K::default();
                quantize_q8_k(&c.x, &mut q);
                assert_eq!(q.to_ggml_bytes(), c.act_bytes, "{:?} q8_K", c.fmt);
            }
            ActKind::Q8_0 => {
                let mut q = ActQ8_0::default();
                quantize_q8_0(&c.x, &mut q);
                assert_eq!(q.to_ggml_bytes(), c.act_bytes, "{:?} q8_0", c.fmt);
            }
        }
    }
}

#[test]
fn scalar_dot_matches_ggml_exactly() {
    for c in load() {
        let rb = c.fmt.row_bytes(c.k);
        let (ak, az) = (ActQ8K::from_ggml_bytes(&c.act_bytes), ActQ8_0::from_ggml_bytes(&c.act_bytes));
        for r in 0..c.rows {
            let row = &c.weights[r * rb..(r + 1) * rb];
            let act = match c.fmt.act_kind() {
                ActKind::Q8K => ActRef::K(ak.view()),
                ActKind::Q8_0 => ActRef::Z(az.view()),
            };
            let got = dot_scalar(c.fmt, row, &act);
            assert_eq!(got.to_bits(), c.expect[r].to_bits(), "{:?} row {r}: got {got} want {}", c.fmt, c.expect[r]);
        }
    }
}

#[test]
fn best_kernel_agrees_with_ggml() {
    for c in load() {
        let rb = c.fmt.row_bytes(c.k);
        let (ak, az) = (ActQ8K::from_ggml_bytes(&c.act_bytes), ActQ8_0::from_ggml_bytes(&c.act_bytes));
        let scale = c.expect.iter().fold(0f32, |m, v| m.max(v.abs()));
        for r in 0..c.rows {
            let row = &c.weights[r * rb..(r + 1) * rb];
            let got = match row_dot(c.fmt, false) {
                RowDot::K(f) => f(row, &ak.view()),
                RowDot::Z(f) => f(row, &az.view()),
            };
            assert!((got - c.expect[r]).abs() <= 1e-5 * scale, "{:?} row {r}: got {got} want {}", c.fmt, c.expect[r]);
        }
    }
}

/// The AVX2 kernel source, run on real AVX2 hardware or on the software model of the intrinsics (emu.rs).
#[test]
fn avx2_kernels_agree_with_ggml() {
    #[cfg(target_arch = "x86_64")]
    if !pym_cpu::dot::have_avx2() {
        eprintln!("no AVX2 on this CPU, skipped");
        return;
    }
    for c in load() {
        let rb = c.fmt.row_bytes(c.k);
        let (ak, az) = (ActQ8K::from_ggml_bytes(&c.act_bytes), ActQ8_0::from_ggml_bytes(&c.act_bytes));
        let scale = c.expect.iter().fold(0f32, |m, v| m.max(v.abs()));
        for r in 0..c.rows {
            let row = &c.weights[r * rb..(r + 1) * rb];
            let got = match pym_cpu::dot::avx2::pick(c.fmt) {
                RowDot::K(f) => f(row, &ak.view()),
                RowDot::Z(f) => f(row, &az.view()),
            };
            assert!((got - c.expect[r]).abs() <= 1e-5 * scale, "AVX2 {:?} row {r}: got {got} want {}", c.fmt, c.expect[r]);
        }
    }
}
