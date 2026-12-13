use super::*;
use crate::types::GgmlType as T;
use std::path::PathBuf;

fn testdata(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(rel)
}

fn f16b(x: f32) -> [u8; 2] {
    f32_to_f16(x).to_le_bytes()
}

fn read_f32s(path: &PathBuf) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

// ------------------------------------------------------------ float conversions

#[test]
fn f16_known_values() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x3800), 0.5);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24)); // smallest subnormal
    assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14)); // smallest normal
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert!(f16_to_f32(0x7e00).is_nan());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
}

#[test]
fn f16_roundtrip_all_finite_values() {
    for h in 0..=u16::MAX {
        let x = f16_to_f32(h);
        if x.is_nan() {
            continue;
        }
        assert_eq!(f32_to_f16(x), h, "half {h:#06x} -> {x}");
    }
}

#[test]
fn f16_rounds_to_nearest_even() {
    // 1 + 2^-11 is exactly halfway between 1.0 and 1 + 2^-10, ties go to even (1.0)
    assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3c02);
    assert_eq!(f32_to_f16(70000.0), 0x7c00);
}

#[test]
fn bf16_conversions() {
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(f32_to_bf16(1.0), 0x3f80);
    assert_eq!(f32_to_bf16(-2.5), 0xc020);
    assert_eq!(bf16_to_f32(f32_to_bf16(0.1)), 0.10009765625);
}

// ------------------------------------------------------------ hand computed blocks

#[test]
fn q8_0_hand_computed() {
    // d = 0.5, quants 0,1,2,...,31 minus 16 -> weights 0.5 * (i - 16)
    let mut b = vec![];
    b.extend(f16b(0.5));
    for i in 0..32i32 {
        b.push((i - 16) as i8 as u8);
    }
    let w = dequantize_vec(T::Q8_0, &b, 32).unwrap();
    for i in 0..32 {
        assert_eq!(w[i], 0.5 * (i as f32 - 16.0));
    }
}

#[test]
fn q4_0_hand_computed() {
    // d = 2, byte j = (hi << 4) | lo. weights 0..16 use lo, 16..32 use hi. value = (nibble - 8) * 2
    let mut b = vec![];
    b.extend(f16b(2.0));
    for j in 0..16u8 {
        b.push(((15 - j) << 4) | j);
    }
    let w = dequantize_vec(T::Q4_0, &b, 32).unwrap();
    for j in 0..16 {
        assert_eq!(w[j], 2.0 * (j as f32 - 8.0));
        assert_eq!(w[j + 16], 2.0 * ((15 - j) as f32 - 8.0));
    }
}

#[test]
fn q5_0_hand_computed() {
    // d = 1, all nibbles 0, qh sets the 5th bit of weight 3 (low half) and weight 16 (high half, bit 16)
    let mut b = vec![];
    b.extend(f16b(1.0));
    b.extend((1u32 << 3 | 1u32 << 16).to_le_bytes());
    b.extend([0u8; 16]);
    let w = dequantize_vec(T::Q5_0, &b, 32).unwrap();
    for i in 0..32 {
        let want = if i == 3 || i == 16 { 0.0 } else { -16.0 };
        assert_eq!(w[i], want, "weight {i}");
    }
}

#[test]
fn iq4_nl_hand_computed() {
    // d = 0.25, nibble 8 -> table 1, nibble 15 -> 113, nibble 0 -> -127
    let mut b = vec![];
    b.extend(f16b(0.25));
    b.push(0x80 | 0x0f); // lo = 15, hi = 8
    b.extend([0u8; 15]); // lo 0, hi 0
    let w = dequantize_vec(T::Iq4Nl, &b, 32).unwrap();
    assert_eq!(w[0], 0.25 * 113.0);
    assert_eq!(w[16], 0.25 * 1.0);
    assert_eq!(w[1], 0.25 * -127.0);
    assert_eq!(w[17], 0.25 * -127.0);
}

#[test]
fn mxfp4_hand_computed() {
    // e = 127 means scale 2^0 = 1, stored table is doubled so weight = table / 2.
    // nibble 7 -> 12 -> 6.0, nibble 15 -> -12 -> -6.0, nibble 1 -> 0.5
    let mut b = vec![127u8];
    b.push(0xf7); // lo = 7, hi = 15
    b.push(0x01); // lo = 1, hi = 0
    b.extend([0u8; 14]);
    let w = dequantize_vec(T::Mxfp4, &b, 32).unwrap();
    assert_eq!(w[0], 6.0);
    assert_eq!(w[16], -6.0);
    assert_eq!(w[1], 0.5);
    assert_eq!(w[17], 0.0);
    // e = 130 scales by 8
    b[0] = 130;
    let w = dequantize_vec(T::Mxfp4, &b, 32).unwrap();
    assert_eq!(w[0], 48.0);
    // e = 0 is the smallest subnormal-ish scale 2^-128 and must not blow up
    b[0] = 0;
    let w = dequantize_vec(T::Mxfp4, &b, 32).unwrap();
    assert!(w[0] > 0.0 && w[0] < 1e-37);
}

#[test]
fn q4_k_hand_computed() {
    // d = 1, dmin = 0.5. scales bytes 0..4 are the group 0..4 scales, 4..8 the mins (6 bit).
    // group 0: scale 3, min 2.  Quant byte 0 = 0xA5 -> weight 0 uses low nibble 5, weight 32 uses high nibble 10
    // weight 0 = 1*3*5 - 0.5*2 = 14. Group 1 (weights 32..64): scale 1, min 4 -> 1*1*10 - 0.5*4 = 8
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&f16b(1.0));
    b[2..4].copy_from_slice(&f16b(0.5));
    b[4] = 3; // scale g0
    b[5] = 1; // scale g1
    b[8] = 2; // min g0
    b[9] = 4; // min g1
    b[16] = 0xA5;
    let w = dequantize_vec(T::Q4K, &b, 256).unwrap();
    assert_eq!(w[0], 14.0);
    assert_eq!(w[32], 8.0);
    // an all-zero quant in group 0 gives -dmin*min
    assert_eq!(w[1], -1.0);
}

#[test]
fn q6_k_hand_computed() {
    // all quants zero -> value -32 * scale * d. d = 0.5, scale of group 0 = 2 -> -32.
    let mut b = vec![0u8; 210];
    b[192] = 2;
    b[208..210].copy_from_slice(&f16b(0.5));
    let w = dequantize_vec(T::Q6K, &b, 256).unwrap();
    assert_eq!(w[0], -32.0);
    assert_eq!(w[15], -32.0);
    assert_eq!(w[16], 0.0); // group 1 has scale 0
    // set ql[0] = 0x1f -> low nibble 15, high nibble 1; qh[0] = 0b11_01_10_01
    b[0] = 0x1f;
    b[128] = 0b1101_1001; // fields (from low): 1, 2, 1, 3
    let w = dequantize_vec(T::Q6K, &b, 256).unwrap();
    // weight 0: low nibble 15 | field0 (1) << 4 = 31, minus 32 = -1 -> 0.5*2*-1 = -1
    assert_eq!(w[0], -1.0);
}

#[test]
fn q2_k_hand_computed() {
    // d = 1, dmin = 1. group 0: scale 2, min 1. byte 16+0 = 0b11_10_01_00: weight 0 -> 0, 32 -> 1, 64 -> 2, 96 -> 3
    let mut b = vec![0u8; 84];
    b[0] = 2 | (1 << 4);
    b[16] = 0b1110_0100;
    b[80..82].copy_from_slice(&f16b(1.0));
    b[82..84].copy_from_slice(&f16b(1.0));
    let w = dequantize_vec(T::Q2K, &b, 256).unwrap();
    assert_eq!(w[0], 2.0 * 0.0 - 1.0);
    // weight 32 is in group 2, whose scale and min are zero
    assert_eq!(w[32], 0.0);
}

#[test]
fn iq2_xxs_hand_computed() {
    // d = 1. Group 0: indices all 0 -> grid[0] = 0x0808080808080808 (eight 8s). Sign index 0 -> no flips.
    // scale nibble 3 -> db = (0.5 + 3) * 0.25 = 0.875. weights = 0.875 * 8 = 7
    let mut b = vec![0u8; 66];
    b[0..2].copy_from_slice(&f16b(1.0));
    b[6..10].copy_from_slice(&(3u32 << 28).to_le_bytes());
    let w = dequantize_vec(T::Iq2Xxs, &b, 256).unwrap();
    assert!(w[..32].iter().all(|&v| v == 7.0));
    // other groups have scale nibble 0 -> db = 0.125 -> 1.0
    assert!(w[32..].iter().all(|&v| v == 1.0));
    // sign index 1 -> pattern 129 = bit0 and bit7 set: weights 0 and 7 of the first 8 are negated
    b[6..10].copy_from_slice(&((3u32 << 28) | 1).to_le_bytes());
    let w = dequantize_vec(T::Iq2Xxs, &b, 256).unwrap();
    assert_eq!(w[0], -7.0);
    assert_eq!(w[1], 7.0);
    assert_eq!(w[7], -7.0);
}

#[test]
fn iq3_s_hand_computed() {
    // d = 1, scale nibble 2 -> 1 + 2*2 = 5. grid index 0 of IQ3S is 0x01010101, so weights = 5. sign byte 0x01 flips weight 0
    let mut b = vec![0u8; 110];
    b[0..2].copy_from_slice(&f16b(1.0));
    b[106] = 2; // scales for groups 0 (low nibble) and 1 (high nibble)
    b[74] = 0x01; // first sign byte
    assert_eq!(IQ3S_GRID[0], 0x0101_0101);
    let w = dequantize_vec(T::Iq3S, &b, 256).unwrap();
    assert_eq!(w[0], -5.0);
    assert_eq!(w[1], 5.0);
    assert_eq!(w[8], 5.0);
    assert_eq!(w[32], 1.0); // group 1 scale nibble 0 -> 1
}

#[test]
fn iq3_xxs_hand_computed() {
    // d = 2, group 0 scale nibble 1 -> 2 * 1.5 * 0.5 = 1.5; grid[0] of IQ3XXS = 0x04040404 -> weights 6.0
    assert_eq!(IQ3XXS_GRID[0], 0x0404_0404);
    let mut b = vec![0u8; 98];
    b[0..2].copy_from_slice(&f16b(2.0));
    b[66..70].copy_from_slice(&(1u32 << 28).to_le_bytes());
    let w = dequantize_vec(T::Iq3Xxs, &b, 256).unwrap();
    assert!(w[..32].iter().all(|&v| v == 6.0));
}

#[test]
fn ksigns_table_is_even_parity_of_index() {
    for i in 0..128usize {
        let parity = (i.count_ones() & 1) as u8;
        assert_eq!(KSIGNS_IQ2XS[i], i as u8 | (parity << 7), "index {i}");
    }
}

#[test]
fn grids_have_expected_value_sets() {
    // IQ2 grids only contain the magnitudes 8, 25, 43. IQ3 grids contain odd values 1..15.
    for g in IQ2XXS_GRID.iter().chain(IQ2XS_GRID.iter()).chain(IQ2S_GRID.iter()) {
        for b in g.to_le_bytes() {
            assert!([8u8, 25, 43].contains(&b), "bad iq2 grid byte {b}");
        }
    }
    for g in IQ3XXS_GRID.iter() {
        for b in g.to_le_bytes() {
            assert!([4u8, 12, 20, 28, 36, 44, 52, 62].contains(&b), "bad iq3xxs grid byte {b}");
        }
    }
    for g in IQ3S_GRID.iter() {
        for b in g.to_le_bytes() {
            assert!(b % 2 == 1 && b <= 15, "bad iq3s grid byte {b}");
        }
    }
    // all codebook entries are distinct
    let mut s: Vec<u64> = IQ2XS_GRID.to_vec();
    s.sort();
    s.dedup();
    assert_eq!(s.len(), 512);
    let mut s: Vec<u64> = IQ2S_GRID.to_vec();
    s.sort();
    s.dedup();
    assert_eq!(s.len(), 1024);
}

// ------------------------------------------------------------ oracle comparisons

const ORACLE_TYPES: &[(&str, T)] = &[
    ("F32", T::F32),
    ("F16", T::F16),
    ("BF16", T::Bf16),
    ("Q4_0", T::Q4_0),
    ("Q4_1", T::Q4_1),
    ("Q5_0", T::Q5_0),
    ("Q5_1", T::Q5_1),
    ("Q8_0", T::Q8_0),
    ("Q2_K", T::Q2K),
    ("Q3_K", T::Q3K),
    ("Q4_K", T::Q4K),
    ("Q5_K", T::Q5K),
    ("Q6_K", T::Q6K),
    ("IQ2_XXS", T::Iq2Xxs),
    ("IQ2_XS", T::Iq2Xs),
    ("IQ2_S", T::Iq2S),
    ("IQ3_XXS", T::Iq3Xxs),
    ("IQ3_S", T::Iq3S),
    ("IQ4_NL", T::Iq4Nl),
    ("IQ4_XS", T::Iq4Xs),
    ("MXFP4", T::Mxfp4),
];

fn compare_with_oracle(bin: PathBuf, f32p: PathBuf, ty: T) {
    let data = std::fs::read(&bin).unwrap();
    let want = read_f32s(&f32p);
    let got = dequantize_vec(ty, &data, want.len()).unwrap();
    let mut exact = 0;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-6 * w.abs().max(1e-3), "{ty} {}: weight {i}: got {g} want {w}", bin.display());
        if g.to_bits() == w.to_bits() {
            exact += 1;
        }
    }
    // The oracle is independent code (numpy), so we expect bit equality almost everywhere.
    assert!(exact * 100 >= got.len() * 99, "{ty}: only {exact}/{} bit-equal", got.len());
}

#[test]
fn random_blocks_match_python_oracle() {
    // fixtures made with the `gguf` python package (tools/make_fixtures.py), random bytes with sane scales
    for (name, ty) in ORACLE_TYPES {
        compare_with_oracle(testdata(&format!("golden/{name}.bin")), testdata(&format!("golden/{name}.f32")), *ty);
    }
}

#[test]
fn real_model_blocks_match_python_oracle() {
    // bytes cut straight out of the AtomicChat Q2_K shards (and the Unsloth Engram file), see testdata/README.txt
    for (name, ty) in ORACLE_TYPES {
        for tag in ["a", "b"] {
            let bin = testdata(&format!("samples/{name}_{tag}.bin"));
            if bin.exists() {
                compare_with_oracle(bin, testdata(&format!("samples/{name}_{tag}.f32")), *ty);
            }
        }
    }
    // make sure the fixtures we rely on are really there for every type our model uses
    for name in ["Q8_0", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "MXFP4", "BF16", "F32"] {
        assert!(testdata(&format!("samples/{name}_a.bin")).exists(), "missing real sample for {name}");
    }
}

// ------------------------------------------------------------ dot products

/// Deterministic pseudo random floats, no external crates.
fn lcg_floats(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0
        })
        .collect()
}

#[test]
fn vec_dot_matches_dequantize_then_multiply() {
    for (name, ty) in ORACLE_TYPES {
        let data = std::fs::read(testdata(&format!("golden/{name}.bin"))).unwrap();
        let n = data.len() / ty.block_bytes() * ty.block_elems();
        let blocks = n / ty.block_elems();
        let row = &data[..blocks * ty.block_bytes()];
        let fmt = act_format(*ty).unwrap();
        let x = lcg_floats(n, 7);
        let act = quantize_act(fmt, &x).unwrap();
        let got = vec_dot(*ty, row, &act, n).unwrap() as f64;
        let want = if fmt == ActFormat::F32 {
            let wf = dequantize_vec(*ty, row, n).unwrap();
            wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()
        } else {
            dot_via_dequant(*ty, row, fmt, &act, n).unwrap()
        };
        let scale = want.abs().max(1.0);
        assert!((got - want).abs() <= 1e-4 * scale, "{name}: dot {got} vs {want}");
    }
}

#[test]
fn vec_dot_real_expert_rows_close_to_float_dot() {
    // end to end sanity: dequantised real weights dotted with a float vector, versus the quantised-activation dot
    for (name, ty) in ORACLE_TYPES.iter().filter(|(n, _)| ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q6_K"].contains(n)) {
        let data = std::fs::read(testdata(&format!("samples/{name}_a.bin"))).unwrap();
        let n = data.len() / ty.block_bytes() * 256;
        let x = lcg_floats(n, 99);
        let exact: f64 = dequantize_vec(*ty, &data, n).unwrap().iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let act = quantize_act(act_format(*ty).unwrap(), &x).unwrap();
        let got = vec_dot(*ty, &data, &act, n).unwrap() as f64;
        let norm: f64 = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() * 0.01).sqrt();
        // activation quantisation to 8 bits adds a small error
        assert!((got - exact).abs() < 0.02 * norm.max(1e-3) + 1e-3, "{name}: {got} vs {exact}");
    }
}

#[test]
fn q8_0_activation_hand_computed() {
    // values 0..32 scaled: amax = 31 -> d = 31/127, q = round(v / d)
    let x: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let a = quantize_act(ActFormat::Q8_0, &x).unwrap();
    assert_eq!(a.len(), 34);
    let d = f16_to_f32(u16::from_le_bytes([a[0], a[1]]));
    assert!((d - 31.0 / 127.0).abs() < 1e-4);
    assert_eq!(a[2 + 31] as i8, 127);
    assert_eq!(a[2] as i8, 0);
    // an all-zero block quantises to zeros without dividing by zero
    let z = quantize_act(ActFormat::Q8_0, &[0.0; 32]).unwrap();
    assert!(z.iter().all(|&b| b == 0));
}

#[test]
fn q8_k_activation_properties() {
    let x = lcg_floats(256, 5);
    let a = quantize_act(ActFormat::Q8K, &x).unwrap();
    assert_eq!(a.len(), 292);
    let d = f32::from_le_bytes([a[0], a[1], a[2], a[3]]);
    // the largest magnitude value always maps to -127 (llama.cpp convention: iscale = -127 / max, d flips sign)
    let (imax, _) = x.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()).unwrap();
    assert_eq!(a[4 + imax] as i8, -127);
    // block sums really are the sums of 16 quants
    for g in 0..16 {
        let s: i32 = (0..16).map(|i| a[4 + g * 16 + i] as i8 as i32).sum();
        let bs = i16::from_le_bytes([a[260 + 2 * g], a[261 + 2 * g]]) as i32;
        assert_eq!(s, bs);
    }
    // reconstruction error is below one quantisation step
    let back = dequantize_vec(T::Q8K, &a, 256).unwrap();
    for (o, r) in x.iter().zip(&back) {
        assert!((o - r).abs() <= d.abs() * 0.51 + 1e-6);
    }
}

#[test]
fn errors_are_reported_not_panics() {
    assert!(dequantize_vec(T::Q8_0, &[0u8; 10], 32).is_err());
    assert!(dequantize_vec(T::Iq1S, &[0u8; 50], 256).is_err());
    assert!(vec_dot(T::Q6K, &[0u8; 210], &[0u8; 10], 256).is_err());
    assert!(act_format(T::Q8K).is_err());
    assert!(!T::Iq1M.is_supported());
}
