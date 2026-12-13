//! Quantised dot products: one weight row (GGUF blocks) times one quantised activation vector.
//!
//! `scalar` is a plain Rust version of the math (same integer arithmetic and the same per block float
//! accumulation order as ggml's generic C kernels, so it matches them bit for bit, see tests/ggml_fixture.rs).
//! `avx2` is the Zen 3 version (AVX2 + FMA + F16C, no AVX-512, no VNNI). It accumulates floats in vector lanes,
//! so it agrees with the scalar version to about 1e-6 relative, not bit for bit.
//! Written from the format definitions, with ggml (MIT) kernels read for inspiration only.

use crate::quant::{ActQ8K, ActQ8_0, ActKind, Format};
use crate::tables::*;

/// Borrowed view of a quantised activation in 256 element blocks.
#[derive(Clone, Copy)]
pub struct Q8KView<'a> {
    pub d: &'a [f32],
    pub qs: &'a [i8],
    pub bsums: &'a [i16],
}
/// Borrowed view of a quantised activation in 32 element blocks.
#[derive(Clone, Copy)]
pub struct Q80View<'a> {
    pub d: &'a [u16],
    pub df: &'a [f32],
    pub qs: &'a [i8],
}

impl ActQ8K {
    pub fn view(&self) -> Q8KView<'_> {
        Q8KView { d: &self.d, qs: &self.qs, bsums: &self.bsums }
    }
    /// view of blocks [from, to)
    pub fn view_blocks(&self, from: usize, to: usize) -> Q8KView<'_> {
        Q8KView { d: &self.d[from..to], qs: &self.qs[from * 256..to * 256], bsums: &self.bsums[from * 16..to * 16] }
    }
}
impl ActQ8_0 {
    pub fn view(&self) -> Q80View<'_> {
        Q80View { d: &self.d, df: &self.df, qs: &self.qs }
    }
    pub fn view_blocks(&self, from: usize, to: usize) -> Q80View<'_> {
        Q80View { d: &self.d[from..to], df: &self.df[from..to], qs: &self.qs[from * 32..to * 32] }
    }
}

/// Max simultaneous activations per multi-token weight-reuse row dot.
pub const MAX_MULTI: usize = 16;

/// A resolved row kernel for one format (picked once, called in the hot loop).
#[derive(Clone, Copy)]
pub enum RowDot {
    K(fn(&[u8], &Q8KView) -> f32),
    Z(fn(&[u8], &Q80View) -> f32),
}

/// Multi-token weight-reuse row kernel: decodes each weight block once and dots against `acts.len()` tokens.
#[derive(Clone, Copy)]
pub enum RowDotMulti {
    K(fn(&[u8], &[Q8KView], &mut [f32])),
    Z(fn(&[u8], &[Q80View], &mut [f32])),
}

/// 2-row paired kernel: loads each activation block ONCE and dots against 2 weight rows (0-ULP bit-exact with `RowDot`).
#[derive(Clone, Copy)]
pub enum RowDot2 {
    K(fn(&[u8], &[u8], &Q8KView) -> (f32, f32)),
    Z(fn(&[u8], &[u8], &Q80View) -> (f32, f32)),
}

/// True when this CPU can run the AVX2 kernels.
pub fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Pick the best kernel for `fmt` on this CPU. `force_scalar` is for tests and A/B benchmarks.
pub fn row_dot(fmt: Format, force_scalar: bool) -> RowDot {
    #[cfg(target_arch = "x86_64")]
    {
        if !force_scalar && have_avx2() {
            return avx2::pick(fmt);
        }
    }
    let _ = force_scalar;
    scalar::pick(fmt)
}

/// Pick the best multi-token weight-reuse kernel for `fmt` on this CPU.
pub fn row_dot_multi(fmt: Format, force_scalar: bool) -> RowDotMulti {
    #[cfg(target_arch = "x86_64")]
    {
        if !force_scalar && have_avx2() {
            return avx2::pick_multi(fmt);
        }
    }
    let _ = force_scalar;
    scalar::pick_multi(fmt)
}

/// Pick the best 2-row paired kernel for `fmt` on this CPU.
pub fn row_dot2(fmt: Format, force_scalar: bool) -> RowDot2 {
    #[cfg(target_arch = "x86_64")]
    {
        if !force_scalar && have_avx2() {
            return avx2::pick2(fmt);
        }
    }
    let _ = force_scalar;
    scalar::pick2(fmt)
}

/// Activation reference for the generic entry point.
pub enum ActRef<'a> {
    K(Q8KView<'a>),
    Z(Q80View<'a>),
}

impl<'a> ActRef<'a> {
    pub fn kind(&self) -> ActKind {
        match self {
            ActRef::K(_) => ActKind::Q8K,
            ActRef::Z(_) => ActKind::Q8_0,
        }
    }
}

/// Convenience: dot of one row with an activation, using the scalar kernels.
pub fn dot_scalar(fmt: Format, row: &[u8], act: &ActRef) -> f32 {
    match (scalar::pick(fmt), act) {
        (RowDot::K(f), ActRef::K(a)) => f(row, a),
        (RowDot::Z(f), ActRef::Z(a)) => f(row, a),
        _ => panic!("activation kind does not match format {:?}", fmt),
    }
}

/// Matrix times vector for rows [r0, r1) of a row-major matrix with `row_bytes` per row, results into out[0..r1-r0].
pub fn matvec(kern: RowDot, mat: &[u8], row_bytes: usize, r0: usize, r1: usize, act: &ActRef, out: &mut [f32]) {
    match (kern, act) {
        (RowDot::K(f), ActRef::K(a)) => {
            for r in r0..r1 {
                out[r - r0] = f(&mat[r * row_bytes..(r + 1) * row_bytes], a);
            }
        }
        (RowDot::Z(f), ActRef::Z(a)) => {
            for r in r0..r1 {
                out[r - r0] = f(&mat[r * row_bytes..(r + 1) * row_bytes], a);
            }
        }
        _ => panic!("activation kind does not match kernel"),
    }
}

#[inline(always)]
fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline(always)]
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// ggml's "half of e8m0" scale used by MXFP4 (the value table is doubled, so the scale is halved).
#[inline(always)]
pub const fn e8m0_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// Compile-time 1 KiB L1D-resident LUT for MXFP4 e8m0_half(0..=255), zero runtime init.
pub const E8M0_HALF_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = e8m0_half(i as u8);
        i += 1;
    }
    t
};

pub mod scalar {
    use super::*;
    use crate::quant::f16_to_f32;

    pub fn pick(fmt: Format) -> RowDot {
        match fmt {
            Format::Iq2Xxs => RowDot::K(iq2_xxs),
            Format::Iq2Xs => RowDot::K(iq2_xs),
            Format::Iq2S => RowDot::K(iq2_s),
            Format::Iq3Xxs => RowDot::K(iq3_xxs),
            Format::Iq3S => RowDot::K(iq3_s),
            Format::Q8_0 => RowDot::Z(q8_0),
            Format::Mxfp4 => RowDot::Z(mxfp4),
            Format::Iq4Nl => RowDot::Z(iq4_nl),
            Format::X4 => RowDot::K(x4),
            Format::X4Xxs => RowDot::K(x4_xxs),
        }
    }

    pub fn pick_multi(fmt: Format) -> RowDotMulti {
        match fmt {
            Format::Iq2Xxs => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq2_xxs(r, x); }),
            Format::Iq2Xs => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq2_xs(r, x); }),
            Format::Iq2S => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq2_s(r, x); }),
            Format::Iq3Xxs => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq3_xxs(r, x); }),
            Format::Iq3S => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq3_s(r, x); }),
            Format::Q8_0 => RowDotMulti::Z(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = q8_0(r, x); }),
            Format::Mxfp4 => RowDotMulti::Z(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = mxfp4(r, x); }),
            Format::Iq4Nl => RowDotMulti::Z(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = iq4_nl(r, x); }),
            Format::X4 => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = x4(r, x); }),
            Format::X4Xxs => RowDotMulti::K(|r, a, o| for (i, x) in a.iter().enumerate() { o[i] = x4_xxs(r, x); }),
        }
    }

    pub fn pick2(fmt: Format) -> RowDot2 {
        match fmt {
            Format::Iq2Xxs => RowDot2::K(|r0, r1, a| (iq2_xxs(r0, a), iq2_xxs(r1, a))),
            Format::Iq2Xs => RowDot2::K(|r0, r1, a| (iq2_xs(r0, a), iq2_xs(r1, a))),
            Format::Iq2S => RowDot2::K(|r0, r1, a| (iq2_s(r0, a), iq2_s(r1, a))),
            Format::Iq3Xxs => RowDot2::K(|r0, r1, a| (iq3_xxs(r0, a), iq3_xxs(r1, a))),
            Format::Iq3S => RowDot2::K(|r0, r1, a| (iq3_s(r0, a), iq3_s(r1, a))),
            Format::Q8_0 => RowDot2::Z(|r0, r1, a| (q8_0(r0, a), q8_0(r1, a))),
            Format::Mxfp4 => RowDot2::Z(|r0, r1, a| (mxfp4(r0, a), mxfp4(r1, a))),
            Format::Iq4Nl => RowDot2::Z(|r0, r1, a| (iq4_nl(r0, a), iq4_nl(r1, a))),
            Format::X4 => RowDot2::K(|r0, r1, a| (x4(r0, a), x4(r1, a))),
            Format::X4Xxs => RowDot2::K(|r0, r1, a| (x4_xxs(r0, a), x4_xxs(r1, a))),
        }
    }

    pub fn x4(w: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(w.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let mut sumf = 0.0f32;
        for i in 0..nb {
            let blk = &w[i * 140..(i + 1) * 140];
            let d_w = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            let d = d_w * a.d[i];
            let scales = &blk[4..12];
            let qs = &blk[12..140];
            let a_qs = &a.qs[i * 256..(i + 1) * 256];
            let a_bsums = &a.bsums[i * 16..(i + 1) * 16];
            let mut sumi = 0i32;
            let mut bias_sum = 0i32;
            for ib in 0..8 {
                let sc = scales[ib] as i32;
                let q_sub = &qs[ib * 16..(ib + 1) * 16];
                let a_sub = &a_qs[ib * 32..(ib + 1) * 32];
                let mut sub_dot = 0i32;
                for j in 0..16 {
                    let byte = q_sub[j];
                    let lo = (byte & 0x0F) as i32;
                    let hi = (byte >> 4) as i32;
                    sub_dot += lo * (a_sub[j] as i32) + hi * (a_sub[j + 16] as i32);
                }
                sumi += (2 * sc) * sub_dot;
                bias_sum += sc * ((a_bsums[ib * 2] as i32) + (a_bsums[ib * 2 + 1] as i32));
            }
            sumf += d * ((sumi - 15 * bias_sum) as f32);
        }
        sumf
    }

    pub fn x4_xxs(w: &[u8], a: &Q8KView) -> f32 {
        use crate::quant::LUT_IQ3XXS_U8;
        let nb = a.d.len();
        debug_assert_eq!(w.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let mut sumf = 0.0f32;
        for i in 0..nb {
            let blk = &w[i * 140..(i + 1) * 140];
            let d_w = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            let d = d_w * a.d[i];
            let scales = &blk[4..12];
            let qs = &blk[12..140];
            let a_qs = &a.qs[i * 256..(i + 1) * 256];
            let a_bsums = &a.bsums[i * 16..(i + 1) * 16];
            let mut sumi = 0i32;
            let mut bias_sum = 0i32;
            for ib in 0..8 {
                let sc = scales[ib] as i32;
                let q_sub = &qs[ib * 16..(ib + 1) * 16];
                let a_sub = &a_qs[ib * 32..(ib + 1) * 32];
                let mut sub_dot = 0i32;
                for j in 0..16 {
                    let byte = q_sub[j];
                    let lo = LUT_IQ3XXS_U8[(byte & 0x0F) as usize] as i32;
                    let hi = LUT_IQ3XXS_U8[(byte >> 4) as usize] as i32;
                    sub_dot += lo * (a_sub[j] as i32) + hi * (a_sub[j + 16] as i32);
                }
                sumi += sc * sub_dot;
                bias_sum += sc * ((a_bsums[ib * 2] as i32) + (a_bsums[ib * 2 + 1] as i32));
            }
            sumf += d * ((sumi - 31 * bias_sum) as f32);
        }
        sumf
    }

    #[inline(always)]
    fn sgn(signs: u8, j: usize, v: i32) -> i32 {
        if signs & KMASK_IQ2XS[j] != 0 {
            -v
        } else {
            v
        }
    }

    pub fn iq2_xxs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 66);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 66..(i + 1) * 66];
            let d = f16_to_f32(rd16(blk, 0)) * a.d[i];
            let q8 = &a.qs[i * 256..(i + 1) * 256];
            let mut bsum = 0i32;
            for ib in 0..8 {
                let o = 2 + ib * 8;
                let a0 = rd32(blk, o);
                let a1 = rd32(blk, o + 4);
                let ls = (2 * (a1 >> 28) + 1) as i32;
                let mut sumi = 0i32;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xFF) as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        sumi += sgn(signs, j, grid[j] as i32 * q8[ib * 32 + l * 8 + j] as i32);
                    }
                }
                bsum += sumi * ls;
            }
            sumf += d * bsum as f32;
        }
        0.125 * sumf
    }

    pub fn iq2_xs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 74);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 74..(i + 1) * 74];
            let d = f16_to_f32(rd16(blk, 0)) * a.d[i];
            let q8 = &a.qs[i * 256..(i + 1) * 256];
            let sc = &blk[66..74];
            let mut bsum = 0i32;
            for ib in 0..8 {
                let ls1 = (2 * (sc[ib] & 0xF) + 1) as i32;
                let ls2 = (2 * (sc[ib] >> 4) + 1) as i32;
                let (mut s1, mut s2) = (0i32, 0i32);
                for l in 0..4 {
                    let q = rd16(blk, 2 + (ib * 4 + l) * 2) as usize;
                    let grid = IQ2XS_GRID[q & 511].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[q >> 9];
                    let mut s = 0i32;
                    for j in 0..8 {
                        s += sgn(signs, j, grid[j] as i32 * q8[ib * 32 + l * 8 + j] as i32);
                    }
                    if l < 2 {
                        s1 += s;
                    } else {
                        s2 += s;
                    }
                }
                bsum += s1 * ls1 + s2 * ls2;
            }
            sumf += d * bsum as f32;
        }
        0.125 * sumf
    }

    pub fn iq2_s(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 82);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 82..(i + 1) * 82];
            let d = f16_to_f32(rd16(blk, 0)) * a.d[i];
            let qs = &blk[2..66]; // 32 grid low bytes then 32 sign bytes
            let qh = &blk[66..74];
            let sc = &blk[74..82];
            let q8 = &a.qs[i * 256..(i + 1) * 256];
            let mut bsum = 0i32;
            for ib in 0..8 {
                let ls1 = (1 + 2 * (sc[ib] & 0xF)) as i32;
                let ls2 = (1 + 2 * (sc[ib] >> 4)) as i32;
                let (mut s1, mut s2) = (0i32, 0i32);
                for l in 0..4 {
                    let idx = qs[ib * 4 + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300);
                    let grid = IQ2S_GRID[idx].to_le_bytes();
                    let signs = qs[32 + ib * 4 + l];
                    let mut s = 0i32;
                    for j in 0..8 {
                        s += sgn(signs, j, grid[j] as i32 * q8[ib * 32 + l * 8 + j] as i32);
                    }
                    if l < 2 {
                        s1 += s;
                    } else {
                        s2 += s;
                    }
                }
                bsum += ls1 * s1 + ls2 * s2;
            }
            sumf += d * bsum as f32;
        }
        0.125 * sumf
    }

    pub fn iq3_xxs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 98);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 98..(i + 1) * 98];
            let d = f16_to_f32(rd16(blk, 0)) * a.d[i];
            let q3 = &blk[2..66];
            let gas = &blk[66..98];
            let q8 = &a.qs[i * 256..(i + 1) * 256];
            let mut bsum = 0i32;
            for ib in 0..8 {
                let aux = rd32(gas, ib * 4);
                let ls = (2 * (aux >> 28) + 1) as i32;
                let mut sumi = 0i32;
                for l in 0..4 {
                    let g1 = IQ3XXS_GRID[q3[ib * 8 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[q3[ib * 8 + 2 * l + 1] as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    for j in 0..4 {
                        sumi += sgn(signs, j, g1[j] as i32 * q8[ib * 32 + l * 8 + j] as i32);
                        sumi += sgn(signs, j + 4, g2[j] as i32 * q8[ib * 32 + l * 8 + 4 + j] as i32);
                    }
                }
                bsum += sumi * ls;
            }
            sumf += d * bsum as f32;
        }
        0.25 * sumf
    }

    pub fn iq3_s(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 110);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 110..(i + 1) * 110];
            let d = f16_to_f32(rd16(blk, 0)) * a.d[i];
            let qs = &blk[2..66];
            let qh = &blk[66..74];
            let signs = &blk[74..106];
            let sc = &blk[106..110];
            let q8 = &a.qs[i * 256..(i + 1) * 256];
            let mut bsum = 0i32;
            for ib in 0..8 {
                let ls = if ib % 2 == 0 { 2 * (sc[ib / 2] & 0xF) + 1 } else { 2 * (sc[ib / 2] >> 4) + 1 } as i32;
                let mut sumi = 0i32;
                for l in 0..4 {
                    let i1 = qs[ib * 8 + 2 * l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 256);
                    let i2 = qs[ib * 8 + 2 * l + 1] as usize | ((qh[ib] as usize) << (7 - 2 * l) & 256);
                    let g1 = IQ3S_GRID[i1].to_le_bytes();
                    let g2 = IQ3S_GRID[i2].to_le_bytes();
                    let sg = signs[ib * 4 + l];
                    for j in 0..4 {
                        sumi += sgn(sg, j, g1[j] as i32 * q8[ib * 32 + l * 8 + j] as i32);
                        sumi += sgn(sg, j + 4, g2[j] as i32 * q8[ib * 32 + l * 8 + 4 + j] as i32);
                    }
                }
                bsum += sumi * ls;
            }
            sumf += d * bsum as f32;
        }
        sumf
    }

    pub fn q8_0(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 34);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 34..(i + 1) * 34];
            let mut sumi = 0i32;
            for j in 0..32 {
                sumi += (blk[2 + j] as i8 as i32) * a.qs[i * 32 + j] as i32;
            }
            sumf += sumi as f32 * (f16_to_f32(rd16(blk, 0)) * a.df[i]);
        }
        sumf
    }

    pub fn mxfp4(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 17);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 17..(i + 1) * 17];
            let d = a.df[i] * e8m0_half(blk[0]);
            let (mut s1, mut s2) = (0i32, 0i32);
            for j in 0..16 {
                s1 += a.qs[i * 32 + j] as i32 * KVALUES_FP4[(blk[1 + j] & 0xF) as usize] as i32;
                s2 += a.qs[i * 32 + 16 + j] as i32 * KVALUES_FP4[(blk[1 + j] >> 4) as usize] as i32;
            }
            sumf += d * (s1 + s2) as f32;
        }
        sumf
    }

    pub fn iq4_nl(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 18);
        let mut sumf = 0f32;
        for i in 0..nb {
            let blk = &row[i * 18..(i + 1) * 18];
            let d = f16_to_f32(rd16(blk, 0)) * a.df[i];
            let (mut s1, mut s2) = (0i32, 0i32);
            for j in 0..16 {
                s1 += a.qs[i * 32 + j] as i32 * KVALUES_IQ4NL[(blk[2 + j] & 0xF) as usize] as i32;
                s2 += a.qs[i * 32 + 16 + j] as i32 * KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as i32;
            }
            sumf += d * (s1 + s2) as f32;
        }
        sumf
    }
}

/// AVX2 kernels. On x86_64 they use the real intrinsics. On other CPUs the same source runs on the software model
/// in emu.rs (slow, used by the tests to check the kernel logic on this Mac), and `row_dot` never selects it.
pub mod avx2 {
    use super::*;
    #[cfg(not(target_arch = "x86_64"))]
    use crate::emu::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use std::sync::OnceLock;


    /// 1 KiB L1D-resident sign LUT for `KSIGNS_IQ2XS` (128 entries x 8 bytes of +1 / -1 as i8).
    /// Eliminates `KSIGNS_IQ2XS` bit-packing + `sign_bytes(s4)` (5 AVX2 instructions per sub-block).
    fn ksigns_i8() -> &'static [i64; 128] {
        static LUT: OnceLock<[i64; 128]> = OnceLock::new();
        LUT.get_or_init(|| {
            let mut table = [0i64; 128];
            for s in 0..128usize {
                let signs = KSIGNS_IQ2XS[s];
                let mut bytes = [0u8; 8];
                for k in 0..8usize {
                    bytes[k] = if ((signs >> k) & 1) != 0 { (-1i8) as u8 } else { 1u8 };
                }
                table[s] = i64::from_le_bytes(bytes);
            }
            table
        })
    }

    pub fn pick(fmt: Format) -> RowDot {
        // Safety: these wrappers are only handed out after have_avx2() returned true.
        match fmt {
            Format::Iq2Xxs => RowDot::K(|r, a| unsafe { iq2_xxs(r, a) }),
            Format::Iq2Xs => RowDot::K(|r, a| unsafe { iq2_xs(r, a) }),
            Format::Iq2S => RowDot::K(|r, a| unsafe { iq2_s(r, a) }),
            Format::Iq3Xxs => RowDot::K(|r, a| unsafe { iq3_xxs(r, a) }),
            Format::Iq3S => RowDot::K(|r, a| unsafe { iq3_s(r, a) }),
            Format::Q8_0 => RowDot::Z(|r, a| unsafe { q8_0(r, a) }),
            Format::Mxfp4 => RowDot::Z(|r, a| unsafe { mxfp4(r, a) }),
            Format::Iq4Nl => RowDot::Z(|r, a| unsafe { iq4_nl(r, a) }),
            Format::X4 => RowDot::K(|r, a| unsafe { x4(r, a) }),
            Format::X4Xxs => RowDot::K(|r, a| unsafe { x4_xxs(r, a) }),
        }
    }

    pub fn pick_multi(fmt: Format) -> RowDotMulti {
        match fmt {
            Format::Iq2Xxs => RowDotMulti::K(|r, a, o| unsafe { iq2_xxs_multi(r, a, o) }),
            Format::Iq2Xs => RowDotMulti::K(|r, a, o| unsafe { iq2_xs_multi(r, a, o) }),
            Format::Iq2S => RowDotMulti::K(|r, a, o| unsafe { iq2_s_multi(r, a, o) }),
            Format::Iq3Xxs => RowDotMulti::K(|r, a, o| unsafe { iq3_xxs_multi(r, a, o) }),
            Format::Iq3S => RowDotMulti::K(|r, a, o| unsafe { iq3_s_multi(r, a, o) }),
            Format::Q8_0 => RowDotMulti::Z(|r, a, o| unsafe { q8_0_multi(r, a, o) }),
            Format::Mxfp4 => RowDotMulti::Z(|r, a, o| unsafe { mxfp4_multi(r, a, o) }),
            Format::Iq4Nl => RowDotMulti::Z(|r, a, o| unsafe { iq4_nl_multi(r, a, o) }),
            Format::X4 => RowDotMulti::K(|r, a, o| unsafe { x4_multi(r, a, o) }),
            Format::X4Xxs => RowDotMulti::K(|r, a, o| unsafe { x4_xxs_multi(r, a, o) }),
        }
    }

    pub fn pick2(fmt: Format) -> RowDot2 {
        match fmt {
            Format::Iq2Xxs => RowDot2::K(|r0, r1, a| unsafe { iq2_xxs_dot2(r0, r1, a) }),
            Format::Iq2Xs => RowDot2::K(|r0, r1, a| unsafe { iq2_xs_dot2(r0, r1, a) }),
            Format::Iq2S => RowDot2::K(|r0, r1, a| unsafe { iq2_s_dot2(r0, r1, a) }),
            Format::Iq3Xxs => RowDot2::K(|r0, r1, a| unsafe { (iq3_xxs(r0, a), iq3_xxs(r1, a)) }),
            Format::Iq3S => RowDot2::K(|r0, r1, a| unsafe { iq3_s_dot2(r0, r1, a) }),
            Format::Q8_0 => RowDot2::Z(|r0, r1, a| unsafe { (q8_0(r0, a), q8_0(r1, a)) }),
            Format::Mxfp4 => RowDot2::Z(|r0, r1, a| unsafe { mxfp4_dot2(r0, r1, a) }),
            Format::Iq4Nl => RowDot2::Z(|r0, r1, a| unsafe { (iq4_nl(r0, a), iq4_nl(r1, a)) }),
            Format::X4 => RowDot2::K(|r0, r1, a| unsafe { x4_dot2(r0, r1, a) }),
            Format::X4Xxs => RowDot2::K(|r0, r1, a| unsafe { x4_xxs_dot2(r0, r1, a) }),
        }
    }


    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn h2f(h: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// 4 sign bytes (bit j of byte g set means weight 8g+j is negative) as 32 bytes of -1 or +1.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn sign_bytes(s4: u32) -> __m256i {
        let v = _mm256_set1_epi32(s4 as i32);
        let shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        let sh = _mm256_shuffle_epi8(v, shuf);
        let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let m = _mm256_cmpeq_epi8(_mm256_and_si256(sh, bits), bits);
        _mm256_or_si256(m, _mm256_set1_epi8(1))
    }

    /// sum over 32 positions: pairs (u8 weight * i8 act with sign applied) -> 16 x i16, then x scale -> 8 x i32
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn mad32(grid: __m256i, act: *const i8, signs: __m256i, scale: __m256i) -> __m256i {
        let a = _mm256_loadu_si256(act as *const __m256i);
        let s = _mm256_sign_epi8(a, signs);
        let p = _mm256_maddubs_epi16(grid, s);
        _mm256_madd_epi16(p, scale)
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn two_scales(ls1: i32, ls2: i32) -> __m256i {
        _mm256_set_m128i(_mm_set1_epi16(ls2 as i16), _mm_set1_epi16(ls1 as i16))
    }

    #[inline(always)]
    unsafe fn prefetch_t0(p: *const u8) {
        #[cfg(target_arch = "x86_64")]
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = p;
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xxs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 66);
        let klut = ksigns_i8().as_ptr();
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 66));
            }
            let blk = row.as_ptr().add(i * 66);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let mut bs = _mm256_setzero_si256();
            for ib in 0..8 {
                let p = blk.add(2 + ib * 8);
                let a0 = (p as *const u32).read_unaligned();
                let a1 = (p.add(4) as *const u32).read_unaligned();
                let ls = (2 * (a1 >> 28) + 1) as i32;
                let g = _mm256_set_epi64x(
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 24) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 16) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 8) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked((a0 & 0xFF) as usize) as i64,
                );
                let signs = _mm256_set_epi64x(
                    *klut.add(((a1 >> 21) & 0x7F) as usize),
                    *klut.add(((a1 >> 14) & 0x7F) as usize),
                    *klut.add(((a1 >> 7) & 0x7F) as usize),
                    *klut.add((a1 & 0x7F) as usize),
                );
                let q_i8 = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(g, _mm256_sign_epi8(q_i8, signs));
                bs = _mm256_add_epi32(bs, _mm256_madd_epi16(p16, _mm256_set1_epi16(ls as i16)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
        }
        0.125 * hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let m4b = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut bias_acc = 0.0f32;
        let a_bsums = a.bsums.as_ptr();
        for i in 0..nb {
            if i + 2 < nb {
                let pf = row.as_ptr().add((i + 2) * crate::quant::X4_BLOCK_BYTES);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let d_w = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
            let d = d_w * *a.d.get_unchecked(i);
            let scales_ptr = blk.add(4);
            let qs_ptr = blk.add(12);
            let q_row = a.qs.as_ptr().add(i * 256);
            let b_row = a_bsums.add(i * 16);
            let mut bs = _mm256_setzero_si256();
            let mut bias_sum = 0i32;
            for ib in 0..8 {
                let q128 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let lo = _mm_and_si128(q128, m4b);
                let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), m4b);
                let w_u8 = _mm256_set_m128i(hi, lo);
                let q_i8 = _mm256_loadu_si256(q_row.add(ib * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(w_u8, q_i8);
                let sc = *scales_ptr.add(ib) as i32;
                bs = _mm256_add_epi32(bs, _mm256_madd_epi16(p16, _mm256_set1_epi16((2 * sc) as i16)));
                bias_sum += sc * ((*b_row.add(ib * 2) as i32) + (*b_row.add(ib * 2 + 1) as i32));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
            bias_acc = d.mul_add(bias_sum as f32, bias_acc);
        }
        hsum(acc) - 15.0 * bias_acc
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * crate::quant::X4_BLOCK_BYTES);
        debug_assert_eq!(row1.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let m4b = _mm_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut bias_acc0 = 0.0f32;
        let mut bias_acc1 = 0.0f32;
        let a_bsums = a.bsums.as_ptr();
        for i in 0..nb {
            if i + 2 < nb {
                let off = (i + 2) * crate::quant::X4_BLOCK_BYTES;
                let pf0 = row0.as_ptr().add(off);
                prefetch_t0(pf0);
                prefetch_t0(pf0.add(64));
                let pf1 = row1.as_ptr().add(off);
                prefetch_t0(pf1);
                prefetch_t0(pf1.add(64));
            }
            let blk0 = row0.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let blk1 = row1.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let ad = *a.d.get_unchecked(i);
            let d0 = f32::from_le_bytes([*blk0, *blk0.add(1), *blk0.add(2), *blk0.add(3)]) * ad;
            let d1 = f32::from_le_bytes([*blk1, *blk1.add(1), *blk1.add(2), *blk1.add(3)]) * ad;
            let sc0_ptr = blk0.add(4);
            let sc1_ptr = blk1.add(4);
            let qs0_ptr = blk0.add(12);
            let qs1_ptr = blk1.add(12);
            let q_row = a.qs.as_ptr().add(i * 256);
            let b_row = a_bsums.add(i * 16);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            let mut bias_sum0 = 0i32;
            let mut bias_sum1 = 0i32;
            for ib in 0..8 {
                let q_i8 = _mm256_loadu_si256(q_row.add(ib * 32) as *const __m256i);
                let bsum_ib = (*b_row.add(ib * 2) as i32) + (*b_row.add(ib * 2 + 1) as i32);

                let q128_0 = _mm_loadu_si128(qs0_ptr.add(ib * 16) as *const __m128i);
                let lo0 = _mm_and_si128(q128_0, m4b);
                let hi0 = _mm_and_si128(_mm_srli_epi16(q128_0, 4), m4b);
                let w0_u8 = _mm256_set_m128i(hi0, lo0);
                let p16_0 = _mm256_maddubs_epi16(w0_u8, q_i8);
                let sc0 = *sc0_ptr.add(ib) as i32;
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(p16_0, _mm256_set1_epi16((2 * sc0) as i16)));
                bias_sum0 += sc0 * bsum_ib;

                let q128_1 = _mm_loadu_si128(qs1_ptr.add(ib * 16) as *const __m128i);
                let lo1 = _mm_and_si128(q128_1, m4b);
                let hi1 = _mm_and_si128(_mm_srli_epi16(q128_1, 4), m4b);
                let w1_u8 = _mm256_set_m128i(hi1, lo1);
                let p16_1 = _mm256_maddubs_epi16(w1_u8, q_i8);
                let sc1 = *sc1_ptr.add(ib) as i32;
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(p16_1, _mm256_set1_epi16((2 * sc1) as i16)));
                bias_sum1 += sc1 * bsum_ib;
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            bias_acc0 = d0.mul_add(bias_sum0 as f32, bias_acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
            bias_acc1 = d1.mul_add(bias_sum1 as f32, bias_acc1);
        }
        (hsum(acc0) - 15.0 * bias_acc0, hsum(acc1) - 15.0 * bias_acc1)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xxs_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * 66);
        debug_assert_eq!(row1.len(), nb * 66);
        let klut = ksigns_i8().as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                let off = (i + 3) * 66;
                prefetch_t0(row0.as_ptr().add(off));
                prefetch_t0(row1.as_ptr().add(off));
            }
            let blk0 = row0.as_ptr().add(i * 66);
            let blk1 = row1.as_ptr().add(i * 66);
            let ad = *a.d.get_unchecked(i);
            let d0 = h2f((blk0 as *const u16).read_unaligned()) * ad;
            let d1 = h2f((blk1 as *const u16).read_unaligned()) * ad;
            let q8 = a.qs.as_ptr().add(i * 256);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let q_i8 = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);

                let p0 = blk0.add(2 + ib * 8);
                let a0_0 = (p0 as *const u32).read_unaligned();
                let a1_0 = (p0.add(4) as *const u32).read_unaligned();
                let ls0 = (2 * (a1_0 >> 28) + 1) as i32;
                let g0 = _mm256_set_epi64x(
                    *IQ2XXS_GRID.get_unchecked(((a0_0 >> 24) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0_0 >> 16) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0_0 >> 8) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked((a0_0 & 0xFF) as usize) as i64,
                );
                let signs0 = _mm256_set_epi64x(
                    *klut.add(((a1_0 >> 21) & 0x7F) as usize),
                    *klut.add(((a1_0 >> 14) & 0x7F) as usize),
                    *klut.add(((a1_0 >> 7) & 0x7F) as usize),
                    *klut.add((a1_0 & 0x7F) as usize),
                );
                let p16_0 = _mm256_maddubs_epi16(g0, _mm256_sign_epi8(q_i8, signs0));
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(p16_0, _mm256_set1_epi16(ls0 as i16)));

                let p1 = blk1.add(2 + ib * 8);
                let a0_1 = (p1 as *const u32).read_unaligned();
                let a1_1 = (p1.add(4) as *const u32).read_unaligned();
                let ls1 = (2 * (a1_1 >> 28) + 1) as i32;
                let g1 = _mm256_set_epi64x(
                    *IQ2XXS_GRID.get_unchecked(((a0_1 >> 24) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0_1 >> 16) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0_1 >> 8) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked((a0_1 & 0xFF) as usize) as i64,
                );
                let signs1 = _mm256_set_epi64x(
                    *klut.add(((a1_1 >> 21) & 0x7F) as usize),
                    *klut.add(((a1_1 >> 14) & 0x7F) as usize),
                    *klut.add(((a1_1 >> 7) & 0x7F) as usize),
                    *klut.add((a1_1 & 0x7F) as usize),
                );
                let p16_1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(q_i8, signs1));
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1 as i16)));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
        }
        (0.125 * hsum(acc0), 0.125 * hsum(acc1))
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4_xxs(row: &[u8], a: &Q8KView) -> f32 {
        use crate::quant::LUT_IQ3XXS_U8;
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let m4b = _mm_set1_epi8(0x0F);
        let lut128 = _mm_loadu_si128(LUT_IQ3XXS_U8.as_ptr() as *const __m128i);
        let lut256 = _mm256_set_m128i(lut128, lut128);
        let mut acc = _mm256_setzero_ps();
        let mut bias_acc = 0.0f32;
        let a_bsums = a.bsums.as_ptr();
        for i in 0..nb {
            if i + 2 < nb {
                let pf = row.as_ptr().add((i + 2) * crate::quant::X4_BLOCK_BYTES);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let d_w = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
            let d = d_w * *a.d.get_unchecked(i);
            let scales_ptr = blk.add(4);
            let qs_ptr = blk.add(12);
            let q_row = a.qs.as_ptr().add(i * 256);
            let b_row = a_bsums.add(i * 16);
            let mut bs = _mm256_setzero_si256();
            let mut bias_sum = 0i32;
            for ib in 0..8 {
                let q128 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let lo = _mm_and_si128(q128, m4b);
                let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), m4b);
                let idx = _mm256_set_m128i(hi, lo);
                let w_u8 = _mm256_shuffle_epi8(lut256, idx);
                let q_i8 = _mm256_loadu_si256(q_row.add(ib * 32) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(w_u8, q_i8);
                let sc = *scales_ptr.add(ib) as i32;
                bs = _mm256_add_epi32(bs, _mm256_madd_epi16(p16, _mm256_set1_epi16(sc as i16)));
                bias_sum += sc * ((*b_row.add(ib * 2) as i32) + (*b_row.add(ib * 2 + 1) as i32));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
            bias_acc = d.mul_add(bias_sum as f32, bias_acc);
        }
        hsum(acc) - 31.0 * bias_acc
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4_xxs_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        use crate::quant::LUT_IQ3XXS_U8;
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * crate::quant::X4_BLOCK_BYTES);
        debug_assert_eq!(row1.len(), nb * crate::quant::X4_BLOCK_BYTES);
        let m4b = _mm_set1_epi8(0x0F);
        let lut128 = _mm_loadu_si128(LUT_IQ3XXS_U8.as_ptr() as *const __m128i);
        let lut256 = _mm256_set_m128i(lut128, lut128);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut bias_acc0 = 0.0f32;
        let mut bias_acc1 = 0.0f32;
        let a_bsums = a.bsums.as_ptr();
        for i in 0..nb {
            if i + 2 < nb {
                let off = (i + 2) * crate::quant::X4_BLOCK_BYTES;
                let pf0 = row0.as_ptr().add(off);
                prefetch_t0(pf0);
                prefetch_t0(pf0.add(64));
                let pf1 = row1.as_ptr().add(off);
                prefetch_t0(pf1);
                prefetch_t0(pf1.add(64));
            }
            let blk0 = row0.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let blk1 = row1.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let ad = *a.d.get_unchecked(i);
            let d0 = f32::from_le_bytes([*blk0, *blk0.add(1), *blk0.add(2), *blk0.add(3)]) * ad;
            let d1 = f32::from_le_bytes([*blk1, *blk1.add(1), *blk1.add(2), *blk1.add(3)]) * ad;
            let sc0_ptr = blk0.add(4);
            let sc1_ptr = blk1.add(4);
            let qs0_ptr = blk0.add(12);
            let qs1_ptr = blk1.add(12);
            let q_row = a.qs.as_ptr().add(i * 256);
            let b_row = a_bsums.add(i * 16);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            let mut bias_sum0 = 0i32;
            let mut bias_sum1 = 0i32;
            for ib in 0..8 {
                let q_i8 = _mm256_loadu_si256(q_row.add(ib * 32) as *const __m256i);
                let bsum_ib = (*b_row.add(ib * 2) as i32) + (*b_row.add(ib * 2 + 1) as i32);

                let q128_0 = _mm_loadu_si128(qs0_ptr.add(ib * 16) as *const __m128i);
                let lo0 = _mm_and_si128(q128_0, m4b);
                let hi0 = _mm_and_si128(_mm_srli_epi16(q128_0, 4), m4b);
                let idx0 = _mm256_set_m128i(hi0, lo0);
                let w0_u8 = _mm256_shuffle_epi8(lut256, idx0);
                let p16_0 = _mm256_maddubs_epi16(w0_u8, q_i8);
                let sc0 = *sc0_ptr.add(ib) as i32;
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(p16_0, _mm256_set1_epi16(sc0 as i16)));
                bias_sum0 += sc0 * bsum_ib;

                let q128_1 = _mm_loadu_si128(qs1_ptr.add(ib * 16) as *const __m128i);
                let lo1 = _mm_and_si128(q128_1, m4b);
                let hi1 = _mm_and_si128(_mm_srli_epi16(q128_1, 4), m4b);
                let idx1 = _mm256_set_m128i(hi1, lo1);
                let w1_u8 = _mm256_shuffle_epi8(lut256, idx1);
                let p16_1 = _mm256_maddubs_epi16(w1_u8, q_i8);
                let sc1 = *sc1_ptr.add(ib) as i32;
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(p16_1, _mm256_set1_epi16(sc1 as i16)));
                bias_sum1 += sc1 * bsum_ib;
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            bias_acc0 = d0.mul_add(bias_sum0 as f32, bias_acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
            bias_acc1 = d1.mul_add(bias_sum1 as f32, bias_acc1);
        }
        (hsum(acc0) - 31.0 * bias_acc0, hsum(acc1) - 31.0 * bias_acc1)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 74);
        let klut = ksigns_i8().as_ptr();
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 74));
            }
            let blk = row.as_ptr().add(i * 74);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let sc = blk.add(66);
            let mut bs = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = blk.add(2 + ib * 8) as *const u16;
                let q0 = q.read_unaligned() as usize;
                let q1 = q.add(1).read_unaligned() as usize;
                let q2 = q.add(2).read_unaligned() as usize;
                let q3 = q.add(3).read_unaligned() as usize;
                let g = _mm256_set_epi64x(
                    *IQ2XS_GRID.get_unchecked(q3 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q2 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q1 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q0 & 511) as i64,
                );
                let signs = _mm256_set_epi64x(
                    *klut.add(q3 >> 9),
                    *klut.add(q2 >> 9),
                    *klut.add(q1 >> 9),
                    *klut.add(q0 >> 9),
                );
                let sb = *sc.add(ib);
                let scale = two_scales(2 * (sb & 0xF) as i32 + 1, 2 * (sb >> 4) as i32 + 1);
                bs = _mm256_add_epi32(bs, mad32(g, q8.add(ib * 32), signs, scale));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
        }
        0.125 * hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xs_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * 74);
        debug_assert_eq!(row1.len(), nb * 74);
        let klut = ksigns_i8().as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                let off = (i + 3) * 74;
                prefetch_t0(row0.as_ptr().add(off));
                prefetch_t0(row1.as_ptr().add(off));
            }
            let blk0 = row0.as_ptr().add(i * 74);
            let blk1 = row1.as_ptr().add(i * 74);
            let ad = *a.d.get_unchecked(i);
            let d0 = h2f((blk0 as *const u16).read_unaligned()) * ad;
            let d1 = h2f((blk1 as *const u16).read_unaligned()) * ad;
            let q8 = a.qs.as_ptr().add(i * 256);
            let sc0 = blk0.add(66);
            let sc1 = blk1.add(66);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let a_i8 = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);

                let q_0 = blk0.add(2 + ib * 8) as *const u16;
                let q0_0 = q_0.read_unaligned() as usize;
                let q1_0 = q_0.add(1).read_unaligned() as usize;
                let q2_0 = q_0.add(2).read_unaligned() as usize;
                let q3_0 = q_0.add(3).read_unaligned() as usize;
                let g0 = _mm256_set_epi64x(
                    *IQ2XS_GRID.get_unchecked(q3_0 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q2_0 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q1_0 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q0_0 & 511) as i64,
                );
                let signs0 = _mm256_set_epi64x(
                    *klut.add(q3_0 >> 9),
                    *klut.add(q2_0 >> 9),
                    *klut.add(q1_0 >> 9),
                    *klut.add(q0_0 >> 9),
                );
                let sb0 = *sc0.add(ib);
                let scale0 = two_scales(2 * (sb0 & 0xF) as i32 + 1, 2 * (sb0 >> 4) as i32 + 1);
                let p0 = _mm256_maddubs_epi16(g0, _mm256_sign_epi8(a_i8, signs0));
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(p0, scale0));

                let q_1 = blk1.add(2 + ib * 8) as *const u16;
                let q0_1 = q_1.read_unaligned() as usize;
                let q1_1 = q_1.add(1).read_unaligned() as usize;
                let q2_1 = q_1.add(2).read_unaligned() as usize;
                let q3_1 = q_1.add(3).read_unaligned() as usize;
                let g1 = _mm256_set_epi64x(
                    *IQ2XS_GRID.get_unchecked(q3_1 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q2_1 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q1_1 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q0_1 & 511) as i64,
                );
                let signs1 = _mm256_set_epi64x(
                    *klut.add(q3_1 >> 9),
                    *klut.add(q2_1 >> 9),
                    *klut.add(q1_1 >> 9),
                    *klut.add(q0_1 >> 9),
                );
                let sb1 = *sc1.add(ib);
                let scale1 = two_scales(2 * (sb1 & 0xF) as i32 + 1, 2 * (sb1 >> 4) as i32 + 1);
                let p1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(a_i8, signs1));
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(p1, scale1));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
        }
        (0.125 * hsum(acc0), 0.125 * hsum(acc1))
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_s(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 82);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 82));
            }
            let blk = row.as_ptr().add(i * 82);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let qs = blk.add(2);
            let qh = blk.add(66);
            let sc = blk.add(74);
            let mut bs = _mm256_setzero_si256();
            for ib in 0..8 {
                let h = *qh.add(ib) as usize;
                let i0 = *qs.add(ib * 4) as usize | (h << 8 & 0x300);
                let i1 = *qs.add(ib * 4 + 1) as usize | (h << 6 & 0x300);
                let i2 = *qs.add(ib * 4 + 2) as usize | (h << 4 & 0x300);
                let i3 = *qs.add(ib * 4 + 3) as usize | (h << 2 & 0x300);
                let g = _mm256_set_epi64x(
                    *IQ2S_GRID.get_unchecked(i3) as i64,
                    *IQ2S_GRID.get_unchecked(i2) as i64,
                    *IQ2S_GRID.get_unchecked(i1) as i64,
                    *IQ2S_GRID.get_unchecked(i0) as i64,
                );
                let s4 = (qs.add(32 + ib * 4) as *const u32).read_unaligned();
                let sb = *sc.add(ib);
                let scale = two_scales(1 + 2 * (sb & 0xF) as i32, 1 + 2 * (sb >> 4) as i32);
                bs = _mm256_add_epi32(bs, mad32(g, q8.add(ib * 32), sign_bytes(s4), scale));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
        }
        0.125 * hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_s_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * 82);
        debug_assert_eq!(row1.len(), nb * 82);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                let off = (i + 3) * 82;
                prefetch_t0(row0.as_ptr().add(off));
                prefetch_t0(row1.as_ptr().add(off));
            }
            let blk0 = row0.as_ptr().add(i * 82);
            let blk1 = row1.as_ptr().add(i * 82);
            let ad = *a.d.get_unchecked(i);
            let d0 = h2f((blk0 as *const u16).read_unaligned()) * ad;
            let d1 = h2f((blk1 as *const u16).read_unaligned()) * ad;
            let q8 = a.qs.as_ptr().add(i * 256);
            let qs0 = blk0.add(2);
            let qh0 = blk0.add(66);
            let sc0 = blk0.add(74);
            let qs1 = blk1.add(2);
            let qh1 = blk1.add(66);
            let sc1 = blk1.add(74);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let a_i8 = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);

                let h0 = *qh0.add(ib) as usize;
                let i0_0 = *qs0.add(ib * 4) as usize | (h0 << 8 & 0x300);
                let i1_0 = *qs0.add(ib * 4 + 1) as usize | (h0 << 6 & 0x300);
                let i2_0 = *qs0.add(ib * 4 + 2) as usize | (h0 << 4 & 0x300);
                let i3_0 = *qs0.add(ib * 4 + 3) as usize | (h0 << 2 & 0x300);
                let g0 = _mm256_set_epi64x(
                    *IQ2S_GRID.get_unchecked(i3_0) as i64,
                    *IQ2S_GRID.get_unchecked(i2_0) as i64,
                    *IQ2S_GRID.get_unchecked(i1_0) as i64,
                    *IQ2S_GRID.get_unchecked(i0_0) as i64,
                );
                let s4_0 = (qs0.add(32 + ib * 4) as *const u32).read_unaligned();
                let sb0 = *sc0.add(ib);
                let scale0 = two_scales(1 + 2 * (sb0 & 0xF) as i32, 1 + 2 * (sb0 >> 4) as i32);
                let p0 = _mm256_maddubs_epi16(g0, _mm256_sign_epi8(a_i8, sign_bytes(s4_0)));
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(p0, scale0));

                let h1 = *qh1.add(ib) as usize;
                let i0_1 = *qs1.add(ib * 4) as usize | (h1 << 8 & 0x300);
                let i1_1 = *qs1.add(ib * 4 + 1) as usize | (h1 << 6 & 0x300);
                let i2_1 = *qs1.add(ib * 4 + 2) as usize | (h1 << 4 & 0x300);
                let i3_1 = *qs1.add(ib * 4 + 3) as usize | (h1 << 2 & 0x300);
                let g1 = _mm256_set_epi64x(
                    *IQ2S_GRID.get_unchecked(i3_1) as i64,
                    *IQ2S_GRID.get_unchecked(i2_1) as i64,
                    *IQ2S_GRID.get_unchecked(i1_1) as i64,
                    *IQ2S_GRID.get_unchecked(i0_1) as i64,
                );
                let s4_1 = (qs1.add(32 + ib * 4) as *const u32).read_unaligned();
                let sb1 = *sc1.add(ib);
                let scale1 = two_scales(1 + 2 * (sb1 & 0xF) as i32, 1 + 2 * (sb1 >> 4) as i32);
                let p1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(a_i8, sign_bytes(s4_1)));
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(p1, scale1));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
        }
        (0.125 * hsum(acc0), 0.125 * hsum(acc1))
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq3_xxs(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 98);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 98);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let q3 = blk.add(2);
            let gas = blk.add(66);
            let mut bs = _mm256_setzero_si256();
            for ib in 0..8 {
                let aux = (gas.add(ib * 4) as *const u32).read_unaligned();
                let ls = (2 * (aux >> 28) + 1) as i32;
                let p = q3.add(ib * 8);
                let g = _mm256_set_epi32(
                    *IQ3XXS_GRID.get_unchecked(*p.add(7) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(6) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(5) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(4) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(3) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(2) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(1) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p as usize) as i32,
                );
                let s4 = *KSIGNS_IQ2XS.get_unchecked((aux & 127) as usize) as u32
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 7) & 127) as usize) as u32) << 8
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 14) & 127) as usize) as u32) << 16
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 21) & 127) as usize) as u32) << 24;
                bs = _mm256_add_epi32(bs, mad32(g, q8.add(ib * 32), sign_bytes(s4), _mm256_set1_epi16(ls as i16)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
        }
        0.25 * hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq3_s(row: &[u8], a: &Q8KView) -> f32 {
        let nb = a.d.len();
        debug_assert_eq!(row.len(), nb * 110);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                let pf = row.as_ptr().add((i + 3) * 110);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * 110);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let qs = blk.add(2);
            let qh = blk.add(66);
            let signs = blk.add(74);
            let sc = blk.add(106);
            let mut bs = _mm256_setzero_si256();
            for ib in 0..8 {
                let h = *qh.add(ib) as usize;
                let p = qs.add(ib * 8);
                let mut idx = [0usize; 8];
                for l in 0..4 {
                    idx[2 * l] = *p.add(2 * l) as usize | ((h << (8 - 2 * l)) & 256);
                    idx[2 * l + 1] = *p.add(2 * l + 1) as usize | ((h << (7 - 2 * l)) & 256);
                }
                let g = _mm256_set_epi32(
                    *IQ3S_GRID.get_unchecked(idx[7]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[6]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[5]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[4]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[3]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[2]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[1]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[0]) as i32,
                );
                let s4 = (signs.add(ib * 4) as *const u32).read_unaligned();
                let sb = *sc.add(ib / 2);
                let ls = if ib % 2 == 0 { 2 * (sb & 0xF) as i32 + 1 } else { 2 * (sb >> 4) as i32 + 1 };
                bs = _mm256_add_epi32(bs, mad32(g, q8.add(ib * 32), sign_bytes(s4), _mm256_set1_epi16(ls as i16)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs), acc);
        }
        hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq3_s_dot2(row0: &[u8], row1: &[u8], a: &Q8KView) -> (f32, f32) {
        let nb = a.d.len();
        debug_assert_eq!(row0.len(), nb * 110);
        debug_assert_eq!(row1.len(), nb * 110);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..nb {
            if i + 3 < nb {
                let off = (i + 3) * 110;
                let pf0 = row0.as_ptr().add(off);
                let pf1 = row1.as_ptr().add(off);
                prefetch_t0(pf0);
                prefetch_t0(pf0.add(64));
                prefetch_t0(pf1);
                prefetch_t0(pf1.add(64));
            }
            let da = *a.d.get_unchecked(i);
            let q8 = a.qs.as_ptr().add(i * 256);
            let blk0 = row0.as_ptr().add(i * 110);
            let blk1 = row1.as_ptr().add(i * 110);
            let d0 = h2f((blk0 as *const u16).read_unaligned()) * da;
            let d1 = h2f((blk1 as *const u16).read_unaligned()) * da;
            let qs0 = blk0.add(2);
            let qh0 = blk0.add(66);
            let signs0 = blk0.add(74);
            let sc0 = blk0.add(106);
            let qs1 = blk1.add(2);
            let qh1 = blk1.add(66);
            let signs1 = blk1.add(74);
            let sc1 = blk1.add(106);
            let mut bs0 = _mm256_setzero_si256();
            let mut bs1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let a_i8 = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);

                let h0 = *qh0.add(ib) as usize;
                let p0 = qs0.add(ib * 8);
                let g0 = _mm256_set_epi32(
                    *IQ3S_GRID.get_unchecked(*p0.add(7) as usize | ((h0 << 1) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(6) as usize | ((h0 << 2) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(5) as usize | ((h0 << 3) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(4) as usize | ((h0 << 4) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(3) as usize | ((h0 << 5) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(2) as usize | ((h0 << 6) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0.add(1) as usize | ((h0 << 7) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p0 as usize | ((h0 << 8) & 256)) as i32,
                );
                let s4_0 = (signs0.add(ib * 4) as *const u32).read_unaligned();
                let sb0 = *sc0.add(ib / 2);
                let ls0 = if ib % 2 == 0 { 2 * (sb0 & 0xF) as i32 + 1 } else { 2 * (sb0 >> 4) as i32 + 1 };
                let m0 = _mm256_maddubs_epi16(g0, _mm256_sign_epi8(a_i8, sign_bytes(s4_0)));
                bs0 = _mm256_add_epi32(bs0, _mm256_madd_epi16(m0, _mm256_set1_epi16(ls0 as i16)));

                let h1 = *qh1.add(ib) as usize;
                let p1 = qs1.add(ib * 8);
                let g1 = _mm256_set_epi32(
                    *IQ3S_GRID.get_unchecked(*p1.add(7) as usize | ((h1 << 1) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(6) as usize | ((h1 << 2) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(5) as usize | ((h1 << 3) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(4) as usize | ((h1 << 4) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(3) as usize | ((h1 << 5) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(2) as usize | ((h1 << 6) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1.add(1) as usize | ((h1 << 7) & 256)) as i32,
                    *IQ3S_GRID.get_unchecked(*p1 as usize | ((h1 << 8) & 256)) as i32,
                );
                let s4_1 = (signs1.add(ib * 4) as *const u32).read_unaligned();
                let sb1 = *sc1.add(ib / 2);
                let ls1 = if ib % 2 == 0 { 2 * (sb1 & 0xF) as i32 + 1 } else { 2 * (sb1 >> 4) as i32 + 1 };
                let m1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(a_i8, sign_bytes(s4_1)));
                bs1 = _mm256_add_epi32(bs1, _mm256_madd_epi16(m1, _mm256_set1_epi16(ls1 as i16)));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(bs0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(bs1), acc1);
        }
        (hsum(acc0), hsum(acc1))
    }

    /// dot of 32 signed weights with 32 signed activations -> 8 x i32 partial sums
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn dot_i8x32(w: __m256i, a: __m256i) -> __m256i {
        let aw = _mm256_sign_epi8(w, w); // |w|
        let sa = _mm256_sign_epi8(a, w); // a with the sign of w (0 where w == 0)
        _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), _mm256_set1_epi16(1))
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn q8_0(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 34);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 34);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.df.get_unchecked(i);
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let y = _mm256_loadu_si256(a.qs.as_ptr().add(i * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot_i8x32(w, y)), acc);
        }
        hsum(acc)
    }

    /// 32 nibble weights (low nibbles = first 16, high nibbles = last 16) mapped through a 16 entry i8 table
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn nibbles32(q: *const u8, table: __m128i) -> __m256i {
        let raw = _mm_loadu_si128(q as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
        _mm256_set_m128i(hi, lo)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn mxfp4(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 17);
        let table = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
        let lut = E8M0_HALF_LUT.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            if (i & 3) == 0 && i + 16 < nb {
                prefetch_t0(row.as_ptr().wrapping_add((i + 16) * 17));
            }
            let blk = row.as_ptr().add(i * 17);
            let d = *a.df.get_unchecked(i) * *lut.add(*blk as usize);
            let w = nibbles32(blk.add(1), table);
            let y = _mm256_loadu_si256(a.qs.as_ptr().add(i * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot_i8x32(w, y)), acc);
        }
        hsum(acc)
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn mxfp4_dot2(r0: &[u8], r1: &[u8], a: &Q80View) -> (f32, f32) {
        let nb = a.df.len();
        debug_assert_eq!(r0.len(), nb * 17);
        debug_assert_eq!(r1.len(), nb * 17);
        let table = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
        let lut = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..nb {
            if (i & 3) == 0 && i + 16 < nb {
                let off = (i + 16) * 17;
                prefetch_t0(r0.as_ptr().wrapping_add(off));
                prefetch_t0(r1.as_ptr().wrapping_add(off));
            }
            let b0 = r0.as_ptr().add(i * 17);
            let b1 = r1.as_ptr().add(i * 17);
            let ad = *a.df.get_unchecked(i);
            let y = _mm256_loadu_si256(a.qs.as_ptr().add(i * 32) as *const __m256i);
            let d0 = ad * *lut.add(*b0 as usize);
            let w0 = nibbles32(b0.add(1), table);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(dot_i8x32(w0, y)), acc0);
            let d1 = ad * *lut.add(*b1 as usize);
            let w1 = nibbles32(b1.add(1), table);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(dot_i8x32(w1, y)), acc1);
        }
        (hsum(acc0), hsum(acc1))
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq4_nl(row: &[u8], a: &Q80View) -> f32 {
        let nb = a.df.len();
        debug_assert_eq!(row.len(), nb * 18);
        let table = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mut acc = _mm256_setzero_ps();
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 18);
            let d = h2f((blk as *const u16).read_unaligned()) * *a.df.get_unchecked(i);
            let w = nibbles32(blk.add(2), table);
            let y = _mm256_loadu_si256(a.qs.as_ptr().add(i * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot_i8x32(w, y)), acc);
        }
        hsum(acc)
    }

    // ---- Multi-token weight-reuse AVX2 kernels (const-generic N=2..6 keeps accumulators in YMM registers, 0 spills!) ----

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq2_xxs_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let klut = ksigns_i8().as_ptr();
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 66));
            }
            let blk = row.as_ptr().add(i * 66);
            let dw = h2f((blk as *const u16).read_unaligned());
            let mut bs = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let p = blk.add(2 + ib * 8);
                let a0 = (p as *const u32).read_unaligned();
                let a1 = (p.add(4) as *const u32).read_unaligned();
                let ls = (2 * (a1 >> 28) + 1) as i32;
                let g = _mm256_set_epi64x(
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 24) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 16) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked(((a0 >> 8) & 0xFF) as usize) as i64,
                    *IQ2XXS_GRID.get_unchecked((a0 & 0xFF) as usize) as i64,
                );
                let signs = _mm256_set_epi64x(
                    *klut.add(((a1 >> 21) & 0x7F) as usize),
                    *klut.add(((a1 >> 14) & 0x7F) as usize),
                    *klut.add(((a1 >> 7) & 0x7F) as usize),
                    *klut.add((a1 & 0x7F) as usize),
                );
                let scale = _mm256_set1_epi16(ls as i16);
                let qoff = i * 256 + ib * 32;
                for t in 0..n {
                    let q_i8 = _mm256_loadu_si256(q_ptrs[t].add(qoff) as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(g, _mm256_sign_epi8(q_i8, signs));
                    bs[t] = _mm256_add_epi32(bs[t], _mm256_madd_epi16(p16, scale));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = 0.125 * hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xxs_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq2_xxs(row, acts.get_unchecked(0)),
            2 => iq2_xxs_multi_n::<2>(row, acts, out),
            3 => iq2_xxs_multi_n::<3>(row, acts, out),
            4 => iq2_xxs_multi_n::<4>(row, acts, out),
            5 => iq2_xxs_multi_n::<5>(row, acts, out),
            6 => iq2_xxs_multi_n::<6>(row, acts, out),
            _ => iq2_xxs_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn x4_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let m4b = _mm_set1_epi8(0x0F);
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        let mut b_ptrs = [std::ptr::null::<i16>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
            b_ptrs[t] = acts.get_unchecked(t).bsums.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        let mut bias_acc = [0.0f32; N];
        for i in 0..nb {
            if i + 2 < nb {
                let pf = row.as_ptr().add((i + 2) * crate::quant::X4_BLOCK_BYTES);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let dw = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
            let scales_ptr = blk.add(4);
            let qs_ptr = blk.add(12);
            let mut bs = [_mm256_setzero_si256(); N];
            let mut bias_sum = [0i32; N];
            for ib in 0..8 {
                let q128 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let lo = _mm_and_si128(q128, m4b);
                let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), m4b);
                let w_u8 = _mm256_set_m128i(hi, lo);
                let sc = *scales_ptr.add(ib) as i32;
                let scale2 = _mm256_set1_epi16((2 * sc) as i16);
                let qoff = i * 256 + ib * 32;
                let boff = i * 16 + ib * 2;
                for t in 0..n {
                    let q_i8 = _mm256_loadu_si256(q_ptrs[t].add(qoff) as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(w_u8, q_i8);
                    bs[t] = _mm256_add_epi32(bs[t], _mm256_madd_epi16(p16, scale2));
                    bias_sum[t] += sc * ((*b_ptrs[t].add(boff) as i32) + (*b_ptrs[t].add(boff + 1) as i32));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
                bias_acc[t] = d.mul_add(bias_sum[t] as f32, bias_acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]) - 15.0 * bias_acc[t];
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = x4(row, acts.get_unchecked(0)),
            2 => x4_multi_n::<2>(row, acts, out),
            3 => x4_multi_n::<3>(row, acts, out),
            4 => x4_multi_n::<4>(row, acts, out),
            5 => x4_multi_n::<5>(row, acts, out),
            6 => x4_multi_n::<6>(row, acts, out),
            _ => x4_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn x4_xxs_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        use crate::quant::LUT_IQ3XXS_U8;
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let m4b = _mm_set1_epi8(0x0F);
        let lut128 = _mm_loadu_si128(LUT_IQ3XXS_U8.as_ptr() as *const __m128i);
        let lut256 = _mm256_set_m128i(lut128, lut128);
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        let mut b_ptrs = [std::ptr::null::<i16>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
            b_ptrs[t] = acts.get_unchecked(t).bsums.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        let mut bias_acc = [0.0f32; N];
        for i in 0..nb {
            if i + 2 < nb {
                let pf = row.as_ptr().add((i + 2) * crate::quant::X4_BLOCK_BYTES);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * crate::quant::X4_BLOCK_BYTES);
            let dw = f32::from_le_bytes([*blk, *blk.add(1), *blk.add(2), *blk.add(3)]);
            let scales_ptr = blk.add(4);
            let qs_ptr = blk.add(12);
            let mut bs = [_mm256_setzero_si256(); N];
            let mut bias_sum = [0i32; N];
            for ib in 0..8 {
                let q128 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let lo = _mm_and_si128(q128, m4b);
                let hi = _mm_and_si128(_mm_srli_epi16(q128, 4), m4b);
                let idx = _mm256_set_m128i(hi, lo);
                let w_u8 = _mm256_shuffle_epi8(lut256, idx);
                let sc = *scales_ptr.add(ib) as i32;
                let scale = _mm256_set1_epi16(sc as i16);
                let qoff = i * 256 + ib * 32;
                let boff = i * 16 + ib * 2;
                for t in 0..n {
                    let q_i8 = _mm256_loadu_si256(q_ptrs[t].add(qoff) as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(w_u8, q_i8);
                    bs[t] = _mm256_add_epi32(bs[t], _mm256_madd_epi16(p16, scale));
                    bias_sum[t] += sc * ((*b_ptrs[t].add(boff) as i32) + (*b_ptrs[t].add(boff + 1) as i32));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
                bias_acc[t] = d.mul_add(bias_sum[t] as f32, bias_acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]) - 31.0 * bias_acc[t];
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn x4_xxs_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = x4_xxs(row, acts.get_unchecked(0)),
            2 => x4_xxs_multi_n::<2>(row, acts, out),
            3 => x4_xxs_multi_n::<3>(row, acts, out),
            4 => x4_xxs_multi_n::<4>(row, acts, out),
            5 => x4_xxs_multi_n::<5>(row, acts, out),
            6 => x4_xxs_multi_n::<6>(row, acts, out),
            _ => x4_xxs_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq2_xs_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let klut = ksigns_i8().as_ptr();
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 74));
            }
            let blk = row.as_ptr().add(i * 74);
            let dw = h2f((blk as *const u16).read_unaligned());
            let sc = blk.add(66);
            let mut bs = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let q = blk.add(2 + ib * 8) as *const u16;
                let q0 = q.read_unaligned() as usize;
                let q1 = q.add(1).read_unaligned() as usize;
                let q2 = q.add(2).read_unaligned() as usize;
                let q3 = q.add(3).read_unaligned() as usize;
                let g = _mm256_set_epi64x(
                    *IQ2XS_GRID.get_unchecked(q3 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q2 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q1 & 511) as i64,
                    *IQ2XS_GRID.get_unchecked(q0 & 511) as i64,
                );
                let signs = _mm256_set_epi64x(
                    *klut.add(q3 >> 9),
                    *klut.add(q2 >> 9),
                    *klut.add(q1 >> 9),
                    *klut.add(q0 >> 9),
                );
                let sb = *sc.add(ib);
                let scale = two_scales(2 * (sb & 0xF) as i32 + 1, 2 * (sb >> 4) as i32 + 1);
                let qoff = i * 256 + ib * 32;
                for t in 0..n {
                    bs[t] = _mm256_add_epi32(bs[t], mad32(g, q_ptrs[t].add(qoff), signs, scale));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = 0.125 * hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_xs_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq2_xs(row, acts.get_unchecked(0)),
            2 => iq2_xs_multi_n::<2>(row, acts, out),
            3 => iq2_xs_multi_n::<3>(row, acts, out),
            4 => iq2_xs_multi_n::<4>(row, acts, out),
            5 => iq2_xs_multi_n::<5>(row, acts, out),
            6 => iq2_xs_multi_n::<6>(row, acts, out),
            _ => iq2_xs_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq2_s_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            if i + 3 < nb {
                prefetch_t0(row.as_ptr().add((i + 3) * 82));
            }
            let blk = row.as_ptr().add(i * 82);
            let dw = h2f((blk as *const u16).read_unaligned());
            let qs = blk.add(2);
            let qh = blk.add(66);
            let sc = blk.add(74);
            let mut bs = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let h = *qh.add(ib) as usize;
                let i0 = *qs.add(ib * 4) as usize | (h << 8 & 0x300);
                let i1 = *qs.add(ib * 4 + 1) as usize | (h << 6 & 0x300);
                let i2 = *qs.add(ib * 4 + 2) as usize | (h << 4 & 0x300);
                let i3 = *qs.add(ib * 4 + 3) as usize | (h << 2 & 0x300);
                let g = _mm256_set_epi64x(
                    *IQ2S_GRID.get_unchecked(i3) as i64,
                    *IQ2S_GRID.get_unchecked(i2) as i64,
                    *IQ2S_GRID.get_unchecked(i1) as i64,
                    *IQ2S_GRID.get_unchecked(i0) as i64,
                );
                let s4 = (qs.add(32 + ib * 4) as *const u32).read_unaligned();
                let signs = sign_bytes(s4);
                let sb = *sc.add(ib);
                let scale = two_scales(1 + 2 * (sb & 0xF) as i32, 1 + 2 * (sb >> 4) as i32);
                let qoff = i * 256 + ib * 32;
                for t in 0..n {
                    bs[t] = _mm256_add_epi32(bs[t], mad32(g, q_ptrs[t].add(qoff), signs, scale));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = 0.125 * hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq2_s_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq2_s(row, acts.get_unchecked(0)),
            2 => iq2_s_multi_n::<2>(row, acts, out),
            3 => iq2_s_multi_n::<3>(row, acts, out),
            4 => iq2_s_multi_n::<4>(row, acts, out),
            5 => iq2_s_multi_n::<5>(row, acts, out),
            6 => iq2_s_multi_n::<6>(row, acts, out),
            _ => iq2_s_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq3_xxs_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 98);
            let dw = h2f((blk as *const u16).read_unaligned());
            let q3 = blk.add(2);
            let gas = blk.add(66);
            let mut bs = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let aux = (gas.add(ib * 4) as *const u32).read_unaligned();
                let ls = (2 * (aux >> 28) + 1) as i32;
                let p = q3.add(ib * 8);
                let g = _mm256_set_epi32(
                    *IQ3XXS_GRID.get_unchecked(*p.add(7) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(6) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(5) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(4) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(3) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(2) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p.add(1) as usize) as i32,
                    *IQ3XXS_GRID.get_unchecked(*p as usize) as i32,
                );
                let s4 = *KSIGNS_IQ2XS.get_unchecked((aux & 127) as usize) as u32
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 7) & 127) as usize) as u32) << 8
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 14) & 127) as usize) as u32) << 16
                    | (*KSIGNS_IQ2XS.get_unchecked(((aux >> 21) & 127) as usize) as u32) << 24;
                let signs = sign_bytes(s4);
                let scale = _mm256_set1_epi16(ls as i16);
                let qoff = i * 256 + ib * 32;
                for t in 0..n {
                    bs[t] = _mm256_add_epi32(bs[t], mad32(g, q_ptrs[t].add(qoff), signs, scale));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = 0.25 * hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq3_xxs_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq3_xxs(row, acts.get_unchecked(0)),
            2 => iq3_xxs_multi_n::<2>(row, acts, out),
            3 => iq3_xxs_multi_n::<3>(row, acts, out),
            4 => iq3_xxs_multi_n::<4>(row, acts, out),
            5 => iq3_xxs_multi_n::<5>(row, acts, out),
            6 => iq3_xxs_multi_n::<6>(row, acts, out),
            _ => iq3_xxs_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq3_s_multi_n<const N: usize>(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).d.len();
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut d_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            d_ptrs[t] = acts.get_unchecked(t).d.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            if i + 3 < nb {
                let pf = row.as_ptr().add((i + 3) * 110);
                prefetch_t0(pf);
                prefetch_t0(pf.add(64));
            }
            let blk = row.as_ptr().add(i * 110);
            let dw = h2f((blk as *const u16).read_unaligned());
            let qs = blk.add(2);
            let qh = blk.add(66);
            let signs_p = blk.add(74);
            let sc = blk.add(106);
            let mut bs = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let h = *qh.add(ib) as usize;
                let p = qs.add(ib * 8);
                let mut idx = [0usize; 8];
                for l in 0..4 {
                    idx[2 * l] = *p.add(2 * l) as usize | ((h << (8 - 2 * l)) & 256);
                    idx[2 * l + 1] = *p.add(2 * l + 1) as usize | ((h << (7 - 2 * l)) & 256);
                }
                let g = _mm256_set_epi32(
                    *IQ3S_GRID.get_unchecked(idx[7]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[6]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[5]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[4]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[3]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[2]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[1]) as i32,
                    *IQ3S_GRID.get_unchecked(idx[0]) as i32,
                );
                let s4 = (signs_p.add(ib * 4) as *const u32).read_unaligned();
                let signs = sign_bytes(s4);
                let sb = *sc.add(ib / 2);
                let ls = if ib % 2 == 0 { 2 * (sb & 0xF) as i32 + 1 } else { 2 * (sb >> 4) as i32 + 1 };
                let scale = _mm256_set1_epi16(ls as i16);
                let qoff = i * 256 + ib * 32;
                for t in 0..n {
                    bs[t] = _mm256_add_epi32(bs[t], mad32(g, q_ptrs[t].add(qoff), signs, scale));
                }
            }
            for t in 0..n {
                let d = dw * *d_ptrs[t].add(i);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(bs[t]), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq3_s_multi(row: &[u8], acts: &[Q8KView], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq3_s(row, acts.get_unchecked(0)),
            2 => iq3_s_multi_n::<2>(row, acts, out),
            3 => iq3_s_multi_n::<3>(row, acts, out),
            4 => iq3_s_multi_n::<4>(row, acts, out),
            5 => iq3_s_multi_n::<5>(row, acts, out),
            6 => iq3_s_multi_n::<6>(row, acts, out),
            _ => iq3_s_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn q8_0_multi_n<const N: usize>(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).df.len();
        let ones = _mm256_set1_epi16(1);
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut df_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            df_ptrs[t] = acts.get_unchecked(t).df.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 34);
            let dw = h2f((blk as *const u16).read_unaligned());
            let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            for t in 0..n {
                let d = dw * *df_ptrs[t].add(i);
                let y = _mm256_loadu_si256(q_ptrs[t].add(i * 32) as *const __m256i);
                let sa = _mm256_sign_epi8(y, w);
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn q8_0_multi(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = q8_0(row, acts.get_unchecked(0)),
            2 => q8_0_multi_n::<2>(row, acts, out),
            3 => q8_0_multi_n::<3>(row, acts, out),
            4 => q8_0_multi_n::<4>(row, acts, out),
            5 => q8_0_multi_n::<5>(row, acts, out),
            6 => q8_0_multi_n::<6>(row, acts, out),
            _ => q8_0_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn mxfp4_multi_n<const N: usize>(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).df.len();
        let table = _mm_loadu_si128(KVALUES_FP4.as_ptr() as *const __m128i);
        let lut = E8M0_HALF_LUT.as_ptr();
        let ones = _mm256_set1_epi16(1);
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut df_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            df_ptrs[t] = acts.get_unchecked(t).df.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            if (i & 3) == 0 && i + 16 < nb {
                prefetch_t0(row.as_ptr().wrapping_add((i + 16) * 17));
            }
            let blk = row.as_ptr().add(i * 17);
            let dw = *lut.add(*blk as usize);
            let w = nibbles32(blk.add(1), table);
            let aw = _mm256_sign_epi8(w, w);
            for t in 0..n {
                let d = dw * *df_ptrs[t].add(i);
                let y = _mm256_loadu_si256(q_ptrs[t].add(i * 32) as *const __m256i);
                let sa = _mm256_sign_epi8(y, w);
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn mxfp4_multi(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = mxfp4(row, acts.get_unchecked(0)),
            2 => mxfp4_multi_n::<2>(row, acts, out),
            3 => mxfp4_multi_n::<3>(row, acts, out),
            4 => mxfp4_multi_n::<4>(row, acts, out),
            5 => mxfp4_multi_n::<5>(row, acts, out),
            6 => mxfp4_multi_n::<6>(row, acts, out),
            _ => mxfp4_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }

    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn iq4_nl_multi_n<const N: usize>(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        let n = acts.len().min(N);
        let nb = acts.get_unchecked(0).df.len();
        let table = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let ones = _mm256_set1_epi16(1);
        let mut q_ptrs = [std::ptr::null::<i8>(); N];
        let mut df_ptrs = [std::ptr::null::<f32>(); N];
        for t in 0..n {
            q_ptrs[t] = acts.get_unchecked(t).qs.as_ptr();
            df_ptrs[t] = acts.get_unchecked(t).df.as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = row.as_ptr().add(i * 18);
            let dw = h2f((blk as *const u16).read_unaligned());
            let w = nibbles32(blk.add(2), table);
            let aw = _mm256_sign_epi8(w, w);
            for t in 0..n {
                let d = dw * *df_ptrs[t].add(i);
                let y = _mm256_loadu_si256(q_ptrs[t].add(i * 32) as *const __m256i);
                let sa = _mm256_sign_epi8(y, w);
                let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod), acc[t]);
            }
        }
        for t in 0..n {
            *out.get_unchecked_mut(t) = hsum(acc[t]);
        }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    pub unsafe fn iq4_nl_multi(row: &[u8], acts: &[Q80View], out: &mut [f32]) {
        match acts.len() {
            1 => *out.get_unchecked_mut(0) = iq4_nl(row, acts.get_unchecked(0)),
            2 => iq4_nl_multi_n::<2>(row, acts, out),
            3 => iq4_nl_multi_n::<3>(row, acts, out),
            4 => iq4_nl_multi_n::<4>(row, acts, out),
            5 => iq4_nl_multi_n::<5>(row, acts, out),
            6 => iq4_nl_multi_n::<6>(row, acts, out),
            _ => iq4_nl_multi_n::<MAX_MULTI>(row, acts, out),
        }
    }
}

#[cfg(test)]
mod dot2_tests {
    use super::*;
    use crate::quant::{quantize_q8_k, ActQ8K, X4_BLOCK_BYTES};

    fn make_act(nb: usize) -> ActQ8K {
        let mut x = vec![0.0f32; nb * 256];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.137).sin() * 2.5 - ((i as f32) * 0.071).cos() * 1.1;
        }
        let mut a = ActQ8K::default();
        quantize_q8_k(&x, &mut a);
        a
    }

    fn make_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut out = vec![0u8; len];
        for b in &mut out {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        out
    }

    fn set_x4_scales(buf: &mut [u8], nb: usize) {
        for i in 0..nb {
            let d: f32 = 0.015 * ((i as f32) + 1.0);
            buf[i * X4_BLOCK_BYTES..i * X4_BLOCK_BYTES + 4].copy_from_slice(&d.to_le_bytes());
        }
    }

    fn set_iq2xxs_scales(buf: &mut [u8], nb: usize) {
        for i in 0..nb {
            // valid f16 ~ 0.5 + 0.01*i: 0x3800 is 0.5f16
            let h: u16 = 0x3800 + ((i as u16) & 0xFF);
            buf[i * 66..i * 66 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }

    #[test]
    fn avx2_dot2_bit_exact() {
        let nb = 8;
        let act = make_act(nb);
        let view = act.view();

        let mut x4_r0 = make_bytes(nb * X4_BLOCK_BYTES, 11);
        let mut x4_r1 = make_bytes(nb * X4_BLOCK_BYTES, 29);
        set_x4_scales(&mut x4_r0, nb);
        set_x4_scales(&mut x4_r1, nb);
        let (a0, a1) = unsafe { avx2::x4_dot2(&x4_r0, &x4_r1, &view) };
        let b0 = unsafe { avx2::x4(&x4_r0, &view) };
        let b1 = unsafe { avx2::x4(&x4_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "x4_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "x4_dot2 row1 mismatch: {a1} vs {b1}");

        let (a0, a1) = unsafe { avx2::x4_xxs_dot2(&x4_r0, &x4_r1, &view) };
        let b0 = unsafe { avx2::x4_xxs(&x4_r0, &view) };
        let b1 = unsafe { avx2::x4_xxs(&x4_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "x4_xxs_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "x4_xxs_dot2 row1 mismatch: {a1} vs {b1}");

        let mut iq_r0 = make_bytes(nb * 66, 47);
        let mut iq_r1 = make_bytes(nb * 66, 83);
        set_iq2xxs_scales(&mut iq_r0, nb);
        set_iq2xxs_scales(&mut iq_r1, nb);
        let (a0, a1) = unsafe { avx2::iq2_xxs_dot2(&iq_r0, &iq_r1, &view) };
        let b0 = unsafe { avx2::iq2_xxs(&iq_r0, &view) };
        let b1 = unsafe { avx2::iq2_xxs(&iq_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "iq2_xxs_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "iq2_xxs_dot2 row1 mismatch: {a1} vs {b1}");

        let mut xs_r0 = make_bytes(nb * 74, 101);
        let mut xs_r1 = make_bytes(nb * 74, 211);
        for i in 0..nb {
            let h: u16 = 0x3800 + ((i as u16) & 0xFF);
            xs_r0[i * 74..i * 74 + 2].copy_from_slice(&h.to_le_bytes());
            xs_r1[i * 74..i * 74 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let (a0, a1) = unsafe { avx2::iq2_xs_dot2(&xs_r0, &xs_r1, &view) };
        let b0 = unsafe { avx2::iq2_xs(&xs_r0, &view) };
        let b1 = unsafe { avx2::iq2_xs(&xs_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "iq2_xs_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "iq2_xs_dot2 row1 mismatch: {a1} vs {b1}");

        let mut s_r0 = make_bytes(nb * 82, 307);
        let mut s_r1 = make_bytes(nb * 82, 409);
        for i in 0..nb {
            let h: u16 = 0x3800 + ((i as u16) & 0xFF);
            s_r0[i * 82..i * 82 + 2].copy_from_slice(&h.to_le_bytes());
            s_r1[i * 82..i * 82 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let (a0, a1) = unsafe { avx2::iq2_s_dot2(&s_r0, &s_r1, &view) };
        let b0 = unsafe { avx2::iq2_s(&s_r0, &view) };
        let b1 = unsafe { avx2::iq2_s(&s_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "iq2_s_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "iq2_s_dot2 row1 mismatch: {a1} vs {b1}");

        let mut iq3_r0 = make_bytes(nb * 110, 503);
        let mut iq3_r1 = make_bytes(nb * 110, 607);
        for i in 0..nb {
            let h: u16 = 0x3800 + ((i as u16) & 0xFF);
            iq3_r0[i * 110..i * 110 + 2].copy_from_slice(&h.to_le_bytes());
            iq3_r1[i * 110..i * 110 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let (a0, a1) = unsafe { avx2::iq3_s_dot2(&iq3_r0, &iq3_r1, &view) };
        let b0 = unsafe { avx2::iq3_s(&iq3_r0, &view) };
        let b1 = unsafe { avx2::iq3_s(&iq3_r1, &view) };
        assert_eq!(a0.to_bits(), b0.to_bits(), "iq3_s_dot2 row0 mismatch: {a0} vs {b0}");
        assert_eq!(a1.to_bits(), b1.to_bits(), "iq3_s_dot2 row1 mismatch: {a1} vs {b1}");
    }

    #[test]
    fn e8m0_half_lut_and_mxfp4_dot2_exact() {
        for e in 0u8..=255 {
            assert_eq!(
                E8M0_HALF_LUT[e as usize].to_bits(),
                e8m0_half(e).to_bits(),
                "E8M0_HALF_LUT mismatch at e={e}"
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") || !is_x86_feature_detected!("f16c") {
                return;
            }
            use crate::quant::{quantize_q8_0, ActQ8_0};
            let nb = 32usize;
            let mut x = vec![0.0f32; nb * 32];
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i as f32) * 0.193).sin() * 2.1 + ((i as f32) * 0.053).cos() * 0.7;
            }
            let mut a = ActQ8_0::default();
            quantize_q8_0(&x, &mut a);
            let view = a.view();
            let mut r0 = make_bytes(nb * 17, 503);
            let mut r1 = make_bytes(nb * 17, 607);
            // Cover subnormal e=0,1 and normal scales
            for i in 0..nb {
                r0[i * 17] = if i < 2 { i as u8 } else { 120 + (i as u8 % 16) };
                r1[i * 17] = if i < 2 { (1 - i) as u8 } else { 115 + (i as u8 % 20) };
            }
            let (a0, a1) = unsafe { avx2::mxfp4_dot2(&r0, &r1, &view) };
            let b0 = unsafe { avx2::mxfp4(&r0, &view) };
            let b1 = unsafe { avx2::mxfp4(&r1, &view) };
            assert_eq!(a0.to_bits(), b0.to_bits(), "mxfp4_dot2 row0 mismatch: {a0} vs {b0}");
            assert_eq!(a1.to_bits(), b1.to_bits(), "mxfp4_dot2 row1 mismatch: {a1} vs {b1}");
        }
    }
}
