//! Block layouts. Each function reads one block (`b`) and fills a [`BlockUnpack`].
//! Layouts are the public GGUF/ggml ones, byte offsets are listed in each function.

use super::tables::*;
use super::{rd_f16, rd_u16, rd_u32, BlockUnpack};
use crate::error::{Error, Result};
use crate::types::GgmlType;

/// Fill `out` from one block of type `ty`. `b` must be exactly `ty.block_bytes()` long.
pub fn unpack_block(ty: GgmlType, b: &[u8], out: &mut BlockUnpack) -> Result<()> {
    if b.len() != ty.block_bytes() {
        return Err(Error::Invalid(format!("{ty} block must be {} bytes, got {}", ty.block_bytes(), b.len())));
    }
    match ty {
        GgmlType::Q8_0 => q8_0(b, out),
        GgmlType::Q4_0 => q4_0(b, out),
        GgmlType::Q4_1 => q4_1(b, out),
        GgmlType::Q5_0 => q5_0(b, out),
        GgmlType::Q5_1 => q5_1(b, out),
        GgmlType::Q2K => q2_k(b, out),
        GgmlType::Q3K => q3_k(b, out),
        GgmlType::Q4K => q4_k(b, out),
        GgmlType::Q5K => q5_k(b, out),
        GgmlType::Q6K => q6_k(b, out),
        GgmlType::Iq2Xxs => iq2_xxs(b, out),
        GgmlType::Iq2Xs => iq2_xs(b, out),
        GgmlType::Iq2S => iq2_s(b, out),
        GgmlType::Iq3Xxs => iq3_xxs(b, out),
        GgmlType::Iq3S => iq3_s(b, out),
        GgmlType::Iq4Nl => iq4_nl(b, out),
        GgmlType::Iq4Xs => iq4_xs(b, out),
        GgmlType::Mxfp4 => mxfp4(b, out),
        other => return Err(Error::UnsupportedType(format!("{other} cannot be unpacked into quants and scales"))),
    }
    Ok(())
}

/// The 16 non-linear levels of IQ4_NL / IQ4_XS.
pub static KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// FP4 (e2m1) values, doubled so they are integers. MXFP4 compensates with a half-size scale.
pub static KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn set_shape(o: &mut BlockUnpack, n: usize, group: usize) {
    o.n = n;
    o.group = group;
}

// -------- legacy 32-weight blocks

/// Q8_0, 34 bytes: f16 d at 0, 32 x i8 at 2.  w = d * q
fn q8_0(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = 0.0;
    for i in 0..32 {
        o.q[i] = b[2 + i] as i8;
    }
}

/// Q4_0, 18 bytes: f16 d, 16 bytes of nibbles. Low nibbles are weights 0..16, high nibbles 16..32.
/// w = d * (nibble - 8)
fn q4_0(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = 0.0;
    for j in 0..16 {
        o.q[j] = (b[2 + j] & 0xf) as i8 - 8;
        o.q[j + 16] = (b[2 + j] >> 4) as i8 - 8;
    }
}

/// Q4_1, 20 bytes: f16 d, f16 m, 16 nibble bytes. w = d * nibble + m
fn q4_1(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = -rd_f16(b, 2);
    for j in 0..16 {
        o.q[j] = (b[4 + j] & 0xf) as i8;
        o.q[j + 16] = (b[4 + j] >> 4) as i8;
    }
}

/// Q5_0, 22 bytes: f16 d, u32 qh (the 5th bits), 16 nibble bytes. w = d * (q5 - 16)
fn q5_0(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = 0.0;
    let qh = rd_u32(b, 2);
    for j in 0..16 {
        let lo = (b[6 + j] & 0xf) as u32 | (((qh >> j) & 1) << 4);
        let hi = (b[6 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
        o.q[j] = lo as i8 - 16;
        o.q[j + 16] = hi as i8 - 16;
    }
}

/// Q5_1, 24 bytes: f16 d, f16 m, u32 qh, 16 nibble bytes. w = d * q5 + m
fn q5_1(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = -rd_f16(b, 2);
    let qh = rd_u32(b, 4);
    for j in 0..16 {
        o.q[j] = ((b[8 + j] & 0xf) as u32 | (((qh >> j) & 1) << 4)) as i8;
        o.q[j + 16] = ((b[8 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i8;
    }
}

// -------- K-quants (256-weight super blocks)

/// Q2_K, 84 bytes: 16 scale bytes (low nibble scale, high nibble min), 64 bytes of 2-bit quants,
/// f16 d at 80, f16 dmin at 82. Group of 16: w = d*sc*q - dmin*mn.
/// Quant layout: the 64 bytes are two halves of 32 bytes. In each half, shift 0,2,4,6 each pull a
/// 2-bit field from all 32 bytes, giving 4 x 32 weights, the first 16 bytes of a field form one group.
fn q2_k(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 16);
    let d = rd_f16(b, 80);
    let dmin = rd_f16(b, 82);
    for g in 0..16 {
        o.scale[g] = d * (b[g] & 0xf) as f32;
        o.min[g] = dmin * (b[g] >> 4) as f32;
    }
    for half in 0..2 {
        let q = &b[16 + half * 32..16 + half * 32 + 32];
        for j in 0..4 {
            let shift = 2 * j;
            for l in 0..32 {
                o.q[half * 128 + j * 32 + l] = ((q[l] >> shift) & 3) as i8;
            }
        }
    }
}

/// Q3_K, 110 bytes: 32 bytes hmask, 64 bytes low 2 bits, 12 bytes of packed 6-bit scales, f16 d at 108.
/// w = d * (sc - 32) * (q2 - (hmask bit ? 0 : 4))
fn q3_k(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 16);
    let d = rd_f16(b, 108);
    let sc = &b[96..108];
    // Unpack sixteen 6-bit scales: low 4 bits from the first 8 bytes, high 2 bits from the last 4 bytes.
    let mut s = [0i32; 16];
    for i in 0..16 {
        let low = if i < 8 { sc[i] & 0xf } else { sc[i - 8] >> 4 } as i32;
        let high = ((sc[8 + (i % 4)] >> (2 * (i / 4))) & 3) as i32;
        s[i] = low | (high << 4);
        o.scale[i] = d * (s[i] - 32) as f32;
        o.min[i] = 0.0;
    }
    let hm = &b[0..32];
    let mut m = 1u8;
    for half in 0..2 {
        let q = &b[32 + half * 32..32 + half * 32 + 32];
        for j in 0..4 {
            let shift = 2 * j;
            for l in 0..32 {
                let low = ((q[l] >> shift) & 3) as i8;
                o.q[half * 128 + j * 32 + l] = low - if hm[l] & m != 0 { 0 } else { 4 };
            }
            m <<= 1;
        }
    }
}

/// Scale/min pair `j` (0..8) from the 12-byte packed 6-bit table used by Q4_K and Q5_K.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q4_K, 144 bytes: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles.
/// Eight groups of 32. Group 2k uses the low nibbles of 32-byte run k, group 2k+1 the high nibbles.
/// w = d*sc*q - dmin*mn
fn q4_k(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    let dmin = rd_f16(b, 2);
    let sc = &b[4..16];
    let qs = &b[16..144];
    for g in 0..8 {
        let (s, m) = scale_min_k4(g, sc);
        o.scale[g] = d * s as f32;
        o.min[g] = dmin * m as f32;
    }
    for run in 0..4 {
        for l in 0..32 {
            o.q[run * 64 + l] = (qs[run * 32 + l] & 0xf) as i8;
            o.q[run * 64 + 32 + l] = (qs[run * 32 + l] >> 4) as i8;
        }
    }
}

/// Q5_K, 176 bytes: f16 d, f16 dmin, 12 scale bytes, 32 bytes qh (5th bits), 128 bytes nibbles.
fn q5_k(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    let dmin = rd_f16(b, 2);
    let sc = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for g in 0..8 {
        let (s, m) = scale_min_k4(g, sc);
        o.scale[g] = d * s as f32;
        o.min[g] = dmin * m as f32;
    }
    for run in 0..4 {
        let u1 = 1u8 << (2 * run);
        let u2 = 2u8 << (2 * run);
        for l in 0..32 {
            let lo = (qs[run * 32 + l] & 0xf) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi = (qs[run * 32 + l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
            o.q[run * 64 + l] = lo as i8;
            o.q[run * 64 + 32 + l] = hi as i8;
        }
    }
}

/// Q6_K, 210 bytes: 128 bytes low 4 bits, 64 bytes high 2 bits, 16 x i8 scales, f16 d at 208.
/// w = d * scale[g] * (q6 - 32), groups of 16.
fn q6_k(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 16);
    let d = rd_f16(b, 208);
    for g in 0..16 {
        o.scale[g] = d * (b[192 + g] as i8) as f32;
        o.min[g] = 0.0;
    }
    for half in 0..2 {
        let ql = &b[half * 64..half * 64 + 64];
        let qh = &b[128 + half * 32..128 + half * 32 + 32];
        for l in 0..32 {
            let v0 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
            let v1 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let v2 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let v3 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            let base = half * 128;
            o.q[base + l] = v0 as i8;
            o.q[base + l + 32] = v1 as i8;
            o.q[base + l + 64] = v2 as i8;
            o.q[base + l + 96] = v3 as i8;
        }
    }
}

// -------- IQ family

fn sign_of(signs: u8, j: usize) -> i8 {
    if signs & (1 << j) != 0 {
        -1
    } else {
        1
    }
}

/// IQ2_XXS, 66 bytes: f16 d, then 8 groups of 8 bytes (two u32). First u32: four 8-bit codebook indices.
/// Second u32: four 7-bit sign-pattern indices (bits 0..28) and a 4-bit scale in the top bits.
/// Group of 32: w = d * (0.5 + scale4) * 0.25 * grid * sign.
fn iq2_xxs(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    for ib in 0..8 {
        let a0 = rd_u32(b, 2 + 8 * ib);
        let a1 = rd_u32(b, 2 + 8 * ib + 4);
        o.scale[ib] = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        o.min[ib] = 0.0;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                o.q[ib * 32 + l * 8 + j] = grid[j] as i8 * sign_of(signs, j);
            }
        }
    }
}

/// IQ2_XS, 74 bytes: f16 d, 32 x u16 (9-bit codebook index, 7-bit sign index), 8 scale bytes
/// (two nibbles, one per 16 weights). w = d * (0.5 + nibble) * 0.25 * grid * sign.
fn iq2_xs(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 16);
    let d = rd_f16(b, 0);
    for ib in 0..8 {
        let sb = b[66 + ib];
        o.scale[2 * ib] = d * (0.5 + (sb & 0xf) as f32) * 0.25;
        o.scale[2 * ib + 1] = d * (0.5 + (sb >> 4) as f32) * 0.25;
        for l in 0..4 {
            let v = rd_u16(b, 2 + 2 * (4 * ib + l));
            let grid = IQ2XS_GRID[(v & 511) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
            for j in 0..8 {
                o.q[ib * 32 + l * 8 + j] = grid[j] as i8 * sign_of(signs, j);
            }
        }
    }
    o.min[..16].fill(0.0);
}

/// IQ2_S, 82 bytes: f16 d, 64 bytes low codebook index bytes, then 32 bytes sign bytes (stored directly,
/// 8 sign bits each), 8 bytes of high index bits, 8 scale bytes. The sign bytes sit inside the
/// 64-byte `qs` field of the struct (its second half). 10-bit index = qs[l] | 2 bits from qh.
fn iq2_s(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 16);
    let d = rd_f16(b, 0);
    let qs = &b[2..66]; // first 32 bytes: index low bits, last 32: signs
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib in 0..8 {
        o.scale[2 * ib] = d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25;
        o.scale[2 * ib + 1] = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | ((((qh[ib] as usize) << (8 - 2 * l)) & 0x300));
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let signs = qs[32 + 4 * ib + l];
            for j in 0..8 {
                o.q[ib * 32 + l * 8 + j] = grid[j] as i8 * sign_of(signs, j);
            }
        }
    }
    o.min[..16].fill(0.0);
}

/// IQ3_XXS, 98 bytes: f16 d, 64 bytes of 8-bit codebook indices (each picks 4 weights), then 8 x u32
/// (four 7-bit sign indices and a 4-bit scale on top). Group of 32: w = d * (0.5 + scale4) * 0.5 * grid * sign.
fn iq3_xxs(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    for ib in 0..8 {
        let aux = rd_u32(b, 66 + 4 * ib);
        o.scale[ib] = d * (0.5 + (aux >> 28) as f32) * 0.5;
        o.min[ib] = 0.0;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize].to_le_bytes();
            let g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1] as usize].to_le_bytes();
            for j in 0..4 {
                o.q[ib * 32 + l * 8 + j] = g1[j] as i8 * sign_of(signs, j);
                o.q[ib * 32 + l * 8 + 4 + j] = g2[j] as i8 * sign_of(signs, j + 4);
            }
        }
    }
}

/// IQ3_S, 110 bytes: f16 d, 64 bytes qs (low 8 bits of 9-bit indices), 8 bytes qh (high bits),
/// 32 bytes of raw sign bytes, 4 scale bytes. Group of 32: w = d * (1 + 2*scale4) * grid * sign.
fn iq3_s(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    for ib in 0..8 {
        let sc4 = if ib % 2 == 0 { scales[ib / 2] & 0xf } else { scales[ib / 2] >> 4 };
        o.scale[ib] = d * (1 + 2 * sc4 as u32) as f32;
        o.min[ib] = 0.0;
        let qhb = qh[ib] as usize;
        for l in 0..4 {
            let i1 = qs[8 * ib + 2 * l] as usize | ((qhb << (8 - 2 * l)) & 256);
            let i2 = qs[8 * ib + 2 * l + 1] as usize | ((qhb << (7 - 2 * l)) & 256);
            let g1 = IQ3S_GRID[i1].to_le_bytes();
            let g2 = IQ3S_GRID[i2].to_le_bytes();
            let sg = signs[4 * ib + l];
            for j in 0..4 {
                o.q[ib * 32 + l * 8 + j] = g1[j] as i8 * sign_of(sg, j);
                o.q[ib * 32 + l * 8 + 4 + j] = g2[j] as i8 * sign_of(sg, j + 4);
            }
        }
    }
}

/// IQ4_NL, 18 bytes: f16 d, 16 nibble bytes indexing a 16-entry table. w = d * table[nibble]
fn iq4_nl(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    o.scale[0] = rd_f16(b, 0);
    o.min[0] = 0.0;
    for j in 0..16 {
        o.q[j] = KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize];
        o.q[j + 16] = KVALUES_IQ4NL[(b[2 + j] >> 4) as usize];
    }
}

/// IQ4_XS, 136 bytes: f16 d, u16 scales_h, 4 bytes scales_l, 128 nibble bytes. Eight groups of 32 with
/// 6-bit scales (ls - 32): w = d * (ls-32) * table[nibble]
fn iq4_xs(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 256, 32);
    let d = rd_f16(b, 0);
    let sh = rd_u16(b, 2) as u32;
    let sl = &b[4..8];
    for ib in 0..8 {
        let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((sh >> (2 * ib)) & 3) << 4);
        o.scale[ib] = d * (ls as i32 - 32) as f32;
        o.min[ib] = 0.0;
        for j in 0..16 {
            let byte = b[8 + 16 * ib + j];
            o.q[ib * 32 + j] = KVALUES_IQ4NL[(byte & 0xf) as usize];
            o.q[ib * 32 + j + 16] = KVALUES_IQ4NL[(byte >> 4) as usize];
        }
    }
}

/// MXFP4, 17 bytes: one E8M0 exponent byte then 16 nibble bytes of FP4 (e2m1) codes.
/// Scale is 2^(e-127), applied as 2^(e-128) because the integer table holds doubled values.
fn mxfp4(b: &[u8], o: &mut BlockUnpack) {
    set_shape(o, 32, 32);
    let e = b[0] as u32;
    // exact power of two, built from the float bit pattern. e < 2 are subnormal floats.
    let scale = if e < 2 { f32::from_bits(0x0020_0000u32 << e) } else { f32::from_bits((e - 1) << 23) };
    o.scale[0] = scale;
    o.min[0] = 0.0;
    for j in 0..16 {
        o.q[j] = KVALUES_MXFP4[(b[1 + j] & 0xf) as usize];
        o.q[j + 16] = KVALUES_MXFP4[(b[1 + j] >> 4) as usize];
    }
}
