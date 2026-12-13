//! Quantisation formats the CPU lane reads, activation quantisers and f16 helpers.
//!
//! Layouts follow the GGUF block definitions (ggml-common.h, MIT license) so that tensor bytes from pym-gguf can be
//! used unchanged. The activation quantisers are bit exact against ggml's `quantize_row_q8_K_ref` and
//! `quantize_row_q8_0_ref` (checked in tests/ggml_fixture.rs with vectors produced by the real C code).

/// Weight formats with a CPU dot product in this crate.
/// When pym-gguf exposes its own tensor type enum, add a `From` impl for it here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Format {
    Iq2Xxs = 1,
    Iq2Xs = 2,
    Iq2S = 3,
    Iq3Xxs = 4,
    Iq3S = 5,
    Q8_0 = 6,
    Mxfp4 = 7,
    Iq4Nl = 8,
    X4 = 9,
    X4Xxs = 10,
}

/// Which quantised activation a weight format is multiplied with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    /// 256 element blocks, f32 scale (used by the IQ2, IQ3, and X4 formats)
    Q8K,
    /// 32 element blocks, f16 scale (used by Q8_0, MXFP4, IQ4_NL)
    Q8_0,
}

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;
pub const Q8K_BYTES: usize = 292;
pub const Q8_0_BYTES: usize = 34;
pub const X4_BLOCK_BYTES: usize = 140;
pub const LUT_IQ3XXS_U8: [u8; 16] = [0, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 62];

impl Format {
    pub const ALL: [Format; 10] = [Format::Iq2Xxs, Format::Iq2Xs, Format::Iq2S, Format::Iq3Xxs, Format::Iq3S, Format::Q8_0, Format::Mxfp4, Format::Iq4Nl, Format::X4, Format::X4Xxs];

    pub fn from_id(id: u8) -> Option<Format> {
        Format::ALL.iter().copied().find(|f| *f as u8 == id)
    }
    /// elements per block
    pub fn block_elems(self) -> usize {
        match self {
            Format::Iq2Xxs | Format::Iq2Xs | Format::Iq2S | Format::Iq3Xxs | Format::Iq3S | Format::X4 | Format::X4Xxs => QK_K,
            Format::Q8_0 | Format::Mxfp4 | Format::Iq4Nl => QK8_0,
        }
    }
    /// bytes per block
    pub fn block_bytes(self) -> usize {
        match self {
            Format::Iq2Xxs => 66,
            Format::Iq2Xs => 74,
            Format::Iq2S => 82,
            Format::Iq3Xxs => 98,
            Format::Iq3S => 110,
            Format::Q8_0 => 34,
            Format::Mxfp4 => 17,
            Format::Iq4Nl => 18,
            Format::X4 | Format::X4Xxs => X4_BLOCK_BYTES,
        }
    }
    pub fn act_kind(self) -> ActKind {
        match self {
            Format::Iq2Xxs | Format::Iq2Xs | Format::Iq2S | Format::Iq3Xxs | Format::Iq3S | Format::X4 | Format::X4Xxs => ActKind::Q8K,
            _ => ActKind::Q8_0,
        }
    }
    /// bytes of one row of `cols` weights
    pub fn row_bytes(self, cols: usize) -> usize {
        assert!(cols % self.block_elems() == 0, "cols must be a multiple of the block size");
        cols / self.block_elems() * self.block_bytes()
    }
    pub fn bits_per_weight(self) -> f64 {
        self.block_bytes() as f64 * 8.0 / self.block_elems() as f64
    }
    pub fn name(self) -> &'static str {
        match self {
            Format::Iq2Xxs => "IQ2_XXS",
            Format::Iq2Xs => "IQ2_XS",
            Format::Iq2S => "IQ2_S",
            Format::Iq3Xxs => "IQ3_XXS",
            Format::Iq3S => "IQ3_S",
            Format::Q8_0 => "Q8_0",
            Format::Mxfp4 => "MXFP4",
            Format::Iq4Nl => "IQ4_NL",
            Format::X4 => "X4",
            Format::X4Xxs => "X4_XXS",
        }
    }
}

// ---------------------------------------------------------------- f16

/// IEEE half to f32 (exact).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal half: normalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 to IEEE half, round to nearest even (same as ggml's GGML_FP32_TO_FP16).
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let man = x & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = sign | ((e as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h
}

// ---------------------------------------------------------------- activation blocks

/// One quantised activation vector in 256 element blocks, structure of arrays for fast kernels.
/// Byte layout of an equivalent ggml block_q8_K is d (f32), qs (256 x i8), bsums (16 x i16) = 292 bytes.
#[derive(Clone, Debug, Default)]
pub struct ActQ8K {
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    pub bsums: Vec<i16>,
}

/// One quantised activation vector in 32 element blocks (ggml block_q8_0: f16 scale and 32 x i8 = 34 bytes).
#[derive(Clone, Debug, Default)]
pub struct ActQ8_0 {
    pub d: Vec<u16>,
    pub df: Vec<f32>,
    pub qs: Vec<i8>,
}

impl ActQ8K {
    pub fn blocks(&self) -> usize {
        self.d.len()
    }
    /// ggml compatible bytes (used by tests and by anything that wants to hand blocks to C code)
    pub fn to_ggml_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.d.len() * Q8K_BYTES);
        for b in 0..self.d.len() {
            out.extend_from_slice(&self.d[b].to_le_bytes());
            out.extend(self.qs[b * 256..(b + 1) * 256].iter().map(|&v| v as u8));
            for s in &self.bsums[b * 16..(b + 1) * 16] {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out
    }
    pub fn from_ggml_bytes(bytes: &[u8]) -> ActQ8K {
        let n = bytes.len() / Q8K_BYTES;
        let mut a = ActQ8K::default();
        for b in 0..n {
            let blk = &bytes[b * Q8K_BYTES..(b + 1) * Q8K_BYTES];
            a.d.push(f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]));
            a.qs.extend(blk[4..260].iter().map(|&v| v as i8));
            for i in 0..16 {
                a.bsums.push(i16::from_le_bytes([blk[260 + 2 * i], blk[261 + 2 * i]]));
            }
        }
        a
    }
}

impl ActQ8_0 {
    pub fn blocks(&self) -> usize {
        self.d.len()
    }
    pub fn to_ggml_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.d.len() * Q8_0_BYTES);
        for b in 0..self.d.len() {
            out.extend_from_slice(&self.d[b].to_le_bytes());
            out.extend(self.qs[b * 32..(b + 1) * 32].iter().map(|&v| v as u8));
        }
        out
    }
    pub fn from_ggml_bytes(bytes: &[u8]) -> ActQ8_0 {
        let n = bytes.len() / Q8_0_BYTES;
        let mut a = ActQ8_0::default();
        for b in 0..n {
            let blk = &bytes[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
            let h = u16::from_le_bytes([blk[0], blk[1]]);
            a.d.push(h);
            a.df.push(f16_to_f32(h));
            a.qs.extend(blk[2..34].iter().map(|&v| v as i8));
        }
        a
    }
}

/// Quantise one block of 256 floats (ggml quantize_row_q8_K_ref for one block). Returns the block scale.
pub fn quantize_q8_k_block(xb: &[f32], qs: &mut [i8], bsums: &mut [i16]) -> f32 {
    debug_assert!(xb.len() == QK_K && qs.len() == QK_K && bsums.len() == 16);
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in xb {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax == 0.0 {
        qs.iter_mut().for_each(|q| *q = 0);
        bsums.iter_mut().for_each(|b| *b = 0);
        return 0.0;
    }
    let iscale = -127.0f32 / max;
    for (q, &v) in qs.iter_mut().zip(xb) {
        *q = ((iscale * v).round_ties_even() as i32).min(127) as i8;
    }
    for j in 0..16 {
        bsums[j] = qs[j * 16..j * 16 + 16].iter().map(|&v| v as i32).sum::<i32>() as i16;
    }
    1.0 / iscale
}

/// Quantise one block of 32 floats (ggml quantize_row_q8_0_ref for one block). Returns the f16 scale bits.
pub fn quantize_q8_0_block(xb: &[f32], qs: &mut [i8]) -> u16 {
    debug_assert!(xb.len() == QK8_0 && qs.len() == QK8_0);
    let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for (q, &v) in qs.iter_mut().zip(xb) {
        *q = (v * id).round() as i8;
    }
    f32_to_f16(d)
}

/// Quantise `x` (length multiple of 256) the way ggml's quantize_row_q8_K_ref does.
pub fn quantize_q8_k(x: &[f32], out: &mut ActQ8K) {
    assert!(x.len() % QK_K == 0);
    let nb = x.len() / QK_K;
    out.d.clear();
    out.qs.clear();
    out.bsums.clear();
    out.d.resize(nb, 0.0);
    out.qs.resize(x.len(), 0);
    out.bsums.resize(nb * 16, 0);
    for b in 0..nb {
        out.d[b] = quantize_q8_k_block(&x[b * QK_K..(b + 1) * QK_K], &mut out.qs[b * QK_K..(b + 1) * QK_K], &mut out.bsums[b * 16..(b + 1) * 16]);
    }
}

/// Quantise `x` (length multiple of 32) the way ggml's quantize_row_q8_0_ref does.
pub fn quantize_q8_0(x: &[f32], out: &mut ActQ8_0) {
    assert!(x.len() % QK8_0 == 0);
    let nb = x.len() / QK8_0;
    out.d.clear();
    out.df.clear();
    out.qs.clear();
    out.d.resize(nb, 0);
    out.df.resize(nb, 0.0);
    out.qs.resize(x.len(), 0);
    for b in 0..nb {
        let h = quantize_q8_0_block(&x[b * QK8_0..(b + 1) * QK8_0], &mut out.qs[b * QK8_0..(b + 1) * QK8_0]);
        out.d[b] = h;
        out.df[b] = f16_to_f32(h);
    }
}

/// Activation prepared once per layer in every kind the layer's tensors need.
#[derive(Clone, Debug, Default)]
pub struct QuantAct {
    pub q8k: Option<ActQ8K>,
    pub q8_0: Option<ActQ8_0>,
}

impl QuantAct {
    pub fn new(x: &[f32], need_k: bool, need_0: bool) -> QuantAct {
        let mut a = QuantAct::default();
        if need_k {
            let mut q = ActQ8K::default();
            quantize_q8_k(x, &mut q);
            a.q8k = Some(q);
        }
        if need_0 {
            let mut q = ActQ8_0::default();
            quantize_q8_0(x, &mut q);
            a.q8_0 = Some(q);
        }
        a
    }
}

/// Maps a signed odd IQ3 weight `v in {-15, -13, ..., -1, +1, ..., +15}`
/// to an unsigned 4-bit nibble `n in 0..=15` such that `v = 2 * n - 15`.
#[inline(always)]
#[allow(dead_code)]
fn encode_iq3_nibble(grid_byte: u8, is_neg: bool) -> u8 {
    debug_assert!((grid_byte & 1) == 1 && grid_byte <= 15);
    let v = if is_neg { -(grid_byte as i32) } else { grid_byte as i32 };
    ((v + 15) >> 1) as u8
}

/// Maps `IQ3XXS_GRID` bytes `{4, 12, 20, 28, 36, 44, 52, 62}` + sign into exact 4-bit `LUT_IQ3XXS_U8` index `0..=15`.
#[inline(always)]
#[allow(dead_code)]
fn encode_iq3_xxs_nibble(grid_byte: u8, is_neg: bool) -> u8 {
    let idx = (grid_byte >> 3) as u8;
    debug_assert!(idx < 8);
    if is_neg { 7 - idx } else { 8 + idx }
}

const SIGN4_XOR: [u32; 16] = {
    let mut t = [0u32; 16];
    let mut s = 0usize;
    while s < 16 {
        let b0 = if (s & 1) != 0 { 0x0Fu32 } else { 0 };
        let b1 = if (s & 2) != 0 { 0x0Fu32 } else { 0 };
        let b2 = if (s & 4) != 0 { 0x0Fu32 } else { 0 };
        let b3 = if (s & 8) != 0 { 0x0Fu32 } else { 0 };
        t[s] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        s += 1;
    }
    t
};

const IQ3XXS_NIB4: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let g = crate::tables::IQ3XXS_GRID[i].to_le_bytes();
        let n0 = (8 + (g[0] >> 3)) as u32;
        let n1 = (8 + (g[1] >> 3)) as u32;
        let n2 = (8 + (g[2] >> 3)) as u32;
        let n3 = (8 + (g[3] >> 3)) as u32;
        t[i] = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
        i += 1;
    }
    t
};

const IQ3S_NIB4: [u32; 512] = {
    let mut t = [0u32; 512];
    let mut i = 0usize;
    while i < 512 {
        let g = crate::tables::IQ3S_GRID[i].to_le_bytes();
        let n0 = (8 + (g[0] >> 1)) as u32;
        let n1 = (8 + (g[1] >> 1)) as u32;
        let n2 = (8 + (g[2] >> 1)) as u32;
        let n3 = (8 + (g[3] >> 1)) as u32;
        t[i] = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
        i += 1;
    }
    t
};

/// Lossless, bit-exact recoder from `IQ3_XXS` (98 B / 256 weights) to `X4Xxs` (140 B / 256 weights).
pub fn recode_iq3_xxs_row_to_x4(src: &[u8], dst: &mut [u8]) {
    use crate::tables::KSIGNS_IQ2XS;
    assert_eq!(src.len() % 98, 0, "IQ3_XXS row length must be a multiple of 98");
    let nb = src.len() / 98;
    assert_eq!(dst.len(), nb * X4_BLOCK_BYTES, "X4 dst length mismatch");
    for b in 0..nb {
        let sblk = &src[b * 98..(b + 1) * 98];
        let dblk = &mut dst[b * X4_BLOCK_BYTES..(b + 1) * X4_BLOCK_BYTES];
        let d_raw = u16::from_le_bytes([sblk[0], sblk[1]]);
        let d = f16_to_f32(d_raw) * 0.5;
        dblk[0..4].copy_from_slice(&d.to_le_bytes());
        let qs_src = &sblk[2..66];
        let sas_src = &sblk[66..98];
        for ib in 0..8 {
            let aux32 = u32::from_le_bytes([
                sas_src[ib * 4],
                sas_src[ib * 4 + 1],
                sas_src[ib * 4 + 2],
                sas_src[ib * 4 + 3],
            ]);
            let ls = (aux32 >> 28) & 0x0F;
            dblk[4 + ib] = (2 * ls + 1) as u8;
            let s0 = KSIGNS_IQ2XS[(aux32 & 0x7F) as usize] as usize;
            let s1 = KSIGNS_IQ2XS[((aux32 >> 7) & 0x7F) as usize] as usize;
            let s2 = KSIGNS_IQ2XS[((aux32 >> 14) & 0x7F) as usize] as usize;
            let s3 = KSIGNS_IQ2XS[((aux32 >> 21) & 0x7F) as usize] as usize;
            let q8 = &qs_src[ib * 8..ib * 8 + 8];
            let lo0 = IQ3XXS_NIB4[q8[0] as usize] ^ SIGN4_XOR[s0 & 0x0F];
            let lo1 = IQ3XXS_NIB4[q8[1] as usize] ^ SIGN4_XOR[s0 >> 4];
            let lo2 = IQ3XXS_NIB4[q8[2] as usize] ^ SIGN4_XOR[s1 & 0x0F];
            let lo3 = IQ3XXS_NIB4[q8[3] as usize] ^ SIGN4_XOR[s1 >> 4];
            let hi0 = IQ3XXS_NIB4[q8[4] as usize] ^ SIGN4_XOR[s2 & 0x0F];
            let hi1 = IQ3XXS_NIB4[q8[5] as usize] ^ SIGN4_XOR[s2 >> 4];
            let hi2 = IQ3XXS_NIB4[q8[6] as usize] ^ SIGN4_XOR[s3 & 0x0F];
            let hi3 = IQ3XXS_NIB4[q8[7] as usize] ^ SIGN4_XOR[s3 >> 4];
            let q_dst = &mut dblk[12 + ib * 16..12 + (ib + 1) * 16];
            q_dst[0..4].copy_from_slice(&(lo0 | (hi0 << 4)).to_le_bytes());
            q_dst[4..8].copy_from_slice(&(lo1 | (hi1 << 4)).to_le_bytes());
            q_dst[8..12].copy_from_slice(&(lo2 | (hi2 << 4)).to_le_bytes());
            q_dst[12..16].copy_from_slice(&(lo3 | (hi3 << 4)).to_le_bytes());
        }
    }
}

/// Lossless, bit-exact recoder from `IQ3_S` (110 B / 256 weights) to `X4` (140 B / 256 weights).
pub fn recode_iq3_s_row_to_x4(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len() % 110, 0, "IQ3_S row length must be a multiple of 110");
    let nb = src.len() / 110;
    assert_eq!(dst.len(), nb * X4_BLOCK_BYTES, "X4 dst length mismatch");
    for b in 0..nb {
        let sblk = &src[b * 110..(b + 1) * 110];
        let dblk = &mut dst[b * X4_BLOCK_BYTES..(b + 1) * X4_BLOCK_BYTES];
        let d_raw = u16::from_le_bytes([sblk[0], sblk[1]]);
        let d = f16_to_f32(d_raw);
        dblk[0..4].copy_from_slice(&d.to_le_bytes());
        let qs_src = &sblk[2..66];
        let qh_src = &sblk[66..74];
        let signs_src = &sblk[74..106];
        let scales_src = &sblk[106..110];
        for ib in 0..8 {
            let ls = if (ib & 1) == 0 { scales_src[ib >> 1] & 0x0F } else { scales_src[ib >> 1] >> 4 };
            dblk[4 + ib] = (2 * ls + 1) as u8;
            let qh = qh_src[ib] as usize;
            let q8 = &qs_src[ib * 8..ib * 8 + 8];
            let s4 = &signs_src[ib * 4..ib * 4 + 4];
            let lo0 = IQ3S_NIB4[(q8[0] as usize) | ((qh & 1) << 8)] ^ SIGN4_XOR[(s4[0] & 0x0F) as usize];
            let lo1 = IQ3S_NIB4[(q8[1] as usize) | (((qh >> 1) & 1) << 8)] ^ SIGN4_XOR[(s4[0] >> 4) as usize];
            let lo2 = IQ3S_NIB4[(q8[2] as usize) | (((qh >> 2) & 1) << 8)] ^ SIGN4_XOR[(s4[1] & 0x0F) as usize];
            let lo3 = IQ3S_NIB4[(q8[3] as usize) | (((qh >> 3) & 1) << 8)] ^ SIGN4_XOR[(s4[1] >> 4) as usize];
            let hi0 = IQ3S_NIB4[(q8[4] as usize) | (((qh >> 4) & 1) << 8)] ^ SIGN4_XOR[(s4[2] & 0x0F) as usize];
            let hi1 = IQ3S_NIB4[(q8[5] as usize) | (((qh >> 5) & 1) << 8)] ^ SIGN4_XOR[(s4[2] >> 4) as usize];
            let hi2 = IQ3S_NIB4[(q8[6] as usize) | (((qh >> 6) & 1) << 8)] ^ SIGN4_XOR[(s4[3] & 0x0F) as usize];
            let hi3 = IQ3S_NIB4[(q8[7] as usize) | (((qh >> 7) & 1) << 8)] ^ SIGN4_XOR[(s4[3] >> 4) as usize];
            let q_dst = &mut dblk[12 + ib * 16..12 + (ib + 1) * 16];
            q_dst[0..4].copy_from_slice(&(lo0 | (hi0 << 4)).to_le_bytes());
            q_dst[4..8].copy_from_slice(&(lo1 | (hi1 << 4)).to_le_bytes());
            q_dst[8..12].copy_from_slice(&(lo2 | (hi2 << 4)).to_le_bytes());
            q_dst[12..16].copy_from_slice(&(lo3 | (hi3 << 4)).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_all_finite() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "half {h:#06x} -> {f}");
        }
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(1e9), 0x7C00);
        assert_eq!(f32_to_f16(6.1035156e-5), 0x0400);
    }

    #[test]
    fn block_sizes() {
        for f in Format::ALL {
            assert_eq!(Format::from_id(f as u8), Some(f));
            assert!(f.bits_per_weight() > 2.0 && f.bits_per_weight() < 9.0);
        }
        assert_eq!(Format::Iq2Xxs.row_bytes(5120), 20 * 66);
        assert_eq!(Format::Iq3Xxs.row_bytes(2304), 9 * 98);
    }

    #[test]
    fn q8k_properties() {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let mut q = ActQ8K::default();
        quantize_q8_k(&x, &mut q);
        assert_eq!(q.blocks(), 2);
        for b in 0..2 {
            for j in 0..16 {
                let s: i32 = q.qs[b * 256 + j * 16..b * 256 + j * 16 + 16].iter().map(|&v| v as i32).sum();
                assert_eq!(s as i16, q.bsums[b * 16 + j]);
            }
        }
        let back = ActQ8K::from_ggml_bytes(&q.to_ggml_bytes());
        assert_eq!(back.qs, q.qs);
        assert_eq!(back.d, q.d);
        // dequantised values are close
        for i in 0..512 {
            let r = q.qs[i] as f32 * q.d[i / 256];
            assert!((r - x[i]).abs() < q.d[i / 256].abs() * 0.51 + 1e-6);
        }
    }

    #[test]
    fn swar_iq3_recoders_match_scalar_bit_exact() {
        use crate::tables::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
        // Build 16 blocks covering all 256 IQ3_XXS grid indices and diverse sign/scale patterns
        let nb = 16usize;
        let mut src_xxs = vec![0u8; nb * 98];
        for b in 0..nb {
            let blk = &mut src_xxs[b * 98..(b + 1) * 98];
            let d = f32_to_f16(0.01 * (b as f32 + 1.0));
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for i in 0..64 {
                blk[2 + i] = ((b * 64 + i) & 0xFF) as u8;
            }
            for ib in 0..8 {
                let s0 = ((b * 13 + ib * 7) & 0x7F) as u32;
                let s1 = ((b * 17 + ib * 11 + 3) & 0x7F) as u32;
                let s2 = ((b * 23 + ib * 5 + 19) & 0x7F) as u32;
                let s3 = ((b * 29 + ib * 3 + 41) & 0x7F) as u32;
                let ls = ((b + ib) & 0x0F) as u32;
                let aux = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (ls << 28);
                blk[66 + ib * 4..66 + ib * 4 + 4].copy_from_slice(&aux.to_le_bytes());
            }
        }
        let mut got_xxs = vec![0u8; nb * X4_BLOCK_BYTES];
        recode_iq3_xxs_row_to_x4(&src_xxs, &mut got_xxs);
        let mut want_xxs = vec![0u8; nb * X4_BLOCK_BYTES];
        for b in 0..nb {
            let sblk = &src_xxs[b * 98..(b + 1) * 98];
            let dblk = &mut want_xxs[b * X4_BLOCK_BYTES..(b + 1) * X4_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([sblk[0], sblk[1]])) * 0.5;
            dblk[0..4].copy_from_slice(&d.to_le_bytes());
            for ib in 0..8 {
                let aux = u32::from_le_bytes([sblk[66 + ib * 4], sblk[67 + ib * 4], sblk[68 + ib * 4], sblk[69 + ib * 4]]);
                dblk[4 + ib] = (2 * ((aux >> 28) & 0x0F) + 1) as u8;
                let mut nibs = [0u8; 32];
                for l in 0..4 {
                    let g1 = IQ3XXS_GRID[sblk[2 + ib * 8 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[sblk[2 + ib * 8 + 2 * l + 1] as usize].to_le_bytes();
                    let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 0x7F) as usize];
                    for j in 0..4 {
                        nibs[l * 8 + j] = encode_iq3_xxs_nibble(g1[j], (sg & (1 << j)) != 0);
                        nibs[l * 8 + 4 + j] = encode_iq3_xxs_nibble(g2[j], (sg & (1 << (j + 4))) != 0);
                    }
                }
                for j in 0..16 {
                    dblk[12 + ib * 16 + j] = (nibs[j] & 0x0F) | ((nibs[j + 16] & 0x0F) << 4);
                }
            }
        }
        assert_eq!(got_xxs, want_xxs, "SWAR recode_iq3_xxs_row_to_x4 mismatch");

        // Build 16 blocks covering all 512 IQ3_S grid indices (low 8 bits + qh high bit)
        let mut src_s = vec![0u8; nb * 110];
        for b in 0..nb {
            let blk = &mut src_s[b * 110..(b + 1) * 110];
            let d = f32_to_f16(0.02 * (b as f32 + 1.0));
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for i in 0..64 {
                blk[2 + i] = ((b * 64 + i) & 0xFF) as u8;
            }
            for ib in 0..8 {
                blk[66 + ib] = if (b & 1) == 0 { 0xAA } else { 0x55 };
            }
            for i in 0..32 {
                blk[74 + i] = ((b * 37 + i * 19) & 0xFF) as u8;
            }
            for i in 0..4 {
                blk[106 + i] = ((b * 11 + i * 29) & 0xFF) as u8;
            }
        }
        let mut got_s = vec![0u8; nb * X4_BLOCK_BYTES];
        recode_iq3_s_row_to_x4(&src_s, &mut got_s);
        let mut want_s = vec![0u8; nb * X4_BLOCK_BYTES];
        for b in 0..nb {
            let sblk = &src_s[b * 110..(b + 1) * 110];
            let dblk = &mut want_s[b * X4_BLOCK_BYTES..(b + 1) * X4_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([sblk[0], sblk[1]]));
            dblk[0..4].copy_from_slice(&d.to_le_bytes());
            for ib in 0..8 {
                let ls = if (ib & 1) == 0 { sblk[106 + (ib >> 1)] & 0x0F } else { sblk[106 + (ib >> 1)] >> 4 };
                dblk[4 + ib] = (2 * ls + 1) as u8;
                let qh = sblk[66 + ib] as usize;
                let mut nibs = [0u8; 32];
                for l in 0..4 {
                    let i1 = (sblk[2 + ib * 8 + 2 * l] as usize) | (((qh >> (2 * l)) & 1) << 8);
                    let i2 = (sblk[2 + ib * 8 + 2 * l + 1] as usize) | (((qh >> (2 * l + 1)) & 1) << 8);
                    let g1 = IQ3S_GRID[i1].to_le_bytes();
                    let g2 = IQ3S_GRID[i2].to_le_bytes();
                    let sg = sblk[74 + ib * 4 + l];
                    for j in 0..4 {
                        nibs[l * 8 + j] = encode_iq3_nibble(g1[j], (sg & (1 << j)) != 0);
                        nibs[l * 8 + 4 + j] = encode_iq3_nibble(g2[j], (sg & (1 << (j + 4))) != 0);
                    }
                }
                for j in 0..16 {
                    dblk[12 + ib * 16 + j] = (nibs[j] & 0x0F) | ((nibs[j + 16] & 0x0F) << 4);
                }
            }
        }
        assert_eq!(got_s, want_s, "SWAR recode_iq3_s_row_to_x4 mismatch");
    }
}
