//! Reference (slow, simple, correct) CPU dequantisation and block dot products for every
//! quantisation format the Pym model uses, written from the public format definitions.
//!
//! The one idea that keeps this small: every format here stores a block of weights as
//!   * small integers `q[i]` (the "quants"),
//!   * one scale `s[g]` and optionally one offset `m[g]` for each group of 16 or 32 weights,
//! and the weight is `w[i] = s[g] * q[i] - m[g]`. So each format only needs an `unpack` function
//! that fills a [`BlockUnpack`], and dequantising and dot products are shared code.
//! Kernel authors can also use [`unpack_block`] to learn exactly how a block is laid out.
//!
//! Dot products follow the llama.cpp convention: the activation vector is first quantised to the
//! partner format of the weight type ([`act_format`]), then the dot product is an integer sum per
//! group scaled by floats. Accumulation here is in f64, so results can differ from an AVX2 kernel in
//! the last bits. Tests compare against dequantise-then-multiply with a tight relative tolerance.

mod formats;
mod tables;

pub use formats::unpack_block;

use crate::error::{invalid, Error, Result};
use crate::types::GgmlType;

pub use tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};

/// Largest block this module unpacks (the K-quant super-block).
pub const MAX_BLOCK: usize = 256;

/// One block in "integer quants plus group scales" form.
#[derive(Clone, Debug)]
pub struct BlockUnpack {
    /// Weights in this block (32 or 256).
    pub n: usize,
    /// Weights per scale group (16 or 32).
    pub group: usize,
    pub q: [i8; MAX_BLOCK],
    /// `n / group` scales. Already multiplied by the block-level `d`.
    pub scale: [f32; MAX_BLOCK / 16],
    /// `n / group` offsets, subtracted: `w = scale * q - min`.
    pub min: [f32; MAX_BLOCK / 16],
}

impl BlockUnpack {
    pub fn new(n: usize, group: usize) -> BlockUnpack {
        BlockUnpack { n, group, q: [0; MAX_BLOCK], scale: [0.0; MAX_BLOCK / 16], min: [0.0; MAX_BLOCK / 16] }
    }
    pub fn groups(&self) -> usize {
        self.n / self.group
    }
    pub fn weight(&self, i: usize) -> f32 {
        let g = i / self.group;
        self.scale[g] * self.q[i] as f32 - self.min[g]
    }
}

// ---------------------------------------------------------------- float helpers

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e: i32 = 113;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Round to nearest even, like hardware conversion.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let lsb = (b >> 16) & 1;
    ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[inline]
pub(crate) fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
pub(crate) fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Round half to even, same as llama.cpp's `nearest_int`.
#[inline]
fn nearest_int(x: f32) -> i32 {
    x.round_ties_even() as i32
}

// ---------------------------------------------------------------- support table

/// Types this module can dequantise and dot.
pub fn is_supported(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(
        ty,
        F32 | F16
            | Bf16
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | Q2K
            | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Q8K
            | Iq2Xxs
            | Iq2Xs
            | Iq2S
            | Iq3Xxs
            | Iq3S
            | Iq4Nl
            | Iq4Xs
            | Mxfp4
    )
}

fn check_supported(ty: GgmlType) -> Result<()> {
    if is_supported(ty) {
        Ok(())
    } else {
        Err(Error::UnsupportedType(format!("{} has no reference kernel in pym-gguf", ty)))
    }
}

fn is_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
}

// ---------------------------------------------------------------- dequantise

/// Dequantise a whole row (or any run of whole blocks) into `out`. `out.len()` must be a multiple
/// of the block size and `data` must hold exactly that many blocks.
pub fn dequantize(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<()> {
    check_supported(ty)?;
    let be = ty.block_elems();
    let bb = ty.block_bytes();
    if out.len() % be != 0 || data.len() != out.len() / be * bb {
        return invalid(format!(
            "dequantize {ty}: {} bytes for {} weights (block is {bb} bytes for {be} weights)",
            data.len(),
            out.len()
        ));
    }
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Bf16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8K => {
            // activation type: d (f32), 256 i8, 16 i16 sums
            for (ob, blk) in out.chunks_exact_mut(256).zip(data.chunks_exact(bb)) {
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                for i in 0..256 {
                    ob[i] = d * (blk[4 + i] as i8) as f32;
                }
            }
        }
        _ => {
            let mut u = BlockUnpack::new(be, 32);
            for (ob, blk) in out.chunks_exact_mut(be).zip(data.chunks_exact(bb)) {
                unpack_block(ty, blk, &mut u)?;
                for (i, o) in ob.iter_mut().enumerate() {
                    *o = u.weight(i);
                }
            }
        }
    }
    Ok(())
}

/// Convenience: dequantise into a new vector.
pub fn dequantize_vec(ty: GgmlType, data: &[u8], n: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    dequantize(ty, data, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------- activations

/// Format an activation vector must have to be dotted with a weight type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActFormat {
    F32,
    Q8_0,
    Q8K,
}

impl ActFormat {
    pub fn as_type(self) -> GgmlType {
        match self {
            ActFormat::F32 => GgmlType::F32,
            ActFormat::Q8_0 => GgmlType::Q8_0,
            ActFormat::Q8K => GgmlType::Q8K,
        }
    }
}

/// Which activation format pairs with a weight type (llama.cpp's `vec_dot_type`, except that we
/// use plain f32 for the float weight types, which keeps the reference simple).
pub fn act_format(w: GgmlType) -> Result<ActFormat> {
    use GgmlType::*;
    check_supported(w)?;
    Ok(match w {
        F32 | F16 | Bf16 => ActFormat::F32,
        Q4_0 | Q5_0 | Q8_0 | Iq4Nl | Mxfp4 => ActFormat::Q8_0,
        Q4_1 | Q5_1 => ActFormat::Q8_0,
        Q2K | Q3K | Q4K | Q5K | Q6K | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S | Iq4Xs => ActFormat::Q8K,
        Q8K => return Err(Error::UnsupportedType("Q8_K is an activation format, not a weight type".into())),
        _ => unreachable!(),
    })
}

/// Quantise a float vector into the activation format. Rounding follows llama.cpp's reference.
pub fn quantize_act(fmt: ActFormat, x: &[f32]) -> Result<Vec<u8>> {
    match fmt {
        ActFormat::F32 => Ok(x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ActFormat::Q8_0 => {
            if x.len() % 32 != 0 {
                return invalid("Q8_0 activation length must be a multiple of 32");
            }
            let mut out = Vec::with_capacity(x.len() / 32 * 34);
            for blk in x.chunks_exact(32) {
                let amax = blk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for v in blk {
                    // llama.cpp uses roundf here (half away from zero)
                    out.push((v * id).round() as i8 as u8);
                }
            }
            Ok(out)
        }
        ActFormat::Q8K => {
            if x.len() % 256 != 0 {
                return invalid("Q8_K activation length must be a multiple of 256");
            }
            let mut out = Vec::with_capacity(x.len() / 256 * 292);
            for blk in x.chunks_exact(256) {
                let mut amax = 0.0f32;
                let mut max = 0.0f32;
                for &v in blk {
                    if v.abs() > amax {
                        amax = v.abs();
                        max = v;
                    }
                }
                if amax == 0.0 {
                    out.extend_from_slice(&0.0f32.to_le_bytes());
                    out.extend(std::iter::repeat(0u8).take(256 + 32));
                    continue;
                }
                let iscale = -127.0f32 / max;
                let q: Vec<i8> = blk.iter().map(|&v| nearest_int(iscale * v).min(127) as i8).collect();
                out.extend_from_slice(&(1.0 / iscale).to_le_bytes());
                out.extend(q.iter().map(|&v| v as u8));
                for g in 0..16 {
                    let s: i32 = q[g * 16..g * 16 + 16].iter().map(|&v| v as i32).sum();
                    out.extend_from_slice(&(s as i16).to_le_bytes());
                }
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------- dot product

/// Dot product of one weight row (`n` weights of type `ty`, as stored) with an activation row that
/// was produced by [`quantize_act`] with `act_format(ty)`.
pub fn vec_dot(ty: GgmlType, w: &[u8], act: &[u8], n: usize) -> Result<f32> {
    let fmt = act_format(ty)?;
    let be = ty.block_elems();
    if n % be != 0 || w.len() != n / be * ty.block_bytes() {
        return invalid(format!("vec_dot {ty}: {} weight bytes for {n} weights", w.len()));
    }
    if is_float(ty) {
        if act.len() != n * 4 {
            return invalid("vec_dot: f32 activation has the wrong length");
        }
        let mut acc = 0.0f64;
        let wf = dequantize_vec(ty, w, n)?;
        for (i, wv) in wf.iter().enumerate() {
            let a = f32::from_le_bytes([act[4 * i], act[4 * i + 1], act[4 * i + 2], act[4 * i + 3]]);
            acc += *wv as f64 * a as f64;
        }
        return Ok(acc as f32);
    }
    let (ablk_elems, ablk_bytes) = match fmt {
        ActFormat::Q8_0 => (32usize, 34usize),
        ActFormat::Q8K => (256, 292),
        ActFormat::F32 => unreachable!(),
    };
    if act.len() != n / ablk_elems * ablk_bytes {
        return invalid(format!("vec_dot {ty}: activation has {} bytes for {n} weights", act.len()));
    }
    let wb = ty.block_bytes();
    let mut u = BlockUnpack::new(be, 32);
    let mut total = 0.0f64;
    // weight blocks and activation blocks can differ in size (Q8_0 weights are 32, IQ4_NL partner is 32,
    // K-quants are 256 with a 256 partner), so walk by elements.
    let mut done = 0usize;
    while done < n {
        let wi = done / be;
        unpack_block(ty, &w[wi * wb..(wi + 1) * wb], &mut u)?;
        let mut block_sum = 0.0f64;
        for g in 0..u.groups() {
            let lo = g * u.group;
            let mut isum = 0i32;
            let mut asum = 0i32;
            // an activation block never straddles a weight group (32 divides 256, 16 divides 32)
            let ai = (done + lo) / ablk_elems;
            let ab = &act[ai * ablk_bytes..(ai + 1) * ablk_bytes];
            let (d_a, qa) = match fmt {
                ActFormat::Q8_0 => (rd_f16(ab, 0), &ab[2..34]),
                _ => (f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]), &ab[4..260]),
            };
            let off = (done + lo) % ablk_elems;
            for i in 0..u.group {
                let a = qa[off + i] as i8 as i32;
                isum += u.q[lo + i] as i32 * a;
                asum += a;
            }
            block_sum += d_a as f64 * (u.scale[g] as f64 * isum as f64 - u.min[g] as f64 * asum as f64);
        }
        total += block_sum;
        done += be;
    }
    Ok(total as f32)
}

/// Reference check helper used by tests and by kernel authors: dequantise the weight row, dequantise
/// the activation row and multiply in f64. `vec_dot` must agree with this to rounding error.
pub fn dot_via_dequant(ty: GgmlType, w: &[u8], act_fmt: ActFormat, act: &[u8], n: usize) -> Result<f64> {
    let wf = dequantize_vec(ty, w, n)?;
    let af = dequantize_vec(act_fmt.as_type(), act, n)?;
    Ok(wf.iter().zip(&af).map(|(a, b)| *a as f64 * *b as f64).sum())
}

#[cfg(test)]
mod tests;
