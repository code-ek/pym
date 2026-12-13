//! Tiny software model of the x86 intrinsics used by the AVX2 kernels in dot.rs.
//! Compiled on non-x86 machines only (this Mac), so the very same kernel source can be run and checked
//! against the scalar kernels and ggml. Each function follows Intel's documented semantics. Slow, tests only.
#![allow(non_camel_case_types, clippy::missing_safety_doc)]

use crate::quant::f16_to_f32;

#[derive(Clone, Copy)]
pub struct __m256i(pub [u8; 32]);
#[derive(Clone, Copy)]
pub struct __m128i(pub [u8; 16]);
#[derive(Clone, Copy)]
pub struct __m256(pub [f32; 8]);
#[derive(Clone, Copy)]
pub struct __m128(pub [f32; 4]);

fn i16s(a: &__m256i) -> [i16; 16] {
    let mut o = [0i16; 16];
    for i in 0..16 {
        o[i] = i16::from_le_bytes([a.0[2 * i], a.0[2 * i + 1]]);
    }
    o
}
fn from_i16s(v: [i16; 16]) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..16 {
        o[2 * i..2 * i + 2].copy_from_slice(&v[i].to_le_bytes());
    }
    __m256i(o)
}
fn i32s(a: &__m256i) -> [i32; 8] {
    let mut o = [0i32; 8];
    for i in 0..8 {
        o[i] = i32::from_le_bytes([a.0[4 * i], a.0[4 * i + 1], a.0[4 * i + 2], a.0[4 * i + 3]]);
    }
    o
}
fn from_i32s(v: [i32; 8]) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..8 {
        o[4 * i..4 * i + 4].copy_from_slice(&v[i].to_le_bytes());
    }
    __m256i(o)
}

pub unsafe fn _mm256_set_epi64x(e3: i64, e2: i64, e1: i64, e0: i64) -> __m256i {
    let mut o = [0u8; 32];
    for (i, e) in [e0, e1, e2, e3].iter().enumerate() {
        o[8 * i..8 * i + 8].copy_from_slice(&e.to_le_bytes());
    }
    __m256i(o)
}
pub unsafe fn _mm256_set_epi32(e7: i32, e6: i32, e5: i32, e4: i32, e3: i32, e2: i32, e1: i32, e0: i32) -> __m256i {
    from_i32s([e0, e1, e2, e3, e4, e5, e6, e7])
}
#[allow(clippy::too_many_arguments)]
pub unsafe fn _mm256_setr_epi8(
    a0: i8, a1: i8, a2: i8, a3: i8, a4: i8, a5: i8, a6: i8, a7: i8, a8: i8, a9: i8, a10: i8, a11: i8, a12: i8, a13: i8, a14: i8, a15: i8,
    b0: i8, b1: i8, b2: i8, b3: i8, b4: i8, b5: i8, b6: i8, b7: i8, b8: i8, b9: i8, b10: i8, b11: i8, b12: i8, b13: i8, b14: i8, b15: i8,
) -> __m256i {
    let v = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15];
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = v[i] as u8;
    }
    __m256i(o)
}
pub unsafe fn _mm256_set1_epi8(v: i8) -> __m256i {
    __m256i([v as u8; 32])
}
pub unsafe fn _mm256_set1_epi16(v: i16) -> __m256i {
    from_i16s([v; 16])
}
pub unsafe fn _mm256_set1_epi32(v: i32) -> __m256i {
    from_i32s([v; 8])
}
pub unsafe fn _mm256_set1_epi64x(v: i64) -> __m256i {
    _mm256_set_epi64x(v, v, v, v)
}
pub unsafe fn _mm256_set1_ps(v: f32) -> __m256 {
    __m256([v; 8])
}
pub unsafe fn _mm256_setzero_ps() -> __m256 {
    __m256([0.0; 8])
}
pub unsafe fn _mm256_setzero_si256() -> __m256i {
    __m256i([0; 32])
}
pub unsafe fn _mm256_loadu_si256(p: *const __m256i) -> __m256i {
    let mut o = [0u8; 32];
    std::ptr::copy_nonoverlapping(p as *const u8, o.as_mut_ptr(), 32);
    __m256i(o)
}
pub unsafe fn _mm_loadu_si128(p: *const __m128i) -> __m128i {
    let mut o = [0u8; 16];
    std::ptr::copy_nonoverlapping(p as *const u8, o.as_mut_ptr(), 16);
    __m128i(o)
}
pub unsafe fn _mm256_shuffle_epi8(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0u8; 32];
    for lane in 0..2 {
        for i in 0..16 {
            let idx = b.0[lane * 16 + i];
            o[lane * 16 + i] = if idx & 0x80 != 0 { 0 } else { a.0[lane * 16 + (idx & 15) as usize] };
        }
    }
    __m256i(o)
}
pub unsafe fn _mm_shuffle_epi8(a: __m128i, b: __m128i) -> __m128i {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = if b.0[i] & 0x80 != 0 { 0 } else { a.0[(b.0[i] & 15) as usize] };
    }
    __m128i(o)
}
pub unsafe fn _mm256_and_si256(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = a.0[i] & b.0[i];
    }
    __m256i(o)
}
pub unsafe fn _mm256_or_si256(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = a.0[i] | b.0[i];
    }
    __m256i(o)
}
pub unsafe fn _mm_and_si128(a: __m128i, b: __m128i) -> __m128i {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = a.0[i] & b.0[i];
    }
    __m128i(o)
}
pub unsafe fn _mm_set1_epi8(v: i8) -> __m128i {
    __m128i([v as u8; 16])
}
pub unsafe fn _mm_set1_epi16(v: i16) -> __m128i {
    let mut o = [0u8; 16];
    for i in 0..8 {
        o[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    __m128i(o)
}
pub unsafe fn _mm_srli_epi16(a: __m128i, imm: i32) -> __m128i {
    let mut o = [0u8; 16];
    for i in 0..8 {
        let v = u16::from_le_bytes([a.0[2 * i], a.0[2 * i + 1]]) >> imm;
        o[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    __m128i(o)
}
pub unsafe fn _mm256_set_m128i(hi: __m128i, lo: __m128i) -> __m256i {
    let mut o = [0u8; 32];
    o[..16].copy_from_slice(&lo.0);
    o[16..].copy_from_slice(&hi.0);
    __m256i(o)
}
pub unsafe fn _mm256_cmpeq_epi8(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = if a.0[i] == b.0[i] { 0xFF } else { 0 };
    }
    __m256i(o)
}
pub unsafe fn _mm256_sign_epi8(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0u8; 32];
    for i in 0..32 {
        let bv = b.0[i] as i8;
        o[i] = if bv < 0 { (a.0[i] as i8).wrapping_neg() as u8 } else if bv == 0 { 0 } else { a.0[i] };
    }
    __m256i(o)
}
pub unsafe fn _mm256_maddubs_epi16(a: __m256i, b: __m256i) -> __m256i {
    let mut o = [0i16; 16];
    for i in 0..16 {
        let s = a.0[2 * i] as i32 * (b.0[2 * i] as i8) as i32 + a.0[2 * i + 1] as i32 * (b.0[2 * i + 1] as i8) as i32;
        o[i] = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    from_i16s(o)
}
pub unsafe fn _mm256_madd_epi16(a: __m256i, b: __m256i) -> __m256i {
    let (x, y) = (i16s(&a), i16s(&b));
    let mut o = [0i32; 8];
    for i in 0..8 {
        o[i] = x[2 * i] as i32 * y[2 * i] as i32 + x[2 * i + 1] as i32 * y[2 * i + 1] as i32;
    }
    from_i32s(o)
}
pub unsafe fn _mm256_add_epi32(a: __m256i, b: __m256i) -> __m256i {
    let (x, y) = (i32s(&a), i32s(&b));
    let mut o = [0i32; 8];
    for i in 0..8 {
        o[i] = x[i].wrapping_add(y[i]);
    }
    from_i32s(o)
}
pub unsafe fn _mm256_cvtepi32_ps(a: __m256i) -> __m256 {
    let x = i32s(&a);
    let mut o = [0f32; 8];
    for i in 0..8 {
        o[i] = x[i] as f32;
    }
    __m256(o)
}
pub unsafe fn _mm256_fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    let mut o = [0f32; 8];
    for i in 0..8 {
        o[i] = a.0[i].mul_add(b.0[i], c.0[i]);
    }
    __m256(o)
}
pub unsafe fn _mm_cvtsi32_si128(v: i32) -> __m128i {
    let mut o = [0u8; 16];
    o[..4].copy_from_slice(&v.to_le_bytes());
    __m128i(o)
}
pub unsafe fn _mm_cvtph_ps(a: __m128i) -> __m128 {
    let mut o = [0f32; 4];
    for i in 0..4 {
        o[i] = f16_to_f32(u16::from_le_bytes([a.0[2 * i], a.0[2 * i + 1]]));
    }
    __m128(o)
}
pub unsafe fn _mm_cvtss_f32(a: __m128) -> f32 {
    a.0[0]
}
pub unsafe fn _mm256_castps256_ps128(a: __m256) -> __m128 {
    __m128([a.0[0], a.0[1], a.0[2], a.0[3]])
}
pub unsafe fn _mm256_extractf128_ps(a: __m256, imm: i32) -> __m128 {
    let o = (imm as usize & 1) * 4;
    __m128([a.0[o], a.0[o + 1], a.0[o + 2], a.0[o + 3]])
}
pub unsafe fn _mm_add_ps(a: __m128, b: __m128) -> __m128 {
    __m128([a.0[0] + b.0[0], a.0[1] + b.0[1], a.0[2] + b.0[2], a.0[3] + b.0[3]])
}
pub unsafe fn _mm_movehl_ps(a: __m128, b: __m128) -> __m128 {
    __m128([b.0[2], b.0[3], a.0[2], a.0[3]])
}
pub unsafe fn _mm_add_ss(a: __m128, b: __m128) -> __m128 {
    __m128([a.0[0] + b.0[0], a.0[1], a.0[2], a.0[3]])
}
pub unsafe fn _mm_shuffle_ps(a: __m128, b: __m128, imm: i32) -> __m128 {
    let i = imm as usize;
    __m128([a.0[i & 3], a.0[(i >> 2) & 3], b.0[(i >> 4) & 3], b.0[(i >> 6) & 3]])
}
