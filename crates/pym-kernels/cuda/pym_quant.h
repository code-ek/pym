// pym_quant.h - the quantisation formats of our model: block geometry and the "unit decoder".
//
// A UNIT is 8 weights of one row that share one scale. decode8 turns a unit into two packed int8x4 words (so that
// dp4a and the int8 tensor core path can consume them directly) plus a float scale:  real weight = sc * w - mn.
// The words do not have to be 8 consecutive weights: ao0/ao1 give the position (inside the block) of the first weight
// of word0/word1, so IQ4_NL and MXFP4 can hand out their low/high nibble halves without any shuffling.
// Block layouts are the public GGUF/ggml ones (ggml-common.h, MIT). Decoding is rewritten here from the layout rules.
#pragma once
#include "pym_compat.h"
#include "pym_tables.h"

enum PymQ {                 // the numbers equal the GGUF tensor type ids on purpose
  PQ_F32 = 0, PQ_F16 = 1, PQ_Q8_0 = 8, PQ_Q2_K = 10, PQ_Q6_K = 14, PQ_IQ2_XXS = 16, PQ_IQ2_XS = 17, PQ_IQ3_XXS = 18,
  PQ_IQ4_NL = 20, PQ_IQ3_S = 21, PQ_IQ2_S = 22, PQ_BF16 = 30, PQ_MXFP4 = 39,
  PQ_Q8_0_SOA = 200         // our own repack of Q8_0: all int8 blocks first, then all half scales (aligned 16 byte loads)
};

template <int F> struct PQ;
#define PYM_DEF_Q(id, bk, bb) template <> struct PQ<id> { static constexpr int BK = bk, BB = bb, UPB = bk / 8; };
PYM_DEF_Q(PQ_Q8_0, 32, 34)
PYM_DEF_Q(PQ_Q8_0_SOA, 32, 34)
PYM_DEF_Q(PQ_Q2_K, 256, 84)
PYM_DEF_Q(PQ_Q6_K, 256, 210)
PYM_DEF_Q(PQ_IQ2_XXS, 256, 66)
PYM_DEF_Q(PQ_IQ2_XS, 256, 74)
PYM_DEF_Q(PQ_IQ2_S, 256, 82)
PYM_DEF_Q(PQ_IQ3_XXS, 256, 98)
PYM_DEF_Q(PQ_IQ3_S, 256, 110)
PYM_DEF_Q(PQ_IQ4_NL, 32, 18)
PYM_DEF_Q(PQ_MXFP4, 32, 17)

static inline int pym_q_block_k(int f) {
  switch (f) { case PQ_Q8_0: case PQ_Q8_0_SOA: case PQ_IQ4_NL: case PQ_MXFP4: return 32; case PQ_F32: case PQ_F16: case PQ_BF16: return 1; default: return 256; }
}
static inline int pym_q_block_bytes(int f) {
  switch (f) { case PQ_Q8_0: case PQ_Q8_0_SOA: return 34; case PQ_Q2_K: return 84; case PQ_Q6_K: return 210; case PQ_IQ2_XXS: return 66; case PQ_IQ2_XS: return 74;
    case PQ_IQ2_S: return 82; case PQ_IQ3_XXS: return 98; case PQ_IQ3_S: return 110; case PQ_IQ4_NL: return 18; case PQ_MXFP4: return 17;
    case PQ_F32: return 4; case PQ_F16: case PQ_BF16: return 2; default: return 0; }
}
static inline long long pym_row_bytes(int f, int K) { return (long long)(K / pym_q_block_k(f)) * pym_q_block_bytes(f); }

// lookup tables used by the decoders (pointers so a kernel can point them at shared memory copies)
struct PymTbl {
  const uint64_t* g2xxs; const uint64_t* g2xs; const uint64_t* g2s; const uint32_t* g3xxs; const uint32_t* g3s;
  uint32_t t_iq4nl[4]; uint32_t t_fp4[4];
};
#ifndef __CUDACC__
static inline PymTbl pym_host_tables() {
  PymTbl t;
  t.g2xxs = pym_iq2xxs_grid; t.g2xs = pym_iq2xs_grid; t.g2s = pym_iq2s_grid; t.g3xxs = pym_iq3xxs_grid; t.g3s = pym_iq3s_grid;
  memcpy(t.t_iq4nl, pym_kvalues_iq4nl, 16); memcpy(t.t_fp4, pym_kvalues_fp4, 16);
  return t;
}
#endif

struct PymU8 { int w0, w1, ao0, ao1; float sc, mn; };

// ---------------------------------------------------------------- small helpers
PYM_HD uint32_t pym_ksigns(uint32_t i7) { return i7 | ((uint32_t)(pym_popc(i7) & 1) << 7); }      // 7 stored bits + even parity bit
PYM_HD uint32_t pym_signmask4(uint32_t b4) { return ((((b4 & 15u) * 0x00204081u) & 0x01010101u) * 0xffu); }   // bit k -> byte k = 0xff
PYM_HD uint32_t pym_negate4(uint32_t w, uint32_t m) { return pym_vsub4(w ^ m, m); }                          // per byte: m==0xff ? -w : w
PYM_HD float pym_e8m0_half(uint32_t e) {
  uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1u) << 23); float r;
#if defined(__CUDA_ARCH__)
  r = __uint_as_float(bits);
#else
  memcpy(&r, &bits, 4);
#endif
  return r;
}
// 16 entry int8 table lookup for 8 nibbles at once. w holds 4 bytes of packed nibbles. lo[k] = T[low nibble of byte k], hi[k] = T[high nibble of byte k].
PYM_HD void pym_lut16x8(uint32_t w, const uint32_t* t, uint32_t& lo, uint32_t& hi) {
  uint32_t s0 = w & 0x7777u, c0 = 0x3210u | ((w & 0x8888u) >> 1);
  uint32_t r0 = pym_byte_perm(pym_byte_perm(t[0], t[1], s0), pym_byte_perm(t[2], t[3], s0), c0);
  uint32_t v = w >> 16, s1 = v & 0x7777u, c1 = 0x3210u | ((v & 0x8888u) >> 1);
  uint32_t r1 = pym_byte_perm(pym_byte_perm(t[0], t[1], s1), pym_byte_perm(t[2], t[3], s1), c1);
  lo = pym_byte_perm(r0, r1, 0x6420u);
  hi = pym_byte_perm(r0, r1, 0x7531u);
}

// ---------------------------------------------------------------- unit offsets inside a block (format and u only, no data needed)
template <int F> PYM_HD void pym_unit_off(int u, int& ao0, int& ao1) {
  if (F == PQ_IQ4_NL || F == PQ_MXFP4) { ao0 = 4 * u; ao1 = 16 + 4 * u; }
  else { ao0 = 8 * u; ao1 = 8 * u + 4; }
}

// ---------------------------------------------------------------- decode8
// blk: start of the block of the row (for Q8_0_SOA: start of its 32 int8 values), aux: Q8_0_SOA only, points to the half scale of the block.
template <int F> PYM_HD void pym_decode8(const uint8_t* blk, const uint8_t* aux, int u, const PymTbl& T, PymU8& o) {
  pym_unit_off<F>(u, o.ao0, o.ao1);
  o.mn = 0.f;
  if (F == PQ_Q8_0) {
    o.sc = pym_h2f((uint16_t)pym_ld16(blk));
    o.w0 = (int)pym_ld32_2(blk + 2 + 8 * u); o.w1 = (int)pym_ld32_2(blk + 6 + 8 * u);
  } else if (F == PQ_Q8_0_SOA) {
    o.sc = pym_h2f((uint16_t)pym_ld16(aux));
    uint64_t v = pym_ld64_8(blk + 8 * u);
    o.w0 = (int)(uint32_t)v; o.w1 = (int)(uint32_t)(v >> 32);
  } else if (F == PQ_Q2_K) {
    int n = u >> 4, j = (u >> 2) & 3, half = (u >> 1) & 1, l0 = (u & 1) * 8;
    const uint8_t* q = blk + 16 + 32 * n + 16 * half + l0;
    uint32_t sb = blk[8 * n + 2 * j + half];
    float d = pym_h2f((uint16_t)pym_ld16(blk + 80)), dm = pym_h2f((uint16_t)pym_ld16(blk + 82));
    o.sc = d * (float)(sb & 15u); o.mn = dm * (float)(sb >> 4);
    int sh = 2 * j;
    o.w0 = (int)((pym_ld32_4(q) >> sh) & 0x03030303u); o.w1 = (int)((pym_ld32_4(q + 4) >> sh) & 0x03030303u);
  } else if (F == PQ_Q6_K) {
    int n = u >> 4, r = (u & 15) * 8, qd = r >> 5, l0 = r & 31;
    const uint8_t* ql = blk + 64 * n + 32 * (qd & 1) + l0;
    const uint8_t* qh = blk + 128 + 32 * n + l0;
    int sl = (qd >> 1) * 4, sh = qd * 2;
    float d = pym_h2f((uint16_t)pym_ld16(blk + 208));
    o.sc = d * (float)(int8_t)blk[192 + 8 * n + (l0 >> 4) + 2 * qd];
    uint32_t a0 = pym_ld32_2(ql), a1 = pym_ld32_2(ql + 4), h0 = pym_ld32_2(qh), h1 = pym_ld32_2(qh + 4);
    o.w0 = (int)pym_vsub4(((a0 >> sl) & 0x0f0f0f0fu) | (((h0 >> sh) & 0x03030303u) << 4), 0x20202020u);
    o.w1 = (int)pym_vsub4(((a1 >> sl) & 0x0f0f0f0fu) | (((h1 >> sh) & 0x03030303u) << 4), 0x20202020u);
  } else if (F == PQ_IQ4_NL) {
    o.sc = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t lo, hi; pym_lut16x8(pym_ld32_2(blk + 2 + 4 * u), T.t_iq4nl, lo, hi); o.w0 = (int)lo; o.w1 = (int)hi;
  } else if (F == PQ_MXFP4) {
    o.sc = pym_e8m0_half(blk[0]);
    uint32_t lo, hi; pym_lut16x8(pym_ld32_1(blk + 1 + 4 * u), T.t_fp4, lo, hi); o.w0 = (int)lo; o.w1 = (int)hi;
  } else if (F == PQ_IQ2_XXS) {
    int ib = u >> 2, l = u & 3;
    float d = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t a0 = pym_ld32_2(blk + 2 + 8 * ib), a1 = pym_ld32_2(blk + 6 + 8 * ib);
    o.sc = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
    uint64_t g = T.g2xxs[(a0 >> (8 * l)) & 255u];
    uint32_t sg = pym_ksigns((a1 >> (7 * l)) & 127u);
    o.w0 = (int)pym_negate4((uint32_t)g, pym_signmask4(sg)); o.w1 = (int)pym_negate4((uint32_t)(g >> 32), pym_signmask4(sg >> 4));
  } else if (F == PQ_IQ2_XS) {
    int ib = u >> 2, l = u & 3;
    float d = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t q = pym_ld16(blk + 2 + 8 * ib + 2 * l);
    uint32_t sb = blk[66 + ib];
    o.sc = d * (0.5f + (float)((sb >> (4 * (l >> 1))) & 15u)) * 0.25f;
    uint64_t g = T.g2xs[q & 511u];
    uint32_t sg = pym_ksigns(q >> 9);
    o.w0 = (int)pym_negate4((uint32_t)g, pym_signmask4(sg)); o.w1 = (int)pym_negate4((uint32_t)(g >> 32), pym_signmask4(sg >> 4));
  } else if (F == PQ_IQ2_S) {
    int ib = u >> 2, l = u & 3;
    float d = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t qa = pym_ld32_2(blk + 2 + 4 * ib), sa = pym_ld32_2(blk + 34 + 4 * ib);
    uint32_t qh = blk[66 + ib], sb = blk[74 + ib];
    o.sc = d * (0.5f + (float)((sb >> (4 * (l >> 1))) & 15u)) * 0.25f;
    uint64_t g = T.g2s[((qa >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u)];
    uint32_t sg = (sa >> (8 * l)) & 255u;
    o.w0 = (int)pym_negate4((uint32_t)g, pym_signmask4(sg)); o.w1 = (int)pym_negate4((uint32_t)(g >> 32), pym_signmask4(sg >> 4));
  } else if (F == PQ_IQ3_XXS) {
    int ib = u >> 2, l = u & 3;
    float d = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t v = pym_ld16(blk + 2 + 8 * ib + 2 * l);
    uint32_t a = pym_ld32_2(blk + 66 + 4 * ib);
    o.sc = d * (0.5f + (float)(a >> 28)) * 0.5f;
    uint32_t sg = pym_ksigns((a >> (7 * l)) & 127u);
    o.w0 = (int)pym_negate4(T.g3xxs[v & 255u], pym_signmask4(sg)); o.w1 = (int)pym_negate4(T.g3xxs[v >> 8], pym_signmask4(sg >> 4));
  } else if (F == PQ_IQ3_S) {
    int ib = u >> 2, l = u & 3;
    float d = pym_h2f((uint16_t)pym_ld16(blk));
    uint32_t v = pym_ld16(blk + 2 + 8 * ib + 2 * l);
    uint32_t qh = blk[66 + ib], sg = blk[74 + 4 * ib + l], sb = blk[106 + (ib >> 1)];
    o.sc = d * (float)(1 + 2 * (int)((sb >> (4 * (ib & 1))) & 15u));
    uint32_t i1 = (v & 255u) | ((qh << (8 - 2 * l)) & 256u), i2 = (v >> 8) | ((qh << (7 - 2 * l)) & 256u);
    o.w0 = (int)pym_negate4(T.g3s[i1], pym_signmask4(sg)); o.w1 = (int)pym_negate4(T.g3s[i2], pym_signmask4(sg >> 4));
  } else {
    o.sc = 0.f; o.w0 = o.w1 = 0;
  }
}

// weight of the unit's word as a float: sc * w - mn
PYM_HD float pym_unit_val(const PymU8& o, int word, int i) {
  int w = word ? o.w1 : o.w0; int v = (int)(int8_t)((w >> (8 * i)) & 0xff);
  return o.sc * (float)v - o.mn;
}

// ---------------------------------------------------------------- activation quantisation (int8, one float scale per 32 values)
// q = rint(x * (127/amax)), d = amax/127. The same arithmetic is used by the GPU kernel, the CPU reference and the numpy reference.
PYM_HD void pym_act_quant_block32(const float* x, int8_t* q, float* d) {
  float amax = 0.f;
  for (int i = 0; i < 32; i++) { float a = x[i] < 0 ? -x[i] : x[i]; amax = a > amax ? a : amax; }
  float id = amax > 0.f ? 127.0f / amax : 0.f;
  for (int i = 0; i < 32; i++) q[i] = (int8_t)(int)rintf(x[i] * id);
  *d = amax / 127.0f;
}
