// pym_attn.cuh - the V4.1 attention path: one shared K=V head of 512 dims (448 plain + 64 rotary tail), 64 query heads, sliding window 128,
// compressed rows (ratio 2 or 1, no overlap, no ape), indexer top 512 plus the decoder candidate pool, attention sink.
// Formulas follow engine/reference/DIFFERENCES.md sections 2 to 8 (V4.1). Code is our own.
//
// KV rows are stored as FP16 holding the already fake-quantised values (storage packing to real fp4/fp8 is a later memory optimisation).
// `qat` = 1 simulates the official quantisers (OFFICIAL profile), qat = 0 skips them (FP32 profile, the right truth for engine tests).
// inv_freq tables are DOUBLE and the angle pos*inv_freq is formed in double and reduced mod 2pi (float32 loses about 0.06 rad at 1M positions).
#pragma once
#include "pym_ops.cuh"

__device__ __forceinline__ void pym_rope_pair(float& x0, float& x1, float pos, double inv_freq, bool inverse) {
  double ang = (double)pos * inv_freq; ang -= 6.283185307179586476925 * rint(ang * 0.15915494309189533577);
  float s, c; sincosf((float)ang, &s, &c);
  float y0 = inverse ? x0 * c + x1 * s : x0 * c - x1 * s;
  float y1 = inverse ? x1 * c - x0 * s : x0 * s + x1 * c;
  x0 = y0; x1 = y1;
}
__device__ __forceinline__ void pym_store_half4(__half* p, const float* v) {
  __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
  ((__half2*)p)[0] = a; ((__half2*)p)[1] = b;
}
// block max over `n` consecutive lanes (n = 2, 4, 8 or 16), butterfly
template <int N> __device__ __forceinline__ float pym_grp_max(float a) {
#pragma unroll
  for (int o = N >> 1; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(PYM_FULL, a, o));
  return a;
}
__device__ __forceinline__ float pym_amax4(const float* v) { return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))); }
// fp8 e4m3 round trip with power of two scale, 4 values per lane, 8 lanes = one block of 32
__device__ __forceinline__ void pym_fp8_b32(float* v) {
  const float am = pym_grp_max<8>(pym_amax4(v));
  const float s = pym_pow2_ceil((float)((double)fmaxf(am, 1e-4f) * (1.0 / 448.0)));
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = pym_fp8e4m3_round(fminf(fmaxf(v[i] / s, -448.f), 448.f)) * s;
}
// fp4 e2m1 round trip, scale rule per format. E8: block 32 (8 lanes), e8m0 scale.  E4: block 16 (4 lanes), e4m3 scale.
template <bool E8> __device__ __forceinline__ void pym_fp4_blk(float* v) {
  float s;
  if (E8) { const float am = pym_grp_max<8>(pym_amax4(v)); s = pym_pow2_ceil((float)((double)fmaxf(am, 6.0f * 1.1754943508222875e-38f) * (1.0 / 6.0))); }
  else    { const float am = pym_grp_max<4>(pym_amax4(v)); s = pym_fp8e4m3_round((float)((double)fmaxf(am, 6.0f * 0.001953125f) / 6.0)); }
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = pym_fp4e2m1_round(fminf(fmaxf(v[i] / s, -6.f), 6.f)) * s;
}

// ---------------------------------------------------------------- queries: rotary on the last 64 of 512 dims only (V4.1 has NO per head q norm). FP16 out.
// q_raw [nt][nh][512] float. One warp per (token, head), block 128 (4 heads).
__global__ void __launch_bounds__(32) pym_k_q_post(const float* __restrict__ q_raw, __half* __restrict__ q_out, const int* __restrict__ pos, const double* __restrict__ inv_freq, int nh) {
  const int lane = threadIdx.x, h = blockIdx.x, t = blockIdx.y; if (h >= nh) return;
  const float* qp = q_raw + ((long long)t * nh + h) * 512 + lane * 16; float v[16];
#pragma unroll
  for (int i = 0; i < 4; i++) { float4 a = ((const float4*)qp)[i]; v[4 * i] = a.x; v[4 * i + 1] = a.y; v[4 * i + 2] = a.z; v[4 * i + 3] = a.w; }
  if (lane >= 28) {
    const float p = (float)pos[t];
#pragma unroll
    for (int j = 0; j < 8; j++) pym_rope_pair(v[2 * j], v[2 * j + 1], p, inv_freq[(lane - 28) * 8 + j], false);
  }
  __half* op = q_out + ((long long)t * nh + h) * 512 + lane * 16;
#pragma unroll
  for (int i = 0; i < 4; i++) pym_store_half4(op + 4 * i, v + 4 * i);
}

// ---------------------------------------------------------------- window key/value row of the new token: RMSNorm(weight, eps 1e-20), rotary on the last 64,
// then (qat) fp8 e4m3 with power of two scale in blocks of 32 over ALL 512 dims. kv_raw [nt][512] float, grid = tokens, block 128.
// row = ring > 0 ? pos % ring : pos - base.
__global__ void __launch_bounds__(128) pym_k_kv_post(const float* __restrict__ kv_raw, const float* __restrict__ nw, __half* __restrict__ cache, const int* __restrict__ pos,
                                                     const double* __restrict__ inv_freq, float eps, int ring, int base, int qat) {
  __shared__ float scratch[32];
  const int t = blockIdx.x, tid = threadIdx.x; const float4 a = ((const float4*)(kv_raw + (long long)t * 512))[tid];
  float v[4] = {a.x, a.y, a.z, a.w};
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss = pym_block_sum(ss, scratch); const float r = rsqrtf(ss * (1.0f / 512.0f) + eps);
  const float4 w = ((const float4*)nw)[tid];
  v[0] *= r * w.x; v[1] *= r * w.y; v[2] *= r * w.z; v[3] *= r * w.w;
  const int p = pos[t];
  if (tid >= 112) { const int j = (tid - 112) * 2; pym_rope_pair(v[0], v[1], (float)p, inv_freq[j], false); pym_rope_pair(v[2], v[3], (float)p, inv_freq[j + 1], false); }
  if (qat) pym_fp8_b32(v);
  const long long row = ring > 0 ? (p % ring) : (p - base);
  pym_store_half4(cache + row * 512 + tid * 4, v);
}

// indexer queries: q_raw [nt][nhi][128] float -> rotary on the last 64 dims, (qat) fp4 e8m0 blocks of 32. NO Hadamard in V4.1. FP16 out. Warp per (token, head).
__global__ void __launch_bounds__(128) pym_k_idx_q_post(const float* __restrict__ q_raw, __half* __restrict__ q_out, const int* __restrict__ pos, const double* __restrict__ inv_freq, int nhi, int qat) {
  const int lane = threadIdx.x & 31, h = blockIdx.x * 4 + (threadIdx.x >> 5), t = blockIdx.y; if (h >= nhi) return;
  const float4 a = ((const float4*)(q_raw + ((long long)t * nhi + h) * 128))[lane]; float v[4] = {a.x, a.y, a.z, a.w};
  if (lane >= 16) { const float p = (float)pos[t]; const int j = (lane - 16) * 2; pym_rope_pair(v[0], v[1], p, inv_freq[j], false); pym_rope_pair(v[2], v[3], p, inv_freq[j + 1], false); }
  if (qat) pym_fp4_blk<true>(v);
  pym_store_half4(q_out + ((long long)t * nhi + h) * 128 + lane * 4, v);
}

// indexer keys: k_raw [n][128] float (= wk(latent)), RMSNorm(weight, eps), rotary on the last 64 at the position of the group's first token (gpos[i]),
// (qat) fp4 e8m0 b32, FP16 out into keys[row0 + i]. One warp per key row, block 32.
__global__ void __launch_bounds__(32) pym_k_idx_k_post(const float* __restrict__ k_raw, const float* __restrict__ nw, const int* __restrict__ gpos, const double* __restrict__ inv_freq,
                                                       __half* __restrict__ keys, int row0, float eps, int qat) {
  const int lane = threadIdx.x, i = blockIdx.x;
  const float4 a = ((const float4*)(k_raw + (long long)i * 128))[lane]; float v[4] = {a.x, a.y, a.z, a.w};
  float ss = pym_warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]); const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float4 w = ((const float4*)nw)[lane]; v[0] *= r * w.x; v[1] *= r * w.y; v[2] *= r * w.z; v[3] *= r * w.w;
  if (lane >= 16) { const float p = (float)gpos[i]; const int j = (lane - 16) * 2; pym_rope_pair(v[0], v[1], p, inv_freq[j], false); pym_rope_pair(v[2], v[3], p, inv_freq[j + 1], false); }
  if (qat) pym_fp4_blk<true>(v);
  pym_store_half4(keys + (long long)(row0 + i) * 128 + lane * 4, v);
}


// ---------------------------------------------------------------- test hook: the three QAT quantisers on plain rows. kind 0 = fp8 e4m3 b32 (pow2 scale), 1 = fp4 e8m0 b32, 2 = fp4 e4m3 b16.
// x, y [rows][width], width a multiple of 32. grid rows, block ceil(width/4 to 32).
__global__ void __launch_bounds__(256) pym_k_fakequant(const float* __restrict__ x, float* __restrict__ y, int kind, int width) {
  const int r = blockIdx.x, tid = threadIdx.x; float v[4] = {0.f, 0.f, 0.f, 0.f}; const bool in = tid * 4 < width;
  if (in) { const float4 a = *(const float4*)(x + (long long)r * width + tid * 4); v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; }
  if (kind == 0) pym_fp8_b32(v); else if (kind == 1) pym_fp4_blk<true>(v); else pym_fp4_blk<false>(v);
  if (in) *(float4*)(y + (long long)r * width + tid * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------- compressor (V4.1): ratio 2 = per channel softmax pooling of 2 tokens, ratio 1 = no pooling.
// No overlap between groups, no absolute position embedding. latent = RMSNorm(weight, eps) of the pooled row (pre rotary, optionally copied to lat_out for the
// indexer key projection), then rotary on the last 64 at the position of the first token of the group, then (qat) fp4 e2m1 with e4m3 scale in blocks of 16.
// Row width is 512, block 128 threads (4 channels each).
__device__ void pym_comp_core(const float* k0, const float* s0, const float* k1, const float* s1, bool pool, const float* nw, float eps, const double* inv_freq, int pos0, int qat,
                              __half* dst, float* lat_out, float* scratch) {
  const int tid = threadIdx.x, c0 = tid * 4; float v[4];
  if (pool) {
    const float4 ka = *(const float4*)(k0 + c0), kb = *(const float4*)(k1 + c0), sa = *(const float4*)(s0 + c0), sb = *(const float4*)(s1 + c0);
    const float kA[4] = {ka.x, ka.y, ka.z, ka.w}, kB[4] = {kb.x, kb.y, kb.z, kb.w}, sA[4] = {sa.x, sa.y, sa.z, sa.w}, sB[4] = {sb.x, sb.y, sb.z, sb.w};
#pragma unroll
    for (int i = 0; i < 4; i++) { const float m = fmaxf(sA[i], sB[i]); const float ea = expf(sA[i] - m), eb = expf(sB[i] - m); v[i] = (ea * kA[i] + eb * kB[i]) / (ea + eb); }
  } else {
    const float4 ka = *(const float4*)(k1 + c0); v[0] = ka.x; v[1] = ka.y; v[2] = ka.z; v[3] = ka.w;
  }
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss = pym_block_sum(ss, scratch); const float rr = rsqrtf(ss * (1.0f / 512.0f) + eps);
  const float4 w = ((const float4*)nw)[tid];
  v[0] *= rr * w.x; v[1] *= rr * w.y; v[2] *= rr * w.z; v[3] *= rr * w.w;
  if (lat_out) *(float4*)(lat_out + c0) = make_float4(v[0], v[1], v[2], v[3]);
  if (c0 >= 448) { const int j = (c0 - 448) >> 1; pym_rope_pair(v[0], v[1], (float)pos0, inv_freq[j], false); pym_rope_pair(v[2], v[3], (float)pos0, inv_freq[j + 1], false); }
  if (qat) pym_fp4_blk<false>(v);
  pym_store_half4(dst + c0, v);
}
// prefill: grid = number of groups emitted by this chunk, block 128. Chunk holds tokens at positions pos_base .. pos_base+nt-1, raw rows kv/sc [nt][512].
// R = 2: group k pairs token (second) with the one before it. If pos_base is odd the first pair uses the pending token in (st_kv, st_sc). out row = (pos_base + i)/2 for the
// second token i. R = 1: one row per token, row = pos_base + i. lat_out (optional) [ngroups][512] float.
__global__ void __launch_bounds__(128) pym_k_comp_prefill(const float* __restrict__ raw_kv, const float* __restrict__ raw_sc, const float* __restrict__ st_kv, const float* __restrict__ st_sc,
                                                           const float* __restrict__ nw, const double* __restrict__ inv_freq, __half* __restrict__ cache_rows, float* __restrict__ lat_out,
                                                           int R, int pos_base, float eps, int qat) {
  __shared__ float scratch[32]; const int k = blockIdx.x;
  float* lo = lat_out ? lat_out + (long long)k * 512 : nullptr;
  if (R == 1) {
    pym_comp_core(nullptr, nullptr, raw_kv + (long long)k * 512, nullptr, false, nw, eps, inv_freq, pos_base + k, qat, cache_rows + (long long)(pos_base + k) * 512, lo, scratch);
  } else {
    const int off = pos_base & 1, i = (off ? 0 : 1) + 2 * k;                       // chunk index of the second token
    const float* pk = i == 0 ? st_kv : raw_kv + (long long)(i - 1) * 512; const float* ps = i == 0 ? st_sc : raw_sc + (long long)(i - 1) * 512;
    pym_comp_core(pk, ps, raw_kv + (long long)i * 512, raw_sc + (long long)i * 512, true, nw, eps, inv_freq, pos_base + i - 1, qat, cache_rows + (long long)((pos_base + i) >> 1) * 512, lo, scratch);
  }
}
// after a chunk: if the last token sits at an even position (first of an unfinished pair) keep it as the pending token. grid 1, block 128.
__global__ void __launch_bounds__(128) pym_k_comp_state_save(const float* __restrict__ raw_kv, const float* __restrict__ raw_sc, float* __restrict__ st_kv, float* __restrict__ st_sc, int nt, int pos_base) {
  if (((pos_base + nt - 1) & 1) != 0) return;
  for (int c = threadIdx.x; c < 512; c += blockDim.x) { st_kv[c] = raw_kv[(long long)(nt - 1) * 512 + c]; st_sc[c] = raw_sc[(long long)(nt - 1) * 512 + c]; }
}
// decode (also small speculative windows): tokens one after the other in ONE block because the pending token changes. grid 1, block 128.
// R = 1 needs no state. The caller snapshots (st_kv, st_sc) before a speculative window (it is 4 KB).
__global__ void __launch_bounds__(128) pym_k_comp_decode(const float* __restrict__ kv_raw, const float* __restrict__ sc_raw, float* __restrict__ st_kv, float* __restrict__ st_sc,
                                                          const float* __restrict__ nw, const double* __restrict__ inv_freq, __half* __restrict__ cache_rows, float* __restrict__ lat_out,
                                                          const int* __restrict__ pos, int nt, int R, float eps, int qat) {
  __shared__ float scratch[32];
  for (int t = 0; t < nt; t++) {
    const int p = pos[t];
    if (R == 1) {
      pym_comp_core(nullptr, nullptr, kv_raw + (long long)t * 512, nullptr, false, nw, eps, inv_freq, p, qat, cache_rows + (long long)p * 512, lat_out ? lat_out + (long long)t * 512 : nullptr, scratch);
    } else if ((p & 1) == 0) {
      for (int c = threadIdx.x; c < 512; c += blockDim.x) { st_kv[c] = kv_raw[(long long)t * 512 + c]; st_sc[c] = sc_raw[(long long)t * 512 + c]; }
    } else {
      pym_comp_core(st_kv, st_sc, kv_raw + (long long)t * 512, sc_raw + (long long)t * 512, true, nw, eps, inv_freq, p - 1, qat, cache_rows + (long long)(p >> 1) * 512,
                    lat_out ? lat_out + (long long)t * 512 : nullptr, scratch);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- indexer scores: score[t][c] = sum_h w[t][h] * relu(q[t][h] . k[c]) for the visible compressed keys c < ncomp[t]
// FP16 tensor cores (m16n8k8 MMA, sm_75 and later), plain loops on older chips. keys [Nc][128] FP16, q [nt][NH][128] FP16, w [nt][NH] float (already scaled by softmax_scale * NH^-0.5).
// grid (ceil(Nc/64), nt), block 128 (4 warps, 16 keys each). Invisible keys get -inf.
__device__ __forceinline__ void pym_mma_f16_m16n8k8(float* c, uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
template <int NH>
__global__ void __launch_bounds__(128) pym_k_idx_scores(const __half* __restrict__ q, const float* __restrict__ w, const __half* __restrict__ keys, const int* __restrict__ ncomp, int Nc, float* __restrict__ scores, long long ld) {
  __shared__ __align__(16) __half sq[NH * 128]; __shared__ float sw[NH];
  const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, kq = lane & 3;
  for (int i = tid; i < NH * 128 / 8; i += 128) ((uint4*)sq)[i] = ((const uint4*)(q + (long long)t * NH * 128))[i];
  if (tid < NH) sw[tid] = w[(long long)t * NH + tid];
  __syncthreads();
  const int nvis = ncomp[t]; const int kbase = blockIdx.x * 64 + warp * 16;
  if (kbase >= nvis && kbase >= 0) { for (int i = lane; i < 16; i += 32) if (kbase + i < Nc) scores[(long long)t * ld + kbase + i] = -INFINITY; return; }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rA = min(kbase + gid, Nc - 1), rB = min(kbase + gid + 8, Nc - 1);
  const uint32_t* kA = (const uint32_t*)(keys + (long long)rA * 128); const uint32_t* kB = (const uint32_t*)(keys + (long long)rB * 128);
  float c[NH / 8][4];
#pragma unroll
  for (int j = 0; j < NH / 8; j++) { c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < 16; ks++) {
    const uint32_t a0 = kA[ks * 4 + kq], a1 = kB[ks * 4 + kq];
#pragma unroll
    for (int j = 0; j < NH / 8; j++) { const uint32_t b0 = ((const uint32_t*)(sq + (j * 8 + gid) * 128))[ks * 4 + kq]; pym_mma_f16_m16n8k8(c[j], a0, a1, b0); }
  }
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int j = 0; j < NH / 8; j++) {
    const float wa = sw[j * 8 + 2 * kq], wb = sw[j * 8 + 2 * kq + 1];
    s0 += fmaxf(c[j][0], 0.f) * wa + fmaxf(c[j][1], 0.f) * wb; s1 += fmaxf(c[j][2], 0.f) * wa + fmaxf(c[j][3], 0.f) * wb;
  }
  s0 += __shfl_xor_sync(PYM_FULL, s0, 1); s0 += __shfl_xor_sync(PYM_FULL, s0, 2); s1 += __shfl_xor_sync(PYM_FULL, s1, 1); s1 += __shfl_xor_sync(PYM_FULL, s1, 2);
  if (kq == 0) {
    const int k0 = kbase + gid, k1 = kbase + gid + 8;
    if (k0 < Nc) scores[(long long)t * ld + k0] = k0 < nvis ? s0 : -INFINITY;
    if (k1 < Nc) scores[(long long)t * ld + k1] = k1 < nvis ? s1 : -INFINITY;
  }
#else
  for (int i = lane; i < 16; i += 32) {
    const int k = kbase + i; if (k >= Nc) continue; float s = 0.f;
    for (int h = 0; h < NH; h++) { float a = 0.f; for (int d = 0; d < 128; d++) a += __half2float(sq[h * 128 + d]) * __half2float(keys[(long long)k * 128 + d]); s += fmaxf(a, 0.f) * sw[h]; }
    scores[(long long)t * ld + k] = k < nvis ? s : -INFINITY;
  }
#endif
}


// ---------------------------------------------------------------- indexer tail kernels: candidate pool (decoder) and the final selection.
// block scores: bs[t][b] = max of scores[t][8b .. 8b+7] over reachable entries, the block that holds the newest reachable position (nvis-1) is pinned to +inf.
// grid (ceil(nblk/256), rows), block 256. unreachable blocks get -inf.
__global__ void __launch_bounds__(256) pym_k_block_max(const float* __restrict__ scores, long long ld, const int* __restrict__ nvis, int Nc, int nblk, float* __restrict__ bs, long long bld) {
  const int t = blockIdx.y, b = blockIdx.x * 256 + threadIdx.x; if (b >= nblk) return;
  const int nv = nvis[t]; float m = -INFINITY;
  for (int i = 0; i < 8; i++) { const int n = b * 8 + i; if (n < Nc && n < nv) m = fmaxf(m, scores[(long long)t * ld + n]); }
  if (nv > 0 && b == (nv - 1) >> 3) m = INFINITY;
  bs[(long long)t * bld + b] = (b * 8 < nv) ? m : -INFINITY;
}
// pool mask: keep only positions inside the chosen blocks (blk [rows][nb] block ids from pym_topk, -1 = unused, bval = their scores, blocks scored -inf are ignored, may be null), others get -inf. In place. grid rows, block 1024, dynamic smem (nblk+31)/32 words.
__global__ void __launch_bounds__(1024) pym_k_pool_mask(float* __restrict__ scores, long long ld, const int* __restrict__ blk, const float* __restrict__ bval, int nb, int Nc, int nblk) {
  unsigned* bits = (unsigned*)pym_smem; const int t = blockIdx.x, nw = (nblk + 31) >> 5;
  for (int i = threadIdx.x; i < nw; i += blockDim.x) bits[i] = 0u;
  __syncthreads();
  for (int i = threadIdx.x; i < nb; i += blockDim.x) { const int b = blk[(long long)t * nb + i]; if (b >= 0 && b < nblk && (!bval || bval[(long long)t * nb + i] > -INFINITY)) atomicOr(&bits[b >> 5], 1u << (b & 31)); }
  __syncthreads();
  for (int n = threadIdx.x; n < Nc; n += blockDim.x) { const int b = n >> 3; if (!((bits[b >> 5] >> (b & 31)) & 1u)) scores[(long long)t * ld + n] = -INFINITY; }
}
// final selection tail: idx [rows][ld] from pym_topk (k entries, any order) -> sorted by position ascending, positions >= nvis[t] become -1 (and sit at the end),
// the others get + offset. k <= 1024. grid rows, block 512. In place.
__global__ void __launch_bounds__(512) pym_k_sort_pos(int* __restrict__ idx, int ld, int k, const int* __restrict__ nvis, int offset) {
  __shared__ int s[1024]; const int t = blockIdx.x, nv = nvis[t]; int* io = idx + (long long)t * ld;
  int P = 1; while (P < k) P <<= 1;
  for (int i = threadIdx.x; i < P; i += blockDim.x) { int v = i < k ? io[i] : 0x7fffffff; if (v < 0 || v >= nv) v = 0x7fffffff; s[i] = v; }
  __syncthreads();
  for (int kk = 2; kk <= P; kk <<= 1) for (int j = kk >> 1; j > 0; j >>= 1) {
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
      const int l = i ^ j;
      if (l > i) { const bool up = (i & kk) == 0; const int a = s[i], b = s[l]; if ((a > b) == up) { s[i] = b; s[l] = a; } }
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) io[i] = s[i] == 0x7fffffff ? -1 : s[i] + offset;
}

// ---------------------------------------------------------------- attention: flash-decoding style split over the keys, one warp per query head
struct PymAttn {
  const __half* q;                    // [nt][nh][512], already scaled? no: scale is applied here
  const __half* kv_win;               // window rows (ring or linear, see ring/win_base)
  const __half* kv_cmp;               // compressed rows
  const int* pos;                     // [nt] absolute position of each query token
  const int* cidx; int cidx_ld;       // compressed row ids per token (-1 = invalid), or null for "all visible rows"
  int ncidx;                          // length of one cidx row (e.g. 512)
  int ratio, ncomp_max;               // range mode: visible compressed rows = min((pos+1)/ratio, ncomp_max)  (ratio 0 = layer has no compressed part)
  int ring, win_base, window;         // ring>0: window key at position p' lives in row p' % ring, else row p' - win_base
  const float* sink;                  // [nh] attention sink logit
  float scale;                        // softmax scale 512^-0.5
  int nh, nsplit;
  float* part_acc;                    // [nt][nh][nsplit][512]
  float* part_ml;                     // [nt][nh][nsplit][2]
};
__device__ __forceinline__ int pym_attn_total_keys(const PymAttn& a, int pos, int& nwin, int& ncmp) {
  nwin = min(pos + 1, a.window);
  if (a.ratio <= 0) ncmp = 0; else if (a.cidx) ncmp = a.ncidx; else ncmp = min((pos + 1) / a.ratio, a.ncomp_max);
  return nwin + ncmp;
}
template <int NW>
__global__ void __launch_bounds__(NW * 32) pym_k_attn_split_t(PymAttn a) {
  __shared__ __align__(16) __half tile[16][512];
  const int t = blockIdx.z, hg = blockIdx.y, sp = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = hg * NW + warp;
  const int pos = a.pos[t]; int nwin, ncmp; const int J = pym_attn_total_keys(a, pos, nwin, ncmp);
  int chunk = (J + a.nsplit - 1) / a.nsplit; chunk = (chunk + 15) & ~15;
  const int j0 = sp * chunk, j1 = min(J, j0 + chunk);
  float qf[8][2], acc[8][2];
  if (h < a.nh) {
    const __half2* qp = (const __half2*)(a.q + ((long long)t * a.nh + h) * 512);
#pragma unroll
    for (int i = 0; i < 8; i++) { float2 f = __half22float2(qp[lane + 32 * i]); qf[i][0] = f.x * a.scale; qf[i][1] = f.y * a.scale; acc[i][0] = 0.f; acc[i][1] = 0.f; }
  }
  float m = -INFINITY, l = 0.f;
  __shared__ const __half* rowp[16];      // (a register prefetch pipeline was tried and was slower on the T4
  for (int jb = j0; jb < j1; jb += 16) {
    if (threadIdx.x < 16) {
      const int j = jb + threadIdx.x; const __half* p = nullptr;
      if (j < j1) {
        if (j < nwin) { const int pp = pos - nwin + 1 + j; const long long row = a.ring > 0 ? (pp % a.ring) : (pp - a.win_base); p = a.kv_win + row * 512; }
        else { const int jc = j - nwin; int id = a.cidx ? a.cidx[(long long)t * a.cidx_ld + jc] : jc; if (id >= 0) p = a.kv_cmp + (long long)id * 512; }
      }
      rowp[threadIdx.x] = p;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * 64; i += NW * 32) { const int r = i >> 6, c = i & 63; const __half* p = rowp[r]; if (p) ((uint4*)tile[r])[c] = ((const uint4*)p)[c]; }
    __syncthreads();
    if (h < a.nh) {
      // 4 keys at a time: four independent dot products and warp sums overlap, one softmax rescale per group (keys with no row count as -inf)
      for (int r0 = 0; r0 < 16; r0 += 4) {
        if (rowp[r0] == nullptr && rowp[r0 + 1] == nullptr && rowp[r0 + 2] == nullptr && rowp[r0 + 3] == nullptr) continue;     // uniform over the block
        float2 kk[4][8]; float sc4[4];
#pragma unroll
        for (int q4 = 0; q4 < 4; q4++) {
          const bool ok = rowp[r0 + q4] != nullptr; const __half2* kr = (const __half2*)tile[r0 + q4]; float s = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) { kk[q4][i] = ok ? __half22float2(kr[lane + 32 * i]) : make_float2(0.f, 0.f); s += qf[i][0] * kk[q4][i].x + qf[i][1] * kk[q4][i].y; }
          sc4[q4] = s;
        }
#pragma unroll
        for (int q4 = 0; q4 < 4; q4++) sc4[q4] = pym_warp_sum(sc4[q4]);
        float mn = m;
#pragma unroll
        for (int q4 = 0; q4 < 4; q4++) if (rowp[r0 + q4] != nullptr) mn = fmaxf(mn, sc4[q4]);
        const float corr = expf(m - mn); float pr[4], lsum = 0.f;
#pragma unroll
        for (int q4 = 0; q4 < 4; q4++) { pr[q4] = rowp[r0 + q4] != nullptr ? expf(sc4[q4] - mn) : 0.f; lsum += pr[q4]; }
        l = l * corr + lsum;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float ax = acc[i][0] * corr, ay = acc[i][1] * corr;
#pragma unroll
          for (int q4 = 0; q4 < 4; q4++) { ax += pr[q4] * kk[q4][i].x; ay += pr[q4] * kk[q4][i].y; }
          acc[i][0] = ax; acc[i][1] = ay;
        }
        m = mn;
      }
    }
    __syncthreads();
  }
  if (h < a.nh) {
    float2* op = (float2*)(a.part_acc + (((long long)t * a.nh + h) * a.nsplit + sp) * 512);
#pragma unroll
    for (int i = 0; i < 8; i++) op[lane + 32 * i] = make_float2(acc[i][0], acc[i][1]);
    if (lane == 0) { float* ml = a.part_ml + (((long long)t * a.nh + h) * a.nsplit + sp) * 2; ml[0] = m; ml[1] = l; }
  }
}

// sm_80+ FP16 Tensor Core attention (m16n8k16 with FP32 accumulation): 16 heads/block, 8 warps (64 dims/warp), 16 keys/tile.
__device__ __forceinline__ void pym_mma_f16_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__global__ void __launch_bounds__(256, 2) pym_k_attn_split_tc(PymAttn a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ __align__(16) __half tile[16][520];
  __shared__ float s_part[8][16][17];
  __shared__ __align__(16) __half s_P[16][18];
  __shared__ float s_m[16], s_l[16], s_corr[16];
  __shared__ const __half* rowp[16];

  const int t = blockIdx.z, h_base = blockIdx.y * 16, sp = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3;
  const int d0 = warp * 64;
  const int pos = a.pos[t];
  int nwin, ncmp;
  const int J = pym_attn_total_keys(a, pos, nwin, ncmp);
  int chunk = (J + a.nsplit - 1) / a.nsplit;
  chunk = (chunk + 15) & ~15;
  const int j0 = sp * chunk, j1 = min(J, j0 + chunk);

  if (tid < 16) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }

  uint32_t q_b0[2][4], q_b1[2][4];
#pragma unroll
  for (int hg2 = 0; hg2 < 2; hg2++) {
    const __half* qp = a.q + ((long long)t * a.nh + h_base + hg2 * 8 + gid) * 512 + d0;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      q_b0[hg2][ks] = *(const uint32_t*)(qp + ks * 16 + tg * 2);
      q_b1[hg2][ks] = *(const uint32_t*)(qp + ks * 16 + tg * 2 + 8);
    }
  }

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; nt++) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  __syncthreads();

  for (int jb = j0; jb < j1; jb += 16) {
    if (tid < 16) {
      const int j = jb + tid;
      const __half* p = nullptr;
      if (j < j1) {
        if (j < nwin) {
          const int pp = pos - nwin + 1 + j;
          const long long row = a.ring > 0 ? (pp % a.ring) : (pp - a.win_base);
          p = a.kv_win + row * 512;
        } else {
          const int jc = j - nwin;
          const int id = a.cidx ? a.cidx[(long long)t * a.cidx_ld + jc] : jc;
          if (id >= 0) p = a.kv_cmp + (long long)id * 512;
        }
      }
      rowp[tid] = p;
    }
    __syncthreads();

    for (int i = tid; i < 16 * 64; i += 256) {
      const int r = i >> 6, c = i & 63;
      const __half* p = rowp[r];
      ((uint4*)tile[r])[c] = p ? ((const uint4*)p)[c] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // QK^T: A = K[16 keys x 64 dims], B^T = Q[16 heads x 64 dims]
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      const int dk = d0 + ks * 16;
      const uint32_t a0 = *(const uint32_t*)(&tile[gid    ][dk + tg * 2]);
      const uint32_t a1 = *(const uint32_t*)(&tile[gid + 8][dk + tg * 2]);
      const uint32_t a2 = *(const uint32_t*)(&tile[gid    ][dk + tg * 2 + 8]);
      const uint32_t a3 = *(const uint32_t*)(&tile[gid + 8][dk + tg * 2 + 8]);
      pym_mma_f16_m16n8k16(c0, a0, a1, a2, a3, q_b0[0][ks], q_b1[0][ks]);
      pym_mma_f16_m16n8k16(c1, a0, a1, a2, a3, q_b0[1][ks], q_b1[1][ks]);
    }
    s_part[warp][gid    ][tg * 2    ] = c0[0];
    s_part[warp][gid    ][tg * 2 + 1] = c0[1];
    s_part[warp][gid + 8][tg * 2    ] = c0[2];
    s_part[warp][gid + 8][tg * 2 + 1] = c0[3];
    s_part[warp][gid    ][8 + tg * 2    ] = c1[0];
    s_part[warp][gid    ][8 + tg * 2 + 1] = c1[1];
    s_part[warp][gid + 8][8 + tg * 2    ] = c1[2];
    s_part[warp][gid + 8][8 + tg * 2 + 1] = c1[3];
    __syncthreads();

    // Online softmax: 16 half-warps (sh = head 0..15, sk = key 0..15)
    {
      const int sh = tid >> 4, sk = tid & 15;
      const bool ok = (rowp[sk] != nullptr);
      float s = -INFINITY;
      if (ok) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) sum += s_part[w][sk][sh];
        s = sum * a.scale;
      }
      float tile_max = s;
      tile_max = fmaxf(tile_max, __shfl_xor_sync(PYM_FULL, tile_max, 8));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(PYM_FULL, tile_max, 4));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(PYM_FULL, tile_max, 2));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(PYM_FULL, tile_max, 1));
      const float m_old = s_m[sh];
      const float mn = fmaxf(m_old, tile_max);
      const float corr = (m_old > -INFINITY && mn > -INFINITY) ? expf(m_old - mn) : 0.f;
      const float p = (ok && mn > -INFINITY) ? expf(s - mn) : 0.f;
      float lsum = p;
      lsum += __shfl_xor_sync(PYM_FULL, lsum, 8);
      lsum += __shfl_xor_sync(PYM_FULL, lsum, 4);
      lsum += __shfl_xor_sync(PYM_FULL, lsum, 2);
      lsum += __shfl_xor_sync(PYM_FULL, lsum, 1);
      s_P[sh][sk] = __float2half_rn(p);
      if (sk == 0) {
        s_corr[sh] = corr;
        s_m[sh] = mn;
        s_l[sh] = s_l[sh] * corr + lsum;
      }
    }
    __syncthreads();

    // PV: A = P[16 heads x 16 keys], B = V[16 keys x 64 dims]
    const float corr0 = s_corr[gid], corr1 = s_corr[gid + 8];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      acc[nt][0] *= corr0; acc[nt][1] *= corr0;
      acc[nt][2] *= corr1; acc[nt][3] *= corr1;
    }
    const uint32_t pa0 = *(const uint32_t*)(&s_P[gid    ][tg * 2]);
    const uint32_t pa1 = *(const uint32_t*)(&s_P[gid + 8][tg * 2]);
    const uint32_t pa2 = *(const uint32_t*)(&s_P[gid    ][tg * 2 + 8]);
    const uint32_t pa3 = *(const uint32_t*)(&s_P[gid + 8][tg * 2 + 8]);
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int d_col = d0 + nt * 8 + gid;
      const uint32_t v0 = (uint32_t)__half_as_ushort(tile[tg * 2    ][d_col]);
      const uint32_t v1 = (uint32_t)__half_as_ushort(tile[tg * 2 + 1][d_col]);
      const uint32_t v2 = (uint32_t)__half_as_ushort(tile[tg * 2 + 8][d_col]);
      const uint32_t v3 = (uint32_t)__half_as_ushort(tile[tg * 2 + 9][d_col]);
      const uint32_t b0 = v0 | (v1 << 16);
      const uint32_t b1 = v2 | (v3 << 16);
      pym_mma_f16_m16n8k16(acc[nt], pa0, pa1, pa2, pa3, b0, b1);
    }
    __syncthreads();
  }

  float* op0 = a.part_acc + (((long long)t * a.nh + h_base + gid    ) * a.nsplit + sp) * 512 + d0;
  float* op1 = a.part_acc + (((long long)t * a.nh + h_base + gid + 8) * a.nsplit + sp) * 512 + d0;
#pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    *(float2*)(op0 + nt * 8 + tg * 2) = make_float2(acc[nt][0], acc[nt][1]);
    *(float2*)(op1 + nt * 8 + tg * 2) = make_float2(acc[nt][2], acc[nt][3]);
  }
  if (tid < 16) {
    float* ml = a.part_ml + (((long long)t * a.nh + h_base + tid) * a.nsplit + sp) * 2;
    ml[0] = s_m[tid];
    ml[1] = s_l[tid];
  }
#endif
}

// merge the splits, add the sink to the denominator, undo the rope on the last 64 dims, optionally quantise to int8 per 32 for the wo_a matvec.
// grid (nh, nt), block 128 (4 dims per thread). out_f [nt][nh*512] float (may be null), q8/d8 may be null.
__global__ void __launch_bounds__(64) pym_k_attn_merge(const float* __restrict__ part_acc, const float* __restrict__ part_ml, const float* __restrict__ sink, const int* __restrict__ pos,
                                                       const double* __restrict__ inv_freq, float* __restrict__ out_f, int8_t* __restrict__ q8, float* __restrict__ d8, int nh, int nsplit, int hpg, int gm_out) {
  const int h = blockIdx.x >> 1, half = blockIdx.x & 1, t = blockIdx.y, tid = half * 64 + threadIdx.x;
  const float* ml = part_ml + ((long long)t * nh + h) * nsplit * 2;
  float M = -INFINITY; for (int s = 0; s < nsplit; s++) M = fmaxf(M, ml[2 * s]);
  float L = 0.f; for (int s = 0; s < nsplit; s++) if (ml[2 * s] > -INFINITY) L += ml[2 * s + 1] * expf(ml[2 * s] - M);
  L += expf(sink[h] - M);
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < nsplit; s++) {
    if (!(ml[2 * s] > -INFINITY)) continue;
    const float wgt = expf(ml[2 * s] - M); const float4 a = ((const float4*)(part_acc + (((long long)t * nh + h) * nsplit + s) * 512))[tid];
    o[0] += wgt * a.x; o[1] += wgt * a.y; o[2] += wgt * a.z; o[3] += wgt * a.w;
  }
  const float inv = 1.0f / L; o[0] *= inv; o[1] *= inv; o[2] *= inv; o[3] *= inv;
  if (tid >= 112) { const float p = (float)pos[t]; const int j = (tid - 112) * 2; pym_rope_pair(o[0], o[1], p, inv_freq[j], true); pym_rope_pair(o[2], o[3], p, inv_freq[j + 1], true); }
  const long long base = (long long)t * nh * 512 + (long long)h * 512 + tid * 4;
  const long long ob = (gm_out && hpg > 0) ? ((long long)(h / hpg) * gridDim.y + t) * hpg * 512 + (long long)(h % hpg) * 512 + tid * 4 : base;
  if (out_f) *(float4*)(out_f + ob) = make_float4(o[0], o[1], o[2], o[3]);
  if (q8) {
    float am = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(PYM_FULL, am, s));          // 8 threads = 32 values
    const float id = am > 0.f ? 127.0f / am : 0.f;
    int pk = (int)(uint8_t)(int8_t)__float2int_rn(o[0] * id) | ((int)(uint8_t)(int8_t)__float2int_rn(o[1] * id) << 8) | ((int)(uint8_t)(int8_t)__float2int_rn(o[2] * id) << 16) | ((int)(uint8_t)(int8_t)__float2int_rn(o[3] * id) << 24);
    // hpg > 0: group major layout [group][token][hpg*512] so the grouped wo_a matvec reads each group with token stride K = hpg*512
    const long long qb = hpg > 0 ? ((long long)(h / hpg) * gridDim.y + t) * hpg * 512 + (long long)(h % hpg) * 512 + tid * 4 : base;
    *(int*)(q8 + qb) = pk;
    if ((tid & 7) == 0) d8[hpg > 0 ? ((long long)(h / hpg) * gridDim.y + t) * hpg * 16 + (long long)(h % hpg) * 16 + (tid >> 3) : (long long)t * nh * 16 + (long long)h * 16 + (tid >> 3)] = am / 127.0f;
  }
}
