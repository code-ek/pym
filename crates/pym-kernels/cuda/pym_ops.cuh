// pym_ops.cuh - the small fused operations that sit between the big matrix kernels:
// RMSNorm (+int8 quantise), embedding, hyper-connection (HC) mixes / sinkhorn / pre / post / head, MoE routing, MoE combine,
// radix top-k, sampling, host-memory pull copy. Every kernel documents which launches it replaces. Math follows the official
// DeepSeek-V4 inference/model.py (read for the maths, code rewritten).
#pragma once
#include "pym_mv.cuh"

// ---------------------------------------------------------------- RMSNorm, optional weight, optional float and/or int8 output
// grid = tokens, dynamic shared memory = (n + 32) floats.  y may be null, q/d may be null.
__global__ void __launch_bounds__(256) pym_k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int8_t* __restrict__ q, float* __restrict__ d,
                                                     int n, float eps, long long x_ts, long long y_ts) {
  float* sy = (float*)pym_smem; float* scratch = sy + n;
  const int t = blockIdx.x; const float* xt = x + (long long)t * x_ts;
  float* yt = y ? (y + (long long)t * y_ts) : nullptr;
  const bool use_f4 = ((n & 3) == 0) && (((uintptr_t)xt & 15u) == 0) && (!w || (((uintptr_t)w & 15u) == 0)) && (!yt || (((uintptr_t)yt & 15u) == 0));
  float ss = 0.f;
  if (use_f4) {
    const int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xt);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      float4 v = x4[i];
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = pym_block_sum(ss, scratch);
    const float r = rsqrtf(ss / (float)n + eps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* sy4 = reinterpret_cast<float4*>(sy);
    float4* y4 = reinterpret_cast<float4*>(yt);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      float4 v = x4[i];
      v.x *= r; v.y *= r; v.z *= r; v.w *= r;
      if (w4) { float4 ww = w4[i]; v.x *= ww.x; v.y *= ww.y; v.z *= ww.z; v.w *= ww.w; }
      sy4[i] = v;
      if (y4) y4[i] = v;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xt[i]; ss += v * v; }
    ss = pym_block_sum(ss, scratch);
    const float r = rsqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      float v = xt[i] * r; if (w) v *= w[i]; sy[i] = v; if (yt) yt[i] = v;
    }
  }
  if (q) {
    __syncthreads();
    const int nb = n >> 5, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = wp; b < nb; b += (blockDim.x >> 5)) {
      float v = sy[b * 32 + lane]; float amax = pym_warp_max(fabsf(v)); float id = amax > 0.f ? 127.0f / amax : 0.f;
      q[(long long)t * n + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
      if (lane == 0) d[(long long)t * nb + b] = amax / 127.0f;
    }
  }
}

// ---------------------------------------------------------------- embedding: dequantise one row per token, replicate into the hc residual streams
template <int F> __global__ void __launch_bounds__(256) pym_k_embed(const uint8_t* __restrict__ W, const int* __restrict__ ids, float* __restrict__ out, int D, int hc) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  PymTbl T = pym_stage_tables<F>();
  const int t = blockIdx.y, nb = D / BK; const long long row = ids[t];
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < (D >> 3); g += gridDim.x * blockDim.x) {
    const int b = g / UPB, u = g % UPB; PymU8 o;
    pym_decode8<F>(W + (size_t)(row * nb + b) * BB, nullptr, u, T, o);
#pragma unroll
    for (int wd = 0; wd < 2; wd++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float v = pym_unit_val(o, wd, i); int k = b * BK + (wd ? o.ao1 : o.ao0) + i;
        for (int h = 0; h < hc; h++) out[((long long)t * hc + h) * D + k] = v;
      }
  }
}
template <int WT> __global__ void __launch_bounds__(256) pym_k_embed_f(const uint8_t* __restrict__ W, const int* __restrict__ ids, float* __restrict__ out, int D, int hc) {
  const int t = blockIdx.y; const long long row = ids[t];
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < D; k += gridDim.x * blockDim.x) {
    float v;
    if (WT == 0) v = ((const float*)W)[row * D + k];
    else if (WT == 1) v = __half2float(((const __half*)W)[row * D + k]);
    else v = pym_bf16_to_f(((const uint16_t*)W)[row * D + k]);
    for (int h = 0; h < hc; h++) out[((long long)t * hc + h) * D + k] = v;
  }
}

// ---------------------------------------------------------------- hyper-connections (hc = 4 residual streams)
// step 1: mixes[t][r] = dot(x[t][0..4D), fn[r]) * rsqrt(mean(x^2) + eps).  grid (nmix, nt), block 256.  Replaces F.linear + rsqrt in hc_pre.
// WT: 0 = F32, 1 = F16, 2 = BF16. Safe for arbitrary alignment.
template <int WT>
__global__ void __launch_bounds__(256) pym_k_hc_mixes_wt(const float* __restrict__ x, const void* __restrict__ fn, float* __restrict__ mixes, int D4, int nmix, float eps) {
  __shared__ float scratch[32];
  const int r = blockIdx.x, t = blockIdx.y;
  const float* xt = x + (long long)t * D4;
  float dot = 0.f, ss = 0.f;
  if (WT == 0) {
    const float* fp = (const float*)fn + (long long)r * D4;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
      float a = xt[i], b = fp[i];
      dot += a * b; ss += a * a;
    }
  } else if (WT == 1) {
    const __half* fp = (const __half*)fn + (long long)r * D4;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
      float a = xt[i], b = __half2float(fp[i]);
      dot += a * b; ss += a * a;
    }
  } else {
    const uint16_t* fp = (const uint16_t*)fn + (long long)r * D4;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
      float a = xt[i], b = pym_bf16_to_f(fp[i]);
      dot += a * b; ss += a * a;
    }
  }
  dot = pym_block_sum(dot, scratch); ss = pym_block_sum(ss, scratch);
  if (threadIdx.x == 0) mixes[(long long)t * nmix + r] = dot * rsqrtf(ss / (float)D4 + eps);
}

// Single-pass RMS normalization for batched hc_mixes (after cuBLAS GEMM):
// mixes[t][r] *= rsqrt(mean(x[t]^2) + eps). grid = nt, block = 256.
__global__ void __launch_bounds__(256) pym_k_hc_mixes_norm(const float* __restrict__ x, float* __restrict__ mixes, int D4, int nmix, float eps) {
  __shared__ float scratch[32];
  __shared__ float s_inv;
  const int t = blockIdx.x;
  const float* xt = x + (long long)t * D4;
  float ss = 0.f;
  if (((D4 & 3) == 0) && ((((uintptr_t)xt) & 15u) == 0)) {
    const float4* xp = reinterpret_cast<const float4*>(xt);
    const int n4 = D4 >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      float4 a = xp[i];
      ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
  } else {
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
      float v = xt[i];
      ss += v * v;
    }
  }
  ss = pym_block_sum(ss, scratch);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / (float)D4 + eps);
  __syncthreads();
  const float inv = s_inv;
  float* mt = mixes + (long long)t * nmix;
  for (int r = threadIdx.x; r < nmix; r += blockDim.x) {
    mt[r] *= inv;
  }
}

// High-occupancy single-read multi-token hc_mixes (nt = 1..8, SPLIT_K = 4 -> 96 blocks on 72 SMs).
// Reads fn[r] ONCE per row across all NT tokens, 100% deterministic (no atomicAdd), batch-invariant across NT=1..8.
// WT: 0 = F32 (16B aligned), 1 = F16 (8B aligned), 2 = BF16 (8B aligned).
template <int NT, int SPLIT_K, int WT>
__global__ void __launch_bounds__(256) pym_k_hc_mixes_splitk(
    const float* __restrict__ x, const void* __restrict__ fn, float* __restrict__ partial,
    int D4, int nmix, int nt) {
  __shared__ float scratch[NT][8];
  const int r = blockIdx.x;
  const int sk = blockIdx.y;
  const int n4 = D4 >> 2;
  const int chunk = (n4 + SPLIT_K - 1) / SPLIT_K;
  const int lo = sk * chunk;
  const int hi = min(lo + chunk, n4);
  const float4* xp[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int tt = t < nt ? t : 0;
    xp[t] = reinterpret_cast<const float4*>(x + (long long)tt * D4);
  }
  float dot[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) dot[t] = 0.f;
  if (WT == 0) {
    const float4* fp = reinterpret_cast<const float4*>((const float*)fn + (long long)r * D4);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      const float4 b = fp[i];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4 a = xp[t][i];
        dot[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
    }
  } else if (WT == 1) {
    const uint2* fp = reinterpret_cast<const uint2*>((const uint16_t*)fn + (long long)r * D4);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      const uint2 u2 = fp[i];
      const __half2 h0 = *reinterpret_cast<const __half2*>(&u2.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&u2.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4 a = xp[t][i];
        dot[t] += a.x * f0.x + a.y * f0.y + a.z * f1.x + a.w * f1.y;
      }
    }
  } else {
    const uint2* fp = reinterpret_cast<const uint2*>((const uint16_t*)fn + (long long)r * D4);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      const uint2 u2 = fp[i];
      const float b0 = pym_bf16_to_f((uint16_t)(u2.x & 0xFFFFu));
      const float b1 = pym_bf16_to_f((uint16_t)(u2.x >> 16));
      const float b2 = pym_bf16_to_f((uint16_t)(u2.y & 0xFFFFu));
      const float b3 = pym_bf16_to_f((uint16_t)(u2.y >> 16));
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4 a = xp[t][i];
        dot[t] += a.x * b0 + a.y * b1 + a.z * b2 + a.w * b3;
      }
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float s = pym_warp_sum(dot[t]);
    if (lane == 0) scratch[t][warp] = s;
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float v = (lane < 8) ? scratch[t][lane] : 0.f;
      v = pym_warp_sum(v);
      if (lane == 0 && t < nt) {
        partial[((long long)r * SPLIT_K + sk) * nt + t] = v;
      }
    }
  }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(256) pym_k_hc_mixes_reduce_norm(
    const float* __restrict__ x, const float* __restrict__ partial, float* __restrict__ mixes,
    int D4, int nmix, int nt, float eps) {
  __shared__ float scratch[32];
  __shared__ float s_inv;
  const int t = blockIdx.x;
  const float4* xp = reinterpret_cast<const float4*>(x + (long long)t * D4);
  const int n4 = D4 >> 2;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    const float4 a = xp[i];
    ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
  }
  ss = pym_block_sum(ss, scratch);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / (float)D4 + eps);
  __syncthreads();
  const float inv = s_inv;
  float* mt = mixes + (long long)t * nmix;
  for (int r = threadIdx.x; r < nmix; r += blockDim.x) {
    float sum = 0.f;
#pragma unroll
    for (int sk = 0; sk < SPLIT_K; sk++) {
      sum += partial[((long long)r * SPLIT_K + sk) * nt + t];
    }
    mt[r] = sum * inv;
  }
}

// step 2 (mode 0 = block): pre / post / comb from the mixes (sigmoid, softmax, 20 sinkhorn iterations done by one warp), then
//   y = sum_h pre[h] * x[h], xn = rmsnorm(y) * nw, optional int8 quantised copy for the next matvecs.
// step 2 (mode 1 = final head): pre = sigmoid(mix*scale0 + base) + eps, same y and norm.  grid = tokens, block 256, dynamic smem (D + 32) floats.
__global__ void __launch_bounds__(256) pym_k_hc_pre(const float* __restrict__ x, const float* __restrict__ mixes, const float* __restrict__ hscale, const float* __restrict__ hbase,
                                                    const float* __restrict__ nw, float* __restrict__ post_out, float* __restrict__ comb_out, float* __restrict__ xn,
                                                    int8_t* __restrict__ q, float* __restrict__ dsc, int D, float norm_eps, float hc_eps, int iters, int mode,
                                                    const float* __restrict__ pre_given, float* __restrict__ pre_out) {
  float* sy = (float*)pym_smem; float* scratch = sy + D; __shared__ float s_pre[4];
  const int t = blockIdx.x; const int nmix = mode ? 4 : 24; const float* mx = mixes + (long long)t * nmix;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    if (mode == 1) {
      if (lane < 4) s_pre[lane] = 1.0f / (1.0f + expf(-(mx[lane] * hscale[0] + hbase[lane]))) + hc_eps;
    } else {
      const int c16 = lane & 15;
      if (lane < 4) {
        s_pre[lane] = 1.0f / (1.0f + expf(-(mx[lane] * hscale[0] + hbase[lane]))) + hc_eps;
        if (pre_out) pre_out[(long long)t * 4 + lane] = s_pre[lane];     // V4.1 shifted pre: the NEXT sublayer collapses with this one
        post_out[(long long)t * 4 + lane] = 2.0f / (1.0f + expf(-(mx[4 + lane] * hscale[1] + hbase[4 + lane])));
      }
      float c = mx[8 + c16] * hscale[2] + hbase[8 + c16];
      float mrow = fmaxf(c, __shfl_xor_sync(PYM_FULL, c, 1)); mrow = fmaxf(mrow, __shfl_xor_sync(PYM_FULL, mrow, 2));
      float e = expf(c - mrow); float rs = e + __shfl_xor_sync(PYM_FULL, e, 1); rs += __shfl_xor_sync(PYM_FULL, rs, 2);
      c = e / rs + hc_eps;
      float cs = c + __shfl_xor_sync(PYM_FULL, c, 4); cs += __shfl_xor_sync(PYM_FULL, cs, 8);
      c = c / (cs + hc_eps);
      for (int it = 1; it < iters; it++) {
        rs = c + __shfl_xor_sync(PYM_FULL, c, 1); rs += __shfl_xor_sync(PYM_FULL, rs, 2); c = c / (rs + hc_eps);
        cs = c + __shfl_xor_sync(PYM_FULL, c, 4); cs += __shfl_xor_sync(PYM_FULL, cs, 8); c = c / (cs + hc_eps);
      }
      if (lane < 16) comb_out[(long long)t * 16 + lane] = c;    // comb[j][k] at j*4+k
    }
  }
  __syncthreads();
  // pre_given != null: collapse with the pre of the previous mix (V4.1 single-pass mHC), caller passes {1,0,0,0} for the first block
  const float* pg = pre_given ? pre_given + (long long)t * 4 : s_pre;
  const float p0 = pg[0], p1 = pg[1], p2 = pg[2], p3 = pg[3];
  const float* xt = x + (long long)t * 4 * D; float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = p0 * xt[i] + p1 * xt[D + i] + p2 * xt[2 * D + i] + p3 * xt[3 * D + i]; sy[i] = v; ss += v * v;
  }
  ss = pym_block_sum(ss, scratch);
  const float r = rsqrtf(ss / (float)D + norm_eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = sy[i] * r; if (nw) v *= nw[i]; sy[i] = v; if (xn) xn[(long long)t * D + i] = v; }
  if (q) {
    __syncthreads();
    const int nb = D >> 5, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = wp; b < nb; b += (blockDim.x >> 5)) {
      float v = sy[b * 32 + lane]; float amax = pym_warp_max(fabsf(v)); float id = amax > 0.f ? 127.0f / amax : 0.f;
      q[(long long)t * D + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
      if (lane == 0) dsc[(long long)t * nb + b] = amax / 127.0f;
    }
  }
}

// Fused hc_mixes_reduce_norm + hc_pre for shifted V4.1 mHC (mode == 0, nmix == 24, pre_given != nullptr, nt <= 8).
// Reads x[4*D] ONCE instead of twice and eliminates 80 kernel launches per token across 40 layers.
template <int SPLIT_K>
__global__ void __launch_bounds__(512) pym_k_hc_pre_from_partial(
    const float* __restrict__ x, const float* __restrict__ partial, float* __restrict__ mixes,
    const float* __restrict__ hscale, const float* __restrict__ hbase, const float* __restrict__ nw,
    float* __restrict__ post_out, float* __restrict__ comb_out, float* __restrict__ xn,
    int8_t* __restrict__ q, float* __restrict__ dsc, int D, float norm_eps, float hc_eps, int iters,
    const float* __restrict__ pre_given, float* __restrict__ pre_out, int nt) {
  float* sy = (float*)pym_smem;
  float* scratch = sy + D;
  __shared__ float s_mx[24];
  const int t = blockIdx.x;
  const float* pg = pre_given + (long long)t * 4;
  const float p0 = pg[0], p1 = pg[1], p2 = pg[2], p3 = pg[3];
  const float* xt = x + (long long)t * 4 * D;
  float* xnt = xn ? (xn + (long long)t * D) : nullptr;
  const bool use_f4 = ((D & 3) == 0) && (((uintptr_t)xt & 15u) == 0) && (!nw || (((uintptr_t)nw & 15u) == 0)) && (!xnt || (((uintptr_t)xnt & 15u) == 0));
  float ss_x4 = 0.f, ss_y = 0.f;
  if (use_f4) {
    const int n4 = D >> 2;
    const float4* x0p = reinterpret_cast<const float4*>(xt);
    const float4* x1p = reinterpret_cast<const float4*>(xt + D);
    const float4* x2p = reinterpret_cast<const float4*>(xt + 2 * D);
    const float4* x3p = reinterpret_cast<const float4*>(xt + 3 * D);
    float4* sy4 = reinterpret_cast<float4*>(sy);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const float4 a0 = x0p[i], a1 = x1p[i], a2 = x2p[i], a3 = x3p[i];
      ss_x4 += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w
             + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w
             + a2.x * a2.x + a2.y * a2.y + a2.z * a2.z + a2.w * a2.w
             + a3.x * a3.x + a3.y * a3.y + a3.z * a3.z + a3.w * a3.w;
      const float4 v = make_float4(
          p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x,
          p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y,
          p0 * a0.z + p1 * a1.z + p2 * a2.z + p3 * a3.z,
          p0 * a0.w + p1 * a1.w + p2 * a2.w + p3 * a3.w);
      sy4[i] = v;
      ss_y += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      const float x0 = xt[i], x1 = xt[D + i], x2 = xt[2 * D + i], x3 = xt[3 * D + i];
      ss_x4 += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      const float v = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3;
      sy[i] = v;
      ss_y += v * v;
    }
  }
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  ss_x4 = pym_warp_sum(ss_x4);
  ss_y = pym_warp_sum(ss_y);
  if (lane == 0) {
    scratch[wp] = ss_x4;
    scratch[16 + wp] = ss_y;
  }
  __syncthreads();
  float tot_x4 = (lane < 16) ? scratch[lane] : 0.f;
  float tot_y = (lane < 16) ? scratch[16 + lane] : 0.f;
  tot_x4 = pym_warp_sum(tot_x4);
  tot_y = pym_warp_sum(tot_y);
  const float inv_x4 = rsqrtf(tot_x4 / (float)(4 * D) + norm_eps);
  const float r = rsqrtf(tot_y / (float)D + norm_eps);

  if (wp == 0) {
    if (lane < 24) {
      float sum = 0.f;
#pragma unroll
      for (int sk = 0; sk < SPLIT_K; sk++) {
        sum += partial[((long long)lane * SPLIT_K + sk) * nt + t];
      }
      float mv = sum * inv_x4;
      s_mx[lane] = mv;
      if (mixes) mixes[(long long)t * 24 + lane] = mv;
    }
    __syncwarp();
    const int c16 = lane & 15;
    if (lane < 4) {
      const float pre_v = 1.0f / (1.0f + expf(-(s_mx[lane] * hscale[0] + hbase[lane]))) + hc_eps;
      if (pre_out) pre_out[(long long)t * 4 + lane] = pre_v;
      post_out[(long long)t * 4 + lane] = 2.0f / (1.0f + expf(-(s_mx[4 + lane] * hscale[1] + hbase[4 + lane])));
    }
    float c = s_mx[8 + c16] * hscale[2] + hbase[8 + c16];
    float mrow = fmaxf(c, __shfl_xor_sync(PYM_FULL, c, 1));
    mrow = fmaxf(mrow, __shfl_xor_sync(PYM_FULL, mrow, 2));
    float e = expf(c - mrow);
    float rs = e + __shfl_xor_sync(PYM_FULL, e, 1);
    rs += __shfl_xor_sync(PYM_FULL, rs, 2);
    c = e / rs + hc_eps;
    float cs = c + __shfl_xor_sync(PYM_FULL, c, 4);
    cs += __shfl_xor_sync(PYM_FULL, cs, 8);
    c = c / (cs + hc_eps);
    for (int it = 1; it < iters; it++) {
      rs = c + __shfl_xor_sync(PYM_FULL, c, 1);
      rs += __shfl_xor_sync(PYM_FULL, rs, 2);
      c = c / (rs + hc_eps);
      cs = c + __shfl_xor_sync(PYM_FULL, c, 4);
      cs += __shfl_xor_sync(PYM_FULL, cs, 8);
      c = c / (cs + hc_eps);
    }
    if (lane < 16) comb_out[(long long)t * 16 + lane] = c;
  }

  if (use_f4) {
    const int n4 = D >> 2;
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    float4* sy4 = reinterpret_cast<float4*>(sy);
    float4* xn4 = reinterpret_cast<float4*>(xnt);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      float4 v = sy4[i];
      v.x *= r; v.y *= r; v.z *= r; v.w *= r;
      if (nw4) {
        const float4 ww = nw4[i];
        v.x *= ww.x; v.y *= ww.y; v.z *= ww.z; v.w *= ww.w;
      }
      sy4[i] = v;
      if (xn4) xn4[i] = v;
    }
  } else {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      float v = sy[i] * r;
      if (nw) v *= nw[i];
      sy[i] = v;
      if (xnt) xnt[i] = v;
    }
  }
  if (q) {
    __syncthreads();
    const int nb = D >> 5;
    for (int b = wp; b < nb; b += (blockDim.x >> 5)) {
      float v = sy[b * 32 + lane];
      float amax = pym_warp_max(fabsf(v));
      float id = amax > 0.f ? 127.0f / amax : 0.f;
      q[(long long)t * D + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
      if (lane == 0) dsc[(long long)t * nb + b] = amax / 127.0f;
    }
  }
}

// step 3: out[t][j][d] = post[j] * x[d] + sum_a comb[a][j] * res[a][d].  grid (ceil(D/256), nt).  Replaces hc_post and the residual add.
__global__ void __launch_bounds__(256) pym_k_hc_post(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ post, const float* __restrict__ comb,
                                                     float* __restrict__ out, int D) {
  const int t = blockIdx.y; const int d = blockIdx.x * blockDim.x + threadIdx.x; if (d >= D) return;
  const float* rt = res + (long long)t * 4 * D; const float* cb = comb + (long long)t * 16; const float* po = post + (long long)t * 4; const float xv = x[(long long)t * D + d];
  const float r0 = rt[d], r1 = rt[D + d], r2 = rt[2 * D + d], r3 = rt[3 * D + d];
#pragma unroll
  for (int j = 0; j < 4; j++) out[((long long)t * 4 + j) * D + d] = po[j] * xv + cb[j] * r0 + cb[4 + j] * r1 + cb[8 + j] * r2 + cb[12 + j] * r3;
}

// Vectorized float4 hc_post for D % 4 == 0 and 16B-aligned x, res, out. grid (ceil((D/4)/256), nt), block 256.
__global__ void __launch_bounds__(256) pym_k_hc_post_f4(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ post, const float* __restrict__ comb,
                                                        float* __restrict__ out, int D) {
  const int s = D >> 2;
  const int t = blockIdx.y;
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (d4 >= s) return;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* res4 = reinterpret_cast<const float4*>(res) + (long long)t * 4 * s;
  float4* out4 = reinterpret_cast<float4*>(out) + (long long)t * 4 * s;
  const float* cb = comb + (long long)t * 16;
  const float* po = post + (long long)t * 4;
  const float4 xv = x4[(long long)t * s + d4];
  const float4 r0 = res4[d4], r1 = res4[s + d4], r2 = res4[2 * s + d4], r3 = res4[3 * s + d4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float pj = po[j], c0 = cb[j], c1 = cb[4 + j], c2 = cb[8 + j], c3 = cb[12 + j];
    out4[(long long)j * s + d4] = make_float4(
        pj * xv.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
        pj * xv.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
        pj * xv.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
        pj * xv.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
  }
}

// ---------------------------------------------------------------- MoE routing
// scores = sqrt(softplus(logit)), the selection uses scores + bias (the bias never changes the weights), weights = scores[idx] / sum * scale.
// Hash layers take their experts from tid2eid[token]. Also resolves the weight pointers of the picked experts (null = not resident, the CPU lane or a pull
// must handle it) and writes one miss bitmask per token. grid = tokens, block 128. logits [nt][E], E <= 512, topk <= 16.
__global__ void __launch_bounds__(128) pym_k_route_topk(const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ tid2eid, const int* __restrict__ ids,
                                                        float scale, int E, int topk, int* __restrict__ eidx, float* __restrict__ ew,
                                                        const uint8_t* const* __restrict__ tg, const uint8_t* const* __restrict__ tu, const uint8_t* const* __restrict__ td,
                                                        const uint8_t** __restrict__ og, const uint8_t** __restrict__ ou, const uint8_t** __restrict__ od, unsigned* __restrict__ miss) {
  __shared__ float s_sc[512]; __shared__ float s_sel[512]; __shared__ float s_wv[4]; __shared__ int s_wi[4]; __shared__ int s_pick[16];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  for (int e = tid; e < E; e += 128) { float l = logits[(long long)t * E + e]; float sc = sqrtf(pym_softplus(l)); s_sc[e] = sc; s_sel[e] = sc + (bias ? bias[e] : 0.f); }
  __syncthreads();
  if (tid2eid) {
    if (tid < topk) s_pick[tid] = tid2eid[(long long)ids[t] * topk + tid];
  } else {
    for (int r = 0; r < topk; r++) {
      float bv = -INFINITY; int bi = 0x7fffffff;
      for (int e = tid; e < E; e += 128) { float v = s_sel[e]; if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; } }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) { float ov = __shfl_xor_sync(PYM_FULL, bv, o); int oi = __shfl_xor_sync(PYM_FULL, bi, o); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
      if (lane == 0) { s_wv[wp] = bv; s_wi[wp] = bi; }
      __syncthreads();
      if (tid == 0) {
        float v = s_wv[0]; int i = s_wi[0];
        for (int w = 1; w < 4; w++) if (s_wv[w] > v || (s_wv[w] == v && s_wi[w] < i)) { v = s_wv[w]; i = s_wi[w]; }
        if (i < 0 || i >= E) i = 0;
        s_pick[r] = i; s_sel[i] = -INFINITY;
      }
      __syncthreads();
    }
  }
  __syncthreads();
  if (tid == 0) {
    float sum = 0.f; for (int r = 0; r < topk; r++) sum += s_sc[s_pick[r]];
    unsigned mm = 0;
    for (int r = 0; r < topk; r++) {
      const int e = s_pick[r], m = t * topk + r;
      eidx[m] = e; ew[m] = s_sc[e] / (sum + 1e-20f) * scale;
      if (tg) { og[m] = tg[e]; ou[m] = tu[e]; od[m] = td[e]; if (tg[e] == nullptr) mm |= 1u << r; }
    }
    if (miss) miss[t] = mm;
  }
}

// y[t] = sum over the picked experts that were computed on the GPU (weights are already folded in by PYM_EPI_SCALE) + shared expert + optional CPU lane partial sum.
// grid (ceil(D/256), nt)
__global__ void __launch_bounds__(256) pym_k_moe_combine(const float* __restrict__ yslots, const uint8_t* const* __restrict__ og, const float* __restrict__ shared_out,
                                                         const float* __restrict__ extra, float* __restrict__ out, int D, int ns) {
  const int t = blockIdx.y; const int d = blockIdx.x * blockDim.x + threadIdx.x; if (d >= D) return;
  float s = 0.f;
  for (int j = 0; j < ns; j++) { const int m = t * ns + j; if (!og || og[m] != nullptr) s += yslots[(long long)m * D + d]; }
  if (shared_out) s += shared_out[(long long)t * D + d];
  if (extra) s += extra[(long long)t * D + d];
  out[(long long)t * D + d] = s;
}

// Vectorized float4 MoE combine for D % 4 == 0 and 16B-aligned buffers. Bit-exact with pym_k_moe_combine.
__global__ void __launch_bounds__(256) pym_k_moe_combine_f4(const float* __restrict__ yslots, const uint8_t* const* __restrict__ og, const float* __restrict__ shared_out,
                                                            const float* __restrict__ extra, float* __restrict__ out, int D, int ns) {
  const int s4 = D >> 2;
  const int t = blockIdx.y;
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (d4 >= s4) return;
  const float4* ys4 = reinterpret_cast<const float4*>(yslots);
  float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
  for (int j = 0; j < ns; j++) {
    const int m = t * ns + j;
    if (!og || og[m] != nullptr) {
      const float4 v = ys4[(long long)m * s4 + d4];
      sx += v.x; sy += v.y; sz += v.z; sw += v.w;
    }
  }
  if (shared_out) {
    const float4 v = reinterpret_cast<const float4*>(shared_out)[(long long)t * s4 + d4];
    sx += v.x; sy += v.y; sz += v.z; sw += v.w;
  }
  if (extra) {
    const float4 v = reinterpret_cast<const float4*>(extra)[(long long)t * s4 + d4];
    sx += v.x; sy += v.y; sz += v.z; sw += v.w;
  }
  reinterpret_cast<float4*>(out)[(long long)t * s4 + d4] = make_float4(sx, sy, sz, sw);
}

// Deduplicated multi-token MoE combine (Packed CSR): yslots has layout [nhits][D]; hit_pos[t*ns + j] is packed row >= 0 or -1 for CPU miss.
__global__ void __launch_bounds__(256) pym_k_moe_combine_dedup(const float* __restrict__ yslots, const int* __restrict__ hit_pos, const float* __restrict__ ew,
                                                               const float* __restrict__ shared_out, const float* __restrict__ extra, float* __restrict__ out, int D, int ns) {
  const int t = blockIdx.y; const int d = blockIdx.x * blockDim.x + threadIdx.x; if (d >= D) return;
  float s = 0.f;
  for (int j = 0; j < ns; j++) {
    const int m = t * ns + j;
    const int p = hit_pos[m];
    if (p >= 0) s = __fadd_rn(s, __fmul_rn(ew[m], yslots[(long long)p * D + d]));
  }
  if (shared_out) s += shared_out[(long long)t * D + d];
  if (extra) s += extra[(long long)t * D + d];
  out[(long long)t * D + d] = s;
}

// Vectorized float4 deduplicated MoE combine for D % 4 == 0 and 16B-aligned buffers. Bit-exact with pym_k_moe_combine_dedup.
__global__ void __launch_bounds__(256) pym_k_moe_combine_dedup_f4(const float* __restrict__ yslots, const int* __restrict__ hit_pos, const float* __restrict__ ew,
                                                                  const float* __restrict__ shared_out, const float* __restrict__ extra, float* __restrict__ out, int D, int ns) {
  const int s4 = D >> 2;
  const int t = blockIdx.y;
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (d4 >= s4) return;
  const float4* ys4 = reinterpret_cast<const float4*>(yslots);
  float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
  for (int j = 0; j < ns; j++) {
    const int m = t * ns + j;
    const int p = hit_pos[m];
    if (p >= 0) {
      const float w = ew[m];
      const float4 v = ys4[(long long)p * s4 + d4];
      sx = __fadd_rn(sx, __fmul_rn(w, v.x));
      sy = __fadd_rn(sy, __fmul_rn(w, v.y));
      sz = __fadd_rn(sz, __fmul_rn(w, v.z));
      sw = __fadd_rn(sw, __fmul_rn(w, v.w));
    }
  }
  if (shared_out) {
    const float4 v = reinterpret_cast<const float4*>(shared_out)[(long long)t * s4 + d4];
    sx += v.x; sy += v.y; sz += v.z; sw += v.w;
  }
  if (extra) {
    const float4 v = reinterpret_cast<const float4*>(extra)[(long long)t * s4 + d4];
    sx += v.x; sy += v.y; sz += v.z; sw += v.w;
  }
  reinterpret_cast<float4*>(out)[(long long)t * s4 + d4] = make_float4(sx, sy, sz, sw);
}

// ---------------------------------------------------------------- exact top-k by radix select (indexer top 512, sampling candidates)
// grid = rows, block 1024, dynamic smem 2 * 1024 ints. Output is deterministic: elements above the threshold in index order, then ties in index order.
// scores [rows][N] with row stride ld, nvalid[row] (or null = N) limits the row. oidx [rows][out_ld] (-1 padded), oval optional.
__device__ __forceinline__ uint32_t pym_ordered_key(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__global__ void __launch_bounds__(1024) pym_k_topk(const float* __restrict__ sc, long long ld, const int* __restrict__ nvalid, int N, int k, int* __restrict__ oidx, float* __restrict__ oval, int out_ld) {
  __shared__ int hist[256]; __shared__ uint32_t s_digit; __shared__ int s_need;
  int* s_gt = (int*)pym_smem; int* s_eq = s_gt + 1024;
  const int row = blockIdx.x, tid = threadIdx.x;
  const float* x = sc + (long long)row * ld; int nv = nvalid ? min(nvalid[row], N) : N;
  int* oi = oidx + (long long)row * out_ld; float* ov = oval ? oval + (long long)row * out_ld : nullptr;
  if (nv <= k) {
    for (int i = tid; i < k; i += blockDim.x) { if (i < nv) { oi[i] = i; if (ov) ov[i] = x[i]; } else { oi[i] = -1; if (ov) ov[i] = -INFINITY; } }
    return;
  }
  uint32_t prefix = 0, mask = 0; int need = k;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < nv; i += blockDim.x) { uint32_t key = pym_ordered_key(x[i]); if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1); }
    __syncthreads();
    if (tid == 0) {
      int cum = 0; uint32_t dg = 0; int nd = need;
      for (int dd = 255; dd >= 0; dd--) { int c = hist[dd]; if (cum + c >= need) { dg = (uint32_t)dd; nd = need - cum; break; } cum += c; }
      s_digit = dg; s_need = nd;
    }
    __syncthreads();
    prefix |= s_digit << shift; mask |= 0xffu << shift; need = s_need;
    __syncthreads();
  }
  const int cpt = (nv + blockDim.x - 1) / blockDim.x; const int lo = tid * cpt, hi = min(nv, lo + cpt);
  int cg = 0, ce = 0;
  for (int i = lo; i < hi; i++) { uint32_t key = pym_ordered_key(x[i]); if (key > prefix) cg++; else if (key == prefix) ce++; }
  s_gt[tid] = cg; s_eq[tid] = ce; __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {                       // inclusive Hillis-Steele scans of both counters
    int a = tid >= off ? s_gt[tid - off] : 0, b = tid >= off ? s_eq[tid - off] : 0; __syncthreads(); s_gt[tid] += a; s_eq[tid] += b; __syncthreads();
  }
  const int gt_before = s_gt[tid] - cg, eq_before = s_eq[tid] - ce, G = s_gt[1023];
  int wg = gt_before, we = eq_before;
  for (int i = lo; i < hi; i++) {
    uint32_t key = pym_ordered_key(x[i]);
    if (key > prefix) { oi[wg] = i; if (ov) ov[wg] = x[i]; wg++; }
    else if (key == prefix) { if (we < need) { oi[G + we] = i; if (ov) ov[G + we] = x[i]; } we++; }
  }
  for (int i = tid + k; i < out_ld; i += blockDim.x) { oi[i] = -1; if (ov) ov[i] = -INFINITY; }
}

// ---------------------------------------------------------------- sampling from the top-k candidates: temperature, top-p, deterministic counter based RNG
// grid 1 per sequence (blockIdx.x = sequence), block 1024. cand_idx/cand_val [seq][kc] unsorted, kc <= 1024. Output token id (and its probability among the kept set).
__device__ __forceinline__ float pym_rng_uniform(unsigned long long seed, unsigned long long counter) {
  unsigned long long z = seed + counter * 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; z ^= z >> 31;
  return (float)(z >> 40) * (1.0f / 16777216.0f);
}
__global__ void __launch_bounds__(1024) pym_k_sample(const int* __restrict__ cand_idx, const float* __restrict__ cand_val, int kc, float temperature, float top_p,
                                                     unsigned long long seed, unsigned long long step, int* __restrict__ out_token, float* __restrict__ out_prob) {
  float* sv = (float*)pym_smem; int* si = (int*)(sv + 1024);
  const int s = blockIdx.x, tid = threadIdx.x;
  sv[tid] = tid < kc ? cand_val[(long long)s * kc + tid] : -INFINITY; si[tid] = tid < kc ? cand_idx[(long long)s * kc + tid] : 0x7fffffff;
  __syncthreads();
  for (int size = 2; size <= 1024; size <<= 1) {                    // bitonic sort, descending value, ascending index for ties
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int j = tid ^ stride;
      if (j > tid) {
        const bool up = ((tid & size) == 0);
        const float a = sv[tid], b = sv[j]; const int ia = si[tid], ib = si[j];
        const bool a_first = (a > b) || (a == b && ia < ib);            // a should come before b in the final order
        if (up ? !a_first : a_first) { sv[tid] = b; sv[j] = a; si[tid] = ib; si[j] = ia; }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    if (temperature <= 0.f) { out_token[s] = si[0]; if (out_prob) out_prob[s] = 1.f; return; }
    const float vmax = sv[0]; float z = 0.f;
    for (int i = 0; i < kc; i++) z += expf((sv[i] - vmax) / temperature);
    float cum = 0.f; int keep = kc;
    for (int i = 0; i < kc; i++) { cum += expf((sv[i] - vmax) / temperature) / z; if (cum >= top_p) { keep = i + 1; break; } }
    float zk = 0.f; for (int i = 0; i < keep; i++) zk += expf((sv[i] - vmax) / temperature);
    const float target = pym_rng_uniform(seed + (unsigned long long)s, step) * zk;
    float c = 0.f; int pick = keep - 1;
    for (int i = 0; i < keep; i++) { c += expf((sv[i] - vmax) / temperature); if (target < c) { pick = i; break; } }
    out_token[s] = si[pick]; if (out_prob) out_prob[s] = expf((sv[pick] - vmax) / temperature) / zk;
  }
}

// ---------------------------------------------------------------- copy from pinned host memory (mapped pointer) into VRAM with wide loads, many bytes in flight
// Used for cache-miss experts. n16 = number of 16 byte units. The same loads are what a zero-copy matvec does when it is pointed at a mapped host pointer.
__global__ void __launch_bounds__(256) pym_k_pull(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n16; i += 4 * stride) {            // four independent 16 byte loads per thread in flight
    uint4 a = __ldg(src + i), b = __ldg(src + i + stride), c = __ldg(src + i + 2 * stride), d = __ldg(src + i + 3 * stride);
    dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
  }
  for (; i < n16; i += stride) dst[i] = __ldg(src + i);
}

// ============================================================================
// Zero-sync GPU-side Packed CSR expert deduplication (launch <<<1, 32, 0, s>>>)
// ============================================================================
__global__ void __launch_bounds__(32) pym_k_dedup_hits(
    const int* __restrict__ eidx,
    const uint8_t* const* __restrict__ og,
    const uint8_t* const* __restrict__ ou,
    const uint8_t* const* __restrict__ od,
    const uint8_t** __restrict__ ug,
    const uint8_t** __restrict__ uu,
    const uint8_t** __restrict__ ud,
    int* __restrict__ u_off,
    int* __restrict__ u_cnt,
    int* __restrict__ u_toks,
    int* __restrict__ hit_pos,
    int* __restrict__ d_nhits,
    int tk,
    int topk)
{
    __shared__ int e2u[512];
    __shared__ int cnts[512];
    __shared__ int cur[512];
    for (int i = threadIdx.x; i < 512; i += 32) {
        e2u[i] = -1;
    }
    __syncwarp();
    if (threadIdx.x != 0) return;

    int nu = 0;
    for (int m = 0; m < tk; ++m) {
        const uint8_t* pg = og[m];
        if (pg == nullptr) {
            hit_pos[m] = -1;
            continue;
        }
        const int e = eidx[m];
        int found = (e >= 0 && e < 512) ? e2u[e] : -1;
        if (found < 0) {
            found = nu++;
            if (e >= 0 && e < 512) e2u[e] = found;
            cnts[found] = 0;
            ug[found] = pg;
            uu[found] = ou[m];
            ud[found] = od[m];
        }
        hit_pos[m] = found;
        cnts[found]++;
    }

    int off = 0;
    for (int u = 0; u < nu; ++u) {
        u_off[u] = off;
        u_cnt[u] = cnts[u];
        cur[u] = off;
        off += cnts[u];
    }
    if (d_nhits) *d_nhits = off;

    for (int m = 0; m < tk; ++m) {
        const int u = hit_pos[m];
        if (u < 0) continue;
        const int pos = cur[u]++;
        u_toks[pos] = m / topk;
        hit_pos[m] = pos;
    }

    const int nclear = tk < 512 ? tk : 512;
    for (int u = nu; u < nclear; ++u) {
        ug[u] = nullptr;
        uu[u] = nullptr;
        ud[u] = nullptr;
        u_off[u] = 0;
        u_cnt[u] = 0;
    }
}

// ============================================================================
// Cross-GPU host-mapped FP32 all-reduce (Design C TP=2, sm_86)
// ============================================================================
__device__ __forceinline__ void pym_st_release_sys_u32(unsigned* ptr, unsigned val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ unsigned pym_ld_acquire_sys_u32(const unsigned* ptr) {
    unsigned val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float4 pym_ld_cv_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float pym_ld_cv_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void pym_spin_wait_seq(const unsigned* peer_flag, unsigned seq) {
    while ((int)(pym_ld_acquire_sys_u32(peer_flag) - seq) < 0) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
}

template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) pym_k_tp2_reduce_1blk(
    const float* local_in,
    float* __restrict__ my_mapped,
    const float* __restrict__ peer_mapped,
    float* out,
    unsigned* __restrict__ my_flag,
    const unsigned* __restrict__ peer_flag,
    unsigned seq,
    int n_floats,
    bool use_f4)
{
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(local_in);
        float4* my4 = reinterpret_cast<float4*>(my_mapped);
        for (int i = tid; i < n4; i += stride) {
            my4[i] = in4[i];
        }
    } else {
        for (int i = tid; i < n_floats; i += stride) {
            my_mapped[i] = local_in[i];
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        pym_st_release_sys_u32(my_flag, seq);
        pym_spin_wait_seq(peer_flag, seq);
    }
    __syncthreads();

    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(local_in);
        const float4* peer4 = reinterpret_cast<const float4*>(peer_mapped);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < n4; i += stride) {
            float4 a = in4[i];
            float4 b = pym_ld_cv_f4(&peer4[i]);
            out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else {
        for (int i = tid; i < n_floats; i += stride) {
            out[i] = local_in[i] + pym_ld_cv_f32(&peer_mapped[i]);
        }
    }
}

// Fused TP=2 all-reduce + hc_post for nt <= 2 (D % 4 == 0, 16B-aligned buffers).
// Eliminates writing/reading sub_out in GDDR6 and saves 80 kernel launches/token across AR1+AR2.
template <int BLOCK, int MAX_ITERS>
__global__ void __launch_bounds__(BLOCK) pym_k_tp2_reduce_hc_post_1blk(
    const float* __restrict__ local_in,
    float* __restrict__ my_mapped,
    const float* __restrict__ peer_mapped,
    const float* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    unsigned* __restrict__ my_flag,
    const unsigned* __restrict__ peer_flag,
    unsigned seq,
    int D,
    int nt)
{
    const int tid = threadIdx.x;
    const int s = D >> 2;
    const int total4 = nt * s;
    const float4* in4 = reinterpret_cast<const float4*>(local_in);
    float4* my4 = reinterpret_cast<float4*>(my_mapped);
    float4 loc[MAX_ITERS];
#pragma unroll
    for (int it = 0; it < MAX_ITERS; it++) {
        const int i = tid + it * BLOCK;
        if (i < total4) {
            const float4 v = in4[i];
            loc[it] = v;
            my4[i] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        pym_st_release_sys_u32(my_flag, seq);
        pym_spin_wait_seq(peer_flag, seq);
    }
    __syncthreads();
    const float4* peer4 = reinterpret_cast<const float4*>(peer_mapped);
    const float4* res4 = reinterpret_cast<const float4*>(res);
    float4* out4 = reinterpret_cast<float4*>(out);
#pragma unroll
    for (int it = 0; it < MAX_ITERS; it++) {
        const int i = tid + it * BLOCK;
        if (i < total4) {
            const int t = (i >= s) ? 1 : 0;
            const int d4 = t ? (i - s) : i;
            const float4 a = loc[it];
            const float4 b = pym_ld_cv_f4(&peer4[i]);
            const float4 xv = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const float4* rt = res4 + (long long)t * 4 * s;
            float4* ot = out4 + (long long)t * 4 * s;
            const float* cb = comb + (long long)t * 16;
            const float* po = post + (long long)t * 4;
            const float4 r0 = rt[d4], r1 = rt[s + d4], r2 = rt[2 * s + d4], r3 = rt[3 * s + d4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = po[j], c0 = cb[j], c1 = cb[4 + j], c2 = cb[8 + j], c3 = cb[12 + j];
                ot[(long long)j * s + d4] = make_float4(
                    pj * xv.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
                    pj * xv.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
                    pj * xv.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
                    pj * xv.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
            }
        }
    }
}

// Fused t=1 MoE combine + TP2 host-mapped all-reduce + HC post (1 block, bit-exact with pym_k_moe_combine_f4 + pym_k_tp2_reduce_hc_post_1blk).
template <int BLOCK, int MAX_ITERS>
__global__ void __launch_bounds__(BLOCK) pym_k_tp2_moe_reduce_hc_post_1blk(
    const float* __restrict__ yslots,
    const uint8_t* const* __restrict__ og,
    const float* __restrict__ shared_out,
    const float* __restrict__ extra,
    int ns,
    float* __restrict__ my_mapped,
    const float* __restrict__ peer_mapped,
    const float* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    unsigned* __restrict__ my_flag,
    const unsigned* __restrict__ peer_flag,
    unsigned seq,
    int D)
{
    const int tid = threadIdx.x;
    const int s4 = D >> 2;
    const float4* ys4 = reinterpret_cast<const float4*>(yslots);
    const float4* sh4 = reinterpret_cast<const float4*>(shared_out);
    const float4* ex4 = reinterpret_cast<const float4*>(extra);
    float4* my4 = reinterpret_cast<float4*>(my_mapped);
    uint32_t active_mask = 0u;
    if (ns <= 32) {
        for (int j = 0; j < ns; j++) {
            if (!og || og[j] != nullptr) active_mask |= (1u << j);
        }
    }
    float4 loc[MAX_ITERS];
#pragma unroll
    for (int it = 0; it < MAX_ITERS; it++) {
        const int d4 = tid + it * BLOCK;
        if (d4 < s4) {
            float sx = 0.f, sy = 0.f, sz = 0.f, sw = 0.f;
            if (ns <= 32) {
                for (int j = 0; j < ns; j++) {
                    if (active_mask & (1u << j)) {
                        const float4 v = ys4[(long long)j * s4 + d4];
                        sx += v.x; sy += v.y; sz += v.z; sw += v.w;
                    }
                }
            } else {
                for (int j = 0; j < ns; j++) {
                    if (!og || og[j] != nullptr) {
                        const float4 v = ys4[(long long)j * s4 + d4];
                        sx += v.x; sy += v.y; sz += v.z; sw += v.w;
                    }
                }
            }
            if (sh4) {
                const float4 v = sh4[d4];
                sx += v.x; sy += v.y; sz += v.z; sw += v.w;
            }
            if (ex4) {
                const float4 v = ex4[d4];
                sx += v.x; sy += v.y; sz += v.z; sw += v.w;
            }
            const float4 a = make_float4(sx, sy, sz, sw);
            loc[it] = a;
            my4[d4] = a;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        pym_st_release_sys_u32(my_flag, seq);
        pym_spin_wait_seq(peer_flag, seq);
    }
    __syncthreads();
    const float4* peer4 = reinterpret_cast<const float4*>(peer_mapped);
    const float4* res4 = reinterpret_cast<const float4*>(res);
    float4* out4 = reinterpret_cast<float4*>(out);
    float po[4], cb[16];
#pragma unroll
    for (int j = 0; j < 4; j++) po[j] = post[j];
#pragma unroll
    for (int j = 0; j < 16; j++) cb[j] = comb[j];
#pragma unroll
    for (int it = 0; it < MAX_ITERS; it++) {
        const int d4 = tid + it * BLOCK;
        if (d4 < s4) {
            const float4 a = loc[it];
            const float4 b = pym_ld_cv_f4(&peer4[d4]);
            const float4 xv = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const float4 r0 = res4[d4], r1 = res4[s4 + d4], r2 = res4[2 * s4 + d4], r3 = res4[3 * s4 + d4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = po[j], c0 = cb[j], c1 = cb[4 + j], c2 = cb[8 + j], c3 = cb[12 + j];
                out4[(long long)j * s4 + d4] = make_float4(
                    pj * xv.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
                    pj * xv.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
                    pj * xv.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
                    pj * xv.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
            }
        }
    }
}

__global__ void __launch_bounds__(256) pym_k_tp2_publish(
    const float* __restrict__ local_in,
    float* __restrict__ my_mapped,
    int n_floats,
    bool use_f4)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(local_in);
        float4* my4 = reinterpret_cast<float4*>(my_mapped);
        for (int i = idx; i < n4; i += stride) {
            my4[i] = in4[i];
        }
    } else {
        for (int i = idx; i < n_floats; i += stride) {
            my_mapped[i] = local_in[i];
        }
    }
}

__global__ void __launch_bounds__(1) pym_k_tp2_signal_flag(
    unsigned* __restrict__ my_flag,
    unsigned seq)
{
    __threadfence_system();
    pym_st_release_sys_u32(my_flag, seq);
}

__global__ void __launch_bounds__(256) pym_k_tp2_wait_add(
    const float* local_in,
    const float* __restrict__ peer_mapped,
    float* out,
    const unsigned* __restrict__ peer_flag,
    unsigned seq,
    int n_floats,
    bool use_f4)
{
    if (threadIdx.x == 0) {
        pym_spin_wait_seq(peer_flag, seq);
    }
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(local_in);
        const float4* peer4 = reinterpret_cast<const float4*>(peer_mapped);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (int i = idx; i < n4; i += stride) {
            float4 a = in4[i];
            float4 b = pym_ld_cv_f4(&peer4[i]);
            out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else {
        for (int i = idx; i < n_floats; i += stride) {
            out[i] = local_in[i] + pym_ld_cv_f32(&peer_mapped[i]);
        }
    }
}

__global__ void __launch_bounds__(1) pym_k_tp2_signal_and_wait(
    unsigned* __restrict__ my_flag,
    const unsigned* __restrict__ peer_flag,
    unsigned seq)
{
    __threadfence_system();
    pym_st_release_sys_u32(my_flag, seq);
    pym_spin_wait_seq(peer_flag, seq);
}

__global__ void __launch_bounds__(256) pym_k_tp2_add(
    const float* local_in,
    const float* __restrict__ peer_mapped,
    float* out,
    int n_floats,
    bool use_f4)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(local_in);
        const float4* peer4 = reinterpret_cast<const float4*>(peer_mapped);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (int i = idx; i < n4; i += stride) {
            float4 a = in4[i];
            float4 b = pym_ld_cv_f4(&peer4[i]);
            out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else {
        for (int i = idx; i < n_floats; i += stride) {
            out[i] = local_in[i] + pym_ld_cv_f32(&peer_mapped[i]);
        }
    }
}

__global__ void __launch_bounds__(256) pym_k_tp2_add_hc_post_f4(
    const float* __restrict__ local_in,
    const float* __restrict__ peer_mapped,
    const float* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    int D)
{
    const int s = D >> 2;
    const int t = blockIdx.y;
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= s) return;
    const long long off = (long long)t * s + d4;
    const float4 a = reinterpret_cast<const float4*>(local_in)[off];
    const float4 b = pym_ld_cv_f4(&reinterpret_cast<const float4*>(peer_mapped)[off]);
    const float4 xv = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    const float4* res4 = reinterpret_cast<const float4*>(res) + (long long)t * 4 * s;
    float4* out4 = reinterpret_cast<float4*>(out) + (long long)t * 4 * s;
    const float* cb = comb + (long long)t * 16;
    const float* po = post + (long long)t * 4;
    const float4 r0 = res4[d4], r1 = res4[s + d4], r2 = res4[2 * s + d4], r3 = res4[3 * s + d4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float pj = po[j], c0 = cb[j], c1 = cb[4 + j], c2 = cb[8 + j], c3 = cb[12 + j];
        out4[(long long)j * s + d4] = make_float4(
            pj * xv.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
            pj * xv.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
            pj * xv.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
            pj * xv.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
    }
}

__global__ void __launch_bounds__(1) pym_k_tp2_wait_flag(
    const unsigned* __restrict__ peer_flag,
    unsigned seq)
{
    pym_spin_wait_seq(peer_flag, seq);
}

__global__ void __launch_bounds__(256) pym_k_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n_floats,
    bool use_f4)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (use_f4) {
        const int n4 = n_floats >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = idx; i < n4; i += stride) {
            float4 va = a4[i];
            float4 vb = b4[i];
            o4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        }
    } else {
        for (int i = idx; i < n_floats; i += stride) {
            out[i] = a[i] + b[i];
        }
    }
}
