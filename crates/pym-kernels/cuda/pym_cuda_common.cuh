// pym_cuda_common.cuh - includes and tiny device helpers shared by all .cuh kernel files (one translation unit: pym_api.cu).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define PYM_TBL static const __device__      // grid tables live in device global memory, kernels stage the ones they need into shared memory
#include "pym_quant.h"

#define PYM_FULL 0xffffffffu

__device__ __forceinline__ float pym_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(PYM_FULL, v, o);
  return v;
}
__device__ __forceinline__ float pym_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(PYM_FULL, v, o));
  return v;
}
// block wide sum for blockDim.x multiple of 32 and at most 1024. scratch: 32 floats of shared memory. Result valid in every thread.
__device__ __forceinline__ float pym_block_sum(float v, float* scratch) {
  v = pym_warp_sum(v);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) scratch[w] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < nw; i++) r += scratch[i];
  return r;
}
__device__ __forceinline__ float pym_block_max(float v, float* scratch) {
  v = pym_warp_max(v);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) scratch[w] = v;
  __syncthreads();
  float r = scratch[0];
  for (int i = 1; i < nw; i++) r = fmaxf(r, scratch[i]);
  return r;
}
__device__ __forceinline__ float pym_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float pym_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
// BF16 / FP16 conversion helpers on raw bits
__device__ __forceinline__ float pym_bf16_to_f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ uint16_t pym_f_to_bf16(float f) {                    // round to nearest even
  uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
__device__ __forceinline__ __half pym_f2h(float f) { return __float2half_rn(f); }

// one dynamic shared memory pool, every kernel that needs dynamic shared memory casts it
extern __shared__ __align__(16) unsigned char pym_smem[];

// ---------------------------------------------------------------- QAT simulation helpers of the reference model (kernel.py act_quant / fp4_act_quant)
// FP8 E4M3 round trip: round to nearest even with 3 mantissa bits, subnormal step 2^-9, saturate at 448.
__device__ __forceinline__ float pym_fp8e4m3_round(float v) {
  float a = fminf(fabsf(v), 448.0f);
  int e = (int)((__float_as_uint(a) >> 23) & 255u) - 127; if (e < -6) e = -6;
  float step = __uint_as_float((uint32_t)(e - 3 + 127) << 23);
  float r = rintf(a / step) * step; r = fminf(r, 448.0f);
  return v < 0.f ? -r : r;
}
// FP4 E2M1 round trip (values 0 .5 1 1.5 2 3 4 6), round to nearest even (ties go to the neighbour with even mantissa bit)
__device__ __forceinline__ float pym_fp4e2m1_round(float v) {
  float a = fminf(fabsf(v), 6.0f), r;
  if (a <= 0.25f) r = 0.f; else if (a < 0.75f) r = 0.5f; else if (a <= 1.25f) r = 1.0f; else if (a < 1.75f) r = 1.5f;
  else if (a <= 2.5f) r = 2.0f; else if (a < 3.5f) r = 3.0f; else if (a <= 5.0f) r = 4.0f; else r = 6.0f;
  return v < 0.f ? -r : r;
}
// power of two scale 2^ceil(log2(x)) for x > 0 (bit trick of the reference: exponent plus one if the mantissa is non zero)
__device__ __forceinline__ float pym_pow2_ceil(float x) {
  uint32_t b = __float_as_uint(x); int e = (int)((b >> 23) & 255u) - 127 + ((b & 0x7fffffu) ? 1 : 0);
  return __uint_as_float((uint32_t)(e + 127) << 23);
}
