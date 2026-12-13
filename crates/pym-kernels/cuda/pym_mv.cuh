// pym_mv.cuh - low-bit dequantising matrix-vector (1 to 4 tokens, dp4a) and small-batch matrix-matrix (5 to 16 tokens, int8 tensor cores).
//
// Design (own words, ideas from the public mmvq/mmq family of kernels):
//  * Activations are quantised once to int8 with one float scale per 32 values (pym_k_quant_act), so a weight word (4 x int8 after decoding)
//    meets 4 activations in one dp4a. That keeps the ALU cost per weight small enough for the kernel to stay bandwidth bound.
//  * Weights stay in their natural GGUF block layout (the same bytes the CPU lane and the zero-copy path read, no repack).
//  * One warp owns RW=2 matrix rows, its 32 lanes walk the row in units of 8 weights, so loads of neighbouring lanes are neighbours in memory.
//  * "Matrix" index m (grid.y) selects a weight pointer from a table, so six experts, eight wo_a groups or a whole window of token/expert pairs
//    run in one launch. A null pointer skips the matrix (expert not resident).
//  * Epilogues fused into the kernel: SWIGLU (gate and up of one expert together with clamp) and SCALE (multiply by the routing weight).
#pragma once
#include "pym_cuda_common.cuh"

enum { PYM_EPI_NONE = 0, PYM_EPI_SWIGLU = 1, PYM_EPI_SCALE = 2 };

struct PymMv {
  const uint8_t* wbase; size_t wstride;      // matrix m is at wbase + m*wstride when wptrs == nullptr
  const uint8_t* const* wptrs;               // optional table of device (or mapped host) pointers, nullptr entry skips the matrix
  const uint8_t* const* wptrs2;              // second table (up projection) for PYM_EPI_SWIGLU
  const int8_t* xq; const float* xd;         // activations: xq[t*K + k], xd[t*(K/32) + k/32]
  long long xq_ms, xd_ms; int xdiv;          // matrix m reads the activation block number m / xdiv (xdiv >= nmat means one shared activation)
  float* y; long long y_ms;                  // y[m*y_ms + t*rows + row]
  const float* rw; int rw_ts, rw_ms;         // PYM_EPI_SCALE: y *= rw[t*rw_ts + m*rw_ms]
  float limit;                               // SWIGLU clamp (0 = none)
  int rows, K, nt;
};

// ---------------------------------------------------------------- shared memory table staging
template <int F> __device__ __forceinline__ PymTbl pym_stage_tables() {
  PymTbl T; T.g2xxs = nullptr; T.g2xs = nullptr; T.g2s = nullptr; T.g3xxs = nullptr; T.g3s = nullptr;
  for (int i = 0; i < 4; i++) { T.t_iq4nl[i] = 0; T.t_fp4[i] = 0; }
  if constexpr (F == PQ_IQ2_XXS) {
    __shared__ uint64_t s[256]; for (int i = threadIdx.x; i < 256; i += blockDim.x) s[i] = pym_iq2xxs_grid[i]; __syncthreads(); T.g2xxs = s;
  } else if constexpr (F == PQ_IQ2_XS) {
    __shared__ uint64_t s[512]; for (int i = threadIdx.x; i < 512; i += blockDim.x) s[i] = pym_iq2xs_grid[i]; __syncthreads(); T.g2xs = s;
  } else if constexpr (F == PQ_IQ2_S) {
    __shared__ uint64_t s[1024]; for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = pym_iq2s_grid[i]; __syncthreads(); T.g2s = s;
  } else if constexpr (F == PQ_IQ3_XXS) {
    __shared__ uint32_t s[256]; for (int i = threadIdx.x; i < 256; i += blockDim.x) s[i] = pym_iq3xxs_grid[i]; __syncthreads(); T.g3xxs = s;
  } else if constexpr (F == PQ_IQ3_S) {
    __shared__ uint32_t s[512]; for (int i = threadIdx.x; i < 512; i += blockDim.x) s[i] = pym_iq3s_grid[i]; __syncthreads(); T.g3s = s;
  } else if constexpr (F == PQ_IQ4_NL) {
    for (int i = 0; i < 4; i++) T.t_iq4nl[i] = (uint32_t)(uint8_t)pym_kvalues_iq4nl[4 * i] | ((uint32_t)(uint8_t)pym_kvalues_iq4nl[4 * i + 1] << 8) |
                                               ((uint32_t)(uint8_t)pym_kvalues_iq4nl[4 * i + 2] << 16) | ((uint32_t)(uint8_t)pym_kvalues_iq4nl[4 * i + 3] << 24);
  } else if constexpr (F == PQ_MXFP4) {
    for (int i = 0; i < 4; i++) T.t_fp4[i] = (uint32_t)(uint8_t)pym_kvalues_fp4[4 * i] | ((uint32_t)(uint8_t)pym_kvalues_fp4[4 * i + 1] << 8) |
                                             ((uint32_t)(uint8_t)pym_kvalues_fp4[4 * i + 2] << 16) | ((uint32_t)(uint8_t)pym_kvalues_fp4[4 * i + 3] << 24);
  }
  return T;
}

// ---------------------------------------------------------------- activation quantiser: x float [nt][K] -> int8 + one scale per 32
// one warp per 32 values. x_ts = token stride of x in floats.
__global__ void pym_k_quant_act(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int K, int nt, long long x_ts) {
  const int lane = threadIdx.x & 31;
  const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = K >> 5;
  if (gw >= (long long)nt * nb) return;
  const int t = (int)(gw / nb), b = (int)(gw % nb);
  float v = x[(long long)t * x_ts + b * 32 + lane];
  float amax = pym_warp_max(fabsf(v));
  float id = amax > 0.f ? 127.0f / amax : 0.f;
  q[(long long)t * K + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
  if (lane == 0) d[(long long)t * nb + b] = amax / 127.0f;
}

__global__ void pym_k_quant_act_masked(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int K, int max_nt, const int* __restrict__ d_nrows, long long x_ts) {
  const int lane = threadIdx.x & 31;
  const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = K >> 5;
  const int actual_nt = d_nrows ? min(max_nt, *d_nrows) : max_nt;
  if (gw >= (long long)actual_nt * nb) return;
  const int t = (int)(gw / nb), b = (int)(gw % nb);
  float v = x[(long long)t * x_ts + b * 32 + lane];
  float amax = pym_warp_max(fabsf(v));
  float id = amax > 0.f ? 127.0f / amax : 0.f;
  q[(long long)t * K + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
  if (lane == 0) d[(long long)t * nb + b] = amax / 127.0f;
}

__global__ void pym_k_quant_act_ptrs(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int K, int nt, const uint8_t* const* __restrict__ wptrs, long long x_ts) {
  const int lane = threadIdx.x & 31;
  const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = K >> 5;
  if (gw >= (long long)nt * nb) return;
  const int t = (int)(gw / nb), b = (int)(gw % nb);
  if (wptrs && wptrs[t] == nullptr) return;
  float v = x[(long long)t * x_ts + b * 32 + lane];
  float amax = pym_warp_max(fabsf(v));
  float id = amax > 0.f ? 127.0f / amax : 0.f;
  q[(long long)t * K + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
  if (lane == 0) d[(long long)t * nb + b] = amax / 127.0f;
}

// Group-major [ng][nt][rpg] -> token-major [nt][ng*rpg] int8 + scale per 32 (fuses transpose + quant for multi-token wo_a)
__global__ void pym_k_quant_act_groups(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int ng, int rpg, int nt) {
  const int lane = threadIdx.x & 31;
  const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int K = ng * rpg, nb = K >> 5, nbg = rpg >> 5;
  if (gw >= (long long)nt * nb) return;
  const int t = (int)(gw / nb), b = (int)(gw % nb);
  const int g = b / nbg, bg = b % nbg;
  float v = x[((long long)g * nt + t) * rpg + bg * 32 + lane];
  float amax = pym_warp_max(fabsf(v));
  float id = amax > 0.f ? 127.0f / amax : 0.f;
  q[(long long)t * K + b * 32 + lane] = (int8_t)__float2int_rn(v * id);
  if (lane == 0) d[(long long)t * nb + b] = amax / 127.0f;
}

// ---------------------------------------------------------------- matrix-vector, dp4a, 1 to 4 tokens
template <int F, int NT, int RW, int EPI, int NW = 4>
__global__ void __launch_bounds__(NW * 32) pym_k_mv(PymMv p) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  const int m = blockIdx.y;
  const uint8_t* W = p.wptrs ? p.wptrs[m] : p.wbase + (size_t)m * p.wstride;
  const uint8_t* W2 = nullptr;
  if (EPI == PYM_EPI_SWIGLU) W2 = p.wptrs2[m];
  if (W == nullptr || (EPI == PYM_EPI_SWIGLU && W2 == nullptr)) return;     // block uniform, before any barrier
  PymTbl T = pym_stage_tables<F>();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row0 = (blockIdx.x * NW + warp) * RW;
  if (row0 >= p.rows) return;
  const int K = p.K, nb = K / BK, rows = p.rows;
  const int8_t* xq = p.xq + (long long)(m / p.xdiv) * p.xq_ms;
  const float* xd = p.xd + (long long)(m / p.xdiv) * p.xd_ms;

  const uint8_t* wr[RW]; const uint8_t* wa[RW]; const uint8_t* wr2[RW]; const uint8_t* wa2[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) {
    int row = min(row0 + r, rows - 1);
    if (F == PQ_Q8_0_SOA) {
      wr[r] = W + (size_t)row * nb * 32; wa[r] = W + (size_t)rows * nb * 32 + (size_t)row * nb * 2;
      if (EPI == PYM_EPI_SWIGLU) { wr2[r] = W2 + (size_t)row * nb * 32; wa2[r] = W2 + (size_t)rows * nb * 32 + (size_t)row * nb * 2; }
    } else {
      wr[r] = W + (size_t)row * nb * BB; wa[r] = nullptr;
      if (EPI == PYM_EPI_SWIGLU) { wr2[r] = W2 + (size_t)row * nb * BB; wa2[r] = nullptr; }
    }
  }
  float acc[RW][NT], acc2[RW][NT];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < NT; t++) { acc[r][t] = 0.f; acc2[r][t] = 0.f; }

  if constexpr (F == PQ_Q8_0_SOA) {
    const bool aligned16 = ((((uintptr_t)W | (uintptr_t)xq) & 15u) == 0)
        && ((EPI != PYM_EPI_SWIGLU) || (((uintptr_t)W2 & 15u) == 0));
    if (aligned16) {
      if constexpr (NT <= 2) {
#pragma unroll 2
        for (int b = lane; b < nb; b += 32) {
          int4 a0[NT], a1[NT]; float dx[NT];
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const int tt = min(t, p.nt - 1);
            const int8_t* xp = xq + (long long)tt * K + (long long)b * 32;
            a0[t] = *(const int4*)xp;
            a1[t] = *(const int4*)(xp + 16);
            dx[t] = xd[(long long)tt * nb + b];
          }
#pragma unroll
          for (int r = 0; r < RW; r++) {
            const float sc = pym_h2f((uint16_t)pym_ld16(wa[r] + b * 2));
            const int4 w0 = *(const int4*)(wr[r] + (size_t)b * 32);
            const int4 w1 = *(const int4*)(wr[r] + (size_t)b * 32 + 16);
#pragma unroll
            for (int t = 0; t < NT; t++) {
              int s = pym_dp4a(w0.x, a0[t].x, pym_dp4a(w0.y, a0[t].y, pym_dp4a(w0.z, a0[t].z, pym_dp4a(w0.w, a0[t].w, 0))));
              s = pym_dp4a(w1.x, a1[t].x, pym_dp4a(w1.y, a1[t].y, pym_dp4a(w1.z, a1[t].z, pym_dp4a(w1.w, a1[t].w, s))));
              acc[r][t] = fmaf(sc * dx[t], (float)s, acc[r][t]);
            }
            if constexpr (EPI == PYM_EPI_SWIGLU) {
              const float sc2 = pym_h2f((uint16_t)pym_ld16(wa2[r] + b * 2));
              const int4 u0 = *(const int4*)(wr2[r] + (size_t)b * 32);
              const int4 u1 = *(const int4*)(wr2[r] + (size_t)b * 32 + 16);
#pragma unroll
              for (int t = 0; t < NT; t++) {
                int s = pym_dp4a(u0.x, a0[t].x, pym_dp4a(u0.y, a0[t].y, pym_dp4a(u0.z, a0[t].z, pym_dp4a(u0.w, a0[t].w, 0))));
                s = pym_dp4a(u1.x, a1[t].x, pym_dp4a(u1.y, a1[t].y, pym_dp4a(u1.z, a1[t].z, pym_dp4a(u1.w, a1[t].w, s))));
                acc2[r][t] = fmaf(sc2 * dx[t], (float)s, acc2[r][t]);
              }
            }
          }
        }
      } else {
        for (int b = lane; b < nb; b += 32) {
          float dx[NT];
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const int tt = min(t, p.nt - 1);
            dx[t] = xd[(long long)tt * nb + b];
          }
#pragma unroll
          for (int r = 0; r < RW; r++) {
            const float sc = pym_h2f((uint16_t)pym_ld16(wa[r] + b * 2));
            const int4 w0 = *(const int4*)(wr[r] + (size_t)b * 32);
            const int4 w1 = *(const int4*)(wr[r] + (size_t)b * 32 + 16);
#pragma unroll
            for (int t = 0; t < NT; t++) {
              const int tt = min(t, p.nt - 1);
              const int8_t* xp = xq + (long long)tt * K + (long long)b * 32;
              const int4 a0 = *(const int4*)xp;
              const int4 a1 = *(const int4*)(xp + 16);
              int s = pym_dp4a(w0.x, a0.x, pym_dp4a(w0.y, a0.y, pym_dp4a(w0.z, a0.z, pym_dp4a(w0.w, a0.w, 0))));
              s = pym_dp4a(w1.x, a1.x, pym_dp4a(w1.y, a1.y, pym_dp4a(w1.z, a1.z, pym_dp4a(w1.w, a1.w, s))));
              acc[r][t] = fmaf(sc * dx[t], (float)s, acc[r][t]);
            }
            if constexpr (EPI == PYM_EPI_SWIGLU) {
              const float sc2 = pym_h2f((uint16_t)pym_ld16(wa2[r] + b * 2));
              const int4 u0 = *(const int4*)(wr2[r] + (size_t)b * 32);
              const int4 u1 = *(const int4*)(wr2[r] + (size_t)b * 32 + 16);
#pragma unroll
              for (int t = 0; t < NT; t++) {
                const int tt = min(t, p.nt - 1);
                const int8_t* xp = xq + (long long)tt * K + (long long)b * 32;
                const int4 a0 = *(const int4*)xp;
                const int4 a1 = *(const int4*)(xp + 16);
                int s = pym_dp4a(u0.x, a0.x, pym_dp4a(u0.y, a0.y, pym_dp4a(u0.z, a0.z, pym_dp4a(u0.w, a0.w, 0))));
                s = pym_dp4a(u1.x, a1.x, pym_dp4a(u1.y, a1.y, pym_dp4a(u1.z, a1.z, pym_dp4a(u1.w, a1.w, s))));
                acc2[r][t] = fmaf(sc2 * dx[t], (float)s, acc2[r][t]);
              }
            }
          }
        }
      }
    } else {
      const int units = K >> 3;
#pragma unroll 2
      for (int g = lane; g < units; g += 32) {
        const int b = g / UPB, u = g % UPB;
        int ao0, ao1; pym_unit_off<F>(u, ao0, ao1);
        const int kb = b * BK;
        int a0[NT], a1[NT]; float dx[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const int tt = min(t, p.nt - 1);
          const int2 v2 = *(const int2*)(xq + (long long)tt * K + kb + ao0); a0[t] = v2.x; a1[t] = v2.y;
          dx[t] = xd[(long long)tt * (K >> 5) + ((kb + ao0) >> 5)];
        }
#pragma unroll
        for (int r = 0; r < RW; r++) {
          PymU8 o; pym_decode8<F>(wr[r] + b * 32, wa[r] + b * 2, u, T, o);
#pragma unroll
          for (int t = 0; t < NT; t++) {
            int s = pym_dp4a(o.w0, a0[t], pym_dp4a(o.w1, a1[t], 0));
            acc[r][t] = fmaf(o.sc * (float)s, dx[t], acc[r][t]);
          }
          if constexpr (EPI == PYM_EPI_SWIGLU) {
            PymU8 o2; pym_decode8<F>(wr2[r] + b * 32, wa2[r] + b * 2, u, T, o2);
#pragma unroll
            for (int t = 0; t < NT; t++) {
              int s = pym_dp4a(o2.w0, a0[t], pym_dp4a(o2.w1, a1[t], 0));
              acc2[r][t] = fmaf(o2.sc * (float)s, dx[t], acc2[r][t]);
            }
          }
        }
      }
    }
  } else {
  const int units = K >> 3;
#pragma unroll 2
  for (int g = lane; g < units; g += 32) {
    const int b = g / UPB, u = g % UPB;
    int ao0, ao1; pym_unit_off<F>(u, ao0, ao1);
    const int kb = b * BK;
    int a0[NT], a1[NT], xs[NT]; float dx[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const int tt = min(t, p.nt - 1);
      if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
        a0[t] = *(const int*)(xq + (long long)tt * K + kb + ao0);
        a1[t] = *(const int*)(xq + (long long)tt * K + kb + ao1);
      } else {                                           // ao1 = ao0 + 4 and ao0 is a multiple of 8: one 8 byte load (activation buffers are 8 byte aligned)
        const int2 v2 = *(const int2*)(xq + (long long)tt * K + kb + ao0); a0[t] = v2.x; a1[t] = v2.y;
      }
      dx[t] = xd[(long long)tt * (K >> 5) + ((kb + ao0) >> 5)];
      xs[t] = 0;
      if (F == PQ_Q2_K) xs[t] = pym_dp4a(0x01010101, a0[t], pym_dp4a(0x01010101, a1[t], 0));
    }
#pragma unroll
    for (int r = 0; r < RW; r++) {
      PymU8 o;
      pym_decode8<F>(wr[r] + (size_t)b * BB, nullptr, u, T, o);
#pragma unroll
      for (int t = 0; t < NT; t++) {
        int s = pym_dp4a(o.w0, a0[t], pym_dp4a(o.w1, a1[t], 0));
        float v = o.sc * (float)s;
        if (F == PQ_Q2_K) v -= o.mn * (float)xs[t];
        acc[r][t] = fmaf(v, dx[t], acc[r][t]);
      }
      if (EPI == PYM_EPI_SWIGLU) {
        PymU8 o2;
        pym_decode8<F>(wr2[r] + (size_t)b * BB, nullptr, u, T, o2);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          int s = pym_dp4a(o2.w0, a0[t], pym_dp4a(o2.w1, a1[t], 0));
          float v = o2.sc * (float)s;
          if (F == PQ_Q2_K) v -= o2.mn * (float)xs[t];
          acc2[r][t] = fmaf(v, dx[t], acc2[r][t]);
        }
      }
    }
  }
  }
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < NT; t++) { acc[r][t] = pym_warp_sum(acc[r][t]); if (EPI == PYM_EPI_SWIGLU) acc2[r][t] = pym_warp_sum(acc2[r][t]); }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int row = row0 + r;
      if (row >= rows) continue;
#pragma unroll
      for (int t = 0; t < NT; t++) {
        if (t >= p.nt) continue;
        float v = acc[r][t];
        if (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[r][t];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        if (EPI == PYM_EPI_SCALE) v *= p.rw[(long long)t * p.rw_ts + (long long)m * p.rw_ms];
        p.y[(long long)m * p.y_ms + (long long)t * rows + row] = v;
      }
    }
  }
}

// ---------------------------------------------------------------- sparse-active grouped matrix-vector (Packed CSR)
// Computes ONLY the active tokens for each unique expert u = blockIdx.y.
// If u_toks != nullptr: input row is u_toks[off + t0 + i]; else input row is packed (off + t0 + i).
// Output row is always packed: p.y[(off + t0 + i) * rows + row].
template <int F, int NT, int EPI, int RW = 2>
__device__ __forceinline__ void pym_mv_tile_grouped(
    const PymMv& p, const PymTbl& T,
    const uint8_t* const wr[RW], const uint8_t* const wa[RW],
    const uint8_t* const wr2[RW], const uint8_t* const wa2[RW],
    int row0, int rows, int K, int nb,
    const int* __restrict__ u_toks, int off, int t0, int tile_cnt) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  const int lane = threadIdx.x & 31;
  int in_row[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const int idx = off + t0 + min(t, tile_cnt - 1);
    in_row[t] = u_toks ? u_toks[idx] : idx;
  }
  float acc[RW][NT], acc2[RW][NT];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < NT; t++) { acc[r][t] = 0.f; acc2[r][t] = 0.f; }

  const int units = K >> 3;
  if constexpr (NT > 4 && EPI == PYM_EPI_SWIGLU) {
    for (int g = lane; g < units; g += 32) {
      const int b = g / UPB, u = g % UPB;
      int ao0, ao1; pym_unit_off<F>(u, ao0, ao1);
      const int kb = b * BK;
      float dx[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        dx[t] = p.xd[(long long)in_row[t] * (K >> 5) + ((kb + ao0) >> 5)];
      }
#pragma unroll
      for (int r = 0; r < RW; r++) {
        PymU8 o;
        if (F == PQ_Q8_0_SOA) pym_decode8<F>(wr[r] + b * 32, wa[r] + b * 2, u, T, o);
        else pym_decode8<F>(wr[r] + (size_t)b * BB, nullptr, u, T, o);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const int tt = in_row[t];
          int a0, a1;
          if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
            a0 = *(const int*)(p.xq + (long long)tt * K + kb + ao0);
            a1 = *(const int*)(p.xq + (long long)tt * K + kb + ao1);
          } else {
            const int2 v2 = *(const int2*)(p.xq + (long long)tt * K + kb + ao0); a0 = v2.x; a1 = v2.y;
          }
          int s = pym_dp4a(o.w0, a0, pym_dp4a(o.w1, a1, 0));
          float v = o.sc * (float)s;
          if constexpr (F == PQ_Q2_K) {
            const int xs = pym_dp4a(0x01010101, a0, pym_dp4a(0x01010101, a1, 0));
            v -= o.mn * (float)xs;
          }
          acc[r][t] = fmaf(v, dx[t], acc[r][t]);
        }
        PymU8 o2;
        if (F == PQ_Q8_0_SOA) pym_decode8<F>(wr2[r] + b * 32, wa2[r] + b * 2, u, T, o2);
        else pym_decode8<F>(wr2[r] + (size_t)b * BB, nullptr, u, T, o2);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const int tt = in_row[t];
          int a0, a1;
          if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
            a0 = *(const int*)(p.xq + (long long)tt * K + kb + ao0);
            a1 = *(const int*)(p.xq + (long long)tt * K + kb + ao1);
          } else {
            const int2 v2 = *(const int2*)(p.xq + (long long)tt * K + kb + ao0); a0 = v2.x; a1 = v2.y;
          }
          int s = pym_dp4a(o2.w0, a0, pym_dp4a(o2.w1, a1, 0));
          float v = o2.sc * (float)s;
          if constexpr (F == PQ_Q2_K) {
            const int xs = pym_dp4a(0x01010101, a0, pym_dp4a(0x01010101, a1, 0));
            v -= o2.mn * (float)xs;
          }
          acc2[r][t] = fmaf(v, dx[t], acc2[r][t]);
        }
      }
    }
  } else {
#pragma unroll 2
  for (int g = lane; g < units; g += 32) {
    const int b = g / UPB, u = g % UPB;
    int ao0, ao1; pym_unit_off<F>(u, ao0, ao1);
    const int kb = b * BK;
    int a0[NT], a1[NT], xs[NT]; float dx[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const int tt = in_row[t];
      if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
        a0[t] = *(const int*)(p.xq + (long long)tt * K + kb + ao0);
        a1[t] = *(const int*)(p.xq + (long long)tt * K + kb + ao1);
      } else {
        const int2 v2 = *(const int2*)(p.xq + (long long)tt * K + kb + ao0); a0[t] = v2.x; a1[t] = v2.y;
      }
      dx[t] = p.xd[(long long)tt * (K >> 5) + ((kb + ao0) >> 5)];
      xs[t] = 0;
      if (F == PQ_Q2_K) xs[t] = pym_dp4a(0x01010101, a0[t], pym_dp4a(0x01010101, a1[t], 0));
    }
#pragma unroll
    for (int r = 0; r < RW; r++) {
      PymU8 o;
      if (F == PQ_Q8_0_SOA) pym_decode8<F>(wr[r] + b * 32, wa[r] + b * 2, u, T, o);
      else pym_decode8<F>(wr[r] + (size_t)b * BB, nullptr, u, T, o);
#pragma unroll
      for (int t = 0; t < NT; t++) {
        int s = pym_dp4a(o.w0, a0[t], pym_dp4a(o.w1, a1[t], 0));
        float v = o.sc * (float)s;
        if (F == PQ_Q2_K) v -= o.mn * (float)xs[t];
        acc[r][t] = fmaf(v, dx[t], acc[r][t]);
      }
      if constexpr (EPI == PYM_EPI_SWIGLU) {
        PymU8 o2;
        if (F == PQ_Q8_0_SOA) pym_decode8<F>(wr2[r] + b * 32, wa2[r] + b * 2, u, T, o2);
        else pym_decode8<F>(wr2[r] + (size_t)b * BB, nullptr, u, T, o2);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          int s = pym_dp4a(o2.w0, a0[t], pym_dp4a(o2.w1, a1[t], 0));
          float v = o2.sc * (float)s;
          if (F == PQ_Q2_K) v -= o2.mn * (float)xs[t];
          acc2[r][t] = fmaf(v, dx[t], acc2[r][t]);
        }
      }
    }
  }
  }
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < NT; t++) {
      acc[r][t] = pym_warp_sum(acc[r][t]);
      if constexpr (EPI == PYM_EPI_SWIGLU) acc2[r][t] = pym_warp_sum(acc2[r][t]);
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int row = row0 + r;
      if (row >= rows) continue;
#pragma unroll
      for (int t = 0; t < NT; t++) {
        if (t >= tile_cnt) continue;
        float v = acc[r][t];
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[r][t];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        p.y[(long long)(off + t0 + t) * rows + row] = v;
      }
    }
  }
}

__host__ __device__ __forceinline__ int pym_mm_grouped_split(int cnt) {
  if (cnt < 5) return 0;
  const int rem = cnt & 15;
  return (rem >= 1 && rem <= 4) ? (cnt & ~15) : cnt;
}

template <int F, int EPI, int MAX_NT = 4, int RW = 2>
__global__ void __launch_bounds__(128) pym_k_mv_grouped(
    PymMv p, const int* __restrict__ u_off, const int* __restrict__ u_cnt, const int* __restrict__ u_toks, int mm_active = 0) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB;
  const int m = blockIdx.y;
  int cnt = u_cnt[m];
  int off = u_off[m];
  const uint8_t* W = p.wptrs ? p.wptrs[m] : p.wbase + (size_t)m * p.wstride;
  const uint8_t* W2 = nullptr;
  if constexpr (EPI == PYM_EPI_SWIGLU) W2 = p.wptrs2[m];
  if (cnt <= 0 || W == nullptr || (EPI == PYM_EPI_SWIGLU && W2 == nullptr)) return;
  if (mm_active) {
    const int t_start = pym_mm_grouped_split(cnt);
    if (t_start >= cnt) return;
    off += t_start;
    cnt -= t_start;
  }
  PymTbl T = pym_stage_tables<F>();
  const int warp = threadIdx.x >> 5;
  const int row0 = (blockIdx.x * 4 + warp) * RW;
  if (row0 >= p.rows) return;
  const int K = p.K, nb = K / BK, rows = p.rows;

  const uint8_t* wr[RW]; const uint8_t* wa[RW]; const uint8_t* wr2[RW]; const uint8_t* wa2[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) {
    int row = min(row0 + r, rows - 1);
    if (F == PQ_Q8_0_SOA) {
      wr[r] = W + (size_t)row * nb * 32; wa[r] = W + (size_t)rows * nb * 32 + (size_t)row * nb * 2;
      if constexpr (EPI == PYM_EPI_SWIGLU) { wr2[r] = W2 + (size_t)row * nb * 32; wa2[r] = W2 + (size_t)rows * nb * 32 + (size_t)row * nb * 2; }
    } else {
      wr[r] = W + (size_t)row * nb * BB; wa[r] = nullptr;
      if constexpr (EPI == PYM_EPI_SWIGLU) { wr2[r] = W2 + (size_t)row * nb * BB; wa2[r] = nullptr; }
    }
  }

  if constexpr (MAX_NT >= 6) {
    if (cnt == 5 || cnt == 6) {
      pym_mv_tile_grouped<F, 6, EPI, RW>(p, T, wr, wa, wr2, wa2, row0, rows, K, nb, u_toks, off, 0, cnt);
      return;
    }
  }
  int t0 = 0;
  for (; t0 + 4 <= cnt; t0 += 4) {
    pym_mv_tile_grouped<F, 4, EPI, RW>(p, T, wr, wa, wr2, wa2, row0, rows, K, nb, u_toks, off, t0, 4);
  }
  const int rem = cnt - t0;
  if (rem == 3) {
    pym_mv_tile_grouped<F, 4, EPI, RW>(p, T, wr, wa, wr2, wa2, row0, rows, K, nb, u_toks, off, t0, 3);
  } else if (rem == 2) {
    pym_mv_tile_grouped<F, 2, EPI, RW>(p, T, wr, wa, wr2, wa2, row0, rows, K, nb, u_toks, off, t0, 2);
  } else if (rem == 1) {
    pym_mv_tile_grouped<F, 1, EPI, RW>(p, T, wr, wa, wr2, wa2, row0, rows, K, nb, u_toks, off, t0, 1);
  }
}

// ---------------------------------------------------------------- small batch matrix-matrix on int8 tensor cores (tokens 5..16)
// m8n8k16 int8 MMA (available on sm_75 and every later chip). A fragment = 4 weights of one row (one 32 bit word), B fragment = 4 activations of one token.
// Each warp owns 16 rows (two m8 tiles), the weights of a row are decoded exactly once per 8 or 16 tokens.
__device__ __forceinline__ void pym_mma_s8_m8n8k16(int& c0, int& c1, int a, int b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(c0), "=r"(c1) : "r"(a), "r"(b), "r"(0), "r"(0));
#else
  c0 = 0; c1 = 0;
#endif
}

// 4 weights (one word) at position kpos (multiple of 4) inside the block, with their scale
template <int F> __device__ __forceinline__ void pym_piece4(const uint8_t* blk, const uint8_t* aux, int kpos, const PymTbl& T, int& w, float& sc, float& mn) {
  if constexpr (F == PQ_Q8_0) {
    sc = pym_h2f((uint16_t)pym_ld16(blk)); mn = 0.f; w = (int)pym_ld32_2(blk + 2 + kpos);
  } else if constexpr (F == PQ_Q8_0_SOA) {
    sc = pym_h2f((uint16_t)pym_ld16(aux)); mn = 0.f; w = (int)pym_ld32_4(blk + kpos);
  } else if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
    PymU8 o; pym_decode8<F>(blk, aux, (kpos & 15) >> 2, T, o); w = (kpos & 16) ? o.w1 : o.w0; sc = o.sc; mn = o.mn;
  } else {
    PymU8 o; pym_decode8<F>(blk, aux, kpos >> 3, T, o); w = (kpos & 4) ? o.w1 : o.w0; sc = o.sc; mn = o.mn;
  }
}

template <int F, int NTILES, int EPI = 0>
__global__ void __launch_bounds__(128) pym_k_mm(PymMv p) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB;
  const int m = blockIdx.y;
  const uint8_t* W = p.wptrs ? p.wptrs[m] : p.wbase + (size_t)m * p.wstride;
  const uint8_t* W2 = nullptr;
  if constexpr (EPI == PYM_EPI_SWIGLU) W2 = p.wptrs2[m];
  if (W == nullptr || (EPI == PYM_EPI_SWIGLU && W2 == nullptr)) return;
  PymTbl T = pym_stage_tables<F>();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, kq = lane & 3;
  const int row0 = (blockIdx.x * 4 + warp) * 16;
  if (row0 >= p.rows) return;
  const int K = p.K, nb = K / BK, rows = p.rows;
  const int8_t* xq = p.xq + (long long)(m / p.xdiv) * p.xq_ms;
  const float* xd = p.xd + (long long)(m / p.xdiv) * p.xd_ms;
  const int rA = min(row0 + gid, rows - 1), rB = min(row0 + gid + 8, rows - 1);
  const uint8_t *wA, *wB, *aA = nullptr, *aB = nullptr;
  const uint8_t *wA2 = nullptr, *wB2 = nullptr, *aA2 = nullptr, *aB2 = nullptr;
  if (F == PQ_Q8_0_SOA) {
    wA = W + (size_t)rA * nb * 32; wB = W + (size_t)rB * nb * 32;
    aA = W + (size_t)rows * nb * 32 + (size_t)rA * nb * 2; aB = W + (size_t)rows * nb * 32 + (size_t)rB * nb * 2;
    if constexpr (EPI == PYM_EPI_SWIGLU) {
      wA2 = W2 + (size_t)rA * nb * 32; wB2 = W2 + (size_t)rB * nb * 32;
      aA2 = W2 + (size_t)rows * nb * 32 + (size_t)rA * nb * 2; aB2 = W2 + (size_t)rows * nb * 32 + (size_t)rB * nb * 2;
    }
  } else {
    wA = W + (size_t)rA * nb * BB; wB = W + (size_t)rB * nb * BB;
    if constexpr (EPI == PYM_EPI_SWIGLU) { wA2 = W2 + (size_t)rA * nb * BB; wB2 = W2 + (size_t)rB * nb * BB; }
  }

  float acc[NTILES][4];
  float acc2[NTILES][4];
#pragma unroll
  for (int n = 0; n < NTILES; n++) {
    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    if constexpr (EPI == PYM_EPI_SWIGLU) { acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.f; }
  }
  const int ng = K >> 5;
  constexpr bool SH = (F == PQ_Q2_K || F == PQ_Q6_K || F == PQ_IQ2_XS || F == PQ_IQ2_S);
#pragma unroll 2
  for (int g32 = 0; g32 < ng; g32++) {
    const int kb = g32 * 32, b = kb / BK, kin = kb % BK, u = (kin >> 3) + kq;
    float dxv[NTILES][2];
#pragma unroll
    for (int n = 0; n < NTILES; n++)
#pragma unroll
      for (int j = 0; j < 2; j++) { int tt = min(n * 8 + 2 * kq + j, p.nt - 1); dxv[n][j] = xd[(long long)tt * ng + g32]; }
    PymU8 oA, oB, oA2, oB2;
    if (F == PQ_Q8_0_SOA) {
      pym_decode8<F>(wA + b * 32, aA + b * 2, u, T, oA); pym_decode8<F>(wB + b * 32, aB + b * 2, u, T, oB);
      if constexpr (EPI == PYM_EPI_SWIGLU) { pym_decode8<F>(wA2 + b * 32, aA2 + b * 2, u, T, oA2); pym_decode8<F>(wB2 + b * 32, aB2 + b * 2, u, T, oB2); }
    } else {
      pym_decode8<F>(wA + (size_t)b * BB, nullptr, u, T, oA); pym_decode8<F>(wB + (size_t)b * BB, nullptr, u, T, oB);
      if constexpr (EPI == PYM_EPI_SWIGLU) { pym_decode8<F>(wA2 + (size_t)b * BB, nullptr, u, T, oA2); pym_decode8<F>(wB2 + (size_t)b * BB, nullptr, u, T, oB2); }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int wa_, wb_, pos; float sA, sB, mA, mB;
      int wa2_ = 0, wb2_ = 0; float sA2 = 0.f, sB2 = 0.f, mA2 = 0.f, mB2 = 0.f;
      if constexpr (!SH) {
        wa_ = h ? oA.w1 : oA.w0; wb_ = h ? oB.w1 : oB.w0; sA = oA.sc; mA = oA.mn; sB = oB.sc; mB = oB.mn; pos = (kb - kin) + (h ? oA.ao1 : oA.ao0);
        if constexpr (EPI == PYM_EPI_SWIGLU) { wa2_ = h ? oA2.w1 : oA2.w0; wb2_ = h ? oB2.w1 : oB2.w0; sA2 = oA2.sc; mA2 = oA2.mn; sB2 = oB2.sc; mB2 = oB2.mn; }
      } else {
        const int src = (lane & ~3) | (2 * h + (kq >> 1)); const bool odd = (kq & 1) != 0;
        const int a0 = __shfl_sync(PYM_FULL, oA.w0, src), a1 = __shfl_sync(PYM_FULL, oA.w1, src), b0 = __shfl_sync(PYM_FULL, oB.w0, src), b1 = __shfl_sync(PYM_FULL, oB.w1, src);
        wa_ = odd ? a1 : a0; wb_ = odd ? b1 : b0;
        sA = __shfl_sync(PYM_FULL, oA.sc, src); sB = __shfl_sync(PYM_FULL, oB.sc, src); mA = __shfl_sync(PYM_FULL, oA.mn, src); mB = __shfl_sync(PYM_FULL, oB.mn, src);
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          const int a20 = __shfl_sync(PYM_FULL, oA2.w0, src), a21 = __shfl_sync(PYM_FULL, oA2.w1, src), b20 = __shfl_sync(PYM_FULL, oB2.w0, src), b21 = __shfl_sync(PYM_FULL, oB2.w1, src);
          wa2_ = odd ? a21 : a20; wb2_ = odd ? b21 : b20;
          sA2 = __shfl_sync(PYM_FULL, oA2.sc, src); sB2 = __shfl_sync(PYM_FULL, oB2.sc, src); mA2 = __shfl_sync(PYM_FULL, oA2.mn, src); mB2 = __shfl_sync(PYM_FULL, oB2.mn, src);
        }
        pos = kb + 16 * h + 4 * kq;
      }
#pragma unroll
      for (int n = 0; n < NTILES; n++) {
        const int tb = min(n * 8 + gid, p.nt - 1);
        int bw = *(const int*)(xq + (long long)tb * K + pos);
        int c0, c1, c2, c3;
        pym_mma_s8_m8n8k16(c0, c1, wa_, bw);
        pym_mma_s8_m8n8k16(c2, c3, wb_, bw);
        float fa0 = sA * (float)c0, fa1 = sA * (float)c1, fb0 = sB * (float)c2, fb1 = sB * (float)c3;
        int s0 = 0, s1 = 0;
        if (F == PQ_Q2_K) {
          const int t0 = min(n * 8 + 2 * kq, p.nt - 1), t1 = min(n * 8 + 2 * kq + 1, p.nt - 1);
          const int* x0 = (const int*)(xq + (long long)t0 * K + kb + 16 * h); const int* x1 = (const int*)(xq + (long long)t1 * K + kb + 16 * h);
#pragma unroll
          for (int i = 0; i < 4; i++) { s0 = pym_dp4a(0x01010101, x0[i], s0); s1 = pym_dp4a(0x01010101, x1[i], s1); }
          fa0 -= mA * (float)s0; fa1 -= mA * (float)s1; fb0 -= mB * (float)s0; fb1 -= mB * (float)s1;
        }
        acc[n][0] = fmaf(fa0, dxv[n][0], acc[n][0]); acc[n][1] = fmaf(fa1, dxv[n][1], acc[n][1]);
        acc[n][2] = fmaf(fb0, dxv[n][0], acc[n][2]); acc[n][3] = fmaf(fb1, dxv[n][1], acc[n][3]);
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          int d0, d1, d2, d3;
          pym_mma_s8_m8n8k16(d0, d1, wa2_, bw);
          pym_mma_s8_m8n8k16(d2, d3, wb2_, bw);
          float fa0_2 = sA2 * (float)d0, fa1_2 = sA2 * (float)d1, fb0_2 = sB2 * (float)d2, fb1_2 = sB2 * (float)d3;
          if (F == PQ_Q2_K) {
            fa0_2 -= mA2 * (float)s0; fa1_2 -= mA2 * (float)s1; fb0_2 -= mB2 * (float)s0; fb1_2 -= mB2 * (float)s1;
          }
          acc2[n][0] = fmaf(fa0_2, dxv[n][0], acc2[n][0]); acc2[n][1] = fmaf(fa1_2, dxv[n][1], acc2[n][1]);
          acc2[n][2] = fmaf(fb0_2, dxv[n][0], acc2[n][2]); acc2[n][3] = fmaf(fb1_2, dxv[n][1], acc2[n][3]);
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < NTILES; n++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int t = n * 8 + 2 * kq + j;
      if (t >= p.nt) continue;
      if (row0 + gid < rows) {
        float v = acc[n][j];
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[n][j];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        p.y[(long long)m * p.y_ms + (long long)t * rows + row0 + gid] = v;
      }
      if (row0 + gid + 8 < rows) {
        float v = acc[n][2 + j];
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[n][2 + j];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        p.y[(long long)m * p.y_ms + (long long)t * rows + row0 + gid + 8] = v;
      }
    }
}

static __device__ __forceinline__ int pym_grouped_in_row(int off, int cnt, int tl, const int* __restrict__ u_toks) {
  const int slot = off + min(tl, cnt - 1);
  return u_toks ? u_toks[slot] : slot;
}

template <int F, int NTILES, int EPI>
static __device__ __forceinline__ void pym_mm_grouped_tile(
    const PymMv& p, const PymTbl& T,
    const uint8_t* wA, const uint8_t* wB, const uint8_t* aA, const uint8_t* aB,
    const uint8_t* wA2, const uint8_t* wB2, const uint8_t* aA2, const uint8_t* aB2,
    int row0, int rows, int K, int off, int cnt, int t0, const int* __restrict__ u_toks) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB;
  const int lane = threadIdx.x & 31, gid = lane >> 2, kq = lane & 3;
  int tb_row[NTILES];
  int tt_row[NTILES][2];
#pragma unroll
  for (int n = 0; n < NTILES; n++) {
    tb_row[n] = pym_grouped_in_row(off, cnt, t0 + n * 8 + gid, u_toks);
    tt_row[n][0] = pym_grouped_in_row(off, cnt, t0 + n * 8 + 2 * kq, u_toks);
    tt_row[n][1] = pym_grouped_in_row(off, cnt, t0 + n * 8 + 2 * kq + 1, u_toks);
  }
  float acc[NTILES][4];
  float acc2[NTILES][4];
#pragma unroll
  for (int n = 0; n < NTILES; n++) {
    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    if constexpr (EPI == PYM_EPI_SWIGLU) { acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.f; }
  }
  const int ng = K >> 5;
  constexpr bool SH = (F == PQ_Q2_K || F == PQ_Q6_K || F == PQ_IQ2_XS || F == PQ_IQ2_S);
#pragma unroll 2
  for (int g32 = 0; g32 < ng; g32++) {
    const int kb = g32 * 32, b = kb / BK, kin = kb % BK, u = (kin >> 3) + kq;
    float dxv[NTILES][2];
#pragma unroll
    for (int n = 0; n < NTILES; n++)
#pragma unroll
      for (int j = 0; j < 2; j++) { dxv[n][j] = p.xd[(long long)tt_row[n][j] * ng + g32]; }
    PymU8 oA, oB, oA2, oB2;
    if (F == PQ_Q8_0_SOA) {
      pym_decode8<F>(wA + b * 32, aA + b * 2, u, T, oA); pym_decode8<F>(wB + b * 32, aB + b * 2, u, T, oB);
      if constexpr (EPI == PYM_EPI_SWIGLU) { pym_decode8<F>(wA2 + b * 32, aA2 + b * 2, u, T, oA2); pym_decode8<F>(wB2 + b * 32, aB2 + b * 2, u, T, oB2); }
    } else {
      pym_decode8<F>(wA + (size_t)b * BB, nullptr, u, T, oA); pym_decode8<F>(wB + (size_t)b * BB, nullptr, u, T, oB);
      if constexpr (EPI == PYM_EPI_SWIGLU) { pym_decode8<F>(wA2 + (size_t)b * BB, nullptr, u, T, oA2); pym_decode8<F>(wB2 + (size_t)b * BB, nullptr, u, T, oB2); }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int wa_, wb_, pos; float sA, sB, mA, mB;
      int wa2_ = 0, wb2_ = 0; float sA2 = 0.f, sB2 = 0.f, mA2 = 0.f, mB2 = 0.f;
      if constexpr (!SH) {
        wa_ = h ? oA.w1 : oA.w0; wb_ = h ? oB.w1 : oB.w0; sA = oA.sc; mA = oA.mn; sB = oB.sc; mB = oB.mn; pos = (kb - kin) + (h ? oA.ao1 : oA.ao0);
        if constexpr (EPI == PYM_EPI_SWIGLU) { wa2_ = h ? oA2.w1 : oA2.w0; wb2_ = h ? oB2.w1 : oB2.w0; sA2 = oA2.sc; mA2 = oA2.mn; sB2 = oB2.sc; mB2 = oB2.mn; }
      } else {
        const int src = (lane & ~3) | (2 * h + (kq >> 1)); const bool odd = (kq & 1) != 0;
        const int a0 = __shfl_sync(PYM_FULL, oA.w0, src), a1 = __shfl_sync(PYM_FULL, oA.w1, src), b0 = __shfl_sync(PYM_FULL, oB.w0, src), b1 = __shfl_sync(PYM_FULL, oB.w1, src);
        wa_ = odd ? a1 : a0; wb_ = odd ? b1 : b0;
        sA = __shfl_sync(PYM_FULL, oA.sc, src); sB = __shfl_sync(PYM_FULL, oB.sc, src); mA = __shfl_sync(PYM_FULL, oA.mn, src); mB = __shfl_sync(PYM_FULL, oB.mn, src);
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          const int a20 = __shfl_sync(PYM_FULL, oA2.w0, src), a21 = __shfl_sync(PYM_FULL, oA2.w1, src), b20 = __shfl_sync(PYM_FULL, oB2.w0, src), b21 = __shfl_sync(PYM_FULL, oB2.w1, src);
          wa2_ = odd ? a21 : a20; wb2_ = odd ? b21 : b20;
          sA2 = __shfl_sync(PYM_FULL, oA2.sc, src); sB2 = __shfl_sync(PYM_FULL, oB2.sc, src); mA2 = __shfl_sync(PYM_FULL, oA2.mn, src); mB2 = __shfl_sync(PYM_FULL, oB2.mn, src);
        }
        pos = kb + 16 * h + 4 * kq;
      }
#pragma unroll
      for (int n = 0; n < NTILES; n++) {
        int bw = *(const int*)(p.xq + (long long)tb_row[n] * K + pos);
        int c0, c1, c2, c3;
        pym_mma_s8_m8n8k16(c0, c1, wa_, bw);
        pym_mma_s8_m8n8k16(c2, c3, wb_, bw);
        float fa0 = sA * (float)c0, fa1 = sA * (float)c1, fb0 = sB * (float)c2, fb1 = sB * (float)c3;
        int s0 = 0, s1 = 0;
        if (F == PQ_Q2_K) {
          const int* x0 = (const int*)(p.xq + (long long)tt_row[n][0] * K + kb + 16 * h);
          const int* x1 = (const int*)(p.xq + (long long)tt_row[n][1] * K + kb + 16 * h);
#pragma unroll
          for (int i = 0; i < 4; i++) { s0 = pym_dp4a(0x01010101, x0[i], s0); s1 = pym_dp4a(0x01010101, x1[i], s1); }
          fa0 -= mA * (float)s0; fa1 -= mA * (float)s1; fb0 -= mB * (float)s0; fb1 -= mB * (float)s1;
        }
        acc[n][0] = fmaf(fa0, dxv[n][0], acc[n][0]); acc[n][1] = fmaf(fa1, dxv[n][1], acc[n][1]);
        acc[n][2] = fmaf(fb0, dxv[n][0], acc[n][2]); acc[n][3] = fmaf(fb1, dxv[n][1], acc[n][3]);
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          int d0, d1, d2, d3;
          pym_mma_s8_m8n8k16(d0, d1, wa2_, bw);
          pym_mma_s8_m8n8k16(d2, d3, wb2_, bw);
          float fa0_2 = sA2 * (float)d0, fa1_2 = sA2 * (float)d1, fb0_2 = sB2 * (float)d2, fb1_2 = sB2 * (float)d3;
          if (F == PQ_Q2_K) {
            fa0_2 -= mA2 * (float)s0; fa1_2 -= mA2 * (float)s1; fb0_2 -= mB2 * (float)s0; fb1_2 -= mB2 * (float)s1;
          }
          acc2[n][0] = fmaf(fa0_2, dxv[n][0], acc2[n][0]); acc2[n][1] = fmaf(fa1_2, dxv[n][1], acc2[n][1]);
          acc2[n][2] = fmaf(fb0_2, dxv[n][0], acc2[n][2]); acc2[n][3] = fmaf(fb1_2, dxv[n][1], acc2[n][3]);
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < NTILES; n++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int tl = t0 + n * 8 + 2 * kq + j;
      if (tl >= cnt) continue;
      const long long out_base = (long long)(off + tl) * rows;
      if (row0 + gid < rows) {
        float v = acc[n][j];
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[n][j];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        p.y[out_base + row0 + gid] = v;
      }
      if (row0 + gid + 8 < rows) {
        float v = acc[n][2 + j];
        if constexpr (EPI == PYM_EPI_SWIGLU) {
          float g = v, up = acc2[n][2 + j];
          if (p.limit > 0.f) { up = fminf(fmaxf(up, -p.limit), p.limit); g = fminf(g, p.limit); }
          v = pym_silu(g) * up;
        }
        p.y[out_base + row0 + gid + 8] = v;
      }
    }
}

template <int F, int EPI>
__global__ void __launch_bounds__(128) pym_k_mm_grouped(
    PymMv p, const int* __restrict__ u_off, const int* __restrict__ u_cnt, const int* __restrict__ u_toks) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB;
  const int m = blockIdx.y;
  const int cnt = u_cnt[m];
  const int off = u_off[m];
  const uint8_t* W = p.wptrs ? p.wptrs[m] : p.wbase + (size_t)m * p.wstride;
  const uint8_t* W2 = nullptr;
  if constexpr (EPI == PYM_EPI_SWIGLU) W2 = p.wptrs2[m];
  if (blockIdx.x * 64 >= p.rows || cnt < 5 || W == nullptr || (EPI == PYM_EPI_SWIGLU && W2 == nullptr)) return;
  const PymTbl T = pym_stage_tables<F>();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2;
  const int row0 = (blockIdx.x * 4 + warp) * 16;
  if (row0 >= p.rows) return;
  const int K = p.K, nb = K / BK, rows = p.rows;
  const int rA = min(row0 + gid, rows - 1), rB = min(row0 + gid + 8, rows - 1);
  const uint8_t *wA, *wB, *aA = nullptr, *aB = nullptr;
  const uint8_t *wA2 = nullptr, *wB2 = nullptr, *aA2 = nullptr, *aB2 = nullptr;
  if (F == PQ_Q8_0_SOA) {
    wA = W + (size_t)rA * nb * 32; wB = W + (size_t)rB * nb * 32;
    aA = W + (size_t)rows * nb * 32 + (size_t)rA * nb * 2; aB = W + (size_t)rows * nb * 32 + (size_t)rB * nb * 2;
    if constexpr (EPI == PYM_EPI_SWIGLU) {
      wA2 = W2 + (size_t)rA * nb * 32; wB2 = W2 + (size_t)rB * nb * 32;
      aA2 = W2 + (size_t)rows * nb * 32 + (size_t)rA * nb * 2; aB2 = W2 + (size_t)rows * nb * 32 + (size_t)rB * nb * 2;
    }
  } else {
    wA = W + (size_t)rA * nb * BB; wB = W + (size_t)rB * nb * BB;
    if constexpr (EPI == PYM_EPI_SWIGLU) { wA2 = W2 + (size_t)rA * nb * BB; wB2 = W2 + (size_t)rB * nb * BB; }
  }
  int t0 = 0;
  for (; cnt - t0 >= 9; t0 += 16) {
    pym_mm_grouped_tile<F, 2, EPI>(p, T, wA, wB, aA, aB, wA2, wB2, aA2, aB2, row0, rows, K, off, cnt, t0, u_toks);
  }
  if (cnt - t0 >= 5) {
    pym_mm_grouped_tile<F, 1, EPI>(p, T, wA, wB, aA, aB, wA2, wB2, aA2, aB2, row0, rows, K, off, cnt, t0, u_toks);
  }
}

// ---------------------------------------------------------------- float weights (router F32, indexer weights BF16, compressor F32 or F16)
// y[m*y_ms + t*rows + row] = dot(W[row], x[t]). One warp per row, x is float [nt][K] (K multiple of 4), nt <= 6.
template <int WT, int NT, int NW = 4>   // WT: 0 = F32, 1 = F16, 2 = BF16
__global__ void __launch_bounds__(NW * 32) pym_k_mvf(const uint8_t* wbase, size_t wstride, const uint8_t* const* wptrs, const float* x, long long x_ms, int xdiv,
                                                     float* y, long long y_ms, int rows, int K, int nt) {
  const int m = blockIdx.y; const uint8_t* W = wptrs ? wptrs[m] : wbase + (size_t)m * wstride; if (!W) return;
  const int lane = threadIdx.x & 31, row = blockIdx.x * NW + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float* xx = x + (long long)(m / xdiv) * x_ms;
  const uint8_t* wrow = W + (size_t)row * K * (WT == 0 ? 4 : 2);
  const bool w_aligned = (((uintptr_t)wrow & (WT == 0 ? 15 : 7)) == 0) && ((K & 3) == 0);
  const bool x_aligned = (((uintptr_t)xx & 15) == 0) && ((K & 3) == 0);
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) acc[t] = 0.f;
  const int n4 = K >> 2;
  if (w_aligned && x_aligned) {
#pragma unroll 2
    for (int k4 = lane; k4 < n4; k4 += 32) {
      float w[4];
      if constexpr (WT == 0) {
        float4 v = *(const float4*)(wrow + (size_t)k4 * 16);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
      } else {
        uint2 u2 = *(const uint2*)(wrow + (size_t)k4 * 8);
        uint16_t h0 = (uint16_t)(u2.x & 0xffffu), h1 = (uint16_t)(u2.x >> 16);
        uint16_t h2 = (uint16_t)(u2.y & 0xffffu), h3 = (uint16_t)(u2.y >> 16);
        if constexpr (WT == 1) {
          w[0] = __half2float(__ushort_as_half(h0)); w[1] = __half2float(__ushort_as_half(h1));
          w[2] = __half2float(__ushort_as_half(h2)); w[3] = __half2float(__ushort_as_half(h3));
        } else {
          w[0] = pym_bf16_to_f(h0); w[1] = pym_bf16_to_f(h1);
          w[2] = pym_bf16_to_f(h2); w[3] = pym_bf16_to_f(h3);
        }
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        float4 xv = *(const float4*)(xx + (long long)min(t, nt - 1) * K + 4 * k4);
        acc[t] += w[0] * xv.x + w[1] * xv.y + w[2] * xv.z + w[3] * xv.w;
      }
    }
  } else {
    for (int k4 = lane; k4 < n4; k4 += 32) {
      float w[4];
      if constexpr (WT == 0) {
        if (w_aligned) {
          float4 v = *(const float4*)(wrow + (size_t)k4 * 16);
          w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else {
          const float* fp = (const float*)(wrow + (size_t)k4 * 16);
          w[0] = fp[0]; w[1] = fp[1]; w[2] = fp[2]; w[3] = fp[3];
        }
      } else if (w_aligned) {
        uint2 u2 = *(const uint2*)(wrow + (size_t)k4 * 8);
        uint16_t h0 = (uint16_t)(u2.x & 0xffffu), h1 = (uint16_t)(u2.x >> 16);
        uint16_t h2 = (uint16_t)(u2.y & 0xffffu), h3 = (uint16_t)(u2.y >> 16);
        if constexpr (WT == 1) {
          w[0] = __half2float(__ushort_as_half(h0)); w[1] = __half2float(__ushort_as_half(h1));
          w[2] = __half2float(__ushort_as_half(h2)); w[3] = __half2float(__ushort_as_half(h3));
        } else {
          w[0] = pym_bf16_to_f(h0); w[1] = pym_bf16_to_f(h1);
          w[2] = pym_bf16_to_f(h2); w[3] = pym_bf16_to_f(h3);
        }
      } else {
        const uint16_t* hp = (const uint16_t*)(wrow + (size_t)k4 * 8);
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = WT == 1 ? __half2float(__ushort_as_half(hp[i])) : pym_bf16_to_f(hp[i]);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float* xp = xx + (long long)min(t, nt - 1) * K + 4 * k4;
        if (x_aligned) {
          float4 xv = *(const float4*)xp;
          acc[t] += w[0] * xv.x + w[1] * xv.y + w[2] * xv.z + w[3] * xv.w;
        } else {
          acc[t] += w[0] * xp[0] + w[1] * xp[1] + w[2] * xp[2] + w[3] * xp[3];
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < NT; t++) { float v = pym_warp_sum(acc[t]); if (lane == 0 && t < nt) y[(long long)m * y_ms + (long long)t * rows + row] = v; }
}

// High-occupancy 4-warp-per-row float matvec (128 threads/block, grid = (rows, nmat)) for small-row/large-K matrices (router gate, indexer wk/w_score).
// 100% deterministic and batch-invariant across NT = 1..6.
template <int WT, int NT>   // WT: 0 = F32, 1 = F16, 2 = BF16
__global__ void __launch_bounds__(128) pym_k_mvf_wpr4(const uint8_t* wbase, size_t wstride, const uint8_t* const* wptrs, const float* x, long long x_ms, int xdiv,
                                                      float* y, long long y_ms, int rows, int K, int nt) {
  const int m = blockIdx.y;
  const uint8_t* W = wptrs ? wptrs[m] : wbase + (size_t)m * wstride;
  if (!W) return;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const float* xx = x + (long long)(m / xdiv) * x_ms;
  const uint8_t* wrow = W + (size_t)row * K * (WT == 0 ? 4 : 2);
  const bool w_aligned = (((uintptr_t)wrow & (WT == 0 ? 15 : 7)) == 0) && ((K & 3) == 0);
  const bool x_aligned = (((uintptr_t)xx & 15) == 0) && ((K & 3) == 0);
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) acc[t] = 0.f;
  const int n4 = K >> 2;
  if (w_aligned && x_aligned) {
#pragma unroll 2
    for (int k4 = tid; k4 < n4; k4 += 128) {
      float w[4];
      if constexpr (WT == 0) {
        float4 v = *(const float4*)(wrow + (size_t)k4 * 16);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
      } else {
        uint2 u2 = *(const uint2*)(wrow + (size_t)k4 * 8);
        uint16_t h0 = (uint16_t)(u2.x & 0xffffu), h1 = (uint16_t)(u2.x >> 16);
        uint16_t h2 = (uint16_t)(u2.y & 0xffffu), h3 = (uint16_t)(u2.y >> 16);
        if constexpr (WT == 1) {
          w[0] = __half2float(__ushort_as_half(h0)); w[1] = __half2float(__ushort_as_half(h1));
          w[2] = __half2float(__ushort_as_half(h2)); w[3] = __half2float(__ushort_as_half(h3));
        } else {
          w[0] = pym_bf16_to_f(h0); w[1] = pym_bf16_to_f(h1);
          w[2] = pym_bf16_to_f(h2); w[3] = pym_bf16_to_f(h3);
        }
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        float4 xv = *(const float4*)(xx + (long long)min(t, nt - 1) * K + 4 * k4);
        acc[t] += w[0] * xv.x + w[1] * xv.y + w[2] * xv.z + w[3] * xv.w;
      }
    }
  } else {
    for (int k4 = tid; k4 < n4; k4 += 128) {
      float w[4];
      if constexpr (WT == 0) {
        const float* fp = (const float*)(wrow + (size_t)k4 * 16);
        w[0] = fp[0]; w[1] = fp[1]; w[2] = fp[2]; w[3] = fp[3];
      } else {
        const uint16_t* hp = (const uint16_t*)(wrow + (size_t)k4 * 8);
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = WT == 1 ? __half2float(__ushort_as_half(hp[i])) : pym_bf16_to_f(hp[i]);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float* xp = xx + (long long)min(t, nt - 1) * K + 4 * k4;
        acc[t] += w[0] * xp[0] + w[1] * xp[1] + w[2] * xp[2] + w[3] * xp[3];
      }
    }
  }
  __shared__ float sm[NT][4];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float v = pym_warp_sum(acc[t]);
    if (lane == 0) sm[t][warp] = v;
  }
  __syncthreads();
  if (tid < NT && tid < nt) {
    float sum = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    y[(long long)m * y_ms + (long long)tid * rows + row] = sum;
  }
}

// ---------------------------------------------------------------- dequantise rows (tests, embedding rows, FP16/BF16 tiles for prefill GEMM)
// one thread per unit of 8 weights. OUT_MODE: 0 = F32, 1 = F16, 2 = BF16.
__device__ __forceinline__ uint16_t pym_f32_to_bf16_rn(float v) {
  uint32_t u = __float_as_uint(v);
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}
template <int F, int OUT_MODE>
__global__ void __launch_bounds__(256) pym_k_dequant(const uint8_t* W, void* out, int rows, int K) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  PymTbl T = pym_stage_tables<F>();
  const long long units_per_row = K >> 3, total = (long long)rows * units_per_row;
  const long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= total) return;
  const int row = (int)(g / units_per_row); const int gu = (int)(g % units_per_row);
  const int b = gu / UPB, u = gu % UPB, nb = K / BK;
  PymU8 o;
  if (F == PQ_Q8_0_SOA) pym_decode8<F>(W + ((size_t)row * nb + b) * 32, W + (size_t)rows * nb * 32 + ((size_t)row * nb + b) * 2, u, T, o);
  else pym_decode8<F>(W + ((size_t)row * nb + b) * BB, nullptr, u, T, o);
#pragma unroll
  for (int wd = 0; wd < 2; wd++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float v = pym_unit_val(o, wd, i);
      size_t idx = (size_t)row * K + (size_t)b * BK + (wd ? o.ao1 : o.ao0) + i;
      if constexpr (OUT_MODE == 1) ((__half*)out)[idx] = __float2half_rn(v);
      else if constexpr (OUT_MODE == 2) ((uint16_t*)out)[idx] = pym_f32_to_bf16_rn(v);
      else ((float*)out)[idx] = v;
    }
}
