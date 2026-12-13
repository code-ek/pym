// pym_api.cu - the single translation unit that build.rs / the Colab notebooks compile: includes every kernel header and defines the extern "C" launch wrappers.
#include "pym_extra.cuh"
#include "pym_api.h"
#include <cublas_v2.h>
#include <atomic>
#include <cstdlib>
#include <mutex>

static_assert(sizeof(PymMvC) == sizeof(PymMv), "PymMvC layout must match PymMv");
static_assert(sizeof(PymAttnC) == sizeof(PymAttn), "PymAttnC layout must match PymAttn");

#ifdef PYM_QUICK   // compile check only: two formats keep nvcc fast on shared compile services
#define PYM_FOR_FORMATS(X) X(PQ_Q8_0) X(PQ_IQ2_XXS)
#else
#define PYM_FOR_FORMATS(X) X(PQ_Q8_0) X(PQ_Q8_0_SOA) X(PQ_Q2_K) X(PQ_Q6_K) X(PQ_IQ4_NL) X(PQ_MXFP4) X(PQ_IQ2_XXS) X(PQ_IQ2_XS) X(PQ_IQ2_S) X(PQ_IQ3_XXS) X(PQ_IQ3_S)
#endif
#define PYM_LAST(s) (s ? (cudaStream_t)s : (cudaStream_t)0)
static inline int pym_rc() { return (int)cudaGetLastError(); }
static std::atomic<int> g_sm{0};
static std::atomic<int> g_sm_count{0};
extern "C" int pym_sm(void) {
  int sm = g_sm.load(std::memory_order_relaxed);
  if (sm == 0) { int dev = 0, ma = 0, mi = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev); cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev); sm = ma * 10 + mi; g_sm.store(sm, std::memory_order_relaxed); }
  return sm;
}
static inline int pym_sm_count(void) {
  int sc = g_sm_count.load(std::memory_order_relaxed);
  if (sc == 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sc, cudaDevAttrMultiProcessorCount, dev); if (sc <= 0) sc = 72; g_sm_count.store(sc, std::memory_order_relaxed); }
  return sc;
}
extern "C" int pym_abi_version(void) { return 1; }
extern "C" int pym_device_info(int dev, PymDeviceInfo* o) {
  cudaDeviceProp pr; int e = (int)cudaGetDeviceProperties(&pr, dev); if (e) return e;
  memset(o, 0, sizeof(*o)); strncpy(o->name, pr.name, 255); o->sm_major = pr.major; o->sm_minor = pr.minor; o->sm_count = pr.multiProcessorCount; o->total_mem = pr.totalGlobalMem;
  cudaDeviceGetAttribute(&o->mem_clock_khz, cudaDevAttrMemoryClockRate, dev); cudaDeviceGetAttribute(&o->bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
  o->peak_gbps = 2.0 * o->mem_clock_khz * 1e3 * (o->bus_width_bits / 8.0) / 1e9; return 0;
}

// ---------------------------------------------------------------- quantised products
extern "C" int pym_quant_act(const float* x, int8_t* q, float* d, int K, int nt, long long x_ts, void* s) {
  const long long warps = (long long)nt * (K / 32); const int blocks = (int)((warps + 7) / 8);
  pym_k_quant_act<<<blocks, 256, 0, PYM_LAST(s)>>>(x, q, d, K, nt, x_ts); return pym_rc();
}
extern "C" int pym_quant_act_masked(const float* x, int8_t* q, float* d, int K, int max_nt, const int* d_nrows, long long x_ts, void* s) {
  const long long warps = (long long)max_nt * (K / 32); const int blocks = (int)((warps + 7) / 8);
  pym_k_quant_act_masked<<<blocks, 256, 0, PYM_LAST(s)>>>(x, q, d, K, max_nt, d_nrows, x_ts); return pym_rc();
}
extern "C" int pym_quant_act_ptrs(const float* x, int8_t* q, float* d, int K, int nt, const uint8_t* const* wptrs, long long x_ts, void* s) {
  const long long warps = (long long)nt * (K / 32); const int blocks = (int)((warps + 7) / 8);
  pym_k_quant_act_ptrs<<<blocks, 256, 0, PYM_LAST(s)>>>(x, q, d, K, nt, wptrs, x_ts); return pym_rc();
}
extern "C" int pym_quant_act_groups(const float* x, int8_t* q, float* d, int ng, int rpg, int nt, void* s) {
  if (rpg % 32 != 0 || nt < 1) return 1;
  const long long warps = (long long)nt * ((long long)ng * (rpg / 32)); const int blocks = (int)((warps + 7) / 8);
  pym_k_quant_act_groups<<<blocks, 256, 0, PYM_LAST(s)>>>(x, q, d, ng, rpg, nt); return pym_rc();
}
extern "C" int pym_signal_flag(unsigned* dev_flag, unsigned val, void* s) {
  pym_k_signal_flag<<<1, 1, 0, PYM_LAST(s)>>>(dev_flag, val); return pym_rc();
}
extern "C" int pym_mean4(const float* h, float* out, int D, int out_stride, int slot_off, int nt, void* s) {
  pym_k_mean4<<<dim3((D + 255) / 256, nt), 256, 0, PYM_LAST(s)>>>(h, out, D, out_stride, slot_off); return pym_rc();
}

template <int F, int NT, int EPI> static int launch_mv(const PymMv& p, int nmat, cudaStream_t s) {
  if constexpr (NT <= 2 || EPI != PYM_EPI_SWIGLU || F == PQ_Q8_0_SOA) {
    const long long b2 = (long long)((p.rows + 7) / 8) * nmat;
    bool use_rw2 = (p.rows > 0 && b2 >= 128);
    if constexpr (F == PQ_Q8_0_SOA && NT <= 2 && EPI == PYM_EPI_NONE) {
      if (use_rw2 && b2 < 1024) {
        const long long sms = (long long)pym_sm_count();
        const long long b1 = (long long)((p.rows + 3) / 4) * nmat;
        if (((b1 + sms - 1) / sms) < ((b2 + sms - 1) / sms) * 2) {
          use_rw2 = false;
        }
      }
    }
    if (use_rw2) {
      if constexpr (NT <= 2 && (F == PQ_IQ2_XXS || F == PQ_IQ2_XS || F == PQ_IQ2_S || F == PQ_IQ3_XXS || F == PQ_IQ3_S)) {
        const long long b8 = (long long)((p.rows + 15) / 16) * nmat;
        if (b8 >= 144) {
          dim3 grid((p.rows + 15) / 16, nmat);
          pym_k_mv<F, NT, 2, EPI, 8><<<grid, 256, 0, s>>>(p);
          return pym_rc();
        }
      }
      dim3 grid((p.rows + 7) / 8, nmat);
      pym_k_mv<F, NT, 2, EPI, 4><<<grid, 128, 0, s>>>(p);
      return pym_rc();
    }
  }
  dim3 grid((p.rows + 3) / 4, nmat); pym_k_mv<F, NT, 1, EPI, 4><<<grid, 128, 0, s>>>(p); return pym_rc();
}
template <int F, int EPI> static int mv_epi_slices(const PymMv& p, int nmat, cudaStream_t s) {
  const int nt = p.nt;
  if (nt == 1) return launch_mv<F, 1, EPI>(p, nmat, s);
  if (nt == 2) return launch_mv<F, 2, EPI>(p, nmat, s);
  if (nt <= 4) return launch_mv<F, 4, EPI>(p, nmat, s);
  if (nt <= 6) return launch_mv<F, 6, EPI>(p, nmat, s);
  for (int t0 = 0; t0 < nt; t0 += 4) {
    PymMv q = p;
    q.xq = p.xq + (long long)t0 * p.K;
    q.xd = p.xd + (long long)t0 * (p.K / 32);
    q.y = p.y + (long long)t0 * p.rows;
    if constexpr (EPI == PYM_EPI_SCALE) q.rw = p.rw + (long long)t0 * p.rw_ts;
    q.nt = nt - t0 < 4 ? nt - t0 : 4;
    int e = (q.nt == 1) ? launch_mv<F, 1, EPI>(q, nmat, s) : (q.nt == 2) ? launch_mv<F, 2, EPI>(q, nmat, s) : launch_mv<F, 4, EPI>(q, nmat, s);
    if (e) return e;
  }
  return 0;
}
template <int F, int EPI> static int launch_mm_slices(const PymMv& p, int nmat, cudaStream_t s) {
  dim3 grid((p.rows + 63) / 64, nmat);
  for (int t0 = 0; t0 < p.nt; t0 += 16) {
    PymMv q = p;
    q.xq = p.xq + (long long)t0 * p.K;
    q.xd = p.xd + (long long)t0 * (p.K / 32);
    q.y = p.y + (long long)t0 * p.rows;
    q.nt = p.nt - t0 < 16 ? p.nt - t0 : 16;
    if (q.nt <= 4) {
      int e = (EPI == PYM_EPI_SWIGLU)
          ? mv_epi_slices<F, PYM_EPI_SWIGLU>(q, nmat, s)
          : (q.nt == 1 ? launch_mv<F, 1, 0>(q, nmat, s)
           : q.nt == 2 ? launch_mv<F, 2, 0>(q, nmat, s)
                       : launch_mv<F, 4, 0>(q, nmat, s));
      if (e) return e;
    } else {
      if (q.nt <= 8) pym_k_mm<F, 1, EPI><<<grid, 128, 0, s>>>(q);
      else pym_k_mm<F, 2, EPI><<<grid, 128, 0, s>>>(q);
      int e = pym_rc();
      if (e) return e;
    }
  }
  return 0;
}
template <int F> static int mv_fmt(int epi, const PymMv& p, int nmat, cudaStream_t s) {
  static std::atomic<int> g_force_mm_small{-1};
  int force_mm = g_force_mm_small.load(std::memory_order_relaxed);
  if (force_mm < 0) {
    const char* e = getenv("PYM_FORCE_MM_SMALL");
    force_mm = (e && e[0] == '1') ? 1 : 0;
    g_force_mm_small.store(force_mm, std::memory_order_relaxed);
  }
  const int nt = p.nt;
  if (epi == PYM_EPI_SWIGLU) {
    if (!p.wptrs2) return 1;
    if (nt > 6 || (force_mm && nt > 4)) {
      if (pym_sm() >= 75) return launch_mm_slices<F, PYM_EPI_SWIGLU>(p, nmat, s);
    }
    return mv_epi_slices<F, PYM_EPI_SWIGLU>(p, nmat, s);
  }
  if (epi == PYM_EPI_SCALE) { if (!p.rw) return 1; return mv_epi_slices<F, PYM_EPI_SCALE>(p, nmat, s); }
  if (nt <= 4) {
    if (nt == 1) return launch_mv<F, 1, 0>(p, nmat, s);
    if (nt == 2) return launch_mv<F, 2, 0>(p, nmat, s);
    return launch_mv<F, 4, 0>(p, nmat, s);
  }
  if (nt <= 6 && (!g_force_mm_small || ((p.rows + 63) / 64) * nmat < 48)) {
    return launch_mv<F, 6, 0>(p, nmat, s);
  }
  if (pym_sm() >= 75) return launch_mm_slices<F, 0>(p, nmat, s);
  // fallback (older chips): slices of 4 tokens
  for (int t0 = 0; t0 < nt; t0 += 4) {
    PymMv q = p; q.xq = p.xq + (long long)t0 * p.K; q.xd = p.xd + (long long)t0 * (p.K / 32); q.y = p.y + (long long)t0 * p.rows; q.nt = nt - t0 < 4 ? nt - t0 : 4;
    int e = launch_mv<F, 4, 0>(q, nmat, s); if (e) return e;
  }
  return 0;
}
extern "C" int pym_mv(int fmt, int epi, const PymMvC* pc, int nmat, void* st) {
  const PymMv& p = *reinterpret_cast<const PymMv*>(pc); cudaStream_t s = PYM_LAST(st);
  if (p.K % 32 != 0 || p.nt < 1) return 1;
  if (fmt == PQ_Q8_0_SOA && !p.wptrs && nmat > 1 && (p.wstride & 7) != 0) return 1;
  switch (fmt) {
#define X(F) case F: if (p.K % PQ<F>::BK) return 1; return mv_fmt<F>(epi, p, nmat, s);
    PYM_FOR_FORMATS(X)
#undef X
    default: return 2;
  }
}
template <int F> static int mv_grouped_fmt(int epi, const PymMv& p, const int* u_off, const int* u_cnt, const int* u_toks, int nmat, cudaStream_t s) {
  if (nmat <= 0 || p.rows <= 0) return 0;
  if (epi == PYM_EPI_SWIGLU && !p.wptrs2) return 1;
  // Use mm_grouped INT8 TC only for prefill batches (nt >= 16); keep t <= 8 on exact mv_grouped for EXACT_VS_WARM=true!
  const bool use_mm = (pym_sm() >= 75) && ((p.K & 31) == 0) && (p.nt >= 16);
  const bool use_nt6 = (!use_mm) && (p.nt >= 5 && p.nt <= 8);
  const dim3 grid_mv((p.rows + 7) / 8, nmat);
  const dim3 grid_mm((p.rows + 63) / 64, nmat);
  if (epi == PYM_EPI_SWIGLU) {
    if (use_mm) {
      pym_k_mm_grouped<F, PYM_EPI_SWIGLU><<<grid_mm, 128, 0, s>>>(p, u_off, u_cnt, u_toks);
      int rc = pym_rc();
      if (rc) return rc;
    }
    if (use_nt6) {
      pym_k_mv_grouped<F, PYM_EPI_SWIGLU, 6, 2><<<grid_mv, 128, 0, s>>>(p, u_off, u_cnt, u_toks, 0);
    } else {
      pym_k_mv_grouped<F, PYM_EPI_SWIGLU, 4, 2><<<grid_mv, 128, 0, s>>>(p, u_off, u_cnt, u_toks, use_mm ? 1 : 0);
    }
    return pym_rc();
  }
  if (use_mm) {
    pym_k_mm_grouped<F, PYM_EPI_NONE><<<grid_mm, 128, 0, s>>>(p, u_off, u_cnt, u_toks);
    int rc = pym_rc();
    if (rc) return rc;
  }
  if (use_nt6) {
    pym_k_mv_grouped<F, PYM_EPI_NONE, 6, 2><<<grid_mv, 128, 0, s>>>(p, u_off, u_cnt, u_toks, 0);
  } else {
    pym_k_mv_grouped<F, PYM_EPI_NONE, 4, 2><<<grid_mv, 128, 0, s>>>(p, u_off, u_cnt, u_toks, use_mm ? 1 : 0);
  }
  return pym_rc();
}
extern "C" int pym_mv_grouped(int fmt, int epi, const PymMvC* pc, const int* u_off, const int* u_cnt, const int* u_toks, int nmat, void* st) {
  const PymMv& p = *reinterpret_cast<const PymMv*>(pc); cudaStream_t s = PYM_LAST(st);
  if (p.K % 32 != 0 || nmat < 1) return 1;
  switch (fmt) {
#define X(F) case F: if (p.K % PQ<F>::BK) return 1; return mv_grouped_fmt<F>(epi, p, u_off, u_cnt, u_toks, nmat, s);
    PYM_FOR_FORMATS(X)
#undef X
    default: return 2;
  }
}
template <int WT> static int mvf_wt(const uint8_t* wb, size_t ws, const uint8_t* const* wp, const float* x, long long xms, int xdiv, float* y, long long yms, int rows, int K, int nt, int nmat, cudaStream_t s) {
  if (rows > 0 && (long long)rows * nmat <= 512 && K >= 1024) {
    dim3 grid(rows, nmat);
    if (nt == 1) pym_k_mvf_wpr4<WT, 1><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else if (nt == 2) pym_k_mvf_wpr4<WT, 2><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else if (nt <= 4) pym_k_mvf_wpr4<WT, 4><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else pym_k_mvf_wpr4<WT, 6><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    return pym_rc();
  }
  const long long b4 = (long long)((rows + 3) / 4) * nmat;
  const long long b2 = (long long)((rows + 1) / 2) * nmat;
  const long long sms = (long long)pym_sm_count();
  const bool use_nw2 = ((b2 + sms - 1) / sms) * 2 < ((b4 + sms - 1) / sms) * 4;
  if (use_nw2) {
    dim3 grid((rows + 1) / 2, nmat);
    if (nt == 1) pym_k_mvf<WT, 1, 2><<<grid, 64, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else if (nt == 2) pym_k_mvf<WT, 2, 2><<<grid, 64, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else if (nt <= 4) pym_k_mvf<WT, 4, 2><<<grid, 64, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    else pym_k_mvf<WT, 6, 2><<<grid, 64, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
    return pym_rc();
  }
  dim3 grid((rows + 3) / 4, nmat);
  if (nt == 1) pym_k_mvf<WT, 1, 4><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
  else if (nt == 2) pym_k_mvf<WT, 2, 4><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
  else if (nt <= 4) pym_k_mvf<WT, 4, 4><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
  else pym_k_mvf<WT, 6, 4><<<grid, 128, 0, s>>>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt);
  return pym_rc();
}
extern "C" int pym_mvf(int wt, const uint8_t* wb, size_t ws, const uint8_t* const* wp, const float* x, long long xms, int xdiv, float* y, long long yms, int rows, int K, int nt, int nmat, void* st) {
  cudaStream_t s = PYM_LAST(st); if (K % 4 != 0 || nt < 1 || nt > 6) return 1;
  if (wt == PQ_F32) return mvf_wt<0>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt, nmat, s);
  if (wt == PQ_F16) return mvf_wt<1>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt, nmat, s);
  if (wt == PQ_BF16) return mvf_wt<2>(wb, ws, wp, x, xms, xdiv, y, yms, rows, K, nt, nmat, s);
  return 2;
}
extern "C" int pym_dequant(int fmt, const uint8_t* W, void* out, int rows, int K, int out_half, void* st) {
  cudaStream_t s = PYM_LAST(st); const long long total = (long long)rows * (K / 8); const int blocks = (int)((total + 255) / 256);
  switch (fmt) {
#define X(F) case F: if (out_half == 1) pym_k_dequant<F, 1><<<blocks, 256, 0, s>>>(W, out, rows, K); else if (out_half == 2) pym_k_dequant<F, 2><<<blocks, 256, 0, s>>>(W, out, rows, K); else pym_k_dequant<F, 0><<<blocks, 256, 0, s>>>(W, out, rows, K); return pym_rc();
    PYM_FOR_FORMATS(X)
#undef X
    default: return 2;
  }
}

namespace {
constexpr int PYM_MAX_DEVS = 16;
constexpr size_t PYM_CUBLAS_MAX_W_BYTES = 256ULL * 1024ULL * 1024ULL;
constexpr size_t PYM_CUBLAS_MAX_X_BYTES =  64ULL * 1024ULL * 1024ULL;
struct DevCublasState {
  std::mutex mu;
  cublasHandle_t handle = nullptr;
  uint16_t* w_16 = nullptr;
  size_t w_cap = 0;
  uint16_t* x_16 = nullptr;
  size_t x_cap = 0;
  float* hc_tmp = nullptr;
  cudaEvent_t ev_ar_start = nullptr;
  cudaEvent_t ev_ar_done = nullptr;
};
static DevCublasState g_cublas[PYM_MAX_DEVS];

__global__ void pym_k_f32_to_f16_vec4(const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n4) return;
  float4 v = reinterpret_cast<const float4*>(src)[idx];
  half2* d2 = reinterpret_cast<half2*>(dst);
  d2[idx * 2]     = __float22half2_rn(make_float2(v.x, v.y));
  d2[idx * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
}
__global__ void pym_k_f32_to_f16_scalar(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half_rn(src[idx]);
}
__global__ void pym_k_f32_to_bf16_vec4(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n4) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n4) return;
  float4 v = reinterpret_cast<const float4*>(src)[idx];
  uint2 out;
  out.x = (uint32_t)pym_f32_to_bf16_rn(v.x) | ((uint32_t)pym_f32_to_bf16_rn(v.y) << 16);
  out.y = (uint32_t)pym_f32_to_bf16_rn(v.z) | ((uint32_t)pym_f32_to_bf16_rn(v.w) << 16);
  reinterpret_cast<uint2*>(dst)[idx] = out;
}
__global__ void pym_k_f32_to_bf16_scalar(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = pym_f32_to_bf16_rn(src[idx]);
}
inline int pym_ensure_scratch(void** ptr, size_t* cap, size_t need, size_t hard_cap) {
  if (need <= *cap) return 0;
  if (need > hard_cap) return -2;
  size_t alloc = (need + (16ULL << 20) - 1) & ~((16ULL << 20) - 1);
  if (alloc > hard_cap) alloc = hard_cap;
  if (*ptr) { cudaFree(*ptr); *ptr = nullptr; *cap = 0; }
  if (cudaMalloc(ptr, alloc) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  *cap = alloc;
  return 0;
}
} // namespace

extern "C" int pym_cublas_warmup(void) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= PYM_MAX_DEVS) return -1;
  DevCublasState& ds = g_cublas[dev];
  std::lock_guard<std::mutex> lock(ds.mu);
  cudaSetDevice(dev);
  if (!ds.handle) {
    if (cublasCreate(&ds.handle) != CUBLAS_STATUS_SUCCESS) {
      (void)cudaGetLastError();
      return -1;
    }
    cublasSetMathMode(ds.handle, CUBLAS_DEFAULT_MATH);
  }
  int rc1 = pym_ensure_scratch((void**)&ds.w_16, &ds.w_cap, 48ULL << 20, PYM_CUBLAS_MAX_W_BYTES);
  int rc2 = pym_ensure_scratch((void**)&ds.x_16, &ds.x_cap, 16ULL << 20, PYM_CUBLAS_MAX_X_BYTES);
  if (!ds.hc_tmp) {
    if (cudaMalloc(&ds.hc_tmp, 64ULL * 8ULL * 16ULL * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      ds.hc_tmp = nullptr;
    }
  }
  if (!ds.ev_ar_start) {
    if (cudaEventCreateWithFlags(&ds.ev_ar_start, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      ds.ev_ar_start = nullptr;
    }
  }
  if (!ds.ev_ar_done) {
    if (cudaEventCreateWithFlags(&ds.ev_ar_done, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      ds.ev_ar_done = nullptr;
    }
  }
  return (rc1 == 0 && rc2 == 0) ? 0 : -1;
}

extern "C" int pym_gemm_f16(int fmt, const uint8_t* W, const float* X, float* Y, int rows, int K, int nt, void* st) {
  if (rows <= 0 || K <= 0 || nt <= 0) return 0;
  if (!X || !W) return -2;
  const bool is_float = (fmt == PQ_F32 || fmt == PQ_F16 || fmt == PQ_BF16);
  if (!is_float && (K % 8) != 0) return -2;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= PYM_MAX_DEVS) return -1;
  DevCublasState& ds = g_cublas[dev];
  std::lock_guard<std::mutex> lock(ds.mu);
  cudaSetDevice(dev);
  if (!ds.handle) {
    if (cublasCreate(&ds.handle) != CUBLAS_STATUS_SUCCESS) return -1;
    cublasSetMathMode(ds.handle, CUBLAS_DEFAULT_MATH);
  }
  cudaStream_t stream = PYM_LAST(st);
  cublasSetStream(ds.handle, stream);
  const float alpha = 1.0f, beta = 0.0f;
  if (fmt == PQ_F32) {
    cublasStatus_t stat = cublasGemmEx(
        ds.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, nt, K,
        &alpha, W, CUDA_R_32F, K, X, CUDA_R_32F, K,
        &beta, Y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return (stat == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
  }
  size_t x_bytes = (size_t)nt * (size_t)K * sizeof(uint16_t);
  if (x_bytes > PYM_CUBLAS_MAX_X_BYTES) return -2;
  int rc = pym_ensure_scratch((void**)&ds.x_16, &ds.x_cap, x_bytes, PYM_CUBLAS_MAX_X_BYTES);
  if (rc != 0) return rc;
  size_t x_elems = (size_t)nt * (size_t)K;
  if (fmt == PQ_F16 || fmt == PQ_BF16) {
    const bool use_bf16 = (fmt == PQ_BF16);
    if (use_bf16) {
      if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
        size_t n4 = x_elems >> 2;
        pym_k_f32_to_bf16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, ds.x_16, n4);
      } else {
        pym_k_f32_to_bf16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, ds.x_16, x_elems);
      }
    } else {
      if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
        size_t n4 = x_elems >> 2;
        pym_k_f32_to_f16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, n4);
      } else {
        pym_k_f32_to_f16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, x_elems);
      }
    }
    const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    cublasStatus_t stat = cublasGemmEx(
        ds.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, nt, K,
        &alpha, W, dtype, K, ds.x_16, dtype, K,
        &beta, Y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (stat == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
  }
  size_t w_bytes = (size_t)rows * (size_t)K * sizeof(uint16_t);
  if (w_bytes > PYM_CUBLAS_MAX_W_BYTES) return -2;
  rc = pym_ensure_scratch((void**)&ds.w_16, &ds.w_cap, w_bytes, PYM_CUBLAS_MAX_W_BYTES);
  if (rc != 0) return rc;
  const bool use_bf16 = (pym_sm() >= 80);
  rc = pym_dequant(fmt, W, ds.w_16, rows, K, use_bf16 ? 2 : 1, st);
  if (rc != 0) return rc;
  if (use_bf16) {
    if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
      size_t n4 = x_elems >> 2;
      pym_k_f32_to_bf16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, ds.x_16, n4);
    } else {
      pym_k_f32_to_bf16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, ds.x_16, x_elems);
    }
  } else {
    if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
      size_t n4 = x_elems >> 2;
      pym_k_f32_to_f16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, n4);
    } else {
      pym_k_f32_to_f16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, x_elems);
    }
  }
  const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_16F;
  cublasStatus_t stat = cublasGemmEx(
      ds.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, nt, K,
      &alpha, ds.w_16, dtype, K, ds.x_16, dtype, K,
      &beta, Y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (stat == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
}

__global__ void pym_k_swiglu_stacked_f32(const float* __restrict__ gu, float* __restrict__ out, int inter, int nt, float limit) {
  const long long total = (long long)nt * inter;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ti = (int)(idx / inter);
  const int i = (int)(idx % inter);
  const long long base = (long long)ti * (2LL * inter);
  float g = gu[base + i];
  float u = gu[base + inter + i];
  if (limit > 0.f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  out[idx] = pym_silu(g) * u;
}

extern "C" int pym_gemm_f16_swiglu(
    int fmt_g, const uint8_t* Wg, int fmt_u, const uint8_t* Wu,
    const float* X, float* Y_gu_scratch, float* Y_out,
    int inter, int K, int nt, float limit, void* st) {
  if (inter <= 0 || K <= 0 || nt <= 0) return 0;
  if (!X || !Wg || !Wu || !Y_gu_scratch || !Y_out || Y_gu_scratch == Y_out) return -2;
  const bool g_float = (fmt_g == PQ_F32 || fmt_g == PQ_F16 || fmt_g == PQ_BF16);
  const bool u_float = (fmt_u == PQ_F32 || fmt_u == PQ_F16 || fmt_u == PQ_BF16);
  if (g_float || u_float || (K % 8) != 0) return -2;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= PYM_MAX_DEVS) return -1;
  DevCublasState& ds = g_cublas[dev];
  std::lock_guard<std::mutex> lock(ds.mu);
  cudaSetDevice(dev);
  if (!ds.handle) {
    if (cublasCreate(&ds.handle) != CUBLAS_STATUS_SUCCESS) return -1;
    cublasSetMathMode(ds.handle, CUBLAS_DEFAULT_MATH);
  }
  cudaStream_t stream = PYM_LAST(st);
  cublasSetStream(ds.handle, stream);
  const size_t x_bytes = (size_t)nt * (size_t)K * sizeof(uint16_t);
  if (x_bytes > PYM_CUBLAS_MAX_X_BYTES) return -2;
  int rc = pym_ensure_scratch((void**)&ds.x_16, &ds.x_cap, x_bytes, PYM_CUBLAS_MAX_X_BYTES);
  if (rc != 0) return rc;
  const size_t w_bytes = 2ULL * (size_t)inter * (size_t)K * sizeof(uint16_t);
  if (w_bytes > PYM_CUBLAS_MAX_W_BYTES) return -2;
  rc = pym_ensure_scratch((void**)&ds.w_16, &ds.w_cap, w_bytes, PYM_CUBLAS_MAX_W_BYTES);
  if (rc != 0) return rc;
  const bool use_bf16 = (pym_sm() >= 80);
  const int out_half = use_bf16 ? 2 : 1;
  rc = pym_dequant(fmt_g, Wg, ds.w_16, inter, K, out_half, st);
  if (rc != 0) return rc;
  uint16_t* w_u_dst = reinterpret_cast<uint16_t*>(ds.w_16) + (size_t)inter * (size_t)K;
  rc = pym_dequant(fmt_u, Wu, w_u_dst, inter, K, out_half, st);
  if (rc != 0) return rc;
  const size_t x_elems = (size_t)nt * (size_t)K;
  if (use_bf16) {
    if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
      size_t n4 = x_elems >> 2;
      pym_k_f32_to_bf16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, ds.x_16, n4);
    } else {
      pym_k_f32_to_bf16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, ds.x_16, x_elems);
    }
  } else {
    if ((x_elems & 3) == 0 && (((uintptr_t)X) & 15) == 0) {
      size_t n4 = x_elems >> 2;
      pym_k_f32_to_f16_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, n4);
    } else {
      pym_k_f32_to_f16_scalar<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(X, (__half*)ds.x_16, x_elems);
    }
  }
  const float alpha = 1.0f, beta = 0.0f;
  const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_16F;
  const int rows2 = 2 * inter;
  cublasStatus_t stat = cublasGemmEx(
      ds.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows2, nt, K,
      &alpha, ds.w_16, dtype, K, ds.x_16, dtype, K,
      &beta, Y_gu_scratch, CUDA_R_32F, rows2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (stat != CUBLAS_STATUS_SUCCESS) return -1;
  const long long total = (long long)nt * inter;
  pym_k_swiglu_stacked_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(Y_gu_scratch, Y_out, inter, nt, limit);
  return pym_rc();
}

// ---------------------------------------------------------------- small ops
extern "C" int pym_rmsnorm(const float* x, const float* w, float* y, int8_t* q, float* d, int n, float eps, long long x_ts, long long y_ts, int nt, void* st) {
  size_t sm = (size_t)(n + 32) * 4; cudaStream_t s = PYM_LAST(st);
  if (sm > 48 * 1024) cudaFuncSetAttribute(pym_k_rmsnorm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  pym_k_rmsnorm<<<nt, 256, sm, s>>>(x, w, y, q, d, n, eps, x_ts, y_ts); return pym_rc();
}
extern "C" int pym_embed(int fmt, const uint8_t* W, const int* ids, float* out, int D, int hc, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st); dim3 grid((D / 8 + 255) / 256, nt);
  switch (fmt) {
    case PQ_Q6_K: pym_k_embed<PQ_Q6_K><<<grid, 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_Q8_0: pym_k_embed<PQ_Q8_0><<<grid, 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_Q2_K: pym_k_embed<PQ_Q2_K><<<grid, 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_IQ4_NL: pym_k_embed<PQ_IQ4_NL><<<grid, 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_F32: pym_k_embed_f<0><<<dim3((D + 255) / 256, nt), 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_F16: pym_k_embed_f<1><<<dim3((D + 255) / 256, nt), 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    case PQ_BF16: pym_k_embed_f<2><<<dim3((D + 255) / 256, nt), 256, 0, s>>>(W, ids, out, D, hc); return pym_rc();
    default: return 2;
  }
}
static void pym_launch_hc_mixes_splitk_wt(int fn_wt, int nt, int nmix, int D4, const float* x, const void* fn, float* hc_tmp, cudaStream_t s) {
  constexpr int SK = 6;
  const dim3 grid(nmix, SK);
  if (fn_wt == 1) {
    if (nt == 1) pym_k_hc_mixes_splitk<1, SK, 1><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt == 2) pym_k_hc_mixes_splitk<2, SK, 1><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 4) pym_k_hc_mixes_splitk<4, SK, 1><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 6) pym_k_hc_mixes_splitk<6, SK, 1><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else pym_k_hc_mixes_splitk<8, SK, 1><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
  } else if (fn_wt == 2) {
    if (nt == 1) pym_k_hc_mixes_splitk<1, SK, 2><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt == 2) pym_k_hc_mixes_splitk<2, SK, 2><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 4) pym_k_hc_mixes_splitk<4, SK, 2><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 6) pym_k_hc_mixes_splitk<6, SK, 2><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else pym_k_hc_mixes_splitk<8, SK, 2><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
  } else {
    if (nt == 1) pym_k_hc_mixes_splitk<1, SK, 0><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt == 2) pym_k_hc_mixes_splitk<2, SK, 0><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 4) pym_k_hc_mixes_splitk<4, SK, 0><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else if (nt <= 6) pym_k_hc_mixes_splitk<6, SK, 0><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
    else pym_k_hc_mixes_splitk<8, SK, 0><<<grid, 256, 0, s>>>(x, fn, hc_tmp, D4, nmix, nt);
  }
}

extern "C" int pym_hc_mixes_wt(const float* x, const void* fn, int fn_wt, float* mixes, int D, int nmix, float eps, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st);
  const int D4 = 4 * D;
  if (nt >= 16) {
    const int fmt = (fn_wt == 1) ? PQ_F16 : (fn_wt == 2) ? PQ_BF16 : PQ_F32;
    int rc = pym_gemm_f16(fmt, reinterpret_cast<const uint8_t*>(fn), x, mixes, nmix, D4, nt, st);
    if (rc == 0) {
      pym_k_hc_mixes_norm<<<nt, 256, 0, s>>>(x, mixes, D4, nmix, eps);
      return pym_rc();
    }
    (void)cudaGetLastError();
  }
  const bool x_ok = (((uintptr_t)x & 15u) == 0);
  const bool fn_ok = (fn_wt == 0) ? (((uintptr_t)fn & 15u) == 0) : (((uintptr_t)fn & 7u) == 0);
  if (nt >= 1 && nt <= 8 && nmix > 0 && nmix <= 64 && ((D4 & 3) == 0) && x_ok && fn_ok) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < PYM_MAX_DEVS) {
      DevCublasState& ds = g_cublas[dev];
      float* hc_tmp = ds.hc_tmp;
      if (!hc_tmp) {
        std::lock_guard<std::mutex> lock(ds.mu);
        cudaSetDevice(dev);
        if (!ds.hc_tmp) {
          if (cudaMalloc(&ds.hc_tmp, 64ULL * 8ULL * 16ULL * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            ds.hc_tmp = nullptr;
          }
        }
        hc_tmp = ds.hc_tmp;
      }
      if (hc_tmp) {
        constexpr int SK = 6;
        pym_launch_hc_mixes_splitk_wt(fn_wt, nt, nmix, D4, x, fn, hc_tmp, s);
        pym_k_hc_mixes_reduce_norm<SK><<<nt, 256, 0, s>>>(x, hc_tmp, mixes, D4, nmix, nt, eps);
        return pym_rc();
      }
    }
  }
  if (fn_wt == 1) pym_k_hc_mixes_wt<1><<<dim3(nmix, nt), 256, 0, s>>>(x, fn, mixes, D4, nmix, eps);
  else if (fn_wt == 2) pym_k_hc_mixes_wt<2><<<dim3(nmix, nt), 256, 0, s>>>(x, fn, mixes, D4, nmix, eps);
  else pym_k_hc_mixes_wt<0><<<dim3(nmix, nt), 256, 0, s>>>(x, fn, mixes, D4, nmix, eps);
  return pym_rc();
}
extern "C" int pym_hc_mixes(const float* x, const float* fn, float* mixes, int D, int nmix, float eps, int nt, void* st) {
  return pym_hc_mixes_wt(x, fn, 0, mixes, D, nmix, eps, nt, st);
}
extern "C" int pym_hc_pre(const float* x, const float* mixes, const float* hs, const float* hb, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                          int D, float ne, float he, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* st) {
  size_t sm = (size_t)(D + 32) * 4; if (sm > 48 * 1024) cudaFuncSetAttribute(pym_k_hc_pre, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  pym_k_hc_pre<<<nt, 256, sm, PYM_LAST(st)>>>(x, mixes, hs, hb, nw, post, comb, xn, q, dsc, D, ne, he, iters, mode, pre_given, pre_out); return pym_rc();
}
extern "C" int pym_hc_mixes_pre_wt(const float* x, const void* fn, int fn_wt, float* mixes, const float* hs, const float* hb, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                                   int D, int nmix, float ne, float he, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st);
  const int D4 = 4 * D;
  const bool x_ok = (((uintptr_t)x & 15u) == 0);
  const bool fn_ok = (fn_wt == 0) ? (((uintptr_t)fn & 15u) == 0) : (((uintptr_t)fn & 7u) == 0);
  if (nt >= 1 && nt <= 8 && nmix == 24 && mode == 0 && pre_given != nullptr && ((D4 & 3) == 0) && x_ok && fn_ok) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < PYM_MAX_DEVS) {
      DevCublasState& ds = g_cublas[dev];
      float* hc_tmp = ds.hc_tmp;
      if (!hc_tmp) {
        std::lock_guard<std::mutex> lock(ds.mu);
        cudaSetDevice(dev);
        if (!ds.hc_tmp) {
          if (cudaMalloc(&ds.hc_tmp, 64ULL * 8ULL * 16ULL * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            ds.hc_tmp = nullptr;
          }
        }
        hc_tmp = ds.hc_tmp;
      }
      if (hc_tmp) {
        constexpr int SK = 6;
        pym_launch_hc_mixes_splitk_wt(fn_wt, nt, nmix, D4, x, fn, hc_tmp, s);
        size_t sm = (size_t)(D + 32) * 4;
        if (sm > 48 * 1024) cudaFuncSetAttribute(pym_k_hc_pre_from_partial<SK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        pym_k_hc_pre_from_partial<SK><<<nt, 512, sm, s>>>(x, hc_tmp, mixes, hs, hb, nw, post, comb, xn, q, dsc, D, ne, he, iters, pre_given, pre_out, nt);
        return pym_rc();
      }
    }
  }
  int e = pym_hc_mixes_wt(x, fn, fn_wt, mixes, D, nmix, ne, nt, st);
  if (e) return e;
  return pym_hc_pre(x, mixes, hs, hb, nw, post, comb, xn, q, dsc, D, ne, he, iters, mode, pre_given, pre_out, nt, st);
}
extern "C" int pym_hc_mixes_pre(const float* x, const float* fn, float* mixes, const float* hs, const float* hb, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                                int D, int nmix, float ne, float he, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* st) {
  return pym_hc_mixes_pre_wt(x, fn, 0, mixes, hs, hb, nw, post, comb, xn, q, dsc, D, nmix, ne, he, iters, mode, pre_given, pre_out, nt, st);
}
extern "C" int pym_hc_post(const float* x, const float* res, const float* post, const float* comb, float* out, int D, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st);
  if (((D & 3) == 0) && ((((uintptr_t)x | (uintptr_t)res | (uintptr_t)out) & 15u) == 0)) {
    pym_k_hc_post_f4<<<dim3(((D >> 2) + 255) / 256, nt), 256, 0, s>>>(x, res, post, comb, out, D);
  } else {
    pym_k_hc_post<<<dim3((D + 255) / 256, nt), 256, 0, s>>>(x, res, post, comb, out, D);
  }
  return pym_rc();
}
extern "C" int pym_route_topk(const float* logits, const float* bias, const int* tid2eid, const int* ids, float scale, int E, int topk, int* eidx, float* ew,
                              const uint8_t* const* tg, const uint8_t* const* tu, const uint8_t* const* td, const uint8_t** og, const uint8_t** ou, const uint8_t** od, unsigned* miss, int nt, void* st) {
  if (E > 512 || topk > 16) return 1;
  pym_k_route_topk<<<nt, 128, 0, PYM_LAST(st)>>>(logits, bias, tid2eid, ids, scale, E, topk, eidx, ew, tg, tu, td, og, ou, od, miss); return pym_rc();
}
extern "C" int pym_moe_combine(const float* ys, const uint8_t* const* og, const float* sh, const float* ex, float* out, int D, int ns, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st);
  if (((D & 3) == 0) && ((((uintptr_t)ys | (uintptr_t)sh | (uintptr_t)ex | (uintptr_t)out) & 15u) == 0)) {
    pym_k_moe_combine_f4<<<dim3(((D >> 2) + 255) / 256, nt), 256, 0, s>>>(ys, og, sh, ex, out, D, ns);
  } else {
    pym_k_moe_combine<<<dim3((D + 255) / 256, nt), 256, 0, s>>>(ys, og, sh, ex, out, D, ns);
  }
  return pym_rc();
}
extern "C" int pym_moe_combine_dedup(const float* ys, const int* hit_pos, const float* ew, const float* sh, const float* ex, float* out, int D, int ns, int nt, void* st) {
  cudaStream_t s = PYM_LAST(st);
  if (((D & 3) == 0) && ((((uintptr_t)ys | (uintptr_t)sh | (uintptr_t)ex | (uintptr_t)out) & 15u) == 0)) {
    pym_k_moe_combine_dedup_f4<<<dim3(((D >> 2) + 255) / 256, nt), 256, 0, s>>>(ys, hit_pos, ew, sh, ex, out, D, ns);
  } else {
    pym_k_moe_combine_dedup<<<dim3((D + 255) / 256, nt), 256, 0, s>>>(ys, hit_pos, ew, sh, ex, out, D, ns);
  }
  return pym_rc();
}
extern "C" int pym_dedup_hits(const int* eidx, const uint8_t* const* og, const uint8_t* const* ou, const uint8_t* const* od, const uint8_t** ug, const uint8_t** uu, const uint8_t** ud, int* u_off, int* u_cnt, int* u_toks, int* hit_pos, int* d_nhits, int tk, int topk, void* st) {
  if (tk <= 0) return 0;
  if (tk > 16384) return 1;
  pym_k_dedup_hits<<<1, 32, 0, PYM_LAST(st)>>>(eidx, og, ou, od, ug, uu, ud, u_off, u_cnt, u_toks, hit_pos, d_nhits, tk, topk); return pym_rc();
}
extern "C" int pym_tp2_reduce(const float* local_in, float* my_mapped, const float* peer_mapped, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* st) {
  if (n_floats <= 0) return 0;
  cudaStream_t s = PYM_LAST(st);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(local_in) | reinterpret_cast<uintptr_t>(my_mapped) | reinterpret_cast<uintptr_t>(peer_mapped) | reinterpret_cast<uintptr_t>(out);
  const bool use_f4 = ((n_floats & 3) == 0) && ((ptr_bits & 15u) == 0);
  if (n_floats <= 65536) {
    pym_k_tp2_reduce_1blk<256><<<1, 256, 0, s>>>(local_in, my_mapped, peer_mapped, out, my_flag, peer_flag, seq, n_floats, use_f4);
    return pym_rc();
  }
  const int n_work = use_f4 ? (n_floats >> 2) : n_floats;
  int blocks = (n_work + 255) / 256;
  if (blocks > 32) blocks = 32;
  pym_k_tp2_publish<<<blocks, 256, 0, s>>>(local_in, my_mapped, n_floats, use_f4);
  pym_k_tp2_signal_and_wait<<<1, 1, 0, s>>>(my_flag, peer_flag, seq);
  pym_k_tp2_add<<<blocks, 256, 0, s>>>(local_in, peer_mapped, out, n_floats, use_f4);
  return pym_rc();
}
extern "C" int pym_tp2_reduce_hc_post(const float* local_in, float* my_mapped, const float* peer_mapped, const float* res, const float* post, const float* comb, float* out, float* fallback_sub_out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int D, int nt, void* st) {
  if (D <= 0 || nt <= 0) return 0;
  cudaStream_t s = PYM_LAST(st);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(local_in) | reinterpret_cast<uintptr_t>(my_mapped) | reinterpret_cast<uintptr_t>(peer_mapped) | reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(out);
  if (((D & 3) == 0) && ((ptr_bits & 15u) == 0)) {
    if (nt <= 2 && ((long long)nt * D <= 10240)) {
      pym_k_tp2_reduce_hc_post_1blk<512, 5><<<1, 512, 0, s>>>(local_in, my_mapped, peer_mapped, res, post, comb, out, my_flag, peer_flag, seq, D, nt);
      return pym_rc();
    }
    const int n_floats = nt * D;
    int blocks = ((n_floats >> 2) + 255) / 256;
    if (blocks > 32) blocks = 32;
    pym_k_tp2_publish<<<blocks, 256, 0, s>>>(local_in, my_mapped, n_floats, true);
    pym_k_tp2_signal_and_wait<<<1, 1, 0, s>>>(my_flag, peer_flag, seq);
    pym_k_tp2_add_hc_post_f4<<<dim3(((D >> 2) + 255) / 256, nt), 256, 0, s>>>(local_in, peer_mapped, res, post, comb, out, D);
    return pym_rc();
  }
  int rc = pym_tp2_reduce(local_in, my_mapped, peer_mapped, fallback_sub_out, my_flag, peer_flag, seq, nt * D, st);
  if (rc) return rc;
  return pym_hc_post(fallback_sub_out, res, post, comb, out, D, nt, st);
}
extern "C" int pym_tp2_moe_reduce_hc_post(const float* yslots, const uint8_t* const* og, const float* shared_out, const float* extra, int ns, float* my_mapped, const float* peer_mapped, const float* res, const float* post, const float* comb, float* out, float* fallback_partial, float* fallback_sub_out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int D, int nt, void* st) {
  if (D <= 0 || nt <= 0) return 0;
  cudaStream_t s = PYM_LAST(st);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(yslots) | reinterpret_cast<uintptr_t>(shared_out) | reinterpret_cast<uintptr_t>(extra) |
                             reinterpret_cast<uintptr_t>(my_mapped) | reinterpret_cast<uintptr_t>(peer_mapped) |
                             reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(out);
  if (nt == 1 && D <= 6144 && ((D & 3) == 0) && ((ptr_bits & 15u) == 0)) {
    pym_k_tp2_moe_reduce_hc_post_1blk<512, 3><<<1, 512, 0, s>>>(yslots, og, shared_out, extra, ns, my_mapped, peer_mapped, res, post, comb, out, my_flag, peer_flag, seq, D);
    return pym_rc();
  }
  int rc = pym_moe_combine(yslots, og, shared_out, extra, fallback_partial, D, ns, nt, st);
  if (rc) return rc;
  return pym_tp2_reduce_hc_post(fallback_partial, my_mapped, peer_mapped, res, post, comb, out, fallback_sub_out, my_flag, peer_flag, seq, D, nt, st);
}
extern "C" int pym_tp2_reduce_dma(const float* local_in, float* my_host, const float* peer_host, float* peer_tmp_dev, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* st) {
  if (n_floats <= 0) return 0;
  if (!my_host || !peer_host || !peer_tmp_dev) return 1;
  cudaStream_t s = PYM_LAST(st);
  const size_t bytes = (size_t)n_floats * sizeof(float);
  cudaError_t ce = cudaMemcpyAsync(my_host, local_in, bytes, cudaMemcpyDeviceToHost, s);
  if (ce != cudaSuccess) return (int)ce;
  pym_k_tp2_signal_flag<<<1, 1, 0, s>>>(my_flag, seq);
  pym_k_tp2_wait_flag<<<1, 1, 0, s>>>(peer_flag, seq);
  ce = cudaMemcpyAsync(peer_tmp_dev, peer_host, bytes, cudaMemcpyHostToDevice, s);
  if (ce != cudaSuccess) return (int)ce;
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(local_in) | reinterpret_cast<uintptr_t>(peer_tmp_dev) | reinterpret_cast<uintptr_t>(out);
  const bool use_f4 = ((n_floats & 3) == 0) && ((ptr_bits & 15u) == 0);
  const int n_work = use_f4 ? (n_floats >> 2) : n_floats;
  int blocks = (n_work + 255) / 256;
  if (blocks > 512) blocks = 512;
  pym_k_add_f32<<<blocks, 256, 0, s>>>(local_in, peer_tmp_dev, out, n_floats, use_f4);
  return pym_rc();
}
extern "C" int pym_tp2_reduce_dma_pipe(const float* local_in, float* my_host, const float* peer_host, float* peer_tmp_dev, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* st, void* copy_st) {
  if (n_floats <= 0) return 0;
  if (!my_host || !peer_host || !peer_tmp_dev) return 1;
  static int s_pipe_allowed = -1;
  if (s_pipe_allowed < 0) {
    const char* env_mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    const char* env_dis = std::getenv("PYM_DISABLE_DMA_PIPE");
    s_pipe_allowed = ((env_mc && std::atoi(env_mc) == 1) || (env_dis && env_dis[0] == '1')) ? 0 : 1;
  }
  if (!s_pipe_allowed || !copy_st || copy_st == st || out == local_in || n_floats < 262144) {
    return pym_tp2_reduce_dma(local_in, my_host, peer_host, peer_tmp_dev, out, my_flag, peer_flag, seq, n_floats, st);
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= PYM_MAX_DEVS) {
    return pym_tp2_reduce_dma(local_in, my_host, peer_host, peer_tmp_dev, out, my_flag, peer_flag, seq, n_floats, st);
  }
  DevCublasState& ds = g_cublas[dev];
  cudaEvent_t ev_start = ds.ev_ar_start;
  cudaEvent_t ev_done = ds.ev_ar_done;
  if (!ev_start || !ev_done) {
    std::lock_guard<std::mutex> lock(ds.mu);
    cudaSetDevice(dev);
    if (!ds.ev_ar_start) {
      if (cudaEventCreateWithFlags(&ds.ev_ar_start, cudaEventDisableTiming) != cudaSuccess) { (void)cudaGetLastError(); ds.ev_ar_start = nullptr; }
    }
    if (!ds.ev_ar_done) {
      if (cudaEventCreateWithFlags(&ds.ev_ar_done, cudaEventDisableTiming) != cudaSuccess) { (void)cudaGetLastError(); ds.ev_ar_done = nullptr; }
    }
    ev_start = ds.ev_ar_start;
    ev_done = ds.ev_ar_done;
  }
  if (!ev_start || !ev_done) {
    return pym_tp2_reduce_dma(local_in, my_host, peer_host, peer_tmp_dev, out, my_flag, peer_flag, seq, n_floats, st);
  }
  cudaStream_t s = PYM_LAST(st);
  cudaStream_t cs = PYM_LAST(copy_st);
  const uintptr_t base_bits = reinterpret_cast<uintptr_t>(local_in) | reinterpret_cast<uintptr_t>(peer_tmp_dev) | reinterpret_cast<uintptr_t>(out);
  const bool base_aligned16 = ((base_bits & 15u) == 0);
  constexpr int C = 4;
  const int chunk = ((n_floats / C) & ~3);
  int offs[C], lens[C];
  for (int c = 0; c < C; c++) {
    offs[c] = c * chunk;
    lens[c] = (c == C - 1) ? (n_floats - offs[c]) : chunk;
  }
  cudaError_t ce = cudaEventRecord(ev_start, s);
  if (ce != cudaSuccess) return (int)ce;
  ce = cudaStreamWaitEvent(cs, ev_start, 0);
  if (ce != cudaSuccess) return (int)ce;
  // Issue all 4 D2H chunks + per-chunk signal on copy_stream (D2H engine)
  for (int c = 0; c < C; c++) {
    ce = cudaMemcpyAsync(my_host + offs[c], local_in + offs[c], (size_t)lens[c] * sizeof(float), cudaMemcpyDeviceToHost, cs);
    if (ce != cudaSuccess) return (int)ce;
    pym_k_tp2_signal_flag<<<1, 1, 0, cs>>>(my_flag + c, seq);
  }
  ce = cudaEventRecord(ev_done, cs);
  if (ce != cudaSuccess) return (int)ce;
  // Concurrently on compute stream s: wait per-chunk peer flag -> H2D (H2D engine) -> add
  for (int c = 0; c < C; c++) {
    pym_k_tp2_wait_flag<<<1, 1, 0, s>>>(peer_flag + c, seq);
    ce = cudaMemcpyAsync(peer_tmp_dev + offs[c], peer_host + offs[c], (size_t)lens[c] * sizeof(float), cudaMemcpyHostToDevice, s);
    if (ce != cudaSuccess) return (int)ce;
    const bool use_f4_c = base_aligned16 && ((lens[c] & 3) == 0);
    const int n_work = use_f4_c ? (lens[c] >> 2) : lens[c];
    int blocks = (n_work + 255) / 256;
    if (blocks > 512) blocks = 512;
    pym_k_add_f32<<<blocks, 256, 0, s>>>(local_in + offs[c], peer_tmp_dev + offs[c], out + offs[c], lens[c], use_f4_c);
  }
  ce = cudaStreamWaitEvent(s, ev_done, 0);
  if (ce != cudaSuccess) return (int)ce;
  return pym_rc();
}
extern "C" int pym_topk(const float* sc, long long ld, const int* nvalid, int N, int k, int* oidx, float* oval, int out_ld, int rows, void* st) {
  if (k > 1024 || out_ld < k) return 1;
  pym_k_topk<<<rows, 1024, 2 * 1024 * sizeof(int), PYM_LAST(st)>>>(sc, ld, nvalid, N, k, oidx, oval, out_ld); return pym_rc();
}
extern "C" int pym_sample(const int* ci, const float* cv, int kc, float temp, float top_p, unsigned long long seed, unsigned long long step, int* ot, float* op, int nseq, void* st) {
  if (kc > 1024) return 1;
  pym_k_sample<<<nseq, 1024, 1024 * 8, PYM_LAST(st)>>>(ci, cv, kc, temp, top_p, seed, step, ot, op); return pym_rc();
}
extern "C" int pym_pull(const void* src, void* dst, size_t bytes, int blocks, void* st) {
  pym_k_pull<<<blocks, 256, 0, PYM_LAST(st)>>>((const uint4*)src, (uint4*)dst, bytes / 16); return pym_rc();
}

// ---------------------------------------------------------------- attention path
extern "C" int pym_q_post(const float* q_raw, void* q_out, const int* pos, const double* inv_freq, int nh, int nt, void* st) {
  pym_k_q_post<<<dim3(nh, nt), 32, 0, PYM_LAST(st)>>>(q_raw, (__half*)q_out, pos, inv_freq, nh); return pym_rc();
}
extern "C" int pym_kv_post(const float* kv_raw, const float* nw, void* cache, const int* pos, const double* inv_freq, float eps, int ring, int base, int qat, int nt, void* st) {
  pym_k_kv_post<<<nt, 128, 0, PYM_LAST(st)>>>(kv_raw, nw, (__half*)cache, pos, inv_freq, eps, ring, base, qat); return pym_rc();
}
extern "C" int pym_idx_q_post(const float* q_raw, void* q_out, const int* pos, const double* inv_freq, int nhi, int qat, int nt, void* st) {
  pym_k_idx_q_post<<<dim3((nhi + 3) / 4, nt), 128, 0, PYM_LAST(st)>>>(q_raw, (__half*)q_out, pos, inv_freq, nhi, qat); return pym_rc();
}
extern "C" int pym_idx_k_post(const float* k_raw, const float* nw, const int* gpos, const double* inv_freq, void* keys, int row0, float eps, int qat, int n, void* st) {
  pym_k_idx_k_post<<<n, 32, 0, PYM_LAST(st)>>>(k_raw, nw, gpos, inv_freq, (__half*)keys, row0, eps, qat); return pym_rc();
}
extern "C" int pym_comp_prefill(const float* rk, const float* rs, const float* sk, const float* ss, const float* nw, const double* inv_freq, void* rows, float* lat_out,
                                int R, int pos_base, float eps, int qat, int ngroups, void* st) {
  if (R != 1 && R != 2) return 1;
  pym_k_comp_prefill<<<ngroups, 128, 0, PYM_LAST(st)>>>(rk, rs, sk, ss, nw, inv_freq, (__half*)rows, lat_out, R, pos_base, eps, qat); return pym_rc();
}
extern "C" int pym_comp_state_save(const float* rk, const float* rs, float* sk, float* ss, int nt, int pos_base, void* st) {
  pym_k_comp_state_save<<<1, 128, 0, PYM_LAST(st)>>>(rk, rs, sk, ss, nt, pos_base); return pym_rc();
}
extern "C" int pym_comp_decode(const float* kr, const float* sr, float* sk, float* ss, const float* nw, const double* inv_freq, void* rows, float* lat_out, const int* pos, int nt, int R, float eps, int qat, void* st) {
  if (R != 1 && R != 2) return 1;
  pym_k_comp_decode<<<1, 128, 0, PYM_LAST(st)>>>(kr, sr, sk, ss, nw, inv_freq, (__half*)rows, lat_out, pos, nt, R, eps, qat); return pym_rc();
}
extern "C" int pym_idx_block_max(const float* scores, long long ld, const int* nvis, int Nc, float* bs, long long bld, int rows, void* st) {
  const int nblk = (Nc + 7) / 8; pym_k_block_max<<<dim3((nblk + 255) / 256, rows), 256, 0, PYM_LAST(st)>>>(scores, ld, nvis, Nc, nblk, bs, bld); return pym_rc();
}
extern "C" int pym_fake_quant(int kind, const float* x, float* y, int rows, int width, void* st) {
  if (width % 32 || width > 1024) return 1;
  pym_k_fakequant<<<rows, ((width / 4 + 31) / 32) * 32, 0, PYM_LAST(st)>>>(x, y, kind, width); return pym_rc();
}
extern "C" int pym_idx_pool_mask(float* scores, long long ld, const int* blk, const float* bval, int nb, int Nc, int rows, void* st) {
  const int nblk = (Nc + 7) / 8; size_t sm = (size_t)((nblk + 31) / 32) * 4; if (sm > 48 * 1024) cudaFuncSetAttribute(pym_k_pool_mask, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  pym_k_pool_mask<<<rows, 1024, sm, PYM_LAST(st)>>>(scores, ld, blk, bval, nb, Nc, nblk); return pym_rc();
}
extern "C" int pym_idx_sort_pos(int* idx, int ld, int k, const int* nvis, int offset, int rows, void* st) {
  if (k > 1024) return 1;
  pym_k_sort_pos<<<rows, 512, 0, PYM_LAST(st)>>>(idx, ld, k, nvis, offset); return pym_rc();
}
extern "C" int pym_idx_scores(int NH, const void* q, const float* w, const void* keys, const int* ncomp, int Nc, float* scores, long long ld, int nt, void* st) {
  dim3 grid((Nc + 63) / 64, nt);
  if (NH == 32) pym_k_idx_scores<32><<<grid, 128, 0, PYM_LAST(st)>>>((const __half*)q, w, (const __half*)keys, ncomp, Nc, scores, ld);
  else if (NH == 64) pym_k_idx_scores<64><<<grid, 128, 0, PYM_LAST(st)>>>((const __half*)q, w, (const __half*)keys, ncomp, Nc, scores, ld);
  else return 1;
  return pym_rc();
}
extern "C" int pym_attn(const PymAttnC* a, int nt, void* st) {
  const PymAttn& p = *reinterpret_cast<const PymAttn*>(a);
  if (nt <= 2 && (p.nh % 4) == 0) {
    pym_k_attn_split_t<4><<<dim3(p.nsplit, p.nh / 4, nt), 128, 0, PYM_LAST(st)>>>(p); return pym_rc();
  }
  if (p.nh % 8) return 1;
  pym_k_attn_split_t<8><<<dim3(p.nsplit, p.nh / 8, nt), 256, 0, PYM_LAST(st)>>>(p); return pym_rc();
}
extern "C" int pym_attn_tc(const PymAttnC* a, int nt, void* st) {
  const PymAttn& p = *reinterpret_cast<const PymAttn*>(a);
  if (p.nh % 16 == 0 && pym_sm() >= 80) {
    pym_k_attn_split_tc<<<dim3(p.nsplit, p.nh / 16, nt), 256, 0, PYM_LAST(st)>>>(p);
    return pym_rc();
  }
  if (p.nh % 8) return 1;
  pym_k_attn_split_t<8><<<dim3(p.nsplit, p.nh / 8, nt), 256, 0, PYM_LAST(st)>>>(p); return pym_rc();
}
extern "C" int pym_attn_merge(const float* pa, const float* pml, const float* sink, const int* pos, const double* inv_freq, float* of, int8_t* q8, float* d8, int nh, int nsplit, int hpg, int nt, void* st) {
  pym_k_attn_merge<<<dim3(nh * 2, nt), 64, 0, PYM_LAST(st)>>>(pa, pml, sink, pos, inv_freq, of, q8, d8, nh, nsplit, hpg, 0); return pym_rc();
}
extern "C" int pym_attn_merge_gm(const float* pa, const float* pml, const float* sink, const int* pos, const double* inv_freq, float* of, int8_t* q8, float* d8, int nh, int nsplit, int hpg, int nt, void* st) {
  pym_k_attn_merge<<<dim3(nh * 2, nt), 64, 0, PYM_LAST(st)>>>(pa, pml, sink, pos, inv_freq, of, q8, d8, nh, nsplit, hpg, 1); return pym_rc();
}

// ---------------------------------------------------------------- engram, drafter, window lists
extern "C" int pym_engram_hash(const long long* hist, int start, int T, int L, int N, int H, const long long* mult, const long long* primes, const long long* offsets, long long pad_id, long long* out, void* st) {
  const long long n = (long long)T * L * (N - 1) * H; pym_k_engram_hash<<<(unsigned)((n + 127) / 128), 128, 0, PYM_LAST(st)>>>(hist, start, T, L, N, H, mult, primes, offsets, pad_id, out); return pym_rc();
}
extern "C" int pym_engram_gate(float* h, const float* key, const float* value, const float* qw, const float* kw, const unsigned char* tmask, float* gate_out, int D, int hc, float eps, float clampv, int nt, void* st) {
  pym_k_engram_gate<<<dim3(hc, nt), 256, 0, PYM_LAST(st)>>>(h, key, value, qw, kw, tmask, gate_out, D, hc, eps, clampv); return pym_rc();
}
extern "C" int pym_engram_gate_strided(float* h, const float* key, const float* value, long long kv_stride, const float* qw, const float* kw, const unsigned char* tmask, float* gate_out, int D, int hc, float eps, float clampv, int nt, void* st) {
  pym_k_engram_gate_strided<<<dim3(hc, nt), 256, 0, PYM_LAST(st)>>>(h, key, value, kv_stride, qw, kw, tmask, gate_out, D, hc, eps, clampv); return pym_rc();
}
extern "C" int pym_markov_bias(float* logits, const float* embed, const float* head, const int* prev, int V, int r, int n, void* st) {
  if (r > 512) return 1; pym_k_markov_bias<<<dim3((V + 127) / 128, n), 128, 0, PYM_LAST(st)>>>(logits, embed, head, prev, V, r); return pym_rc();
}
extern "C" int pym_markov_argmax(const float* logits, const float* embed, const float* head, const int* prev_ptr, int V, int r, float* scratch_val, int* scratch_idx, int* out_tok, void* st) {
  if (r > 512) return 1;
  const int nb = 256;
  pym_k_markov_argmax_p1<<<nb, 256, 0, PYM_LAST(st)>>>(logits, embed, head, prev_ptr, V, r, scratch_val, scratch_idx);
  pym_k_markov_argmax_p2<<<1, 256, 0, PYM_LAST(st)>>>(scratch_val, scratch_idx, nb, out_tok);
  return pym_rc();
}
extern "C" int pym_markov_argmax_bf16(const float* logits, const uint16_t* embed, const uint16_t* head, const int* prev_ptr, int V, int r, float* scratch_val, int* scratch_idx, int* out_tok, void* st) {
  if (r > 512) return 1;
  const int nb = 576;
  pym_k_markov_argmax_bf16_p1<<<nb, 256, 0, PYM_LAST(st)>>>(logits, embed, head, prev_ptr, V, r, scratch_val, scratch_idx);
  pym_k_markov_argmax_bf16_p2<<<1, 256, 0, PYM_LAST(st)>>>(scratch_val, scratch_idx, nb, out_tok);
  return pym_rc();
}
extern "C" int pym_markov_argmax_bf16_partial(const float* logits, const uint16_t* embed, const uint16_t* head, const int* prev_ptr, int V, int r, int idx_offset, float* scratch_val, int* scratch_idx, float* out_val, int* out_idx, void* st) {
  if (r > 512) return 1;
  const int nb = 576;
  pym_k_markov_argmax_bf16_p1<<<nb, 256, 0, PYM_LAST(st)>>>(logits, embed, head, prev_ptr, V, r, scratch_val, scratch_idx);
  pym_k_markov_argmax_bf16_p2_partial<<<1, 256, 0, PYM_LAST(st)>>>(scratch_val, scratch_idx, nb, idx_offset, out_val, out_idx);
  return pym_rc();
}
extern "C" int pym_markov_conf(const float* x, const float* embed, const float* w, const int* prev, float* out, int D, int r, int n, void* st) {
  pym_k_markov_conf<<<n, 256, 0, PYM_LAST(st)>>>(x, embed, w, prev, out, D, r); return pym_rc();
}
extern "C" int pym_dspark_rows(int sp, int win, int nblock, int* out, void* st) {
  pym_k_dspark_rows<<<1, 1024, 0, PYM_LAST(st)>>>(sp, win, nblock, out); return pym_rc();
}
extern "C" int pym_window_idx(const int* p, int mode, int win, int T, int* out, void* st) {
  pym_k_window_idx<<<mode == 2 ? 1 : T, 128, 0, PYM_LAST(st)>>>(p, mode, win, T, out); return pym_rc();
}

// ---------------------------------------------------------------- Breakthrough #3 (Roofline-Split Hybrid Prefill) & Breakthrough #1 (Cauchy-Schwarz Exact LM Head)
namespace {
__global__ void pym_k_gather_rows_f32(const float* __restrict__ src, const int* __restrict__ toks, float* __restrict__ dst, int K, int m) {
  const long long total = (long long)m * K;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int i = (int)(idx / K);
  const int k = (int)(idx % K);
  dst[idx] = src[(long long)toks[i] * K + k];
}

__global__ void pym_k_swiglu_pair_f32(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n, float limit) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float g = gate[idx];
  float u = up[idx];
  if (limit > 0.f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  out[idx] = pym_silu(g) * u;
}

__global__ void pym_k_scatter_add_weighted_f32(const float* __restrict__ src, const int* __restrict__ toks, const float* __restrict__ weights, float* __restrict__ dst, int D, int m) {
  const long long total = (long long)m * D;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int i = (int)(idx / D);
  const int d = (int)(idx % D);
  dst[(long long)toks[i] * D + d] += weights[i] * src[idx];
}

__global__ void pym_k_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

__device__ __forceinline__ int pym_f32_to_ordered_i32(float f) {
  int bits = __float_as_int(f);
  return (bits >= 0) ? bits : (bits ^ 0x7fffffff);
}
__device__ __forceinline__ float pym_ordered_i32_to_f32(int i) {
  int bits = (i >= 0) ? i : (i ^ 0x7fffffff);
  return __int_as_float(bits);
}

__global__ void pym_k_cs_init(int* __restrict__ d_max_lb_int, int* __restrict__ d_count) {
  *d_max_lb_int = pym_f32_to_ordered_i32(-1e30f);
  *d_count = 0;
}

__global__ void pym_k_cs_bounds_p1(
    const float* __restrict__ x_proj, const float* __restrict__ c_mat, const float* __restrict__ r_norm,
    float x_res_norm, int V, int R, float eps_margin, float* __restrict__ ub_buf, int* __restrict__ d_max_lb_int) {
  __shared__ float s_x[128];
  for (int r = threadIdx.x; r < R && r < 128; r += blockDim.x) s_x[r] = x_proj[r];
  __syncthreads();
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  float lb = -1e30f;
  if (v < V) {
    const float* crow = c_mat + (size_t)v * R;
    float approx = 0.f;
    for (int r = 0; r < R; r++) approx = fmaf(crow[r], s_x[r], approx);
    const float rad = fmaf(r_norm[v], x_res_norm, eps_margin);
    ub_buf[v] = approx + rad;
    lb = approx - rad;
  }
  float wmax = pym_warp_max(lb);
  __shared__ float smax[8];
  if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = wmax;
  __syncthreads();
  if (threadIdx.x < 8) {
    float bmax = smax[threadIdx.x];
    for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(PYM_FULL, bmax, off));
    if (threadIdx.x == 0) atomicMax(d_max_lb_int, pym_f32_to_ordered_i32(bmax));
  }
}

__global__ void pym_k_cs_bounds_p2(
    const float* __restrict__ ub_buf, const int* __restrict__ d_max_lb_int, int V,
    int* __restrict__ out_idx, int* __restrict__ out_count, int max_out) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= V) return;
  const float max_lb = pym_ordered_i32_to_f32(*d_max_lb_int);
  if (ub_buf[v] >= max_lb) {
    int pos = atomicAdd(out_count, 1);
    if (pos < max_out) out_idx[pos] = v;
  }
}

template <int F>
__global__ void __launch_bounds__(128) pym_k_mv_gather_rows(
    const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const int* __restrict__ row_idx, const int* __restrict__ d_nrows, int max_rows,
    float* __restrict__ out_vals, int total_rows, int K) {
  constexpr int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  const int nr = d_nrows ? min(max_rows, *d_nrows) : max_rows;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int s = blockIdx.x * 4 + warp;
  if (s >= nr) return;
  PymTbl T = pym_stage_tables<F>();
  const int row = row_idx[s];
  if (row < 0 || row >= total_rows) { if (lane == 0) out_vals[s] = -1e30f; return; }
  const int nb = K / BK;
  const uint8_t* wr = (F == PQ_Q8_0_SOA) ? (W + (size_t)row * nb * 32) : (W + (size_t)row * nb * BB);
  const uint8_t* wa = (F == PQ_Q8_0_SOA) ? (W + (size_t)total_rows * nb * 32 + (size_t)row * nb * 2) : nullptr;
  float acc = 0.f;
  const int units = K >> 3;
#pragma unroll 2
  for (int g = lane; g < units; g += 32) {
    const int b = g / UPB, u = g % UPB;
    int ao0, ao1; pym_unit_off<F>(u, ao0, ao1);
    const int kb = b * BK;
    int a0, a1;
    if constexpr (F == PQ_IQ4_NL || F == PQ_MXFP4) {
      a0 = *(const int*)(xq + kb + ao0);
      a1 = *(const int*)(xq + kb + ao1);
    } else {
      const int2 v2 = *(const int2*)(xq + kb + ao0); a0 = v2.x; a1 = v2.y;
    }
    const float dx = xd[(kb + ao0) >> 5];
    const int xs = (F == PQ_Q2_K) ? pym_dp4a(0x01010101, a0, pym_dp4a(0x01010101, a1, 0)) : 0;
    PymU8 o;
    if (F == PQ_Q8_0_SOA) pym_decode8<F>(wr + b * 32, wa + b * 2, u, T, o);
    else pym_decode8<F>(wr + (size_t)b * BB, nullptr, u, T, o);
    const int d4 = pym_dp4a(o.w0, a0, pym_dp4a(o.w1, a1, 0));
    float v = o.sc * (float)d4;
    if (F == PQ_Q2_K) v -= o.mn * (float)xs;
    acc = fmaf(v, dx, acc);
  }
  acc = pym_warp_sum(acc);
  if (lane == 0) out_vals[s] = acc;
}
} // namespace

extern "C" int pym_gather_rows_f32(const float* src, const int* toks, float* dst, int K, int m, void* st) {
  if (m <= 0 || K <= 0) return 0;
  const long long total = (long long)m * K;
  pym_k_gather_rows_f32<<<(int)((total + 255) / 256), 256, 0, PYM_LAST(st)>>>(src, toks, dst, K, m);
  return pym_rc();
}
extern "C" int pym_swiglu_pair_f32(const float* gate, const float* up, float* out, int n, float limit, void* st) {
  if (n <= 0) return 0;
  pym_k_swiglu_pair_f32<<<(n + 255) / 256, 256, 0, PYM_LAST(st)>>>(gate, up, out, n, limit);
  return pym_rc();
}
extern "C" int pym_scatter_add_weighted_f32(const float* src, const int* toks, const float* weights, float* dst, int D, int m, void* st) {
  if (m <= 0 || D <= 0) return 0;
  const long long total = (long long)m * D;
  pym_k_scatter_add_weighted_f32<<<(int)((total + 255) / 256), 256, 0, PYM_LAST(st)>>>(src, toks, weights, dst, D, m);
  return pym_rc();
}
extern "C" int pym_add_inplace_f32(float* dst, const float* src, int n, void* st) {
  if (n <= 0) return 0;
  pym_k_add_inplace_f32<<<(n + 255) / 256, 256, 0, PYM_LAST(st)>>>(dst, src, n);
  return pym_rc();
}
extern "C" int pym_transpose_groups_f32(const float* src, float* dst, int ng, int rpg, int nt, void* st) {
  if (ng <= 0 || rpg <= 0 || nt <= 0) return 0;
  const long long total = (long long)nt * ng * rpg;
  pym_k_transpose_groups_f32<<<(int)((total + 255) / 256), 256, 0, PYM_LAST(st)>>>(src, dst, ng, rpg, nt);
  return pym_rc();
}
extern "C" int pym_comp_snap_even(const float* comp_kv, const float* comp_sc, float* snap_kv, float* snap_sc, int start, int nt, int hd, int ring, void* st) {
  if (nt <= 0 || hd <= 0 || ring <= 0) return 0;
  const int p0 = (start & 1) ? (start + 1) : start;
  const int end = start + nt;
  if (p0 >= end) return 0;
  const int n_even = (end - 1 - p0) / 2 + 1;
  const int keep = n_even < ring ? n_even : ring;
  const int k_start = n_even - keep;
  pym_k_comp_snap_even<<<dim3((hd + 255) / 256, keep), 256, 0, PYM_LAST(st)>>>(comp_kv, comp_sc, snap_kv, snap_sc, start, p0, k_start, hd, ring);
  return pym_rc();
}
extern "C" int pym_comp_compact_lat(const float* src, float* dst, int start, int nt, int ratio, int old_n, int hd, void* st) {
  if (nt <= 0 || ratio <= 0 || hd <= 0) return 0;
  const int new_n = (start + nt) / ratio;
  const int added = new_n - old_n;
  if (added <= 0) return 0;
  pym_k_comp_compact_lat<<<dim3((hd + 255) / 256, added), 256, 0, PYM_LAST(st)>>>(src, dst, start, ratio, old_n, hd);
  return pym_rc();
}
extern "C" int pym_combine_add3_f32(const float* a, const float* b, const float* c, float* out, int n, void* st) {
  if (n <= 0) return 0;
  pym_k_combine_add3_f32<<<(n + 255) / 256, 256, 0, PYM_LAST(st)>>>(a, b, c, out, n);
  return pym_rc();
}
extern "C" int pym_cs_bounds_filter(
    const float* x_proj, const float* c_mat, const float* r_norm, float x_res_norm,
    int V, int R, float eps_margin, float* ub_buf, int* d_max_lb_int,
    int* out_idx, int* out_count, int max_out, void* st) {
  if (V <= 0 || R <= 0 || R > 128) return 1;
  cudaStream_t s = PYM_LAST(st);
  pym_k_cs_init<<<1, 1, 0, s>>>(d_max_lb_int, out_count);
  pym_k_cs_bounds_p1<<<(V + 255) / 256, 256, 0, s>>>(x_proj, c_mat, r_norm, x_res_norm, V, R, eps_margin, ub_buf, d_max_lb_int);
  pym_k_cs_bounds_p2<<<(V + 255) / 256, 256, 0, s>>>(ub_buf, d_max_lb_int, V, out_idx, out_count, max_out);
  return pym_rc();
}
extern "C" int pym_mv_gather_rows(
    int fmt, const uint8_t* W, const int8_t* xq, const float* xd,
    const int* row_idx, const int* d_nrows, int max_rows,
    float* out_vals, int total_rows, int K, void* st) {
  if (max_rows <= 0 || K <= 0 || (K % 32) != 0) return 0;
  cudaStream_t s = PYM_LAST(st);
  const int blocks = (max_rows + 3) / 4;
  switch (fmt) {
#define X(F) case F: if (K % PQ<F>::BK) return 1; pym_k_mv_gather_rows<F><<<blocks, 128, 0, s>>>(W, xq, xd, row_idx, d_nrows, max_rows, out_vals, total_rows, K); return pym_rc();
    PYM_FOR_FORMATS(X)
#undef X
    default: return 2;
  }
}

// ---------------------------------------------------------------- host memory
extern "C" int pym_host_alloc_mapped(void** p, size_t bytes) { return (int)cudaHostAlloc(p, bytes, cudaHostAllocMapped | cudaHostAllocPortable); }
extern "C" int pym_host_register(void* p, size_t bytes) { return (int)cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable); }
extern "C" int pym_host_unregister(void* p) { return (int)cudaHostUnregister(p); }
extern "C" int pym_host_free(void* p) { return (int)cudaFreeHost(p); }
extern "C" int pym_host_device_ptr(void** d, void* h) { return (int)cudaHostGetDevicePointer(d, h, 0); }

extern "C" void pym_repack_q8_0_soa(const uint8_t* nat, uint8_t* soa, int rows, int K) {
  const size_t nb = (size_t)(K / 32), n = (size_t)rows * nb;
  for (size_t b = 0; b < n; b++) { memcpy(soa + b * 32, nat + b * 34 + 2, 32); memcpy(soa + n * 32 + b * 2, nat + b * 34, 2); }
}
extern "C" size_t pym_row_bytes_c(int fmt, int K) { return (size_t)pym_row_bytes(fmt, K); }
