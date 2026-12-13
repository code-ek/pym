// pym_extra.cuh - Engram (n-gram hash and gate), DSpark drafter helpers (markov bias, confidence, kv row lists) and window index lists.
// Formulas from engine/reference/DIFFERENCES.md sections 12 and 14 and pymref/engram.py, ops.py. Code is our own.
#pragma once
#include "pym_attn.cuh"

// ---------------------------------------------------------------- Engram hash ids. One thread per (token, layer, column). int64 wrap around products like numpy.
// hist[p] = compressed id of absolute position p (-1 = image token / dead). Output [T][L][(N-1)*H] int64.
// column (i-1)*H + h uses the (i+1)-gram ending at the token: xor of tok[p-s]*mult[l][s] for s = 0..i, mod primes[l][i-1][h], + offsets[l][col].
__global__ void __launch_bounds__(128) pym_k_engram_hash(const long long* __restrict__ hist, int start, int T, int L, int N, int H, const long long* __restrict__ mult,
                                                         const long long* __restrict__ primes, const long long* __restrict__ offsets, long long pad_id, long long* __restrict__ out) {
  const int C = (N - 1) * H; const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)T * L * C) return;
  const int col = (int)(i % C), l = (int)((i / C) % L), t = (int)(i / ((long long)C * L)); const int p = start + t, ng = col / H, h = col % H;   // ng = i-1
  unsigned long long rolling = 0; bool blocked = false;
  for (int s = 0; s <= ng + 1; s++) {
    long long src = (p - s >= 0) ? hist[p - s] : -1; blocked = blocked || (p < s) || (src < 0); const long long tok = blocked ? pad_id : src;
    const unsigned long long prod = (unsigned long long)tok * (unsigned long long)mult[l * N + s]; rolling = s == 0 ? prod : (rolling ^ prod);
  }
  const long long pr = primes[((long long)l * (N - 1) + ng) * H + h]; long long r = (long long)rolling % pr; if (r < 0) r += pr;
  out[i] = r + offsets[l * C + col];
}
// ---------------------------------------------------------------- Engram gate and add. grid (hc, T), block 256. h [T][hc][D] updated in place, key [T][hc][D], value [T][D].
__global__ void __launch_bounds__(256) pym_k_engram_gate(float* __restrict__ h, const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ qw, const float* __restrict__ kw,
                                                         const unsigned char* __restrict__ tmask, float* __restrict__ gate_out, int D, int hc, float eps, float clampv) {
  __shared__ float sc[32]; const int c = blockIdx.x, t = blockIdx.y; float* hp = h + ((long long)t * hc + c) * D; const float* kp = key + ((long long)t * hc + c) * D;
  float shh = 0.f, skk = 0.f, sd = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) { const float a = hp[d], k = kp[d]; shh += a * a; skk += k * k; sd += a * (qw[c * D + d] * kw[c * D + d]) * k; }
  shh = pym_block_sum(shh, sc); skk = pym_block_sum(skk, sc); sd = pym_block_sum(sd, sc);
  const float rstd = rsqrtf(shh / (float)D + eps) * rsqrtf(skk / (float)D + eps); const float dot = sd * rstd * rsqrtf((float)D);
  const float m = sqrtf(fmaxf(fabsf(dot), clampv)); float g = 1.0f / (1.0f + expf(-copysignf(m, dot))); if (tmask && !tmask[t]) g = 0.f;
  if (threadIdx.x == 0 && gate_out) gate_out[t * hc + c] = g;
  for (int d = threadIdx.x; d < D; d += blockDim.x) hp[d] += g * value[(long long)t * D + d];
}
// Strided Engram gate and add: key/value come from interleaved [T][kv_stride] buffer (e.g. kv_stride = (hc + 1) * D).
__global__ void __launch_bounds__(256) pym_k_engram_gate_strided(float* __restrict__ h, const float* __restrict__ key, const float* __restrict__ value, long long kv_stride, const float* __restrict__ qw, const float* __restrict__ kw,
                                                                 const unsigned char* __restrict__ tmask, float* __restrict__ gate_out, int D, int hc, float eps, float clampv) {
  __shared__ float sc[32]; const int c = blockIdx.x, t = blockIdx.y;
  float* hp = h + ((long long)t * hc + c) * D;
  const float* kp = key + (long long)t * kv_stride + (long long)c * D;
  const float* vp = value + (long long)t * kv_stride;
  float shh = 0.f, skk = 0.f, sd = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) { const float a = hp[d], k = kp[d]; shh += a * a; skk += k * k; sd += a * (qw[c * D + d] * kw[c * D + d]) * k; }
  shh = pym_block_sum(shh, sc); skk = pym_block_sum(skk, sc); sd = pym_block_sum(sd, sc);
  const float rstd = rsqrtf(shh / (float)D + eps) * rsqrtf(skk / (float)D + eps); const float dot = sd * rstd * rsqrtf((float)D);
  const float m = sqrtf(fmaxf(fabsf(dot), clampv)); float g = 1.0f / (1.0f + expf(-copysignf(m, dot))); if (tmask && !tmask[t]) g = 0.f;
  if (threadIdx.x == 0 && gate_out) gate_out[t * hc + c] = g;
  for (int d = threadIdx.x; d < D; d += blockDim.x) hp[d] += g * vp[d];
}
// ---------------------------------------------------------------- DSpark markov bias: logits[i][v] += dot(embed[prev[i]], head[v]) (rank r <= 512). grid (ceil(V/128), n), block 128.
__global__ void __launch_bounds__(128) pym_k_markov_bias(float* __restrict__ logits, const float* __restrict__ embed, const float* __restrict__ head, const int* __restrict__ prev, int V, int r) {
  __shared__ float e[512]; const int i = blockIdx.y, v = blockIdx.x * 128 + threadIdx.x;
  for (int k = threadIdx.x; k < r; k += 128) e[k] = embed[(long long)prev[i] * r + k];
  __syncthreads();
  if (v >= V) return; float a = 0.f; const float* hp = head + (long long)v * r; for (int k = 0; k < r; k++) a += e[k] * hp[k];
  logits[(long long)i * V + v] += a;
}
// confidence = dot(w[0..D) , x[i]) + dot(w[D..D+r), embed[prev[i]]). grid n, block 256.
__global__ void __launch_bounds__(256) pym_k_markov_conf(const float* __restrict__ x, const float* __restrict__ embed, const float* __restrict__ w, const int* __restrict__ prev, float* __restrict__ out, int D, int r) {
  __shared__ float sc[32]; const int i = blockIdx.x; float a = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) a += x[(long long)i * D + d] * w[d];
  for (int k = threadIdx.x; k < r; k += blockDim.x) a += embed[(long long)prev[i] * r + k] * w[D + k];
  a = pym_block_sum(a, sc); if (threadIdx.x == 0) out[i] = a;
}
// kv rows a draft block reads at decode position sp: the last `win` main rows then nblock block rows marked 10000000 + i. out has min(sp+1, win) + nblock entries.
__global__ void pym_k_dspark_rows(int sp, int win, int nblock, int* __restrict__ out) {
  const int first = max(0, sp - win + 1), n = sp + 1 - first; const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = first + i; else if (i < n + nblock) out[i] = 10000000 + (i - n);
}
// window key lists. mode 0: positions p[t] -> p-win+1+j (-1 before 0), width win.  mode 1: ring prefill from position 0, T rows of min(T, win) slots (-1 beyond the query).
// mode 2: ring decode at position p[0], one row of win slots oldest first, -1 for slots not yet written. grid rows, block 128.
__global__ void __launch_bounds__(128) pym_k_window_idx(const int* __restrict__ p, int mode, int win, int T, int* __restrict__ out) {
  const int t = blockIdx.x; const int w = mode == 1 ? min(T, win) : win;
  for (int j = threadIdx.x; j < w; j += blockDim.x) {
    int v;
    if (mode == 0) { v = p[t] - (win - 1) + j; if (v < 0) v = -1; }
    else if (mode == 1) { v = max(t - win + 1, 0) + j; if (v > t) v = -1; }
    else { const int sp = p[0], oldest = sp % win + 1; v = (oldest + j) % win; if (v > sp) v = -1; }
    out[(long long)t * w + j] = v;
  }
}

// Host-visible system-fenced flag write for ~2.5 us zero-syscall GPU->CPU handoff
__global__ void pym_k_signal_flag(unsigned* __restrict__ flag, unsigned val) {
  __threadfence_system();
  *flag = val;
}

// Mean over 4 residual copies h[nt][4][D] into out[nt][out_stride] at offset slot_off (used by DSpark main_x layers 37..39).
__global__ void __launch_bounds__(256) pym_k_mean4(const float* __restrict__ h, float* __restrict__ out, int D, int out_stride, int slot_off) {
  const int t = blockIdx.y;
  const int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= D) return;
  const float* base = h + (long long)t * 4 * D + j;
  out[(long long)t * out_stride + slot_off + j] = 0.25f * (base[0] + base[D] + base[2 * D] + base[3 * D]);
}

// Fused DSpark Markov bias + argmax on GPU (zero intermediate D2H/sync).
// Phase 1: gridDim.x blocks (256), blockDim.x = 256 (8 warps/block). Each warp handles 1 vocab row (100% coalesced).
__global__ void __launch_bounds__(256) pym_k_markov_argmax_p1(
    const float* __restrict__ logits, const float* __restrict__ embed, const float* __restrict__ head,
    const int* __restrict__ prev_ptr, int V, int r, float* __restrict__ part_val, int* __restrict__ part_idx) {
  __shared__ float e[512];
  __shared__ float warp_v[8];
  __shared__ int warp_i[8];
  const int prev = *prev_ptr;
  for (int k = threadIdx.x; k < r; k += 256) e[k] = embed[(long long)prev * r + k];
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float best_v = -1e38f;
  int best_i = 0;
  const int stride = gridDim.x * 8;
  for (int v = blockIdx.x * 8 + warp; v < V; v += stride) {
    float a = 0.f;
    const float* hp = head + (long long)v * r;
    for (int k = lane; k < r; k += 32) a += e[k] * hp[k];
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
    if (lane == 0) {
      float val = logits[v] + a;
      if (val > best_v) { best_v = val; best_i = v; }
    }
  }
  if (lane == 0) { warp_v[warp] = best_v; warp_i[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? warp_v[lane] : -1e38f;
    int bi = (lane < 8) ? warp_i[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, bv, off);
      int oi = __shfl_down_sync(0xffffffff, bi, off);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { part_val[blockIdx.x] = bv; part_idx[blockIdx.x] = bi; }
  }
}

// Phase 2: 1 block of 256 threads reduces partial block winners -> *out_tok.
__global__ void __launch_bounds__(256) pym_k_markov_argmax_p2(
    const float* __restrict__ part_val, const int* __restrict__ part_idx, int nblocks, int* __restrict__ out_tok) {
  __shared__ float warp_v[8];
  __shared__ int warp_i[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float bv = (tid < nblocks) ? part_val[tid] : -1e38f;
  int bi = (tid < nblocks) ? part_idx[tid] : 0;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, bv, off);
    int oi = __shfl_down_sync(0xffffffff, bi, off);
    if (ov > bv) { bv = ov; bi = oi; }
  }
  if (lane == 0) { warp_v[warp] = bv; warp_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? warp_v[lane] : -1e38f;
    int i = (lane < 8) ? warp_i[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int oi = __shfl_down_sync(0xffffffff, i, off);
      if (ov > v) { v = ov; i = oi; }
    }
    if (lane == 0) *out_tok = i;
  }
}

// Vectorized native-BF16 DSpark Markov bias + argmax on GPU (zero intermediate D2H/sync, halves DRAM reads).
__global__ void __launch_bounds__(256) pym_k_markov_argmax_bf16_p1(
    const float* __restrict__ logits, const uint16_t* __restrict__ embed, const uint16_t* __restrict__ head,
    const int* __restrict__ prev_ptr, int V, int r, float* __restrict__ part_val, int* __restrict__ part_idx) {
  __shared__ float e[512];
  __shared__ float warp_v[8];
  __shared__ int warp_i[8];
  const int prev = *prev_ptr;
  for (int k = threadIdx.x; k < r; k += 256) e[k] = pym_bf16_to_f(embed[(long long)prev * r + k]);
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float best_v = -1e38f;
  int best_i = 0;
  const int stride = gridDim.x * 8;
  const bool vec8 = ((r & 7) == 0);
  const int r8 = r >> 3;
  for (int v = blockIdx.x * 8 + warp; v < V; v += stride) {
    float a = 0.f;
    const uint16_t* hp = head + (long long)v * r;
    if (vec8) {
      const uint4* hp4 = reinterpret_cast<const uint4*>(hp);
      for (int k8 = lane; k8 < r8; k8 += 32) {
        uint4 w = __ldg(hp4 + k8);
        const int base = k8 << 3;
        a = fmaf(e[base + 0], pym_bf16_to_f((uint16_t)(w.x & 0xffffu)), a);
        a = fmaf(e[base + 1], pym_bf16_to_f((uint16_t)(w.x >> 16)), a);
        a = fmaf(e[base + 2], pym_bf16_to_f((uint16_t)(w.y & 0xffffu)), a);
        a = fmaf(e[base + 3], pym_bf16_to_f((uint16_t)(w.y >> 16)), a);
        a = fmaf(e[base + 4], pym_bf16_to_f((uint16_t)(w.z & 0xffffu)), a);
        a = fmaf(e[base + 5], pym_bf16_to_f((uint16_t)(w.z >> 16)), a);
        a = fmaf(e[base + 6], pym_bf16_to_f((uint16_t)(w.w & 0xffffu)), a);
        a = fmaf(e[base + 7], pym_bf16_to_f((uint16_t)(w.w >> 16)), a);
      }
    } else {
      for (int k = lane; k < r; k += 32) a = fmaf(e[k], pym_bf16_to_f(hp[k]), a);
    }
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
    if (lane == 0) {
      float val = logits[v] + a;
      if (val > best_v) { best_v = val; best_i = v; }
    }
  }
  if (lane == 0) { warp_v[warp] = best_v; warp_i[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? warp_v[lane] : -1e38f;
    int bi = (lane < 8) ? warp_i[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, bv, off);
      int oi = __shfl_down_sync(0xffffffff, bi, off);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { part_val[blockIdx.x] = bv; part_idx[blockIdx.x] = bi; }
  }
}

__global__ void __launch_bounds__(256) pym_k_markov_argmax_bf16_p2(
    const float* __restrict__ part_val, const int* __restrict__ part_idx, int nblocks, int* __restrict__ out_tok) {
  __shared__ float warp_v[8];
  __shared__ int warp_i[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float bv = -1e38f;
  int bi = 0;
  for (int i = tid; i < nblocks; i += 256) {
    float v = part_val[i];
    if (v > bv) { bv = v; bi = part_idx[i]; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, bv, off);
    int oi = __shfl_down_sync(0xffffffff, bi, off);
    if (ov > bv) { bv = ov; bi = oi; }
  }
  if (lane == 0) { warp_v[warp] = bv; warp_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? warp_v[lane] : -1e38f;
    int i = (lane < 8) ? warp_i[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int oi = __shfl_down_sync(0xffffffff, i, off);
      if (ov > v) { v = ov; i = oi; }
    }
    if (lane == 0) *out_tok = i;
  }
}

__global__ void __launch_bounds__(256) pym_k_markov_argmax_bf16_p2_partial(
    const float* __restrict__ part_val, const int* __restrict__ part_idx, int nblocks, int idx_offset,
    float* __restrict__ out_val, int* __restrict__ out_idx) {
  __shared__ float warp_v[8];
  __shared__ int warp_i[8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float bv = -1e38f;
  int bi = 0;
  for (int i = tid; i < nblocks; i += 256) {
    float v = part_val[i];
    if (v > bv) { bv = v; bi = part_idx[i]; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, bv, off);
    int oi = __shfl_down_sync(0xffffffff, bi, off);
    if (ov > bv) { bv = ov; bi = oi; }
  }
  if (lane == 0) { warp_v[warp] = bv; warp_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? warp_v[lane] : -1e38f;
    int i = (lane < 8) ? warp_i[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int oi = __shfl_down_sync(0xffffffff, i, off);
      if (ov > v) { v = ov; i = oi; }
    }
    if (lane == 0) { *out_val = v; *out_idx = i + idx_offset; __threadfence_system(); }
  }
}

// Group-major [ng][nt][rpg] -> token-major [nt][ng*rpg] f32 transpose (enables cuBLAS BF16 TC for wo_b).
__global__ void __launch_bounds__(256) pym_k_transpose_groups_f32(
    const float* __restrict__ src, float* __restrict__ dst, int ng, int rpg, int nt) {
  const long long total = (long long)nt * ng * rpg;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = (int)(idx % rpg);
  const long long gt = idx / rpg;
  const int t = (int)(gt % nt);
  const int g = (int)(gt / nt);
  dst[((long long)t * ng + g) * rpg + r] = src[idx];
}

// Race-free even-position compressor snapshot copy into ring buffer [ring][hd] (and optional snap_sc[ring]).
// Launches grid ((hd+255)/256, keep) where keep = min(n_even, ring), k_start = n_even - keep.
__global__ void __launch_bounds__(256) pym_k_comp_snap_even(
    const float* __restrict__ comp_kv, const float* __restrict__ comp_sc,
    float* __restrict__ snap_kv, float* __restrict__ snap_sc,
    int start, int p0, int k_start, int hd, int ring) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (d >= hd) return;
  const int k = k_start + (int)blockIdx.y;
  const int p = p0 + 2 * k;
  const int i = p - start;
  const int slot = (p / 2) % ring;
  snap_kv[(size_t)slot * hd + d] = comp_kv[(size_t)i * hd + d];
  if (comp_sc && snap_sc) snap_sc[(size_t)slot * hd + d] = comp_sc[(size_t)i * hd + d];
}

// Compact compressor lat_pre rows at group-end positions p = (old_n + row_idx + 1)*ratio - 1 into dst[added][hd].
__global__ void __launch_bounds__(256) pym_k_comp_compact_lat(
    const float* __restrict__ src, float* __restrict__ dst,
    int start, int ratio, int old_n, int hd) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (d >= hd) return;
  const int row_idx = (int)blockIdx.y;
  const int g = old_n + row_idx;
  const int p = (g + 1) * ratio - 1;
  const int i = p - start;
  dst[(size_t)row_idx * hd + d] = src[(size_t)i * hd + d];
}

// Fused 3-way nullable float addition: out[i] = (a?a[i]:0) + (b?b[i]:0) + (c?c[i]:0).
__global__ void __launch_bounds__(256) pym_k_combine_add3_f32(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
    float* __restrict__ out, int n) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= n) return;
  float v = 0.f;
  if (a) v += a[idx];
  if (b) v += b[idx];
  if (c) v += c[idx];
  out[idx] = v;
}
