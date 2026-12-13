// pym_bench.cu - micro-benchmarks that print achieved GB/s against the memory limit of whatever GPU runs them.
// Build: nvcc -O2 -std=c++17 -arch=sm_XX pym_bench.cu -o pym_bench      Run: ./pym_bench [filter]
// IMPORTANT: numbers from a T4 / L4 / A100 / P100 are NOT A10 numbers. Use them for ratios between kernels only. Fractions of peak are what transfers.
#include "pym_api.cu"
#include <vector>
#include <string>
#include <cstdio>
#include <cmath>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
static std::string g_filter; static double g_peak = 0; static int g_chip = 0;
static bool want(const std::string& n) { return g_filter.empty() || n.find(g_filter) != std::string::npos; }

template <class F> static double time_ms(F fn, int iters = 40, int warm = 5) {       // median of per-iteration event timings
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); for (int i = 0; i < warm; i++) fn(); cudaDeviceSynchronize(); std::vector<double> v;
  for (int i = 0; i < iters; i++) { cudaEventRecord(a); fn(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms); }
  std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
static void out(const char* name, double ms, double bytes, const char* extra = "") {
  double gbs = bytes / (ms * 1e-3) / 1e9; printf("BENCH {\"name\":\"%s\",\"us\":%.2f,\"gbps\":%.1f,\"pct_of_peak\":%.1f%s}\n", name, ms * 1e3, gbs, g_peak > 0 ? 100.0 * gbs / g_peak : 0.0, extra); fflush(stdout);
}
static void out_us(const char* name, double ms, const char* extra = "") { printf("BENCH {\"name\":\"%s\",\"us\":%.2f%s}\n", name, ms * 1e3, extra); fflush(stdout); }

__global__ void k_read_sum(const uint4* __restrict__ p, size_t n, float* out) {      // pure streaming read ceiling
  float s = 0; for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = p[i]; s += (float)(v.x ^ v.y ^ v.z ^ v.w); }
  if (s == 123.456f) *out = s;
}
struct Fm { int id; const char* name; };
static const Fm FM[] = {{PQ_Q8_0, "q8_0"}, {PQ_Q8_0_SOA, "q8_0_soa"}, {PQ_Q2_K, "q2_k"}, {PQ_Q6_K, "q6_k"}, {PQ_IQ4_NL, "iq4_nl"}, {PQ_MXFP4, "mxfp4"}, {PQ_IQ2_XXS, "iq2_xxs"}, {PQ_IQ2_XS, "iq2_xs"}, {PQ_IQ2_S, "iq2_s"}, {PQ_IQ3_XXS, "iq3_xxs"}, {PQ_IQ3_S, "iq3_s"}};

int main(int argc, char** argv) {
  if (argc > 1) g_filter = argv[1]; PymDeviceInfo di; if (pym_device_info(0, &di)) return 2; g_chip = di.sm_major * 10 + di.sm_minor; g_peak = di.peak_gbps;
  printf("DEVICE %s sm_%d%d SMs=%d mem=%.1f GB spec_peak=%.0f GB/s (computed from clock x bus width)\n", di.name, di.sm_major, di.sm_minor, di.sm_count, di.total_mem / 1e9, di.peak_gbps);
  // ---- 1. streaming read ceiling
  if (want("ceiling")) { size_t bytes = 1ull << 30; uint4* p; float* o; CK(cudaMalloc(&p, bytes)); CK(cudaMalloc(&o, 4)); CK(cudaMemset(p, 1, bytes));
    for (int blocks : {di.sm_count * 4, di.sm_count * 8}) { char nm[64]; snprintf(nm, sizeof nm, "ceiling_read_1GiB_blocks%d", blocks); out(nm, time_ms([&] { k_read_sum<<<blocks, 512>>>(p, bytes / 16, o); }), (double)bytes); }
    // 12.9 MB reads (one expert), cold: cycle through a big buffer
    size_t chunk = 13u << 20; int nch = (int)(bytes / chunk); int ci = 0; out("ceiling_read_one_expert_13MB", time_ms([&] { k_read_sum<<<di.sm_count * 4, 512>>>((const uint4*)((char*)p + (size_t)(ci++ % nch) * chunk), chunk / 16, o); }, 100), (double)chunk);
    cudaFree(p); cudaFree(o); }
  // ---- 2. matrix-vector per format. a "layer worth": nmat matrices of rows x K in one launch
  for (const Fm& f : FM) for (int nt : {1, 2, 4, 8, 16}) {
    char nm[96]; snprintf(nm, sizeof nm, "mv_%s_nt%d_8mat_2304x5120", f.name, nt); if (!want(nm)) continue; if (nt > 4 && g_chip < 75) continue;
    const int rows = 2304, K = 5120, nmat = 8; size_t rb = (size_t)pym_row_bytes_c(f.id == PQ_Q8_0_SOA ? PQ_Q8_0 : f.id, K), mb = rb * rows; uint8_t* w; CK(cudaMalloc(&w, mb * nmat)); CK(cudaMemset(w, 0x3c, mb * nmat));
    float* x; int8_t* q; float* d; float* y; CK(cudaMalloc(&x, (size_t)nt * K * 4)); CK(cudaMalloc(&q, (size_t)nt * K)); CK(cudaMalloc(&d, (size_t)nt * K / 8)); CK(cudaMalloc(&y, (size_t)nmat * nt * rows * 4)); std::vector<float> hx((size_t)nt * K); for (size_t i = 0; i < hx.size(); i++) hx[i] = std::sin(0.01 * i); CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    pym_quant_act(x, q, d, K, nt, K, 0); PymMvC p; memset(&p, 0, sizeof p); p.wbase = w; p.wstride = mb; p.xq = q; p.xd = d; p.xdiv = 1 << 30; p.y = y; p.y_ms = (long long)nt * rows; p.rows = rows; p.K = K; p.nt = nt;
    double ms = time_ms([&] { pym_mv(f.id, 0, &p, nmat, 0); }); out(nm, ms, (double)mb * nmat); cudaFree(w); cudaFree(x); cudaFree(q); cudaFree(d); cudaFree(y);
  }
  // ---- 3. one expert FFN (gate+up fused, down) as the decode path runs it: 6 experts, IQ2_XXS/IQ3_XXS mix
  if (want("expert_ffn")) {
    const int NM = 6; size_t mg = (size_t)pym_row_bytes_c(PQ_IQ2_XXS, 5120) * 2304, md = (size_t)pym_row_bytes_c(PQ_IQ3_XXS, 2304) * 5120; uint8_t *wg, *wu, *wd; CK(cudaMalloc(&wg, mg * NM)); CK(cudaMalloc(&wu, mg * NM)); CK(cudaMalloc(&wd, md * NM)); CK(cudaMemset(wg, 5, mg * NM)); CK(cudaMemset(wu, 5, mg * NM)); CK(cudaMemset(wd, 5, md * NM));
    std::vector<const uint8_t*> hg(NM), hu(NM), hd(NM); for (int i = 0; i < NM; i++) { hg[i] = wg + i * mg; hu[i] = wu + i * mg; hd[i] = wd + i * md; } const uint8_t **tg, **tu, **td; CK(cudaMalloc(&tg, NM * 8)); CK(cudaMalloc(&tu, NM * 8)); CK(cudaMalloc(&td, NM * 8));
    CK(cudaMemcpy(tg, hg.data(), NM * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(tu, hu.data(), NM * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(td, hd.data(), NM * 8, cudaMemcpyHostToDevice));
    float *x, *inter, *y, *dd1, *dd2, *rw; int8_t *q1, *q2; CK(cudaMalloc(&x, 5120 * 4)); CK(cudaMalloc(&q1, 5120)); CK(cudaMalloc(&dd1, 160 * 4)); CK(cudaMalloc(&inter, NM * 2304 * 4)); CK(cudaMalloc(&q2, NM * 2304)); CK(cudaMalloc(&dd2, NM * 72 * 4)); CK(cudaMalloc(&y, NM * 5120 * 4)); CK(cudaMalloc(&rw, NM * 4));
    CK(cudaMemset(x, 0, 5120 * 4)); CK(cudaMemset(rw, 0, NM * 4));
    PymMvC a; memset(&a, 0, sizeof a); a.wptrs = tg; a.wptrs2 = tu; a.xq = q1; a.xd = dd1; a.xdiv = NM; a.y = inter; a.y_ms = 2304; a.rows = 2304; a.K = 5120; a.nt = 1; a.limit = 10.f;
    PymMvC b; memset(&b, 0, sizeof b); b.wptrs = td; b.xq = q2; b.xd = dd2; b.xq_ms = 2304; b.xd_ms = 72; b.xdiv = 1; b.y = y; b.y_ms = 5120; b.rw = rw; b.rw_ms = 1; b.rows = 5120; b.K = 2304; b.nt = 1;
    double ms = time_ms([&] { pym_quant_act(x, q1, dd1, 5120, 1, 5120, 0); pym_mv(PQ_IQ2_XXS, PYM_EPI_SWIGLU, &a, NM, 0); pym_quant_act(inter, q2, dd2, 2304, NM, 2304, 0); pym_mv(PQ_IQ3_XXS, PYM_EPI_SCALE, &b, NM, 0); });
    out("expert_ffn_6_experts_4_launches", ms, (double)(mg * 2 + md) * NM); }
  // ---- 4. small ops, microseconds (these are what the 9 ms of small-kernel overhead was made of)
  if (want("small")) {
    int D = 5120; float *x, *y, *w, *fn, *mix, *post, *comb, *xn, *d1; int8_t* q; CK(cudaMalloc(&x, 4 * D * 4)); CK(cudaMalloc(&y, 4 * D * 4)); CK(cudaMalloc(&w, D * 4)); CK(cudaMalloc(&fn, 24 * 4 * D * 4)); CK(cudaMalloc(&mix, 24 * 4)); CK(cudaMalloc(&post, 16)); CK(cudaMalloc(&comb, 64)); CK(cudaMalloc(&xn, D * 4)); CK(cudaMalloc(&q, D)); CK(cudaMalloc(&d1, 160 * 4));
    CK(cudaMemset(x, 0, 4 * D * 4)); CK(cudaMemset(w, 0, D * 4)); CK(cudaMemset(fn, 0, 24 * 4 * D * 4)); float *hs, *hb; CK(cudaMalloc(&hs, 12)); CK(cudaMalloc(&hb, 96)); CK(cudaMemset(hs, 0, 12)); CK(cudaMemset(hb, 0, 96));
    out_us("small_rmsnorm_quant_5120", time_ms([&] { pym_rmsnorm(x, w, xn, q, d1, D, 1e-6f, D, D, 1, 0); }, 200));
    out_us("small_hc_mixes_24x20480", time_ms([&] { pym_hc_mixes(x, fn, mix, D, 24, 1e-6f, 1, 0); }, 200));
    out_us("small_hc_pre_sinkhorn_norm_quant", time_ms([&] { pym_hc_pre(x, mix, hs, hb, w, post, comb, xn, q, d1, D, 1e-20f, 1e-6f, 20, 0, nullptr, nullptr, 1, 0); }, 200));
    out_us("small_hc_post", time_ms([&] { pym_hc_post(xn, x, post, comb, y, D, 1, 0); }, 200));
    out_us("small_hc_mixes_pre_post_sequence", time_ms([&] { pym_hc_mixes(x, fn, mix, D, 24, 1e-6f, 1, 0); pym_hc_pre(x, mix, hs, hb, w, post, comb, xn, q, d1, D, 1e-20f, 1e-6f, 20, 0, nullptr, nullptr, 1, 0); pym_hc_post(xn, x, post, comb, y, D, 1, 0); }, 200));
    // CUDA graph of the 3 launches: shows how much of the cost is launch overhead
    cudaStream_t s; cudaStreamCreate(&s); cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int rep = 0; rep < 10; rep++) { pym_hc_mixes(x, fn, mix, D, 24, 1e-6f, 1, s); pym_hc_pre(x, mix, hs, hb, w, post, comb, xn, q, d1, D, 1e-20f, 1e-6f, 20, 0, nullptr, nullptr, 1, s); pym_hc_post(xn, x, post, comb, y, D, 1, s); }
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0); out_us("small_hc_sequence_x10_in_one_cuda_graph_per_sequence", time_ms([&] { cudaGraphLaunch(ge, s); cudaStreamSynchronize(s); }, 100) / 10);
  }
  // ---- 5. attention decode (64 heads, window 128 + 512 selected rows) and the indexer
  if (want("attn")) {
    const int nh = 64, Nc = 64, J = 640; for (int nsplit : {1, 4, 8, 16}) {
      char nm[64]; snprintf(nm, sizeof nm, "attn_decode_64h_640keys_nsplit%d", nsplit); __half *q, *kw, *kc; float *sink, *pa, *pm, *o; double* inv; int *pos, *cidx; int8_t* q8; float* d8;
      CK(cudaMalloc(&q, nh * 512 * 2)); CK(cudaMalloc(&kw, 128 * 512 * 2)); CK(cudaMalloc(&kc, (size_t)Nc * 512 * 2)); CK(cudaMalloc(&sink, nh * 4)); CK(cudaMalloc(&pa, (size_t)nh * nsplit * 512 * 4)); CK(cudaMalloc(&pm, nh * nsplit * 8)); CK(cudaMalloc(&o, nh * 512 * 4)); CK(cudaMalloc(&inv, 256)); CK(cudaMalloc(&pos, 4)); CK(cudaMalloc(&cidx, 512 * 4)); CK(cudaMalloc(&q8, nh * 512)); CK(cudaMalloc(&d8, nh * 16 * 4));
      CK(cudaMemset(q, 0, nh * 512 * 2)); CK(cudaMemset(kw, 0, 128 * 512 * 2)); CK(cudaMemset(kc, 0, (size_t)Nc * 512 * 2)); CK(cudaMemset(sink, 0, nh * 4)); CK(cudaMemset(inv, 0, 256)); int hp = 5000; CK(cudaMemcpy(pos, &hp, 4, cudaMemcpyHostToDevice)); std::vector<int> hc(512); for (int i = 0; i < 512; i++) hc[i] = i % Nc; CK(cudaMemcpy(cidx, hc.data(), 2048, cudaMemcpyHostToDevice));
      PymAttnC a; memset(&a, 0, sizeof a); a.q = q; a.kv_win = kw; a.kv_cmp = kc; a.pos = pos; a.cidx = cidx; a.cidx_ld = 512; a.ncidx = 512; a.ratio = 4; a.ncomp_max = Nc; a.ring = 128; a.window = 128; a.sink = sink; a.scale = 0.044f; a.nh = nh; a.nsplit = nsplit; a.part_acc = pa; a.part_ml = pm;
      double ms = time_ms([&] { pym_attn(&a, 1, 0); pym_attn_merge(pa, pm, sink, pos, inv, o, q8, d8, nh, nsplit, 0, 1, 0); }, 100); out(nm, ms, (double)J * 1024 * 1.0 + nh * 512 * 2);
      { std::string n1 = std::string(nm) + "_split_kernel_only", n2 = std::string(nm) + "_merge_kernel_only"; double m1 = time_ms([&] { pym_attn(&a, 1, 0); }, 100), m2 = time_ms([&] { pym_attn_merge(pa, pm, sink, pos, inv, o, q8, d8, nh, nsplit, 0, 1, 0); }, 100);
        out(n1.c_str(), m1, (double)J * 1024 * 1.0); out(n2.c_str(), m2, (double)nh * nsplit * 2048); }
      cudaFree(q); cudaFree(kw); cudaFree(kc); cudaFree(sink); cudaFree(pa); cudaFree(pm); cudaFree(o); cudaFree(inv); cudaFree(pos); cudaFree(cidx); cudaFree(q8); cudaFree(d8);
    }
    for (int NC : {16384, 65536}) { char nm[64]; snprintf(nm, sizeof nm, "idx_scores_32heads_Nc%d", NC); __half *q, *k; float *w, *s; int* nv; CK(cudaMalloc(&q, 32 * 128 * 2)); CK(cudaMalloc(&k, (size_t)NC * 128 * 2)); CK(cudaMalloc(&w, 32 * 4)); CK(cudaMalloc(&s, (size_t)NC * 4)); CK(cudaMalloc(&nv, 4)); CK(cudaMemset(q, 0, 32 * 128 * 2)); CK(cudaMemset(k, 0, (size_t)NC * 256)); CK(cudaMemset(w, 0, 128)); CK(cudaMemcpy(nv, &NC, 4, cudaMemcpyHostToDevice));
      out(nm, time_ms([&] { pym_idx_scores(32, q, w, k, nv, NC, s, NC, 1, 0); }, 50), (double)NC * 256); cudaFree(q); cudaFree(k); cudaFree(w); cudaFree(s); cudaFree(nv); }
  }
  // ---- 6. top-k (indexer 512 of 65536, sampling 64 of the 129280 vocabulary)
  if (want("topk")) { struct C { int N, k; } cs[] = {{65536, 512}, {16384, 512}, {129280, 64}, {129280, 1}}; for (auto c : cs) { float* s; int* oi; float* ov; CK(cudaMalloc(&s, (size_t)c.N * 4)); CK(cudaMalloc(&oi, c.k * 4)); CK(cudaMalloc(&ov, c.k * 4)); std::vector<float> h(c.N); for (int i = 0; i < c.N; i++) h[i] = std::sin(i * 0.37f) * (1 + (i % 11)); CK(cudaMemcpy(s, h.data(), (size_t)c.N * 4, cudaMemcpyHostToDevice));
      char nm[64]; snprintf(nm, sizeof nm, "topk_N%d_k%d", c.N, c.k); out_us(nm, time_ms([&] { pym_topk(s, c.N, nullptr, c.N, c.k, oi, ov, c.k, 1, 0); }, 100)); cudaFree(s); cudaFree(oi); cudaFree(ov); } }
  // ---- 7. host memory: kernel pull, cudaMemcpyAsync and zero-copy matvec from mapped pinned memory
  if (want("hostmem")) {
    size_t bytes = 13u << 20; void* hp; if (pym_host_alloc_mapped(&hp, bytes * 8) == 0) { memset(hp, 1, bytes * 8); void* dp; CK(cudaHostGetDevicePointer(&dp, hp, 0)); uint8_t* dst; CK(cudaMalloc(&dst, bytes));
      int i = 0; out("hostmem_pull_kernel_13MB_expert", time_ms([&] { pym_pull((char*)dp + (size_t)(i++ % 8) * bytes, dst, bytes, di.sm_count * 4, 0); }, 60), (double)bytes);
      i = 0; out("hostmem_cudaMemcpyAsync_13MB_expert", time_ms([&] { cudaMemcpyAsync(dst, (char*)hp + (size_t)(i++ % 8) * bytes, bytes, cudaMemcpyHostToDevice, 0); }, 60), (double)bytes);
      const int rows = 2304, K = 5120; size_t mb = (size_t)pym_row_bytes_c(PQ_IQ2_XXS, K) * rows; if (mb <= bytes * 8) { int8_t* q; float *d, *y; CK(cudaMalloc(&q, K)); CK(cudaMalloc(&d, 160 * 4)); CK(cudaMalloc(&y, rows * 4)); CK(cudaMemset(q, 1, K)); CK(cudaMemset(d, 0, 640));
        PymMvC p; memset(&p, 0, sizeof p); p.wbase = (const uint8_t*)dp; p.xq = q; p.xd = d; p.xdiv = 1 << 30; p.y = y; p.rows = rows; p.K = K; p.nt = 1;
        out("hostmem_zero_copy_mv_iq2xxs_2304x5120", time_ms([&] { pym_mv(PQ_IQ2_XXS, 0, &p, 1, 0); }, 40), (double)mb); } pym_host_free(hp); cudaFree(dst); }
  }
  return 0;
}
