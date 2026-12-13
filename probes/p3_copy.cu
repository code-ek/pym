// p3_copy.cu - host<->device copy bandwidth (pinned and pageable, sizes from 64 KB to 256 MB, both directions, both GPUs at
// once), and whether copies keep their speed while kernels run (VRAM-bound kernel, compute-bound kernel, zero-copy kernel).
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"

__global__ void k_vram(const float4* __restrict__ a, float4* __restrict__ b, size_t n4, int passes) {
  for (int p = 0; p < passes; p++)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
      float4 v = a[i]; v.x = v.x * 1.0001f + 1.f; v.y += 1.f; v.z += 1.f; v.w += 1.f; b[i] = v;
    }
}
__global__ void k_fma(float* x, int iters) {
  float a = threadIdx.x * 1e-3f + 1.f, b = 1.0001f, c = 0.5f;
  for (int i = 0; i < iters; i++) { a = a * b + c; c = c * b + a * 1e-7f; b = b * 0.9999999f + 1e-7f; }
  if (a == 12345.f) x[0] = a + c;
}

static double copy_gbs(int dev, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s, int reps) {
  cudaSetDevice(dev);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < 2; i++) cudaMemcpyAsync(dst, src, bytes, kind, s);
  cudaEventRecord(a, s);
  for (int i = 0; i < reps; i++) cudaMemcpyAsync(dst, src, bytes, kind, s);
  cudaEventRecord(b, s); cudaEventSynchronize(b);
  float ms = 0; cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a); cudaEventDestroy(b);
  return (double)bytes * reps / (ms * 1e-3) / 1e9;
}
static int reps_for(size_t bytes) { size_t total = (size_t)1 << 30; int r = (int)(total / bytes); return std::max(4, std::min(r, 4096)); }

int main(int argc, char** argv) {
  arm_watchdog(arg_d(argc, argv, "--limit-s", 180), "p3_copy");
  const std::vector<std::string> places = split_csv(arg_s(argc, argv, "--places", "auto,local,remote"));
  const size_t MAXB = (size_t)256 << 20;
  const size_t sizes[] = {65536, 1u << 20, 12900000u & ~4095u, 64u << 20, 256u << 20};
  Js out; out.str("probe", "p3_copy");
  int nd = 0; if (!OKC(cudaGetDeviceCount(&nd)) || nd < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  const int ng = std::min(nd, 2);
  out.i64("device_count", nd).raw("devices", device_info_json());
  cudaStream_t s[2][2]; void* dbuf[2];
  for (int g = 0; g < ng; g++) { cudaSetDevice(g); cudaStreamCreateWithFlags(&s[g][0], cudaStreamNonBlocking); cudaStreamCreateWithFlags(&s[g][1], cudaStreamNonBlocking); CK(cudaMalloc(&dbuf[g], MAXB)); }

  Ja pl_all;
  for (const std::string& pl : places) {
    HostBuf hb[2][2]; bool ok = true; int node[2];
    for (int g = 0; g < ng && ok; g++) {
      node[g] = resolve_place(pl, g);
      if (node[g] == -2) { ok = false; break; }
      for (int k = 0; k < 2; k++) if (!host_alloc(hb[g][k], MAXB, node[g], false, 0x22)) { ok = false; break; }
    }
    Js pj; pj.str("placement", pl);
    if (!ok) { pj.str("status", "skipped_or_alloc_failed"); pl_all.add(pj.end()); for (int g = 0; g < ng; g++) for (int k = 0; k < 2; k++) host_free(hb[g][k]); continue; }
    Ja rows;
    for (size_t sz : sizes) {
      Js r; r.i64("bytes", (long long)sz);
      int reps = reps_for(sz);
      for (int g = 0; g < ng; g++) {
        char k[48];
        snprintf(k, 48, "gpu%d_h2d_gbs", g); r.num(k, copy_gbs(g, dbuf[g], hb[g][0].p, sz, cudaMemcpyHostToDevice, s[g][0], reps));
        snprintf(k, 48, "gpu%d_d2h_gbs", g); r.num(k, copy_gbs(g, hb[g][1].p, dbuf[g], sz, cudaMemcpyDeviceToHost, s[g][1], reps));
      }
      if (ng == 2) {   // everything at once: 2 GPUs x (h2d + d2h)
        double res[2][2]; std::atomic<int> go{0};
        auto work = [&](int g) {
          go++; while (go < 2) {}
          // h2d and d2h concurrently on this GPU, measured by the slower of the two by wall clock
          cudaSetDevice(g);
          double t = now_s();
          for (int i = 0; i < reps; i++) { cudaMemcpyAsync(dbuf[g], hb[g][0].p, sz, cudaMemcpyHostToDevice, s[g][0]); cudaMemcpyAsync(hb[g][1].p, dbuf[g], sz, cudaMemcpyDeviceToHost, s[g][1]); }
          cudaStreamSynchronize(s[g][0]); cudaStreamSynchronize(s[g][1]);
          double dt = now_s() - t; res[g][0] = (double)sz * reps / dt / 1e9; res[g][1] = res[g][0];
        };
        std::thread a(work, 0), b(work, 1); a.join(); b.join();
        r.num("both_gpus_bidir_each_dir_gbs_gpu0", res[0][0]).num("both_gpus_bidir_each_dir_gbs_gpu1", res[1][0]);
      }
      rows.add(r.end());
    }
    pj.raw("by_size", rows.end());
    // pageable for comparison
    if (pl == "auto") {
      Ja pg;
      for (size_t sz : {(size_t)(12900000u & ~4095u), (size_t)64 << 20}) {
        void* pm = malloc(sz); memset(pm, 1, sz); Js r; r.i64("bytes", (long long)sz);
        cudaSetDevice(0); cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); int reps = std::max(4, reps_for(sz) / 4);
        cudaMemcpy(dbuf[0], pm, sz, cudaMemcpyHostToDevice); cudaEventRecord(a, 0);
        for (int i = 0; i < reps; i++) cudaMemcpy(dbuf[0], pm, sz, cudaMemcpyHostToDevice);
        cudaEventRecord(b, 0); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
        r.num("pageable_h2d_gbs", (double)sz * reps / (ms * 1e-3) / 1e9); pg.add(r.end()); free(pm);
      }
      pj.raw("pageable", pg.end());
    }
    pl_all.add(pj.end());
    for (int g = 0; g < ng; g++) for (int k = 0; k < 2; k++) host_free(hb[g][k]);
  }
  out.raw("placements", pl_all.end());

  // ---- concurrency with kernels, GPU 0, local placement if known
  {
    const int g = 0; cudaSetDevice(g);
    int node = resolve_place("local", 0); if (node == -2) node = -1;
    HostBuf hsrc, hzc; host_alloc(hsrc, (size_t)64 << 20, node, false, 0x33); host_alloc(hzc, (size_t)1 << 30, node, true, 0x44);
    const size_t VB = (size_t)1 << 30; float4 *va, *vb; float* fx; CK(cudaMalloc(&va, VB)); CK(cudaMalloc(&vb, VB)); CK(cudaMalloc(&fx, 64));
    unsigned long long* sink; CK(cudaMalloc(&sink, 64));
    int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, g);
    cudaStream_t sc, sk; cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&sk, cudaStreamNonBlocking);
    const size_t CB = (size_t)64 << 20; const int NC = 32;    // 2 GiB of copies
    void* zdp = host_devptr(hzc.p, g);
    Ja cj;
    for (int kind = 0; kind < 3; kind++) {
      const char* nm = kind == 0 ? "vram_bound_kernel" : kind == 1 ? "compute_bound_kernel" : "zero_copy_read_kernel";
      cudaSetDevice(g);
      // kernel launcher with a pass count tuned so the kernel lasts about 250 ms
      auto launch = [&](int passes) {
        if (kind == 0) k_vram<<<sms * 4, 256, 0, sk>>>(va, vb, VB / 16, passes);
        else if (kind == 1) k_fma<<<sms * 4, 256, 0, sk>>>(fx, passes);
        else k_zc_read<<<sms * 4, 256, 0, sk>>>((const uint4*)zdp, ((size_t)1 << 30) / 16, 0, passes, sink);
      };
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
      int p1 = kind == 1 ? 200000 : 2; launch(p1); cudaStreamSynchronize(sk);
      cudaEventRecord(a, sk); launch(p1); cudaEventRecord(b, sk); cudaEventSynchronize(b); float ms1; cudaEventElapsedTime(&ms1, a, b);
      int passes = std::max(1, (int)(p1 * 250.0 / std::max(ms1, 0.01f)));
      cudaEventRecord(a, sk); launch(passes); cudaEventRecord(b, sk); cudaEventSynchronize(b); float k_alone; cudaEventElapsedTime(&k_alone, a, b);
      double c_alone = copy_gbs(g, dbuf[g], hsrc.p, CB, cudaMemcpyHostToDevice, sc, NC);
      // together
      cudaEvent_t ca, cb, ka, kb; cudaEventCreate(&ca); cudaEventCreate(&cb); cudaEventCreate(&ka); cudaEventCreate(&kb);
      cudaEventRecord(ka, sk); launch(passes); cudaEventRecord(kb, sk);
      cudaEventRecord(ca, sc); for (int i = 0; i < NC; i++) cudaMemcpyAsync(dbuf[g], hsrc.p, CB, cudaMemcpyHostToDevice, sc); cudaEventRecord(cb, sc);
      cudaEventSynchronize(kb); cudaEventSynchronize(cb);
      float k_tog, c_ms; cudaEventElapsedTime(&k_tog, ka, kb); cudaEventElapsedTime(&c_ms, ca, cb);
      double c_tog = (double)CB * NC / (c_ms * 1e-3) / 1e9;
      Js r; r.str("kernel", nm).num("kernel_ms_alone", k_alone).num("kernel_ms_with_copies", k_tog).num("copy_gbs_alone", c_alone).num("copy_gbs_with_kernel", c_tog)
        .num("copy_ms_with_kernel", c_ms).num("kernel_slowdown", k_tog / k_alone).num("copy_retained", c_tog / c_alone);
      cj.add(r.end());
    }
    out.raw("copy_with_kernel_gpu0", cj.end()).i64("copy_with_kernel_host_node", node);
  }
  out.str("status", "ok");
  puts(out.end().c_str());
  return 0;
}
