// p2_zerocopy.cu - how fast can a GPU kernel read pinned host RAM directly (zero-copy), per link and with both links at once,
// for several host memory placements (auto, local to the GPU, remote NUMA node) and access patterns.
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"

struct Res { double gbs = 0; int blocks = 0; };

// time `passes` passes of the reader on one device. returns best GB/s over a small block-count sweep.
static Res measure(int dev, const void* devptr, size_t bytes, size_t chunk_bytes, int passes, unsigned long long* sink, cudaStream_t st, bool sweep) {
  cudaSetDevice(dev);
  int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  Res best;
  std::vector<int> mults = sweep ? std::vector<int>{2, 4, 8} : std::vector<int>{4};
  for (int m : mults) {
    int blocks = sms * m;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    k_zc_read<<<blocks, 256, 0, st>>>((const uint4*)devptr, bytes / 16, chunk_bytes / 16, 1, sink);   // warm up
    cudaEventRecord(a, st);
    k_zc_read<<<blocks, 256, 0, st>>>((const uint4*)devptr, bytes / 16, chunk_bytes / 16, passes, sink);
    cudaEventRecord(b, st); cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    double gbs = (double)bytes * passes / (ms * 1e-3) / 1e9;
    if (gbs > best.gbs) { best.gbs = gbs; best.blocks = blocks; }
    cudaEventDestroy(a); cudaEventDestroy(b);
  }
  return best;
}

int main(int argc, char** argv) {
  arm_watchdog(arg_d(argc, argv, "--limit-s", 120), "p2_zerocopy");
  const double gib = arg_d(argc, argv, "--gib", 2.0);
  const int passes = arg_i(argc, argv, "--passes", 3);
  const std::vector<std::string> places = split_csv(arg_s(argc, argv, "--places", "auto,local,remote"));
  const size_t bytes = (size_t)(gib * 1073741824.0) & ~(size_t)0xFFFFF;
  Js out; out.str("probe", "p2_zerocopy").num("gib_per_gpu_buffer", gib);
  int nd = 0; if (!OKC(cudaGetDeviceCount(&nd)) || nd < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  const int ng = std::min(nd, 2);
  out.i64("device_count", nd).raw("devices", device_info_json());
  struct Pat { const char* name; size_t chunk; };
  const Pat pats[] = {{"sequential", 0}, {"chunk64k", 65536}, {"chunk4k", 4096}};
  cudaStream_t st[2]; unsigned long long* sink[2];
  for (int g = 0; g < ng; g++) { cudaSetDevice(g); cudaStreamCreateWithFlags(&st[g], cudaStreamNonBlocking); cudaMalloc(&sink[g], 64); }
  Ja all;
  for (const std::string& pl : places) {
    HostBuf hb[2]; bool ok = true; int node[2];
    for (int g = 0; g < ng; g++) {
      node[g] = resolve_place(pl, g);
      if (node[g] == -2) { ok = false; break; }
      if (!host_alloc(hb[g], bytes, node[g], true, 0x11)) { ok = false; break; }
    }
    Js pj; pj.str("placement", pl);
    if (!ok) { pj.str("status", "skipped_or_alloc_failed").str("error", g_last_err); all.add(pj.end()); for (int g = 0; g < ng; g++) host_free(hb[g]); continue; }
    for (int g = 0; g < ng; g++) { char k[32]; snprintf(k, 32, "node_gpu%d", g); pj.i64(k, node[g]); snprintf(k, 32, "bind_ok_gpu%d", g); pj.boolean(k, hb[g].bind_ok); }
    void* dp[2]; for (int g = 0; g < ng; g++) dp[g] = host_devptr(hb[g].p, g);
    Ja pats_j;
    for (const Pat& pt : pats) {
      Js r; r.str("pattern", pt.name);
      Res single[2];
      for (int g = 0; g < ng; g++) { single[g] = measure(g, dp[g], bytes, pt.chunk, passes, sink[g], st[g], true);
        char k[32]; snprintf(k, 32, "gpu%d_alone_gbs", g); r.num(k, single[g].gbs); }
      if (ng == 2) {   // both links at once, launched from two threads so they overlap
        Res rr[2]; std::atomic<int> go{0};
        auto work = [&](int g) { go++; while (go < 2) {} rr[g] = measure(g, dp[g], bytes, pt.chunk, passes * 2, sink[g], st[g], false); };
        std::thread t0(work, 0), t1(work, 1); t0.join(); t1.join();
        r.num("gpu0_both_gbs", rr[0].gbs).num("gpu1_both_gbs", rr[1].gbs).num("combined_gbs", rr[0].gbs + rr[1].gbs);
      }
      // control: same kernel on device memory, shows the kernel itself is not the limit
      pats_j.add(r.end());
    }
    pj.raw("patterns", pats_j.end());
    all.add(pj.end());
    for (int g = 0; g < ng; g++) host_free(hb[g]);
  }
  out.raw("placements", all.end()).str("status", "ok");
  puts(out.end().c_str());
  return 0;
}
