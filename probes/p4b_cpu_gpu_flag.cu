// p4b_cpu_gpu_flag.cu - spin-flag round trip between a CPU thread and a GPU kernel through host-mapped memory.
// This is the hand-off the CPU expert lane needs once per layer (GPU posts the router result, CPU lane answers).
// Modes: cpu_initiated (CPU measures), gpu_initiated (GPU measures), gpu_with_payload (GPU writes P bytes, CPU reads them and
// writes P bytes back, GPU reads them: the realistic layer hand-off). CPU thread pinned to the GPU's NUMA node or a remote node.
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"

static const int FS = 32;   // flag stride in words

__global__ void k_echo(uint32_t* c2g, uint32_t* g2c, int iters, long long limit, unsigned long long* tot) {
  if (blockIdx.x || threadIdx.x) return;
  int done = 0;
  for (int i = 1; i <= iters; i++) { if (!spin_wait_ge(c2g, (uint32_t)i, limit)) { tot[2] = i; break; } st_rel_sys(g2c, (uint32_t)i); done = i; }
  tot[3] = done;
}
__global__ void k_gpu_init(uint32_t* c2g, uint32_t* g2c, int iters, long long limit, unsigned* lat, unsigned long long* tot) {
  if (blockIdx.x || threadIdx.x) return;
  long long c0 = clock64(); uint64_t g0 = gtimer(); int done = 0;
  for (int i = 1; i <= iters; i++) {
    long long t0 = clock64(); st_rel_sys(g2c, (uint32_t)i);
    if (!spin_wait_ge(c2g, (uint32_t)i, limit)) { tot[2] = i; break; }
    lat[i - 1] = (unsigned)(clock64() - t0); done = i;
  }
  tot[0] = (unsigned long long)(clock64() - c0); tot[1] = gtimer() - g0; tot[3] = done;
}
// payload variant: one block of 256 threads
__global__ void k_gpu_payload(uint32_t* c2g, uint32_t* g2c, float* out_pl, const float* in_pl, int n4, int iters, long long limit, unsigned* lat, unsigned long long* tot) {
  __shared__ int ok; long long c0 = clock64(); uint64_t g0 = gtimer(); int done = 0;
  float4 sinkv = make_float4(0, 0, 0, 0);
  for (int i = 1; i <= iters; i++) {
    long long t0 = clock64();
    for (int k = threadIdx.x; k < n4; k += blockDim.x) st_vol_f4(out_pl + 4 * k, make_float4((float)i, 1.f, 2.f, 3.f));
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) { st_rel_sys(g2c, (uint32_t)i); ok = spin_wait_ge(c2g, (uint32_t)i, limit) ? 1 : 0; }
    __syncthreads();
    if (!ok) { if (threadIdx.x == 0) tot[2] = i; break; }
    for (int k = threadIdx.x; k < n4; k += blockDim.x) { float4 v = ld_vol_f4(in_pl + 4 * k); sinkv.x += v.x; }
    __syncthreads();
    if (threadIdx.x == 0) lat[i - 1] = (unsigned)(clock64() - t0);
    done = i;
  }
  if (threadIdx.x == 0) { tot[0] = (unsigned long long)(clock64() - c0); tot[1] = gtimer() - g0; tot[3] = done; }
  if (sinkv.x == 123456.f) out_pl[0] = sinkv.x;
}

static inline uint32_t cpu_load(const volatile uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void cpu_store(volatile uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

int main(int argc, char** argv) {
  arm_watchdog(arg_d(argc, argv, "--limit-s", 90), "p4b_cpu_gpu_flag");
  const int iters = arg_i(argc, argv, "--iters", 20000);
  Js out; out.str("probe", "p4b_cpu_gpu_flag");
  int nd = 0; if (!OKC(cudaGetDeviceCount(&nd)) || nd < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  const int ng = std::min(nd, 2);
  out.i64("device_count", nd).raw("devices", device_info_json());
  Ja all;
  for (int g = 0; g < ng; g++) {
    cudaSetDevice(g);
    const int gnode = gpu_numa_node(g), nn = numa_node_count();
    std::vector<std::pair<std::string, int>> cpu_places;   // label, node (-1 = unpinned)
    if (gnode >= 0 && nn > 1) { cpu_places.push_back({"cpu_on_gpu_node", gnode}); int far = (gnode + 1) % nn; cpu_places.push_back({"cpu_on_remote_node", far}); }
    else cpu_places.push_back({"cpu_unpinned", -1});
    for (auto& cp : cpu_places) {
      Js pj; pj.i64("gpu", g).str("cpu_placement", cp.first).i64("cpu_node", cp.second).i64("gpu_node", gnode);
      // host memory lives on the GPU's node when known (what the engine would do)
      HostBuf H; const size_t PAY = 1 << 20;
      if (!host_alloc(H, 4096 + 2 * PAY, gnode >= 0 && nn > 1 ? gnode : -1, true, 0)) { pj.str("status", "alloc_failed"); all.add(pj.end()); continue; }
      uint32_t* hc2g = (uint32_t*)H.p; uint32_t* hg2c = hc2g + FS;
      float* h_gpu_pl = (float*)((char*)H.p + 4096); float* h_cpu_pl = (float*)((char*)H.p + 4096 + PAY);
      char* dp = (char*)host_devptr(H.p, g);
      uint32_t* dc2g = (uint32_t*)dp; uint32_t* dg2c = dc2g + FS;
      float* d_gpu_pl = (float*)(dp + 4096); float* d_cpu_pl = (float*)(dp + 4096 + PAY);
      unsigned* dlat; unsigned long long* dtot; cudaMalloc(&dlat, (size_t)iters * 4); cudaMalloc(&dtot, 64);
      cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
      auto reset = [&]() { memset(H.p, 0, 4096); __atomic_thread_fence(__ATOMIC_SEQ_CST); cudaMemset(dtot, 0, 64); cudaMemset(dlat, 0, (size_t)iters * 4); cudaDeviceSynchronize(); };
      Ja modes;
      // ---- cpu initiated
      { reset(); k_echo<<<1, 1, 0, st>>>(dc2g, dg2c, iters, 1500000000LL, dtot);
        std::vector<double> lat; bool to = false;
        std::thread th([&]() { if (cp.second >= 0) pin_cpus(node_cpus(cp.second));
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          for (int i = 1; i <= iters; i++) { double t0 = now_s(); cpu_store(hc2g, i); double dl = t0 + 1.0;
            while (cpu_load(hg2c) < (uint32_t)i) { if (now_s() > dl) { to = true; break; } } if (to) break;
            lat.push_back((now_s() - t0) * 1e6); } });
        th.join(); cudaStreamSynchronize(st);
        Js m; m.str("mode", "cpu_initiated_round_trip").boolean("timeout", to).raw("us", stats_json(make_stats(std::vector<double>(lat.begin() + std::min<size_t>(200, lat.size() / 10), lat.end())))); modes.add(m.end()); }
      // ---- gpu initiated
      { reset(); k_gpu_init<<<1, 1, 0, st>>>(dc2g, dg2c, iters, 1500000000LL, dlat, dtot);
        std::atomic<bool> stop{false}; bool to = false;
        std::thread th([&]() { if (cp.second >= 0) pin_cpus(node_cpus(cp.second));
          for (int i = 1; i <= iters && !stop; i++) { double dl = now_s() + 1.0; while (cpu_load(hg2c) < (uint32_t)i) { if (now_s() > dl) { to = true; return; } } cpu_store(hc2g, i); } });
        cudaStreamSynchronize(st); stop = true; th.join();
        unsigned long long tot[4]; cudaMemcpy(tot, dtot, 32, cudaMemcpyDeviceToHost);
        std::vector<unsigned> l(iters); cudaMemcpy(l.data(), dlat, iters * 4, cudaMemcpyDeviceToHost);
        double cpu = tot[1] ? (double)tot[0] / (tot[1] / 1000.0) : 1500.0; int done = (int)tot[3]; std::vector<double> v;
        for (int i = std::min(200, done / 10); i < done; i++) v.push_back(l[i] / cpu);
        Js m; m.str("mode", "gpu_initiated_round_trip").boolean("timeout", to || tot[2] != 0).raw("us", stats_json(make_stats(v))); modes.add(m.end()); }
      // ---- gpu with payload (hidden state sizes: 5120 floats x 1, 4, 8 tokens = 20 KB, 80 KB, 160 KB)
      for (int tokens : {1, 4, 8}) {
        reset(); const int n4 = 5120 * tokens / 4; const int pit = std::min(iters, 5000);
        k_gpu_payload<<<1, 256, 0, st>>>(dc2g, dg2c, d_gpu_pl, d_cpu_pl, n4, pit, 1500000000LL, dlat, dtot);
        std::atomic<bool> stop{false}; bool to = false; volatile float acc = 0;
        std::thread th([&]() { if (cp.second >= 0) pin_cpus(node_cpus(cp.second));
          for (int i = 1; i <= pit && !stop; i++) { double dl = now_s() + 1.0; while (cpu_load(hg2c) < (uint32_t)i) { if (now_s() > dl) { to = true; return; } }
            float s = 0; for (int k = 0; k < n4 * 4; k += 16) s += h_gpu_pl[k];          // read one value per cache line
            acc = acc + s;
            for (int k = 0; k < n4 * 4; k++) h_cpu_pl[k] = (float)i;                      // write the answer
            cpu_store(hc2g, i); } });
        cudaStreamSynchronize(st); stop = true; th.join();
        unsigned long long tot[4]; cudaMemcpy(tot, dtot, 32, cudaMemcpyDeviceToHost);
        std::vector<unsigned> l(pit); cudaMemcpy(l.data(), dlat, pit * 4, cudaMemcpyDeviceToHost);
        double cpu = tot[1] ? (double)tot[0] / (tot[1] / 1000.0) : 1500.0; int done = (int)tot[3]; std::vector<double> v;
        for (int i = std::min(200, done / 10); i < done; i++) v.push_back(l[i] / cpu);
        Js m; m.str("mode", "gpu_initiated_with_payload").i64("payload_bytes_each_way", (long long)n4 * 16).i64("tokens", tokens).boolean("timeout", to || tot[2] != 0).raw("us", stats_json(make_stats(v))); modes.add(m.end());
      }
      pj.raw("modes", modes.end());
      all.add(pj.end());
      cudaFree(dlat); cudaFree(dtot); host_free(H);
    }
  }
  out.raw("results", all.end()).str("status", "ok").str("last_error", g_last_err);
  puts(out.end().c_str());
  return 0;
}
