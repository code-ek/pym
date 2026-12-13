// p1_m0.cu - M0: two-GPU signalling through host memory (the design C go/no-go).
// Measures (a) one-way flag handoff GPU0 -> GPU1 (ping-pong round trip / 2), (b) one cross-card reduction of a hidden-size
// activation (5120 floats per token, 1..8 tokens) done as: write partial to host-mapped slot, release flag, poll peer flag,
// read peer partial, add. Same thing through peer-to-peer memory when the vGPU allows it. Also soak (reliability) and
// the same under heavy PCIe copy traffic. With one GPU it runs the two sides as two kernels on one card (proxy only).
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"

static const int FLAG_STRIDE = 32;     // words, 128 bytes per flag so flags never share a cache line
static const int MAX_BLOCKS = 16;
static const int MAX_ELEMS = 40960;    // 8 tokens x 5120
static const long long SPIN_LIMIT_CYC = 1500000000LL;   // about 1 s, a timeout means the protocol hung

__host__ __device__ __forceinline__ float base_val(int g, int i) { return 0.5f * (g + 1) + (float)(i % 13); }

// ------------------------------------------------------------------ kernels
// one thread pair. initiator writes seq then waits for the echo. lat gets round trip cycles.
__global__ void k_pingpong(uint32_t* poll, uint32_t* post, int iters, int initiator, unsigned* lat, unsigned long long* tot, long long limit) {
  if (blockIdx.x || threadIdx.x) return;
  long long c0 = clock64(); uint64_t g0 = gtimer();
  int done = 0;
  for (int i = 1; i <= iters; i++) {
    if (initiator) {
      long long t0 = clock64();
      st_rel_sys(post, (uint32_t)i);
      if (!spin_wait_ge(poll, (uint32_t)i, limit)) { tot[2] = i; break; }
      lat[i - 1] = (unsigned)(clock64() - t0);
    } else {
      if (!spin_wait_ge(poll, (uint32_t)i, limit)) { tot[2] = i; break; }
      st_rel_sys(post, (uint32_t)i);
    }
    done = i;
  }
  tot[0] = (unsigned long long)(clock64() - c0); tot[1] = gtimer() - g0; tot[3] = done;
}

struct RedArgs {
  const float* mine; float* out;
  float* tx[2]; const float* rx[2];
  uint32_t* flag_tx; const uint32_t* flag_rx;
  int n, iters, which, fence_mode;
  unsigned* lat; unsigned long long* tot; unsigned long long* errs;   // errs[0] mismatches, errs[1] timeouts
  long long limit;
};

__global__ void k_reduce(RedArgs a) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int n4 = a.n / 4, per = (n4 + nb - 1) / nb, lo = b * per, hi = min(n4, lo + per);
  uint32_t* ftx = a.flag_tx + b * FLAG_STRIDE;
  const uint32_t* frx = a.flag_rx + b * FLAG_STRIDE;
  __shared__ int s_ok;
  const float4* mine4 = reinterpret_cast<const float4*>(a.mine);
  float4* out4 = reinterpret_cast<float4*>(a.out);
  long long c0 = clock64(); uint64_t g0 = gtimer();
  int done = 0;
  for (int it = 1; it <= a.iters; it++) {
    long long t0 = clock64();
    const int slot = it & 1;
    const float add = (float)it;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      float4 v = mine4[i]; v.x += add; v.y += add; v.z += add; v.w += add;
      st_vol_f4(a.tx[slot] + 4 * i, v);
    }
    if (a.fence_mode == 0) __threadfence_system();    // every thread fences its own stores
    __syncthreads();
    if (threadIdx.x == 0) {
      if (a.fence_mode == 1) __threadfence_system();  // only one fence after the barrier (relies on cumulativity)
      st_rel_sys(ftx, (uint32_t)it);
      s_ok = spin_wait_ge(frx, (uint32_t)it, a.limit) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) { if (threadIdx.x == 0) atomicAdd(&a.errs[1], 1ull); break; }
    unsigned long long bad = 0;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      float4 p = ld_vol_f4(a.rx[slot] + 4 * i);
      float4 m = mine4[i];
      int j = 4 * i, pg = 1 - a.which;
      float4 r = make_float4(m.x + add + p.x, m.y + add + p.y, m.z + add + p.z, m.w + add + p.w);
      if (p.x != base_val(pg, j) + add) bad++;
      if (p.y != base_val(pg, j + 1) + add) bad++;
      if (p.z != base_val(pg, j + 2) + add) bad++;
      if (p.w != base_val(pg, j + 3) + add) bad++;
      out4[i] = r;
    }
    if (bad) atomicAdd(&a.errs[0], bad);
    __syncthreads();
    if (threadIdx.x == 0 && a.lat) atomicMax(&a.lat[it - 1], (unsigned)(clock64() - t0));   // slowest block per iteration
    done = it;
  }
  if (b == 0 && threadIdx.x == 0) { a.tot[0] = (unsigned long long)(clock64() - c0); a.tot[1] = gtimer() - g0; a.tot[3] = done; }
}

// ------------------------------------------------------------------ host side
struct Side {
  int dev = 0; cudaStream_t st = nullptr;
  float* mine = nullptr; float* out = nullptr;
  unsigned* lat = nullptr; unsigned long long* tot = nullptr; unsigned long long* errs = nullptr;
  float* pslot[2] = {nullptr, nullptr}; uint32_t* pflags = nullptr;   // peer mode: memory that lives on this device
};
static Side S[2];
static HostBuf H;                 // shared pinned region: flags then slots
static size_t FLAG_BYTES = 2 * MAX_BLOCKS * FLAG_STRIDE * 4, SLOT_BYTES = (size_t)MAX_ELEMS * 4;
static bool g_peer_ok = false, g_same_gpu = false;
static int g_max_iters = 1000000;

static size_t flag_off(int g) { return (size_t)g * MAX_BLOCKS * FLAG_STRIDE * 4; }
static size_t slot_off(int g, int s) { return FLAG_BYTES + ((size_t)g * 2 + s) * SLOT_BYTES; }

struct LoadGen {   // background PCIe traffic on every device used, to see how latency holds up under copies
  std::atomic<bool> stop{false}; std::vector<std::thread> th;
  void start() {
    stop = false;
    std::vector<int> devs = {S[0].dev}; if (!g_same_gpu) devs.push_back(S[1].dev);
    for (int d : devs) th.emplace_back([this, d]() {
      cudaSetDevice(d);
      const size_t B = 32u << 20; void *h1 = nullptr, *h2 = nullptr, *d1 = nullptr, *d2 = nullptr;
      cudaStream_t s1, s2;
      if (!OKC(cudaHostAlloc(&h1, B, 0)) || !OKC(cudaHostAlloc(&h2, B, 0)) || !OKC(cudaMalloc(&d1, B)) || !OKC(cudaMalloc(&d2, B))) return;
      cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
      while (!stop) {
        for (int k = 0; k < 8; k++) { cudaMemcpyAsync(d1, h1, B, cudaMemcpyHostToDevice, s1); cudaMemcpyAsync(h2, d2, B, cudaMemcpyDeviceToHost, s2); }
        cudaStreamSynchronize(s1); cudaStreamSynchronize(s2);
      }
      cudaStreamDestroy(s1); cudaStreamDestroy(s2); cudaFreeHost(h1); cudaFreeHost(h2); cudaFree(d1); cudaFree(d2);
    });
  }
  void end() { stop = true; for (auto& t : th) t.join(); th.clear(); }
};

static void clear_flags(bool peer) {
  if (!peer) { memset((char*)H.p, 0, FLAG_BYTES); std::atomic_thread_fence(std::memory_order_seq_cst); }
  else for (int g = 0; g < 2; g++) { cudaSetDevice(S[g].dev); cudaMemset(S[g].pflags, 0, MAX_BLOCKS * FLAG_STRIDE * 4); cudaDeviceSynchronize(); }
}

struct Pair { uint32_t* poll[2]; uint32_t* post[2]; };
static Pair pingpong_ptrs(bool peer) {
  Pair p;
  for (int g = 0; g < 2; g++) {
    if (!peer) { p.poll[g] = (uint32_t*)((char*)host_devptr(H.p, S[g].dev) + flag_off(1 - g)); p.post[g] = (uint32_t*)((char*)host_devptr(H.p, S[g].dev) + flag_off(g)); }
    else { p.poll[g] = S[g].pflags; p.post[g] = S[1 - g].pflags; }
  }
  return p;
}

struct RunOut { bool ok = false; std::string note; long long timeouts = 0; unsigned long long mism = 0; Stats st[2]; double chain_us[2] = {0, 0}; double cyc_per_us[2] = {0, 0}; };

static void read_back(RunOut& r, int g, int iters, bool has_lat) {
  cudaSetDevice(S[g].dev);
  unsigned long long tot[4] = {0, 0, 0, 0}, errs[2] = {0, 0};
  cudaMemcpy(tot, S[g].tot, sizeof tot, cudaMemcpyDeviceToHost);
  cudaMemcpy(errs, S[g].errs, sizeof errs, cudaMemcpyDeviceToHost);
  r.mism += errs[0]; r.timeouts += (long long)errs[1] + (tot[2] ? 1 : 0);
  double cpu = tot[1] > 0 ? (double)tot[0] / ((double)tot[1] / 1000.0) : 1500.0;   // cycles per microsecond, self calibrated
  r.cyc_per_us[g] = cpu;
  int done = (int)tot[3];
  if (done > 0) r.chain_us[g] = (double)tot[1] / 1000.0 / done;
  if (has_lat && done > 50) {
    std::vector<unsigned> l(done); cudaMemcpy(l.data(), S[g].lat, done * sizeof(unsigned), cudaMemcpyDeviceToHost);
    int warm = std::min(200, done / 10); std::vector<double> v;
    for (int i = warm; i < done; i++) v.push_back(l[i] / cpu);
    r.st[g] = make_stats(v);
  }
}

static RunOut run_pingpong(bool peer, int iters) {
  RunOut r; clear_flags(peer);
  Pair p = pingpong_ptrs(peer);
  for (int g = 0; g < 2; g++) { cudaSetDevice(S[g].dev); cudaMemset(S[g].lat, 0, iters * 4); cudaMemset(S[g].tot, 0, 32); cudaMemset(S[g].errs, 0, 16); }
  for (int g = 0; g < 2; g++) {   // responder (g=1) first so the initiator never waits long for a late kernel
    int gg = 1 - g; cudaSetDevice(S[gg].dev);
    k_pingpong<<<1, 1, 0, S[gg].st>>>(p.poll[gg], p.post[gg], iters, gg == 0 ? 1 : 0, S[gg].lat, S[gg].tot, SPIN_LIMIT_CYC);
  }
  for (int g = 0; g < 2; g++) { cudaSetDevice(S[g].dev); if (!OKC(cudaStreamSynchronize(S[g].st))) { r.note = g_last_err; return r; } }
  read_back(r, 0, iters, true); read_back(r, 1, iters, false);
  // initiator measures a round trip, one way is half
  r.ok = r.timeouts == 0 && r.st[0].n > 0;
  return r;
}

struct RunCfg { bool peer = false; int elems = 5120, blocks = 1, iters = 5000, fence = 0; bool load = false; };

static RunOut run_reduce(const RunCfg& c) {
  RunOut r; clear_flags(c.peer);
  for (int g = 0; g < 2; g++) {
    cudaSetDevice(S[g].dev);
    cudaMemset(S[g].lat, 0, (size_t)c.iters * 4); cudaMemset(S[g].tot, 0, 32); cudaMemset(S[g].errs, 0, 16);
  }
  LoadGen load; if (c.load) { load.start(); std::this_thread::sleep_for(std::chrono::milliseconds(150)); }
  for (int g = 0; g < 2; g++) {
    RedArgs a; memset(&a, 0, sizeof a);
    a.mine = S[g].mine; a.out = S[g].out; a.n = c.elems; a.iters = c.iters; a.which = g; a.fence_mode = c.fence;
    a.lat = S[g].lat; a.tot = S[g].tot; a.errs = S[g].errs; a.limit = SPIN_LIMIT_CYC;
    if (!c.peer) {
      char* dp = (char*)host_devptr(H.p, S[g].dev);
      for (int s = 0; s < 2; s++) { a.tx[s] = (float*)(dp + slot_off(g, s)); a.rx[s] = (const float*)(dp + slot_off(1 - g, s)); }
      a.flag_tx = (uint32_t*)(dp + flag_off(g)); a.flag_rx = (const uint32_t*)(dp + flag_off(1 - g));
    } else {
      for (int s = 0; s < 2; s++) { a.tx[s] = S[1 - g].pslot[s]; a.rx[s] = S[g].pslot[s]; }
      a.flag_tx = S[1 - g].pflags; a.flag_rx = S[g].pflags;
    }
    cudaSetDevice(S[g].dev);
    k_reduce<<<c.blocks, 512, 0, S[g].st>>>(a);
  }
  bool ok = true;
  for (int g = 0; g < 2; g++) { cudaSetDevice(S[g].dev); if (!OKC(cudaStreamSynchronize(S[g].st))) { r.note = g_last_err; ok = false; } }
  if (c.load) load.end();
  if (!ok) return r;
  read_back(r, 0, c.iters, true); read_back(r, 1, c.iters, true);
  r.ok = r.timeouts == 0;
  return r;
}

static std::string run_json(const RunOut& r) {
  Js j; j.boolean("ok", r.ok).i64("timeouts", r.timeouts).i64("mismatches", (long long)r.mism);
  j.raw("gpu0_us", stats_json(r.st[0])).raw("gpu1_us", stats_json(r.st[1]));
  j.num("chain_mean_us_gpu0", r.chain_us[0]).num("chain_mean_us_gpu1", r.chain_us[1]);
  if (!r.note.empty()) j.str("note", r.note);
  return j.end();
}

int main(int argc, char** argv) {
  const double limit_s = arg_d(argc, argv, "--limit-s", 240);
  arm_watchdog(limit_s + 20, "p1_m0");
  const bool quick = arg_f(argc, argv, "--quick");
  const std::string place = arg_s(argc, argv, "--place", "auto");
  const int iters = arg_i(argc, argv, "--iters", quick ? 3000 : 5000);
  const int soak_iters = arg_i(argc, argv, "--soak-iters", quick ? 0 : 200000);
  const double t_begin = now_s();
  Js out; out.str("probe", "p1_m0").str("place", place);

  int ndev = 0; if (!OKC(cudaGetDeviceCount(&ndev)) || ndev < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  g_same_gpu = ndev < 2;
  S[0].dev = 0; S[1].dev = g_same_gpu ? 0 : 1;
  out.i64("device_count", ndev).raw("devices", device_info_json()).str("mode", g_same_gpu ? "same_gpu_two_streams_PROXY_ONLY" : "two_gpus");

  const int node = resolve_place(place, 0);
  if (node == -2) { out.str("status", "placement_not_available"); puts(out.end().c_str()); return 0; }
  out.i64("host_node", node);
  if (!host_alloc(H, FLAG_BYTES + 4 * SLOT_BYTES, node, true, 0)) { out.str("status", "host_alloc_failed").str("error", g_last_err); puts(out.end().c_str()); return 0; }
  out.boolean("bind_ok", H.bind_ok);

  // capabilities
  bool c01 = false, c10 = false;
  if (!g_same_gpu) {
    int a = 0, b = 0; cudaDeviceCanAccessPeer(&a, 0, 1); cudaDeviceCanAccessPeer(&b, 1, 0); c01 = a; c10 = b;
    if (c01 && c10) {
      cudaSetDevice(0); bool e1 = OKC(cudaDeviceEnablePeerAccess(1, 0));
      cudaSetDevice(1); bool e2 = OKC(cudaDeviceEnablePeerAccess(0, 0));
      g_peer_ok = e1 && e2;
    }
  }
  out.boolean("peer_can_access_0to1", c01).boolean("peer_can_access_1to0", c10).boolean("peer_enabled", g_peer_ok);

  // buffers
  std::vector<float> hm(MAX_ELEMS);
  for (int g = 0; g < 2; g++) {
    if (g == 1 && g_same_gpu) { S[1].mine = nullptr; }
    cudaSetDevice(S[g].dev);
    cudaStreamCreateWithFlags(&S[g].st, cudaStreamNonBlocking);
    CK(cudaMalloc(&S[g].mine, MAX_ELEMS * 4)); CK(cudaMalloc(&S[g].out, MAX_ELEMS * 4));
    for (int i = 0; i < MAX_ELEMS; i++) hm[i] = base_val(g, i);
    CK(cudaMemcpy(S[g].mine, hm.data(), MAX_ELEMS * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&S[g].lat, (size_t)g_max_iters * 4)); CK(cudaMalloc(&S[g].tot, 64)); CK(cudaMalloc(&S[g].errs, 32));
    CK(cudaMalloc(&S[g].pflags, MAX_BLOCKS * FLAG_STRIDE * 4));
    for (int s = 0; s < 2; s++) CK(cudaMalloc(&S[g].pslot[s], SLOT_BYTES));
  }

  // ---- (a) flag ping-pong
  Js pp;
  { RunOut r = run_pingpong(false, std::min(iters * 4, 40000));
    Js j; j.boolean("ok", r.ok).i64("timeouts", r.timeouts);
    Stats os = r.st[0]; os.mn /= 2; os.p50 /= 2; os.p90 /= 2; os.p99 /= 2; os.p999 /= 2; os.mx /= 2; os.mean /= 2;
    j.raw("round_trip_us", stats_json(r.st[0])).raw("one_way_us", stats_json(os));
    if (!r.note.empty()) j.str("note", r.note);
    pp.raw("host_mapped", j.end()); }
  if (g_peer_ok) {
    RunOut r = run_pingpong(true, std::min(iters * 4, 40000));
    Js j; j.boolean("ok", r.ok).i64("timeouts", r.timeouts);
    Stats os = r.st[0]; os.mn /= 2; os.p50 /= 2; os.p90 /= 2; os.p99 /= 2; os.p999 /= 2; os.mx /= 2; os.mean /= 2;
    j.raw("round_trip_us", stats_json(r.st[0])).raw("one_way_us", stats_json(os));
    pp.raw("peer_p2p", j.end());
  } else pp.str("peer_p2p", "not_supported");
  out.raw("flag_pingpong", pp.end());

  // ---- (b) reduction sweep
  const std::vector<int> elems_list = quick ? std::vector<int>{5120, 20480} : std::vector<int>{2560, 5120, 10240, 20480, 40960};
  const std::vector<int> block_list = quick ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 16};
  Ja runs;
  bool bail = false; int consecutive_fail = 0;
  for (int mode = 0; mode < (g_peer_ok ? 2 : 1) && !bail; mode++) {
    for (int e : elems_list) for (int b : block_list) {
      if (bail) break;
      if (now_s() - t_begin > limit_s * 0.8) { bail = true; out.str("sweep_note", "stopped early by time limit"); break; }
      RunCfg c; c.peer = mode == 1; c.elems = e; c.blocks = b; c.iters = iters; c.fence = 0;
      RunOut r = run_reduce(c);
      Js j; j.str("path", mode == 0 ? "host_mapped" : "peer_p2p").i64("elems", e).i64("bytes", (long long)e * 4).i64("blocks", b).i64("fence_mode", 0).raw("result", run_json(r));
      runs.add(j.end());
      consecutive_fail = r.ok ? 0 : consecutive_fail + 1; if (consecutive_fail >= 3) { bail = true; out.str("sweep_note", "aborted after 3 failures"); }
    }
  }
  out.raw("reduce_sweep", runs.end());

  // ---- fence mode comparison, and load
  Ja extra;
  if (!bail) {
    for (int b : {1, 4}) for (int f : {0, 1}) {
      RunCfg c; c.elems = 5120; c.blocks = b; c.iters = iters; c.fence = f;
      Js j; j.str("what", "fence_mode_compare").i64("elems", 5120).i64("blocks", b).i64("fence_mode", f).raw("result", run_json(run_reduce(c))); extra.add(j.end());
    }
    for (int b : {1, 4}) {
      RunCfg c; c.elems = 5120; c.blocks = b; c.iters = iters; c.fence = 0; c.load = true;
      Js j; j.str("what", "under_pcie_copy_load").i64("elems", 5120).i64("blocks", b).raw("result", run_json(run_reduce(c))); extra.add(j.end());
    }
  }
  out.raw("extra", extra.end());

  // ---- soak
  Ja soak;
  if (!bail && soak_iters > 0) {
    for (int load = 0; load < 2; load++) {
      if (now_s() - t_begin > limit_s * 0.9) break;
      RunCfg c; c.elems = 5120; c.blocks = 4; c.iters = std::min(soak_iters, g_max_iters); c.fence = 0; c.load = load == 1;
      Js j; j.str("what", load ? "soak_with_load" : "soak").i64("iters", c.iters).raw("result", run_json(run_reduce(c))); soak.add(j.end());
    }
  }
  out.raw("soak", soak.end());
  out.num("elapsed_s", now_s() - t_begin).str("status", "ok");
  puts(out.end().c_str());
  fflush(stdout);
  return 0;
}
