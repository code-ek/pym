// p4a_cpu_membw.cpp - CPU lane facts, no GPU needed: DRAM read bandwidth per NUMA node (thread-count sweep), remote vs local,
// all nodes at once, expert-sized random chunk reads, and spin-flag round trip between two CPU threads (same core group and across nodes).
// Plain C++17, compile with: g++ -O3 -march=native -pthread -o p4a_cpu_membw p4a_cpu_membw.cpp
// Builds and runs on a Mac too (no NUMA there, one node, plain loops), which is how the logic was smoke tested.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cctype>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
// reuse the host-only helpers by copying the small set we need (this file must not depend on CUDA headers)
#define PYM_NO_CUDA 1
static std::string rd_file(const std::string& path) { FILE* f = fopen(path.c_str(), "r"); if (!f) return ""; char buf[8192]; size_t n = fread(buf, 1, sizeof(buf) - 1, f); fclose(f); buf[n] = 0; return buf; }
static std::vector<int> parse_cpulist(const std::string& s) {
  std::vector<int> v; size_t i = 0;
  while (i < s.size()) { while (i < s.size() && !isdigit((unsigned char)s[i])) i++; if (i >= s.size()) break;
    int a = atoi(s.c_str() + i); while (i < s.size() && isdigit((unsigned char)s[i])) i++; int b = a;
    if (i < s.size() && s[i] == '-') { i++; b = atoi(s.c_str() + i); while (i < s.size() && isdigit((unsigned char)s[i])) i++; }
    for (int c = a; c <= b; c++) v.push_back(c); }
  return v;
}
static int numa_node_count() { int n = 0; for (;; n++) { char p[128]; snprintf(p, sizeof p, "/sys/devices/system/node/node%d", n); if (access(p, F_OK) != 0) break; } return n; }
static std::vector<int> node_cpus(int node) {
  std::vector<int> v;
  if (numa_node_count() > 0 && node >= 0) { char p[128]; snprintf(p, sizeof p, "/sys/devices/system/node/node%d/cpulist", node); v = parse_cpulist(rd_file(p)); }
  if (v.empty()) { unsigned h = std::thread::hardware_concurrency(); if (!h) h = 1; for (unsigned i = 0; i < h; i++) v.push_back((int)i); }
  return v;
}
static std::vector<int> node_phys_cpus(int node) {
  std::vector<int> all = node_cpus(node), out, seen;
  for (int c : all) { char p[160]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> sib = parse_cpulist(rd_file(p)); int lead = sib.empty() ? c : *std::min_element(sib.begin(), sib.end());
    if (std::find(seen.begin(), seen.end(), lead) == seen.end()) { seen.push_back(lead); out.push_back(c); } }
  return out;
}
static bool pin_cpus(const std::vector<int>& cpus) {
#if defined(__linux__)
  cpu_set_t set; CPU_ZERO(&set); for (int c : cpus) CPU_SET(c, &set); return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
  (void)cpus; return false;
#endif
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void arm_watchdog(double sec) {
  std::thread([sec]() { std::this_thread::sleep_for(std::chrono::milliseconds((long)(sec * 1000)));
    printf("{\"probe\":\"p4a_cpu_membw\",\"status\":\"watchdog_timeout\",\"limit_s\":%g}\n", sec); fflush(stdout); _exit(3); }).detach();
}

// region bound to a node (mbind) and touched by the thread that will read it
struct Region { char* p = nullptr; size_t bytes = 0; bool bound = false; };
static Region region_alloc(size_t bytes, int node) {
  Region r; r.bytes = bytes;
#if defined(__linux__)
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return r;
#ifdef MADV_HUGEPAGE
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  if (node >= 0 && node < 1024) { unsigned long mask[16]; memset(mask, 0, sizeof mask); mask[node / 64] |= 1UL << (node % 64);
    r.bound = syscall(SYS_mbind, p, bytes, 2, mask, 1024UL, 0UL) == 0; }
  r.p = (char*)p;
#else
  (void)node; r.p = (char*)aligned_alloc(64, bytes);
#endif
  return r;
}
static void region_free(Region& r) {
  if (!r.p) return;
#if defined(__linux__)
  munmap(r.p, r.bytes);
#else
  free(r.p);
#endif
  r.p = nullptr;
}
static void touch(char* p, size_t n) { memset(p, 0x5b, n); }

static uint64_t sum_block(const char* p, size_t n) {   // streaming read, 4 independent accumulators
  uint64_t out = 0;
#if defined(__AVX2__)
  __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
  for (size_t i = 0; i + 128 <= n; i += 128) {
    a0 = _mm256_add_epi64(a0, _mm256_load_si256((const __m256i*)(p + i)));
    a1 = _mm256_add_epi64(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
    a2 = _mm256_add_epi64(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
    a3 = _mm256_add_epi64(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
  }
  a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
  uint64_t t[4]; _mm256_storeu_si256((__m256i*)t, a0); out = t[0] + t[1] + t[2] + t[3];
#else
  uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0; const uint64_t* q = (const uint64_t*)p;
  for (size_t i = 0; i + 16 <= n / 8; i += 16) { for (int k = 0; k < 4; k++) { a0 += q[i + k]; a1 += q[i + 4 + k]; a2 += q[i + 8 + k]; a3 += q[i + 12 + k]; } }
  out = a0 + a1 + a2 + a3;
#endif
  return out;
}

struct Job { int node_cpu_group; int mem_node; std::vector<int> cpus; bool random_chunks = false; };
static std::atomic<uint64_t> g_sink{0};

// run `threads` workers pinned one per cpu in `cpus`, each reading its own slice of the regions, for `secs`. returns GB/s total.
static double run_bw(const std::vector<int>& cpus, std::vector<Region*> regs, double secs, size_t chunk_bytes /*0 = sequential*/) {
  const int nt = (int)cpus.size();
  std::atomic<int> ready{0}; std::atomic<bool> go{false}, stop{false};
  std::vector<double> bytes_done(nt, 0), t_used(nt, 0);
  std::vector<std::thread> th;
  for (int t = 0; t < nt; t++) th.emplace_back([&, t]() {
    pin_cpus({cpus[t]});
    Region* R = regs[t % regs.size()]; size_t per = R->bytes / (nt / regs.size() + 1);
    per &= ~(size_t)127; if (per < 4096) per = R->bytes & ~(size_t)127;
    size_t off = ((size_t)(t / regs.size()) * per); if (off + per > R->bytes) off = 0;
    ready++; while (!go) {}
    double t0 = now_s(); uint64_t acc = 0; double done = 0; uint64_t rng = 88172645463325252ull + t;
    while (!stop) {
      if (chunk_bytes == 0) { acc += sum_block(R->p + off, per); done += per; }
      else { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; size_t nch = R->bytes / chunk_bytes; size_t c = rng % nch; acc += sum_block(R->p + c * chunk_bytes, chunk_bytes); done += chunk_bytes; }
    }
    t_used[t] = now_s() - t0; bytes_done[t] = done; g_sink += acc;
  });
  while (ready < nt) {}
  go = true; std::this_thread::sleep_for(std::chrono::milliseconds((long)(secs * 1000))); stop = true;
  for (auto& x : th) x.join();
  double total = 0; for (int t = 0; t < nt; t++) total += bytes_done[t] / std::max(t_used[t], 1e-9);
  return total / 1e9;
}

static std::string num(double v) { char b[48]; if (!std::isfinite(v)) return "null"; snprintf(b, sizeof b, "%.5g", v); return b; }

// two threads bouncing a counter. returns {p50, p99} round trip in microseconds
static std::pair<double, double> pingpong_cpu(int cpu_a, int cpu_b, int iters) {
  alignas(128) static std::atomic<uint32_t> fa, pad1[32], fb; fa = 0; fb = 0;
  std::vector<double> lat; lat.reserve(iters);
  std::thread resp([&]() { pin_cpus({cpu_b}); for (int i = 1; i <= iters; i++) { while (fa.load(std::memory_order_acquire) < (uint32_t)i) {} fb.store(i, std::memory_order_release); } });
  pin_cpus({cpu_a});
  for (int i = 1; i <= iters; i++) { double t0 = now_s(); fa.store(i, std::memory_order_release); while (fb.load(std::memory_order_acquire) < (uint32_t)i) {} lat.push_back((now_s() - t0) * 1e6); }
  resp.join();
  std::sort(lat.begin(), lat.end());
  return {lat[lat.size() / 2], lat[(size_t)(lat.size() * 0.99)]};
}

int main(int argc, char** argv) {
  double limit = 120, secs = 0.4; double gib = 2.0; bool quick = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--limit-s") && i + 1 < argc) limit = atof(argv[++i]);
    else if (!strcmp(argv[i], "--secs") && i + 1 < argc) secs = atof(argv[++i]);
    else if (!strcmp(argv[i], "--gib-per-node") && i + 1 < argc) gib = atof(argv[++i]);
    else if (!strcmp(argv[i], "--quick")) quick = true;
  }
  if (quick) secs = 0.2;
  arm_watchdog(limit + 15);
  const double t_begin = now_s();
  int nn = numa_node_count(); const bool numa = nn > 0; if (!numa) nn = 1;
  const size_t bytes = (size_t)(gib * 1073741824.0) & ~(size_t)0xFFFFF;
  std::string o = "{\"probe\":\"p4a_cpu_membw\",\"numa_nodes\":" + std::to_string(nn) + ",\"numa_visible\":" + (numa ? "true" : "false")
    + ",\"hw_threads\":" + std::to_string(std::thread::hardware_concurrency()) + ",\"gib_per_node\":" + num(gib)
#if defined(__AVX2__)
    + ",\"avx2_kernel\":true"
#else
    + ",\"avx2_kernel\":false"
#endif
    ;
  std::vector<std::vector<int>> phys(nn);
  for (int n = 0; n < nn; n++) phys[n] = node_phys_cpus(numa ? n : -1);
  std::vector<Region> reg(nn);
  for (int n = 0; n < nn; n++) {
    reg[n] = region_alloc(bytes, numa ? n : -1);
    if (!reg[n].p) { o += ",\"status\":\"alloc_failed\"}"; puts(o.c_str()); return 0; }
    pin_cpus(node_cpus(numa ? n : -1)); touch(reg[n].p, bytes);   // first touch from the node's own CPUs
  }
  o += ",\"bind_ok\":["; for (int n = 0; n < nn; n++) o += std::string(n ? "," : "") + (reg[n].bound ? "true" : "false"); o += "]";
  o += ",\"phys_cores_per_node\":["; for (int n = 0; n < nn; n++) o += std::string(n ? "," : "") + std::to_string(phys[n].size()); o += "]";

  // 1. per node local, thread sweep
  o += ",\"local_sweep\":[";
  bool first = true; std::vector<double> best_local(nn, 0);
  for (int n = 0; n < nn; n++) {
    std::vector<int> counts = {1, 2, 4, 8, 16, (int)phys[n].size()};
    std::sort(counts.begin(), counts.end()); counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    for (int c : counts) {
      if (c > (int)phys[n].size() || c < 1) continue;
      if (now_s() - t_begin > limit * 0.5) break;
      std::vector<int> cpus(phys[n].begin(), phys[n].begin() + c);
      double g = run_bw(cpus, {&reg[n]}, secs, 0); best_local[n] = std::max(best_local[n], g);
      o += std::string(first ? "" : ",") + "{\"node\":" + std::to_string(n) + ",\"threads\":" + std::to_string(c) + ",\"gbs\":" + num(g) + "}"; first = false;
    }
  }
  o += "]";
  o += ",\"best_local_gbs_per_node\":["; for (int n = 0; n < nn; n++) o += std::string(n ? "," : "") + num(best_local[n]); o += "]";
  // 2. remote: cpus of node a read memory of node b
  o += ",\"remote\":[";
  first = true;
  if (nn > 1) for (int a = 0; a < nn; a++) for (int b = 0; b < nn; b++) {
    if (a == b || now_s() - t_begin > limit * 0.65) continue;
    double g = run_bw(phys[a], {&reg[b]}, secs, 0);
    o += std::string(first ? "" : ",") + "{\"cpu_node\":" + std::to_string(a) + ",\"mem_node\":" + std::to_string(b) + ",\"gbs\":" + num(g) + "}"; first = false;
  }
  o += "]";
  // 3. all nodes at once, local only
  { std::vector<int> cpus; std::vector<Region*> regs; std::vector<int> owner;
    // one thread per physical core of every node, each reading its own node's region
    std::atomic<int> dummy{0}; (void)dummy;
    double total = 0;
    std::vector<std::thread> th; std::vector<double> part(nn, 0);
    std::atomic<int> ready{0}; std::atomic<bool> go{false};
    for (int n = 0; n < nn; n++) th.emplace_back([&, n]() { ready++; while (!go) {} part[n] = run_bw(phys[n], {&reg[n]}, secs * 1.5, 0); });
    while (ready < nn) {} go = true; for (auto& t : th) t.join();
    for (double p : part) total += p;
    o += ",\"all_nodes_local_total_gbs\":" + num(total);
  }
  // 4. expert-like chunk reads (12.9 MB random chunks), all cores of each node, local
  o += ",\"expert_chunk_12_9MB_local_gbs\":[";
  for (int n = 0; n < nn; n++) { double g = now_s() - t_begin > limit * 0.8 ? 0 : run_bw(phys[n], {&reg[n]}, secs, (size_t)12900000 & ~(size_t)127); o += std::string(n ? "," : "") + num(g); }
  o += "]";
  // 5. CPU to CPU flag round trip: same node neighbours, and across nodes
  o += ",\"cpu_pingpong_us\":[";
  first = true;
  for (int n = 0; n < nn; n++) {
    if (phys[n].size() < 2) continue;
    auto r = pingpong_cpu(phys[n][0], phys[n][1], 20000);
    o += std::string(first ? "" : ",") + "{\"kind\":\"same_node\",\"node\":" + std::to_string(n) + ",\"p50\":" + num(r.first) + ",\"p99\":" + num(r.second) + "}"; first = false;
    if (quick) break;
  }
  for (int n = 1; n < nn; n++) { auto r = pingpong_cpu(phys[0][0], phys[n][0], 20000);
    o += std::string(first ? "" : ",") + "{\"kind\":\"cross_node\",\"nodes\":[0," + std::to_string(n) + "],\"p50\":" + num(r.first) + ",\"p99\":" + num(r.second) + "}"; first = false; }
  o += "]";
  o += ",\"sink\":" + std::to_string((unsigned long long)(g_sink.load() & 1)) + ",\"elapsed_s\":" + num(now_s() - t_begin) + ",\"status\":\"ok\"}";
  puts(o.c_str());
  return 0;
}
