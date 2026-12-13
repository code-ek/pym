// common.cuh - shared helpers for the Pym node probes (M0 and friends).
// Plain CUDA C++17, no external libraries. Linux-only parts (NUMA, affinity) have no-op stubs so the host code also builds on a Mac.
// STATUS: written on a Mac without nvcc. NOT COMPILED OR RUN YET. 
#pragma once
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
#include <cuda_runtime.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

// ---------------------------------------------------------------- errors
static std::string g_last_err;
static inline bool pym_ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  g_last_err = std::string(what) + ": " + cudaGetErrorString(e);
  fprintf(stderr, "[soft cuda error] %s\n", g_last_err.c_str());
  cudaGetLastError();  // clear non-sticky error
  return false;
}
#define OKC(x) pym_ok((x), #x)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); fflush(stderr); exit(2); } } while (0)

static inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Every probe arms a watchdog so a hung kernel can never keep a paid node busy.
static inline void arm_watchdog(double sec, const char* name) {
  std::string n = name;
  std::thread([sec, n]() {
    std::this_thread::sleep_for(std::chrono::milliseconds((long)(sec * 1000)));
    printf("{\"probe\":\"%s\",\"status\":\"watchdog_timeout\",\"limit_s\":%g}\n", n.c_str(), sec);
    fflush(stdout);
    _exit(3);
  }).detach();
}

// ---------------------------------------------------------------- args
static inline int arg_i(int argc, char** argv, const char* k, int d) {
  for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return atoi(argv[i + 1]);
  return d;
}
static inline double arg_d(int argc, char** argv, const char* k, double d) {
  for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return atof(argv[i + 1]);
  return d;
}
static inline std::string arg_s(int argc, char** argv, const char* k, const char* d) {
  for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
  return d;
}
static inline bool arg_f(int argc, char** argv, const char* k) {
  for (int i = 1; i < argc; i++) if (!strcmp(argv[i], k)) return true;
  return false;
}
static inline std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> v; std::string cur;
  for (char c : s) { if (c == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); } else cur += c; }
  if (!cur.empty()) v.push_back(cur);
  return v;
}

// ---------------------------------------------------------------- tiny JSON writer
static inline std::string jesc(const std::string& v) {
  std::string o = "\"";
  for (char c : v) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if ((unsigned char)c < 32) o += ' '; else o += c; }
  return o + "\"";
}
struct Js {
  std::string s = "{"; bool first = true;
  void k(const char* key) { if (!first) s += ","; first = false; s += "\""; s += key; s += "\":"; }
  Js& num(const char* key, double v) { k(key); if (!std::isfinite(v)) s += "null"; else { char b[48]; snprintf(b, sizeof b, "%.6g", v); s += b; } return *this; }
  Js& i64(const char* key, long long v) { k(key); s += std::to_string(v); return *this; }
  Js& str(const char* key, const std::string& v) { k(key); s += jesc(v); return *this; }
  Js& boolean(const char* key, bool v) { k(key); s += v ? "true" : "false"; return *this; }
  Js& raw(const char* key, const std::string& j) { k(key); s += j; return *this; }
  std::string end() const { return s + "}"; }
};
struct Ja {
  std::string s = "["; bool first = true;
  void add(const std::string& j) { if (!first) s += ","; first = false; s += j; }
  std::string end() const { return s + "]"; }
};

// ---------------------------------------------------------------- stats
struct Stats { size_t n = 0; double mn = 0, p50 = 0, p90 = 0, p99 = 0, p999 = 0, mx = 0, mean = 0; };
static inline Stats make_stats(std::vector<double> v) {
  Stats s; if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) { size_t i = (size_t)std::ceil(p * v.size()); if (i < 1) i = 1; if (i > v.size()) i = v.size(); return v[i - 1]; };
  s.n = v.size(); s.mn = v.front(); s.mx = v.back();
  s.p50 = pct(0.50); s.p90 = pct(0.90); s.p99 = pct(0.99); s.p999 = pct(0.999);
  double t = 0; for (double x : v) t += x; s.mean = t / v.size();
  return s;
}
static inline std::string stats_json(const Stats& s) {
  Js j; j.i64("n", (long long)s.n).num("min", s.mn).num("p50", s.p50).num("p90", s.p90).num("p99", s.p99).num("p999", s.p999).num("max", s.mx).num("mean", s.mean);
  return j.end();
}

// ---------------------------------------------------------------- NUMA and affinity (Linux only, syscalls so no libnuma needed)
static inline std::string rd_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "r"); if (!f) return "";
  char buf[8192]; size_t n = fread(buf, 1, sizeof(buf) - 1, f); fclose(f); buf[n] = 0; return buf;
}
static inline std::vector<int> parse_cpulist(const std::string& s) {
  std::vector<int> v; size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && !isdigit((unsigned char)s[i])) i++;
    if (i >= s.size()) break;
    int a = atoi(s.c_str() + i); while (i < s.size() && isdigit((unsigned char)s[i])) i++;
    int b = a;
    if (i < s.size() && s[i] == '-') { i++; b = atoi(s.c_str() + i); while (i < s.size() && isdigit((unsigned char)s[i])) i++; }
    for (int c = a; c <= b; c++) v.push_back(c);
  }
  return v;
}
static inline int numa_node_count() {
  int n = 0;
  for (;; n++) { char p[128]; snprintf(p, sizeof p, "/sys/devices/system/node/node%d", n); if (access(p, F_OK) != 0) break; }
  return n;
}
static inline std::vector<int> node_cpus(int node) {
  std::vector<int> v;
  if (numa_node_count() > 0 && node >= 0) {
    char p[128]; snprintf(p, sizeof p, "/sys/devices/system/node/node%d/cpulist", node);
    v = parse_cpulist(rd_file(p));
  }
  if (v.empty()) { unsigned h = std::thread::hardware_concurrency(); if (!h) h = 1; for (unsigned i = 0; i < h; i++) v.push_back((int)i); }
  return v;
}
// one logical CPU per physical core (drops hyper-thread siblings)
static inline std::vector<int> node_phys_cpus(int node) {
  std::vector<int> all = node_cpus(node), out; std::vector<int> seen;
  for (int c : all) {
    char p[160]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> sib = parse_cpulist(rd_file(p));
    int lead = sib.empty() ? c : *std::min_element(sib.begin(), sib.end());
    if (std::find(seen.begin(), seen.end(), lead) == seen.end()) { seen.push_back(lead); out.push_back(c); }
  }
  return out;
}
static inline bool pin_cpus(const std::vector<int>& cpus) {
#if defined(__linux__)
  cpu_set_t set; CPU_ZERO(&set); for (int c : cpus) CPU_SET(c, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
  (void)cpus; return false;
#endif
}
struct AffinitySaver {   // restores the calling thread's CPU mask on destruction
#if defined(__linux__)
  cpu_set_t old; bool have = false;
  AffinitySaver() { have = sched_getaffinity(0, sizeof(old), &old) == 0; }
  ~AffinitySaver() { if (have) sched_setaffinity(0, sizeof(old), &old); }
#endif
};
// mmap + bind to a node + touch. Returns nullptr on failure. bound_ok tells whether the explicit bind worked
// (inside containers mbind may be blocked, then first touch from a pinned thread still usually lands on the node).
static inline void* numa_alloc(size_t bytes, int node, bool* bound_ok, unsigned char fill) {
#if defined(__linux__)
  AffinitySaver saver;
  if (node >= 0) pin_cpus(node_cpus(node));
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return nullptr;
#ifdef MADV_HUGEPAGE
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  bool ok = false;
  if (node >= 0 && node < 1024) {
    unsigned long mask[16]; memset(mask, 0, sizeof mask); mask[node / 64] |= 1UL << (node % 64);
    ok = syscall(SYS_mbind, p, bytes, 2 /*MPOL_BIND*/, mask, 1024UL, 0UL) == 0;
  }
  if (bound_ok) *bound_ok = ok;
  memset(p, fill, bytes);   // first touch
  return p;
#else
  (void)node; if (bound_ok) *bound_ok = false;
  void* p = malloc(bytes); if (p) memset(p, fill, bytes); return p;
#endif
}
static inline void numa_free_mem(void* p, size_t bytes) {
#if defined(__linux__)
  munmap(p, bytes);
#else
  (void)bytes; free(p);
#endif
}
// NUMA node of a GPU from sysfs, or -1 when unknown (vGPU may hide it)
static inline int gpu_numa_node(int dev) {
  char bus[32] = {0};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) { cudaGetLastError(); return -1; }
  for (char* c = bus; *c; ++c) *c = (char)tolower((unsigned char)*c);
  std::string s = rd_file(std::string("/sys/bus/pci/devices/") + bus + "/numa_node");
  if (s.empty()) return -1;
  int n = atoi(s.c_str());
  return n < 0 ? -1 : n;
}
// placement spec: auto | gpu0 | gpu1 | other | nodeK .  returns node, -1 for "no binding", -2 for "not available here"
static inline int resolve_place(const std::string& spec, int gpu_for_local = 0) {
  int nn = numa_node_count();
  if (spec == "auto") return -1;
  if (nn <= 0) return -2;
  if (spec == "local") { int n = gpu_numa_node(gpu_for_local); return n >= 0 ? n : -2; }
  if (spec == "remote") {
    int n = gpu_numa_node(gpu_for_local); if (n < 0) return -2;
    for (int k = 0; k < nn; k++) if (k != n) return k;
    return -2;
  }
  if (spec == "gpu0") { int n = gpu_numa_node(0); return n >= 0 ? n : -2; }
  if (spec == "gpu1") { int n = gpu_numa_node(1); return n >= 0 ? n : -2; }
  if (spec == "other") {
    int a = gpu_numa_node(0), b = gpu_numa_node(1);
    for (int k = 0; k < nn; k++) if (k != a && k != b) return k;
    return -2;
  }
  if (spec.rfind("node", 0) == 0) { int k = atoi(spec.c_str() + 4); return k < nn ? k : -2; }
  return -2;
}

// ---------------------------------------------------------------- pinned host memory
struct HostBuf { void* p = nullptr; size_t bytes = 0; bool reg = false; int node = -1; bool bind_ok = false; };
static inline bool host_alloc(HostBuf& b, size_t bytes, int node, bool mapped = true, unsigned char fill = 0x11) {
  b = HostBuf(); b.bytes = bytes; b.node = node;
  unsigned reg_flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0);
  if (node < 0) {
    unsigned fl = cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0);
    if (!OKC(cudaHostAlloc(&b.p, bytes, fl))) { b.p = nullptr; return false; }
    memset(b.p, fill, bytes);
    return true;
  }
  b.p = numa_alloc(bytes, node, &b.bind_ok, fill);
  if (!b.p) return false;
  if (!OKC(cudaHostRegister(b.p, bytes, reg_flags))) { numa_free_mem(b.p, bytes); b.p = nullptr; return false; }
  b.reg = true;
  return true;
}
static inline void host_free(HostBuf& b) {
  if (!b.p) return;
  if (b.reg) { cudaHostUnregister(b.p); numa_free_mem(b.p, b.bytes); } else cudaFreeHost(b.p);
  b.p = nullptr;
}
static inline void* host_devptr(void* p, int dev) {
  void* d = nullptr; cudaSetDevice(dev);
  if (!OKC(cudaHostGetDevicePointer(&d, p, 0))) return nullptr;
  return d;
}

// ---------------------------------------------------------------- device info JSON
static inline std::string device_info_json() {
  int n = 0; cudaGetDeviceCount(&n);
  Ja a;
  for (int d = 0; d < n; d++) {
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, d);
    char bus[32] = {0}; cudaDeviceGetPCIBusId(bus, sizeof bus, d);
    int natom = -1; cudaDeviceGetAttribute(&natom, cudaDevAttrHostNativeAtomicSupported, d);
    Js j; j.i64("index", d).str("name", pr.name).i64("cc_major", pr.major).i64("cc_minor", pr.minor)
      .i64("sms", pr.multiProcessorCount).num("mem_gib", pr.totalGlobalMem / 1073741824.0)
      .str("pci", bus).i64("numa_node", gpu_numa_node(d)).boolean("can_map_host", pr.canMapHostMemory != 0)
      .i64("host_native_atomics", natom);
    a.add(j.end());
  }
  return a.end();
}

// ---------------------------------------------------------------- device-side helpers
#ifdef __CUDACC__
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ld_rlx_sys(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx_sys(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ float4 ld_vol_f4(const float* p) {
  float4 v; asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_vol_f4(float* p, float4 v) {
  asm volatile("st.volatile.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
// spin until *p >= want or the cycle budget is gone. returns false on timeout.
__device__ __forceinline__ bool spin_wait_ge(const uint32_t* p, uint32_t want, long long limit_cycles) {
  long long t = clock64();
  while (ld_acq_sys(p) < want) { if (clock64() - t > limit_cycles) return false; }
  return true;
}

// Zero-copy reader. src is a device-visible pointer to pinned host memory (or device memory for a control run).
// chunk16 == 0: grid-stride sequential. chunk16 > 0: each block reads whole chunks in a scattered order.
__global__ void k_zc_read(const uint4* __restrict__ src, size_t n16, size_t chunk16, int passes, unsigned long long* sink) {
  unsigned long long acc = 0;
  for (int ps = 0; ps < passes; ps++) {
    if (chunk16 == 0) {
      size_t stride = (size_t)gridDim.x * blockDim.x, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      #pragma unroll 4
      for (; i < n16; i += stride) { uint4 v = __ldcg(src + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
    } else {
      size_t nch = n16 / chunk16;
      for (size_t c = blockIdx.x; c < nch; c += gridDim.x) {
        size_t cc = (c * 1000003ull + (size_t)ps * 7919ull) % nch;
        const uint4* base = src + cc * chunk16;
        #pragma unroll 4
        for (size_t i = threadIdx.x; i < chunk16; i += blockDim.x) { uint4 v = __ldcg(base + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
      }
    }
  }
  if (acc == 0x9e3779b97f4a7c15ull) sink[0] = acc;   // practically never true, keeps the loads alive
}
#endif
