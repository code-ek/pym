// pym_test.cu - correctness tests of every kernel against independent references. Build: nvcc -O2 -std=c++17 -arch=sm_XX pym_test.cu -o pym_test
// run: ./pym_test <golden_dir> [name_filter or all] [fixtures_dir]    prints one RESULT line per test and a SUMMARY line, exit code 0 only if nothing failed.
// References: quant formats use golden data produced with the public `gguf` python package (tools/make_golden.py), everything else uses
// tests/host/pym_ref.h (plain C++ written from the official model.py/kernel.py).
#include "pym_api.cu"
#include "../tests/host/pym_ref.h"
#include <vector>
#include <string>
#include <cstdio>
#include <cmath>
#include <map>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
static int g_pass = 0, g_fail = 0, g_skip = 0; static std::string g_filter; static int g_chip = 0;
static bool want(const std::string& n) { return g_filter.empty() || n.find(g_filter) != std::string::npos; }
static void report(const std::string& name, bool ok, double err, double tol, const char* note = "") {
  printf("RESULT {\"test\":\"%s\",\"verdict\":\"%s\",\"err\":%.4g,\"tol\":%.4g%s%s%s}\n", name.c_str(), ok ? "PASS" : "FAIL", err, tol, *note ? ",\"note\":\"" : "", note, *note ? "\"" : ""); fflush(stdout);
  if (ok) g_pass++; else g_fail++;
}
static void skip(const std::string& name, const char* why) { printf("RESULT {\"test\":\"%s\",\"verdict\":\"SKIP\",\"note\":\"%s\"}\n", name.c_str(), why); g_skip++; }
template <class T> struct Dev {
  T* p = nullptr; size_t n = 0;
  explicit Dev(size_t n_ = 0) { alloc(n_); } ~Dev() { if (p) cudaFree(p); }
  void alloc(size_t n_) { if (p) cudaFree(p); p = nullptr; n = n_; if (n) { CK(cudaMalloc((void**)&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); } }
  void up(const std::vector<T>& v) { if (v.size() != n) alloc(v.size()); if (n) CK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> down() const { std::vector<T> v(n); if (n) CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
  Dev(const Dev&) = delete; Dev& operator=(const Dev&) = delete;
};
static void sync() { CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); }
struct Lcg { uint64_t s; explicit Lcg(uint64_t x) : s(x * 2862933555777941757ull + 3037000493ull) {} uint32_t u() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); }
  float uni() { return (u() & 0xffffff) / 16777216.0f; } float nrm() { float a = uni() + uni() + uni() + uni() - 2.0f; return a * 1.7320508f; } };
static std::vector<uint8_t> rdfile(const std::string& p) { FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "missing golden file %s\n", p.c_str()); exit(2); } fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> v(n); if (fread(v.data(), 1, n, f) != (size_t)n) exit(2); fclose(f); return v; }
static float h2f_host(__half h) { return __half2float(h); }
#include "pym_fixture_tests.cuh"

// ---------------------------------------------------------------- golden quant data
struct Fmt { int id; const char* name; const char* gname; };
static const Fmt FMTS[] = {{PQ_Q8_0, "q8_0", "q8_0"}, {PQ_Q8_0_SOA, "q8_0_soa", "q8_0"}, {PQ_Q2_K, "q2_k", "q2_k"}, {PQ_Q6_K, "q6_k", "q6_k"}, {PQ_IQ4_NL, "iq4_nl", "iq4_nl"}, {PQ_MXFP4, "mxfp4", "mxfp4"},
                           {PQ_IQ2_XXS, "iq2_xxs", "iq2_xxs"}, {PQ_IQ2_XS, "iq2_xs", "iq2_xs"}, {PQ_IQ2_S, "iq2_s", "iq2_s"}, {PQ_IQ3_XXS, "iq3_xxs", "iq3_xxs"}, {PQ_IQ3_S, "iq3_s", "iq3_s"}};
struct Golden { std::vector<uint8_t> blocks; std::vector<float> deq; int bk, bb, nb; };
static std::map<std::string, Golden> g_gold; static std::string g_dir;
static Golden& gold(const Fmt& f) {
  auto it = g_gold.find(f.gname); if (it != g_gold.end()) return it->second;
  Golden g; g.blocks = rdfile(g_dir + "/" + f.gname + ".blocks"); auto d = rdfile(g_dir + "/" + f.gname + ".deq"); g.deq.resize(d.size() / 4); memcpy(g.deq.data(), d.data(), d.size());
  g.bk = pym_q_block_k(f.id == PQ_Q8_0_SOA ? PQ_Q8_0 : f.id); g.bb = pym_q_block_bytes(f.id == PQ_Q8_0_SOA ? PQ_Q8_0 : f.id); g.nb = (int)(g.blocks.size() / g.bb);
  return g_gold[f.gname] = g;
}
struct Mat { std::vector<uint8_t> bytes; std::vector<float> wf; int rows, K; };
static Mat make_mat(const Fmt& f, int rows, int K, uint64_t seed) {                 // rows of K weights assembled from golden blocks (natural layout, then SoA if asked)
  Golden& g = gold(f); Mat m; m.rows = rows; m.K = K; int nbr = K / g.bk; m.wf.resize((size_t)rows * K); std::vector<uint8_t> nat((size_t)rows * nbr * g.bb); Lcg r(seed);
  for (int row = 0; row < rows; row++) for (int b = 0; b < nbr; b++) { int gi = (int)(r.u() % g.nb);
    memcpy(&nat[((size_t)row * nbr + b) * g.bb], &g.blocks[(size_t)gi * g.bb], g.bb); memcpy(&m.wf[(size_t)row * K + (size_t)b * g.bk], &g.deq[(size_t)gi * g.bk], g.bk * 4); }
  if (f.id == PQ_Q8_0_SOA) { m.bytes.resize(nat.size()); pym_repack_q8_0_soa(nat.data(), m.bytes.data(), rows, K); } else m.bytes = nat;
  return m;
}
static std::vector<float> make_x(int nt, int K, uint64_t seed) { Lcg r(seed); std::vector<float> x((size_t)nt * K); for (size_t i = 0; i < x.size(); i++) x[i] = r.nrm() * (i % 97 == 0 ? 4.f : 1.f); return x; }

// ---------------------------------------------------------------- test 1: decoders on the GPU versus golden
static void test_dequant() {
  for (const Fmt& f : FMTS) {
    std::string name = std::string("dequant_") + f.name; if (!want(name)) continue;
    Golden& g = gold(f); int K = g.nb * g.bk; std::vector<uint8_t> bytes = g.blocks;
    if (f.id == PQ_Q8_0_SOA) { std::vector<uint8_t> s(bytes.size()); pym_repack_q8_0_soa(bytes.data(), s.data(), 1, K); bytes = s; }
    Dev<uint8_t> dw; dw.up(bytes); Dev<float> dout((size_t)K); Dev<__half> dh((size_t)K);
    CK((cudaError_t)pym_dequant(f.id, dw.p, dout.p, 1, K, 0, 0)); sync(); auto out = dout.down(); double amax = 0, e = 0; for (float v : g.deq) amax = std::max(amax, (double)std::fabs(v));
    for (int i = 0; i < K; i++) e = std::max(e, (double)std::fabs(out[i] - g.deq[i])); report(name, e <= 2e-6 * amax, e / amax, 2e-6);
    CK((cudaError_t)pym_dequant(f.id, dw.p, dh.p, 1, K, 1, 0)); sync(); auto oh = dh.down(); double e2 = 0; for (int i = 0; i < K; i++) e2 = std::max(e2, (double)std::fabs(h2f_host(oh[i]) - g.deq[i]));
    report(name + "_half", e2 <= 1.2e-3 * amax, e2 / amax, 1.2e-3);
  }
}

// ---------------------------------------------------------------- test 2: activation quantiser
static void test_act_quant() {
  if (!want("act_quant")) return; int K = 5120, nt = 3; auto x = make_x(nt, K, 5); Dev<float> dx; dx.up(x); Dev<int8_t> dq((size_t)nt * K); Dev<float> dd((size_t)nt * K / 32);
  CK((cudaError_t)pym_quant_act(dx.p, dq.p, dd.p, K, nt, K, 0)); sync(); auto q = dq.down(); auto d = dd.down(); int bad = 0;
  for (int t = 0; t < nt; t++) for (int b = 0; b < K / 32; b++) { int8_t hq[32]; float hd; pym_act_quant_block32(&x[(size_t)t * K + b * 32], hq, &hd); if (hd != d[(size_t)t * (K / 32) + b]) bad++; for (int i = 0; i < 32; i++) if (hq[i] != q[(size_t)t * K + b * 32 + i]) bad++; }
  report("act_quant_exact", bad == 0, bad, 0);
}

// ---------------------------------------------------------------- test 3: matrix-vector and small batch matrix products
static void test_mv(const Fmt& f, int rows, int K, int nt, uint64_t seed) {
  char nm[96]; snprintf(nm, sizeof nm, "mv_%s_%dx%d_nt%d", f.name, rows, K, nt); if (!want(nm)) return;
  if (nt > 4 && g_chip < 75) { skip(nm, "int8 tensor core path needs sm_75"); }
  Mat m = make_mat(f, rows, K, seed); auto x = make_x(nt, K, seed + 1);
  Dev<uint8_t> dw; dw.up(m.bytes); Dev<float> dx; dx.up(x); Dev<int8_t> dq((size_t)nt * K); Dev<float> dd((size_t)nt * K / 32); Dev<float> dy((size_t)nt * rows);
  CK((cudaError_t)pym_quant_act(dx.p, dq.p, dd.p, K, nt, K, 0));
  PymMvC p; memset(&p, 0, sizeof p); p.wbase = dw.p; p.xq = dq.p; p.xd = dd.p; p.xdiv = 1 << 30; p.y = dy.p; p.rows = rows; p.K = K; p.nt = nt;
  int rc = pym_mv(f.id, 0, &p, 1, 0); sync(); if (rc) { report(nm, false, rc, 0, "launch error"); return; }
  auto y = dy.down(); auto q = dq.down(); auto d = dd.down(); double worst = 0, worst_f = 0;
  for (int t = 0; t < nt; t++) {
    std::vector<double> xh(K); for (int k = 0; k < K; k++) xh[k] = (double)q[(size_t)t * K + k] * d[(size_t)t * (K / 32) + k / 32];
    for (int r = 0; r < rows; r++) { double a = 0, s = 0, af = 0; const float* w = &m.wf[(size_t)r * K];
      for (int k = 0; k < K; k++) { a += w[k] * xh[k]; s += std::fabs(w[k] * xh[k]); af += (double)w[k] * x[(size_t)t * K + k]; }
      double e = std::fabs(y[(size_t)t * rows + r] - a) / (s + 1e-30); worst = std::max(worst, e); worst_f = std::max(worst_f, std::fabs(y[(size_t)t * rows + r] - af) / (s + 1e-30)); }
  }
  char note[64]; snprintf(note, sizeof note, "vs float activations %.2g", worst_f); report(nm, worst <= 3e-5, worst, 3e-5, note);
}

// pointer tables, null skipping, fused SWIGLU and SCALE epilogues (a miniature MoE: 6 experts, expert 2 not resident)
static void test_moe_epi(const Fmt& fa, const Fmt& fb) {
  std::string nm = std::string("moe_epilogues_") + fa.name + "_" + fb.name; if (!want(nm)) return;
  const int NM = 6, R1 = 2304, K1 = 5120, K2 = 2304, R2 = 5120; std::vector<Mat> g(NM), u(NM), dn(NM);
  std::vector<Dev<uint8_t>*> dg, du, dd; std::vector<const uint8_t*> pg(NM), pu(NM), pd(NM);
  for (int i = 0; i < NM; i++) { g[i] = make_mat(fa, R1, K1, 100 + i); u[i] = make_mat(fa, R1, K1, 200 + i); dn[i] = make_mat(fb, R2, K2, 300 + i);
    dg.push_back(new Dev<uint8_t>); du.push_back(new Dev<uint8_t>); dd.push_back(new Dev<uint8_t>); dg[i]->up(g[i].bytes); du[i]->up(u[i].bytes); dd[i]->up(dn[i].bytes);
    pg[i] = i == 2 ? nullptr : dg[i]->p; pu[i] = i == 2 ? nullptr : du[i]->p; pd[i] = i == 2 ? nullptr : dd[i]->p; }
  Dev<const uint8_t*> tg(NM), tu(NM), td(NM); CK(cudaMemcpy(tg.p, pg.data(), NM * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(tu.p, pu.data(), NM * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(td.p, pd.data(), NM * 8, cudaMemcpyHostToDevice));
  auto x = make_x(1, K1, 77); Dev<float> dx; dx.up(x); Dev<int8_t> dq(K1); Dev<float> ds(K1 / 32); CK((cudaError_t)pym_quant_act(dx.p, dq.p, ds.p, K1, 1, K1, 0));
  std::vector<float> sentinel((size_t)NM * R1, 12345.f); Dev<float> inter; inter.up(sentinel);
  PymMvC p; memset(&p, 0, sizeof p); p.wptrs = tg.p; p.wptrs2 = tu.p; p.xq = dq.p; p.xd = ds.p; p.xdiv = NM; p.y = inter.p; p.y_ms = R1; p.rows = R1; p.K = K1; p.nt = 1; p.limit = 10.f;
  int rc = pym_mv(fa.id, PYM_EPI_SWIGLU, &p, NM, 0); sync(); if (rc) { report(nm, false, rc, 0, "swiglu launch"); return; }
  auto in = inter.down(); auto q = dq.down(); auto sc = ds.down(); std::vector<double> xh(K1); for (int k = 0; k < K1; k++) xh[k] = (double)q[k] * sc[k / 32]; double e1 = 0;
  std::vector<std::vector<double>> inter_ref(NM, std::vector<double>(R1, 0));
  for (int i = 0; i < NM; i++) for (int r = 0; r < R1; r++) {
    if (i == 2) { if (in[(size_t)i * R1 + r] != 12345.f) e1 = 1e9; continue; }
    double a = 0, b = 0, s = 0; for (int k = 0; k < K1; k++) { a += g[i].wf[(size_t)r * K1 + k] * xh[k]; b += u[i].wf[(size_t)r * K1 + k] * xh[k]; s += std::fabs(g[i].wf[(size_t)r * K1 + k] * xh[k]) + std::fabs(u[i].wf[(size_t)r * K1 + k] * xh[k]); }
    b = std::min(10.0, std::max(-10.0, b)); a = std::min(a, 10.0); double ref = a / (1 + std::exp(-a)) * b; inter_ref[i][r] = ref; e1 = std::max(e1, std::fabs(in[(size_t)i * R1 + r] - ref) / (s + 1e-3)); }
  report(nm + "_swiglu", e1 <= 1e-4, e1, 1e-4);
  // down projection with routing weights
  Dev<float> din; std::vector<float> flat((size_t)NM * R1); for (int i = 0; i < NM; i++) for (int r = 0; r < R1; r++) flat[(size_t)i * R1 + r] = i == 2 ? 0.f : (float)inter_ref[i][r]; din.up(flat);
  Dev<int8_t> dq2((size_t)NM * K2); Dev<float> ds2((size_t)NM * K2 / 32); CK((cudaError_t)pym_quant_act(din.p, dq2.p, ds2.p, K2, NM, K2, 0));
  std::vector<float> rw = {0.5f, 1.25f, 0.f, 0.75f, 2.f, 0.1f}; Dev<float> drw; drw.up(rw); std::vector<float> ys((size_t)NM * R2, 777.f); Dev<float> dy; dy.up(ys);
  PymMvC p2; memset(&p2, 0, sizeof p2); p2.wptrs = td.p; p2.xq = dq2.p; p2.xd = ds2.p; p2.xq_ms = K2; p2.xd_ms = K2 / 32; p2.xdiv = 1; p2.y = dy.p; p2.y_ms = R2; p2.rw = drw.p; p2.rw_ts = 0; p2.rw_ms = 1; p2.rows = R2; p2.K = K2; p2.nt = 1;
  rc = pym_mv(fb.id, PYM_EPI_SCALE, &p2, NM, 0); sync(); if (rc) { report(nm, false, rc, 0, "scale launch"); return; }
  auto yo = dy.down(); auto q2 = dq2.down(); auto s2 = ds2.down(); double e2 = 0;
  for (int i = 0; i < NM; i++) { std::vector<double> xi(K2); for (int k = 0; k < K2; k++) xi[k] = (double)q2[(size_t)i * K2 + k] * s2[(size_t)i * (K2 / 32) + k / 32];
    for (int r = 0; r < R2; r++) { if (i == 2) { if (yo[(size_t)i * R2 + r] != 777.f) e2 = 1e9; continue; } double a = 0, s = 0; for (int k = 0; k < K2; k++) { double v = dn[i].wf[(size_t)r * K2 + k] * xi[k]; a += v; s += std::fabs(v); }
      e2 = std::max(e2, std::fabs(yo[(size_t)i * R2 + r] - a * rw[i]) / (s * rw[i] + 1e-3)); } }
  report(nm + "_scale", e2 <= 3e-5, e2, 3e-5);
  for (auto* d : dg) delete d; for (auto* d : du) delete d; for (auto* d : dd) delete d;
}

static void test_mvf() {
  for (int wt : {PQ_F32, PQ_F16, PQ_BF16}) for (int nt : {1, 3}) {
    char nm[64]; snprintf(nm, sizeof nm, "mvf_%s_nt%d", wt == PQ_F32 ? "f32" : wt == PQ_F16 ? "f16" : "bf16", nt); if (!want(nm)) continue;
    int rows = 384, K = 5120; Lcg r(9); std::vector<float> w((size_t)rows * K), x((size_t)nt * K); for (auto& v : w) v = r.nrm() * 0.05f; for (auto& v : x) v = r.nrm();
    std::vector<uint8_t> bytes; std::vector<double> wd(w.size());
    if (wt == PQ_F32) { bytes.resize(w.size() * 4); memcpy(bytes.data(), w.data(), bytes.size()); for (size_t i = 0; i < w.size(); i++) wd[i] = w[i]; }
    else { bytes.resize(w.size() * 2); for (size_t i = 0; i < w.size(); i++) { uint16_t b; if (wt == PQ_F16) { __half h = __float2half_rn(w[i]); memcpy(&b, &h, 2); wd[i] = __half2float(h); } else { uint32_t u; memcpy(&u, &w[i], 4); u += 0x7fffu + ((u >> 16) & 1u); b = (uint16_t)(u >> 16); uint32_t uf = (uint32_t)b << 16; float f; memcpy(&f, &uf, 4); wd[i] = f; } memcpy(&bytes[i * 2], &b, 2); } }
    Dev<uint8_t> dw; dw.up(bytes); Dev<float> dx; dx.up(x); Dev<float> dy((size_t)nt * rows);
    int rc = pym_mvf(wt, dw.p, 0, nullptr, dx.p, 0, 1 << 30, dy.p, 0, rows, K, nt, 1, 0); sync(); if (rc) { report(nm, false, rc, 0); continue; }
    auto y = dy.down(); double worst = 0; for (int t = 0; t < nt; t++) for (int rr = 0; rr < rows; rr++) { double a = 0, s = 0; for (int k = 0; k < K; k++) { double v = wd[(size_t)rr * K + k] * x[(size_t)t * K + k]; a += v; s += std::fabs(v); } worst = std::max(worst, std::fabs(y[(size_t)t * rows + rr] - a) / s); }
    report(nm, worst < 2e-6, worst, 2e-6);
  }
}

// ---------------------------------------------------------------- test 4: small ops
static void test_rmsnorm() {
  if (!want("rmsnorm")) return; int n = 5120, nt = 2; Lcg r(3); std::vector<float> x((size_t)nt * n), w(n); for (auto& v : x) v = r.nrm() * 2; for (auto& v : w) v = 0.5f + r.uni();
  Dev<float> dx, dw, dy((size_t)nt * n), dd((size_t)nt * n / 32); Dev<int8_t> dq((size_t)nt * n); dx.up(x); dw.up(w);
  CK((cudaError_t)pym_rmsnorm(dx.p, dw.p, dy.p, dq.p, dd.p, n, 1e-6f, n, n, nt, 0)); sync(); auto y = dy.down(); auto q = dq.down(); auto d = dd.down(); double e = 0; int qbad = 0;
  for (int t = 0; t < nt; t++) { double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[(size_t)t * n + i] * x[(size_t)t * n + i]; double rr = 1.0 / std::sqrt(ss / n + 1e-6);
    for (int i = 0; i < n; i++) e = std::max(e, std::fabs(y[(size_t)t * n + i] - x[(size_t)t * n + i] * rr * w[i]) / (std::fabs(x[(size_t)t * n + i] * rr * w[i]) + 1e-3));
    for (int b = 0; b < n / 32; b++) { int8_t hq[32]; float hd; pym_act_quant_block32(&y[(size_t)t * n + b * 32], hq, &hd); for (int i = 0; i < 32; i++) if (std::abs((int)hq[i] - (int)q[(size_t)t * n + b * 32 + i]) > 1) qbad++; if (std::fabs(hd - d[(size_t)t * (n / 32) + b]) > 1e-5 * hd) qbad++; } }
  report("rmsnorm_float", e < 2e-6, e, 2e-6); report("rmsnorm_int8_within_one_step", qbad == 0, qbad, 0);
}
static void test_hc() {
  if (!want("hc_")) return; int D = 5120, nt = 2; Lcg r(11); std::vector<float> x((size_t)nt * 4 * D), fn((size_t)24 * 4 * D), nw(D); for (auto& v : x) v = r.nrm(); for (auto& v : fn) v = r.nrm() * 0.01f; for (auto& v : nw) v = 0.5f + r.uni();
  float hs[3] = {0.6f, 0.9f, 1.1f}, hb[24]; for (int i = 0; i < 24; i++) hb[i] = 0.2f * r.nrm();
  Dev<float> dx, dfn, dnw, dhs, dhb, dmix((size_t)nt * 24), dpost((size_t)nt * 4), dcomb((size_t)nt * 16), dxn((size_t)nt * D); dx.up(x); dfn.up(fn); dnw.up(nw); dhs.up(std::vector<float>(hs, hs + 3)); dhb.up(std::vector<float>(hb, hb + 24));
  CK((cudaError_t)pym_hc_mixes(dx.p, dfn.p, dmix.p, D, 24, 1e-6f, nt, 0));
  CK((cudaError_t)pym_hc_pre(dx.p, dmix.p, dhs.p, dhb.p, dnw.p, dpost.p, dcomb.p, dxn.p, nullptr, nullptr, D, 1e-6f, 1e-6f, 20, 0, nullptr, nullptr, nt, 0)); sync();
  auto mix = dmix.down(); auto post = dpost.down(); auto comb = dcomb.down(); auto xn = dxn.down(); double em = 0, ep = 0, ec = 0, ex = 0;
  for (int t = 0; t < nt; t++) {
    double ss = 0; for (int i = 0; i < 4 * D; i++) ss += (double)x[(size_t)t * 4 * D + i] * x[(size_t)t * 4 * D + i]; double rs = 1.0 / std::sqrt(ss / (4 * D) + 1e-6); std::vector<double> mr(24);
    for (int o = 0; o < 24; o++) { double a = 0, s = 0; for (int i = 0; i < 4 * D; i++) { double v = (double)fn[(size_t)o * 4 * D + i] * x[(size_t)t * 4 * D + i]; a += v; s += std::fabs(v); } mr[o] = a * rs; em = std::max(em, std::fabs(mix[(size_t)t * 24 + o] - mr[o]) / (s * rs + 1e-9)); }
    double pre[4], po[4], cb[16]; pref::sinkhorn(mr.data(), hs, hb, 1e-6, 20, pre, po, cb); for (int j = 0; j < 4; j++) ep = std::max(ep, std::fabs(post[t * 4 + j] - po[j]) / po[j]); for (int j = 0; j < 16; j++) ec = std::max(ec, std::fabs(comb[t * 16 + j] - cb[j]) / cb[j]);
    // note: the kernel feeds its own mixes (float) to the sinkhorn, so compare against sinkhorn of the GPU mixes too (tighter)
    std::vector<double> mg(24); for (int o = 0; o < 24; o++) mg[o] = mix[(size_t)t * 24 + o]; pref::sinkhorn(mg.data(), hs, hb, 1e-6, 20, pre, po, cb);
    std::vector<double> y(D); double s2 = 0; for (int i = 0; i < D; i++) { double a = 0; for (int h = 0; h < 4; h++) a += pre[h] * x[((size_t)t * 4 + h) * D + i]; y[i] = a; s2 += a * a; } double r2 = 1.0 / std::sqrt(s2 / D + 1e-6);
    for (int i = 0; i < D; i++) { double ref = y[i] * r2 * nw[i]; ex = std::max(ex, std::fabs(xn[(size_t)t * D + i] - ref) / (std::fabs(ref) + 1e-2)); }
  }
  report("hc_mixes", em < 5e-6, em, 5e-6); report("hc_sinkhorn_post_vs_cpu", ep < 2e-3, ep, 2e-3); report("hc_sinkhorn_comb_vs_cpu", ec < 2e-3, ec, 2e-3); report("hc_pre_norm", ex < 2e-4, ex, 2e-4);
  // hc_post
  Dev<float> dres, dxx, dout((size_t)nt * 4 * D); std::vector<float> xs((size_t)nt * D); for (auto& v : xs) v = r.nrm(); dxx.up(xs); dres.up(x);
  CK((cudaError_t)pym_hc_post(dxx.p, dres.p, dpost.p, dcomb.p, dout.p, D, nt, 0)); sync(); auto o = dout.down(); double e = 0;
  for (int t = 0; t < nt; t++) for (int j = 0; j < 4; j++) for (int i = 0; i < D; i += 7) { double a = post[t * 4 + j] * (double)xs[(size_t)t * D + i]; for (int k = 0; k < 4; k++) a += (double)comb[t * 16 + k * 4 + j] * x[((size_t)t * 4 + k) * D + i]; e = std::max(e, std::fabs(o[((size_t)t * 4 + j) * D + i] - a) / (std::fabs(a) + 1e-2)); }
  report("hc_post", e < 1e-5, e, 1e-5);
  // head mode
  std::vector<float> fh((size_t)4 * 4 * D); for (auto& v : fh) v = r.nrm() * 0.01f; float hsc = 0.8f, hbb[4] = {0.1f, -0.2f, 0.3f, 0.f}; Dev<float> dfh, dhs1, dhb1, dmix4((size_t)nt * 4), dxh((size_t)nt * D); dfh.up(fh); dhs1.up({hsc}); dhb1.up(std::vector<float>(hbb, hbb + 4));
  CK((cudaError_t)pym_hc_mixes(dx.p, dfh.p, dmix4.p, D, 4, 1e-6f, nt, 0)); CK((cudaError_t)pym_hc_pre(dx.p, dmix4.p, dhs1.p, dhb1.p, dnw.p, nullptr, nullptr, dxh.p, nullptr, nullptr, D, 1e-6f, 1e-6f, 20, 1, nullptr, nullptr, nt, 0)); sync();
  auto m4 = dmix4.down(); auto xh = dxh.down(); double eh = 0;
  for (int t = 0; t < nt; t++) { double pre[4]; for (int j = 0; j < 4; j++) pre[j] = pref::sigm(m4[(size_t)t * 4 + j] * hsc + hbb[j]) + 1e-6; std::vector<double> y(D); double s2 = 0; for (int i = 0; i < D; i++) { double a = 0; for (int h = 0; h < 4; h++) a += pre[h] * x[((size_t)t * 4 + h) * D + i]; y[i] = a; s2 += a * a; }
    double r2 = 1.0 / std::sqrt(s2 / D + 1e-6); for (int i = 0; i < D; i++) { double ref = y[i] * r2 * nw[i]; eh = std::max(eh, std::fabs(xh[(size_t)t * D + i] - ref) / (std::fabs(ref) + 1e-2)); } }
  report("hc_head_mode", eh < 2e-4, eh, 2e-4);
}
static void test_route() {
  if (!want("route")) return; int E = 384, topk = 6, nt = 3; Lcg r(21); std::vector<float> lg((size_t)nt * E), bias(E); for (auto& v : lg) v = r.nrm() * 2; for (auto& v : bias) v = 0.3f * r.nrm();
  std::vector<int> ids = {5, 17, 100}; std::vector<int> t2e(129280 * 6); for (size_t i = 0; i < t2e.size(); i++) t2e[i] = (int)(Lcg(i + 1).u() % E);
  std::vector<const uint8_t*> tab(E); Dev<uint8_t> dummy(16); for (int e = 0; e < E; e++) tab[e] = (e % 5 == 0) ? nullptr : dummy.p + (e % 16);
  Dev<float> dl, db, dew((size_t)nt * topk); Dev<int> dids, dt2e, de((size_t)nt * topk); Dev<const uint8_t*> dt(E), dg((size_t)nt * topk), du((size_t)nt * topk), dd((size_t)nt * topk); Dev<unsigned> dm(nt);
  dl.up(lg); db.up(bias); dids.up(ids); dt2e.up(t2e); CK(cudaMemcpy(dt.p, tab.data(), E * 8, cudaMemcpyHostToDevice));
  CK((cudaError_t)pym_route_topk(dl.p, db.p, nullptr, dids.p, 1.5f, E, topk, de.p, dew.p, dt.p, dt.p, dt.p, (const uint8_t**)dg.p, (const uint8_t**)du.p, (const uint8_t**)dd.p, dm.p, nt, 0)); sync();
  auto ei = de.down(); auto ew = dew.down(); auto miss = dm.down(); auto og = dg.down(); int bad = 0; double ewe = 0;
  for (int t = 0; t < nt; t++) { std::vector<double> l(E); for (int e = 0; e < E; e++) l[e] = lg[(size_t)t * E + e]; std::vector<int> idx; std::vector<double> w; pref::route(l.data(), bias.data(), E, topk, 1.5, idx, w); unsigned mm = 0;
    for (int j = 0; j < topk; j++) { if (idx[j] != ei[t * topk + j]) bad++; ewe = std::max(ewe, std::fabs(w[j] - ew[t * topk + j]) / w[j]); bool nullp = tab[idx[j]] == nullptr; if (nullp != (og[t * topk + j] == nullptr)) bad++; if (nullp) mm |= 1u << j; } if (mm != miss[t]) bad++; }
  report("route_topk_indices_pointers_miss", bad == 0, bad, 0); report("route_topk_weights", ewe < 1e-5, ewe, 1e-5);
  CK((cudaError_t)pym_route_topk(dl.p, nullptr, dt2e.p, dids.p, 1.5f, E, topk, de.p, dew.p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nt, 0)); sync(); ei = de.down(); ew = dew.down(); int bad2 = 0;
  for (int t = 0; t < nt; t++) { double s = 0; std::vector<double> sc(topk); for (int j = 0; j < topk; j++) { if (ei[t * topk + j] != t2e[(size_t)ids[t] * 6 + j]) bad2++; sc[j] = std::sqrt(pref::softplus(lg[(size_t)t * E + ei[t * topk + j]])); s += sc[j]; } for (int j = 0; j < topk; j++) if (std::fabs(ew[t * topk + j] - sc[j] / s * 1.5) > 1e-5) bad2++; }
  report("route_hash_layer", bad2 == 0, bad2, 0);
  // combine
  int D = 512, ns = 6; std::vector<float> ys((size_t)nt * ns * D), sh((size_t)nt * D), ex((size_t)nt * D); for (auto& v : ys) v = r.nrm(); for (auto& v : sh) v = r.nrm(); for (auto& v : ex) v = r.nrm();
  Dev<float> dys, dsh, dex, dout((size_t)nt * D); dys.up(ys); dsh.up(sh); dex.up(ex); CK((cudaError_t)pym_moe_combine(dys.p, (const uint8_t* const*)dg.p, dsh.p, dex.p, dout.p, D, ns, nt, 0)); sync(); auto o = dout.down(); double e = 0;
  for (int t = 0; t < nt; t++) for (int d = 0; d < D; d++) { double a = sh[(size_t)t * D + d] + ex[(size_t)t * D + d]; for (int j = 0; j < ns; j++) if (og[t * ns + j] != nullptr) a += ys[((size_t)t * ns + j) * D + d]; e = std::max(e, std::fabs(o[(size_t)t * D + d] - a)); }
  report("moe_combine_skips_missing", e < 1e-5, e, 1e-5);
}
static void test_topk_sample() {
  for (int N : {1000, 65536, 129280}) for (int k : {6, 64, 512}) {
    char nm[64]; snprintf(nm, sizeof nm, "topk_N%d_k%d", N, k); if (!want(nm)) continue; int rows = 2; Lcg r(N + k); std::vector<float> sc((size_t)rows * N); for (auto& v : sc) v = (float)(int)(r.nrm() * 20) / 8.f;   // many ties
    std::vector<int> nv = {N, std::max(N / 2, k + 1)};  /* rows shorter than k are tested separately below */ Dev<float> ds; ds.up(sc); Dev<int> dnv, di((size_t)rows * k); Dev<float> dv((size_t)rows * k); dnv.up(nv);
    CK((cudaError_t)pym_topk(ds.p, N, dnv.p, N, k, di.p, dv.p, k, rows, 0)); sync(); auto oi = di.down(); int bad = 0;
    for (int row = 0; row < rows; row++) { int n = nv[row]; std::vector<int> ord(n); for (int i = 0; i < n; i++) ord[i] = i; std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return sc[(size_t)row * N + a] > sc[(size_t)row * N + b]; });
      float thr = sc[(size_t)row * N + ord[k - 1]]; std::vector<int> expect; for (int i = 0; i < n; i++) if (sc[(size_t)row * N + i] > thr) expect.push_back(i); int need = k - (int)expect.size(); for (int i = 0; i < n && need > 0; i++) if (sc[(size_t)row * N + i] == thr) { expect.push_back(i); need--; }
      for (int j = 0; j < k; j++) if (oi[(size_t)row * k + j] != expect[j]) bad++; }
    report(nm, bad == 0, bad, 0);
  }
  if (want("topk_short_rows")) {
    const int N = 600, k = 512, rows = 3; std::vector<int> nv = {0, 17, 511}; Lcg r(3); std::vector<float> sc((size_t)rows * N); for (auto& v : sc) v = r.nrm(); Dev<float> ds, dv((size_t)rows * k); ds.up(sc); Dev<int> dn, di((size_t)rows * k); dn.up(nv);
    CK((cudaError_t)pym_topk(ds.p, N, dn.p, N, k, di.p, dv.p, k, rows, 0)); sync(); auto oi = di.down(); int bad = 0;
    for (int row = 0; row < rows; row++) for (int j = 0; j < k; j++) if (oi[(size_t)row * k + j] != (j < nv[row] ? j : -1)) bad++;
    report("topk_rows_shorter_than_k_return_in_order_then_minus1", bad == 0, bad, 0);
  }
  if (want("sample")) {
    int kc = 40; std::vector<float> v(kc); std::vector<int> id(kc); for (int i = 0; i < kc; i++) { v[i] = 3.0f - 0.2f * ((i * 7) % kc); id[i] = 1000 + i; } Dev<float> dv; dv.up(v); Dev<int> di, dt(1); di.up(id); Dev<float> dp(1);
    CK((cudaError_t)pym_sample(di.p, dv.p, kc, 0.f, 1.f, 1, 0, dt.p, dp.p, 1, 0)); sync(); int best = 0; for (int i = 1; i < kc; i++) if (v[i] > v[best]) best = i; report("sample_greedy", dt.down()[0] == id[best], dt.down()[0], id[best]);
    std::vector<int> cnt(kc, 0); const int draws = 3000; for (int s = 0; s < draws; s++) { CK((cudaError_t)pym_sample(di.p, dv.p, kc, 1.0f, 1.0f, 99, s, dt.p, dp.p, 1, 0)); int tk = dt.down()[0]; cnt[tk - 1000]++; }
    double z = 0; for (int i = 0; i < kc; i++) z += std::exp(v[i] - 3.0); double chi = 0; int dof = 0; for (int i = 0; i < kc; i++) { double ex = draws * std::exp(v[i] - 3.0) / z; if (ex >= 5) { chi += (cnt[i] - ex) * (cnt[i] - ex) / ex; dof++; } }
    report("sample_temperature1_chi_square", chi < dof + 5 * std::sqrt(2.0 * dof), chi, dof + 5 * std::sqrt(2.0 * dof));
    // top-p 0.5 must only ever return the leading candidates
    std::vector<int> order(kc); for (int i = 0; i < kc; i++) order[i] = i; std::sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; }); double cum = 0; int keep = kc; for (int i = 0; i < kc; i++) { cum += std::exp(v[order[i]] - 3.0) / z; if (cum >= 0.5) { keep = i + 1; break; } }
    int outside = 0; for (int s = 0; s < 500; s++) { CK((cudaError_t)pym_sample(di.p, dv.p, kc, 1.0f, 0.5f, 5, s, dt.p, dp.p, 1, 0)); int tk = dt.down()[0] - 1000; bool in = false; for (int i = 0; i < keep; i++) if (order[i] == tk) in = true; if (!in) outside++; }
    report("sample_top_p_cut", outside == 0, outside, 0);
  }
}

// ---------------------------------------------------------------- test 5: attention path
static std::vector<float> yarn_freqs(bool compress) { return compress ? pref::yarn_inv_freq(64, 160000.0, 65536, 16.0, 32, 1) : pref::yarn_inv_freq(64, 10000.0, 0, 16.0, 32, 1); }
static void test_attention() {
  struct Case { const char* name; bool ring; int ratio; bool use_cidx; int pos; int nsplit; int ntok; };
  Case cases[] = {{"attn_decode_ring_ratio128_split1", true, 128, false, 300, 1, 1}, {"attn_decode_ring_ratio128_split3", true, 128, false, 777, 3, 1}, {"attn_decode_ratio4_cidx_split4", true, 4, true, 1000, 4, 1},
                  {"attn_decode_early_pos10_nocomp", true, 0, false, 10, 2, 1}, {"attn_prefill_linear_ratio128", false, 128, false, 0, 1, 6}};
  for (const Case& cs : cases) {
    if (!want(cs.name)) continue; const int nh = 8, Nc = 12; Lcg r(51); auto inv = yarn_freqs(cs.ratio > 0); const int nt = cs.ntok; const int W = 128;
    // keys: window rows and compressed rows are random fp16 values
    int nwinrows = cs.ring ? W : 256; std::vector<__half> kw((size_t)nwinrows * 512), kc((size_t)Nc * 512); std::vector<pref::vd> kwd((size_t)nwinrows, pref::vd(512)), kcd(Nc, pref::vd(512));
    for (int i = 0; i < nwinrows; i++) for (int d = 0; d < 512; d++) { float v = r.nrm(); __half h = __float2half_rn(v); kw[(size_t)i * 512 + d] = h; kwd[i][d] = __half2float(h); }
    for (int i = 0; i < Nc; i++) for (int d = 0; d < 512; d++) { float v = r.nrm(); __half h = __float2half_rn(v); kc[(size_t)i * 512 + d] = h; kcd[i][d] = __half2float(h); }
    std::vector<__half> q((size_t)nt * nh * 512); std::vector<std::vector<pref::vd>> qd(nt, std::vector<pref::vd>(nh, pref::vd(512)));
    for (int t = 0; t < nt; t++) for (int h = 0; h < nh; h++) for (int d = 0; d < 512; d++) { float v = r.nrm() * 0.5f; __half hh = __float2half_rn(v); q[((size_t)t * nh + h) * 512 + d] = hh; qd[t][h][d] = __half2float(hh); }
    std::vector<float> sink(nh); for (auto& v : sink) v = r.nrm(); std::vector<int> pos(nt); for (int t = 0; t < nt; t++) pos[t] = cs.ring ? cs.pos : t;
    const int ncid = 16; std::vector<int> cidx((size_t)nt * ncid, -1); if (cs.use_cidx) for (int t = 0; t < nt; t++) for (int j = 0; j < ncid; j++) cidx[(size_t)t * ncid + j] = (j % 5 == 4) ? -1 : (j * 7) % Nc;
    Dev<__half> dq, dkw, dkc; dq.up(q); dkw.up(kw); dkc.up(kc); Dev<int> dpos, dcidx; Dev<double> dinv; dpos.up(pos); dcidx.up(cidx); Dev<float> dsink, pacc((size_t)nt * nh * cs.nsplit * 512), pml((size_t)nt * nh * cs.nsplit * 2), outf((size_t)nt * nh * 512), d8((size_t)nt * nh * 16); Dev<int8_t> q8((size_t)nt * nh * 512);
    dsink.up(sink); dinv.up(std::vector<double>(inv.begin(), inv.end()));
    PymAttnC a; memset(&a, 0, sizeof a); a.q = dq.p; a.kv_win = dkw.p; a.kv_cmp = dkc.p; a.pos = dpos.p; a.cidx = cs.use_cidx ? dcidx.p : nullptr; a.cidx_ld = ncid; a.ncidx = ncid; a.ratio = cs.ratio; a.ncomp_max = Nc; a.ring = cs.ring ? W : 0; a.win_base = 0; a.window = W;
    a.sink = dsink.p; a.scale = (float)(1.0 / std::sqrt(512.0)); a.nh = nh; a.nsplit = cs.nsplit; a.part_acc = pacc.p; a.part_ml = pml.p;
    CK((cudaError_t)pym_attn(&a, nt, 0)); CK((cudaError_t)pym_attn_merge(pacc.p, pml.p, dsink.p, dpos.p, dinv.p, outf.p, q8.p, d8.p, nh, cs.nsplit, 0, nt, 0)); sync();
    auto of = outf.down(); auto o8 = q8.down(); auto od = d8.down(); double e = 0; int q8bad = 0;
    for (int t = 0; t < nt; t++) {
      int p = pos[t]; int nwin = std::min(p + 1, W); std::vector<const double*> keys;
      for (int j = 0; j < nwin; j++) { int pp = p - nwin + 1 + j; int row = cs.ring ? pp % W : pp; keys.push_back(kwd[row].data()); }
      if (cs.ratio > 0) { if (cs.use_cidx) { for (int j = 0; j < ncid; j++) { int id = cidx[(size_t)t * ncid + j]; if (id >= 0) keys.push_back(kcd[id].data()); } } else { int nc = std::min((p + 1) / cs.ratio, Nc); for (int j = 0; j < nc; j++) keys.push_back(kcd[j].data()); } }
      std::vector<pref::vd> ref; pref::attn_one(qd[t], keys, sink, 1.0 / std::sqrt(512.0), p, inv.data(), ref);
      for (int h = 0; h < nh; h++) for (int d = 0; d < 512; d++) e = std::max(e, std::fabs(of[((size_t)t * nh + h) * 512 + d] - ref[h][d]) / (std::fabs(ref[h][d]) + 0.05));
      for (int h = 0; h < nh; h++) for (int b = 0; b < 16; b++) { int8_t hq[32]; float hd; pym_act_quant_block32(&of[((size_t)t * nh + h) * 512 + b * 32], hq, &hd); if (std::fabs(hd - od[(size_t)t * nh * 16 + h * 16 + b]) > 1e-5 * hd) q8bad++;
        for (int i = 0; i < 32; i++) if (std::abs((int)hq[i] - (int)o8[((size_t)t * nh + h) * 512 + b * 32 + i]) > 1) q8bad++; }
    }
    report(cs.name, e < 2e-4, e, 2e-4); report(std::string(cs.name) + "_int8_out", q8bad == 0, q8bad, 0);
  }
}
static void test_idx_scores() {
  for (int NH : {32, 64}) {
    char nm[64]; snprintf(nm, sizeof nm, "idx_scores_NH%d", NH); if (!want(nm)) continue; int Nc = 300, nt = 2; Lcg r(61 + NH); std::vector<__half> q((size_t)nt * NH * 128), k((size_t)Nc * 128); std::vector<double> qd(q.size()), kd(k.size());
    for (size_t i = 0; i < q.size(); i++) { q[i] = __float2half_rn(r.nrm()); qd[i] = __half2float(q[i]); } for (size_t i = 0; i < k.size(); i++) { k[i] = __float2half_rn(r.nrm()); kd[i] = __half2float(k[i]); }
    std::vector<float> w((size_t)nt * NH); for (auto& v : w) v = 0.1f * r.nrm(); std::vector<int> nvis = {300, 123}; Dev<__half> dq, dk; dq.up(q); dk.up(k); Dev<float> dw, dsc((size_t)nt * 320); Dev<int> dn; dw.up(w); dn.up(nvis);
    if (g_chip < 75) { skip(nm, "uses the plain fallback path on this chip (still tested)"); }
    CK((cudaError_t)pym_idx_scores(NH, dq.p, dw.p, dk.p, dn.p, Nc, dsc.p, 320, nt, 0)); sync(); auto s = dsc.down(); double e = 0; int visbad = 0;
    for (int t = 0; t < nt; t++) for (int c = 0; c < Nc; c++) { if (c >= nvis[t]) { if (!(s[(size_t)t * 320 + c] == -INFINITY)) visbad++; continue; } double a = 0, mag = 0; for (int h = 0; h < NH; h++) { double d = 0; for (int i = 0; i < 128; i++) d += qd[((size_t)t * NH + h) * 128 + i] * kd[(size_t)c * 128 + i]; a += std::max(d, 0.0) * w[(size_t)t * NH + h]; mag += std::max(d, 0.0) * std::fabs(w[(size_t)t * NH + h]); } e = std::max(e, std::fabs(s[(size_t)t * 320 + c] - a) / (mag + 1e-6)); }
    report(nm, e < 2e-5 && visbad == 0, e, 2e-5);
  }
}

// ---------------------------------------------------------------- test 6: pinned host memory, pull copy and zero-copy matvec
static void test_hostmem() {
  if (!want("hostmem")) return; const size_t bytes = 13 * 1024 * 1024 + 16 * 5; void* hp = nullptr; int rc = pym_host_alloc_mapped(&hp, (bytes + 15) / 16 * 16); if (rc) { skip("hostmem_pull_copy", "cudaHostAlloc mapped failed"); return; }
  Lcg r(71); uint8_t* h = (uint8_t*)hp; for (size_t i = 0; i < bytes; i++) h[i] = (uint8_t)r.u(); void* dp = nullptr; CK(cudaHostGetDevicePointer(&dp, hp, 0)); Dev<uint8_t> dst(bytes);
  CK((cudaError_t)pym_pull(dp, dst.p, bytes / 16 * 16, 72, 0)); sync(); auto o = dst.down(); size_t bad = 0; for (size_t i = 0; i < bytes / 16 * 16; i++) if (o[i] != h[i]) bad++; report("hostmem_pull_copy_exact", bad == 0, (double)bad, 0);
  // zero-copy matvec: weights in mapped pinned memory, kernel reads them over PCIe
  const Fmt& f = FMTS[6]; Mat m = make_mat(f, 512, 5120, 5); void* hw = nullptr; if (pym_host_alloc_mapped(&hw, m.bytes.size())) { skip("hostmem_zero_copy_mv", "alloc"); return; } memcpy(hw, m.bytes.data(), m.bytes.size()); void* dw = nullptr; CK(cudaHostGetDevicePointer(&dw, hw, 0));
  auto x = make_x(1, 5120, 8); Dev<float> dx; dx.up(x); Dev<int8_t> dq(5120); Dev<float> dd(160), dy1(512), dy2(512); CK((cudaError_t)pym_quant_act(dx.p, dq.p, dd.p, 5120, 1, 5120, 0)); Dev<uint8_t> dvram; dvram.up(m.bytes);
  PymMvC p; memset(&p, 0, sizeof p); p.wbase = (const uint8_t*)dw; p.xq = dq.p; p.xd = dd.p; p.xdiv = 1 << 30; p.y = dy1.p; p.rows = 512; p.K = 5120; p.nt = 1; pym_mv(f.id, 0, &p, 1, 0); p.wbase = dvram.p; p.y = dy2.p; pym_mv(f.id, 0, &p, 1, 0); sync();
  auto a = dy1.down(), b = dy2.down(); double e = 0; for (int i = 0; i < 512; i++) e = std::max(e, (double)std::fabs(a[i] - b[i])); report("hostmem_zero_copy_mv_equals_vram_mv", e == 0, e, 0);
  pym_host_free(hp); pym_host_free(hw);
}

int main(int argc, char** argv) {
  g_dir = argc > 1 ? argv[1] : "golden"; if (argc > 2 && std::string(argv[2]) != "all") g_filter = argv[2]; g_fix = argc > 3 ? argv[3] : g_dir + "/../fixtures";
  PymDeviceInfo di; if (pym_device_info(0, &di)) { fprintf(stderr, "no CUDA device\n"); return 2; } g_chip = di.sm_major * 10 + di.sm_minor;
  printf("DEVICE %s sm_%d%d SMs=%d mem=%.1f GB peak_bw=%.0f GB/s\n", di.name, di.sm_major, di.sm_minor, di.sm_count, di.total_mem / 1e9, di.peak_gbps);
  test_dequant(); test_act_quant();
  for (const Fmt& f : FMTS) for (int nt : {1, 2, 3, 4, 5, 8, 9, 16}) { test_mv(f, 2304, 5120, nt, 1000 + nt); test_mv(f, 5120, 2304, nt, 2000 + nt); }
  for (const Fmt& f : FMTS) test_mv(f, 37, 512, 1, 3000);
  test_moe_epi(FMTS[6], FMTS[9]); test_moe_epi(FMTS[0], FMTS[0]); test_moe_epi(FMTS[5], FMTS[8]);
  test_mvf(); test_rmsnorm(); test_hc(); test_route(); test_topk_sample(); test_attention(); run_fixture_tests(); test_idx_scores(); test_hostmem();
  printf("SUMMARY pass=%d fail=%d skip=%d\n", g_pass, g_fail, g_skip); return g_fail ? 1 : 0;
}
