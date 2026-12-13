// Mac test: sanity properties of the reference code itself (so a bug in the reference does not hide a bug in a kernel).
#include <cstdio>
#include "pym_ref.h"
static int fails = 0;
static void chk(const char* n, bool ok) { printf("%-58s %s\n", n, ok ? "PASS" : "FAIL"); if (!ok) fails++; }
int main() {
  using namespace pref;
  // hadamard is orthonormal and its own inverse
  { vd x(128); for (int i = 0; i < 128; i++) x[i] = std::sin(i * 0.37) * (1 + i % 5); vd y = x; hadamard(y.data(), 128); double n0 = 0, n1 = 0; for (int i = 0; i < 128; i++) { n0 += x[i] * x[i]; n1 += y[i] * y[i]; }
    hadamard(y.data(), 128); double e = 0; for (int i = 0; i < 128; i++) e = std::max(e, std::fabs(y[i] - x[i])); chk("hadamard128 preserves norm and inverts", std::fabs(n0 - n1) < 1e-9 * n0 && e < 1e-12); }
  // fp8 grid: every representable value maps to itself, midpoints round to the even neighbour, saturation
  { bool ok = fp8_round(448.0) == 448.0 && fp8_round(1000.0) == 448.0 && fp8_round(-1000.0) == -448.0 && fp8_round(0.0) == 0.0 && fp8_round(1.0625) == 1.0 && fp8_round(1.1875) == 1.25 && fp8_round(std::ldexp(1.0, -10)) == 0.0 && fp8_round(std::ldexp(1.5, -9)) == std::ldexp(2.0, -9);
    chk("fp8 e4m3 round trip values and ties", ok); }
  { bool ok = fp4_round(0.25) == 0.0 && fp4_round(0.75) == 1.0 && fp4_round(1.25) == 1.0 && fp4_round(1.75) == 2.0 && fp4_round(2.5) == 2.0 && fp4_round(3.5) == 4.0 && fp4_round(5.0) == 4.0 && fp4_round(5.1) == 6.0 && fp4_round(-0.3) == -0.5;
    chk("fp4 e2m1 round trip ties go to even code", ok); }
  // sinkhorn: comb rows and columns sum to about 1 after the iterations, pre in (eps, 1+eps), post in (0, 2)
  { double mix[24], pre[4], post[4], comb[16]; float sc[3] = {0.7f, 1.1f, 0.9f}, base[24]; for (int i = 0; i < 24; i++) { mix[i] = std::sin(i * 1.3) * 2; base[i] = (float)std::cos(i * 0.7) * 0.3f; }
    sinkhorn(mix, sc, base, 1e-6, 20, pre, post, comb); bool ok = true; for (int j = 0; j < 4; j++) { double rs = 0, cs = 0; for (int k = 0; k < 4; k++) { rs += comb[j * 4 + k]; cs += comb[k * 4 + j]; } ok = ok && std::fabs(rs - 1) < 1e-3 && std::fabs(cs - 1) < 1e-3; }
    chk("sinkhorn comb is doubly stochastic", ok); }
  // compressor: decode path reproduces the prefill path (both overlap ratio 4 and plain ratio 128 with D reduced for speed is not possible: D=128 rotate and D=512)
  for (int variant = 0; variant < 3; variant++) {
    CompCfg c; c.D = variant == 2 ? 128 : 512; c.R = variant == 1 ? 128 : 4; c.overlap = (c.R == 4); c.rotate = (variant == 2); c.eps = 1e-6; int coff = c.overlap ? 2 : 1;
    c.nw.assign(c.D, 0); for (int i = 0; i < c.D; i++) c.nw[i] = 0.5 + 0.01 * (i % 37); c.ape.assign(c.R * coff * c.D, 0); for (size_t i = 0; i < c.ape.size(); i++) c.ape[i] = 0.3f * std::sin(0.01f * i);
    c.inv_freq = yarn_inv_freq(64, 160000.0, 65536, 16.0, 32, 1);
    int seq = c.R * 3 + (variant == 1 ? 0 : 0); std::vector<vd> kv(seq, vd(coff * c.D)), sc(seq, vd(coff * c.D));
    for (int t = 0; t < seq; t++) for (int i = 0; i < coff * c.D; i++) { kv[t][i] = std::sin(t * 0.9 + i * 0.013) * 2; sc[t][i] = std::cos(t * 0.31 + i * 0.007) * 1.5; }
    auto rows = comp_prefill(kv, sc, c); CompState st; comp_state_init(st, c); std::vector<vd> rows2; for (int t = 0; t < seq; t++) { vd r; if (comp_decode(st, kv[t], sc[t], t, c, r)) rows2.push_back(r); }
    double e = 0; bool shape = rows.size() == rows2.size() && !rows.empty(); if (shape) for (size_t g = 0; g < rows.size(); g++) for (int d = 0; d < c.D; d++) e = std::max(e, std::fabs(rows[g][d] - rows2[g][d]));
    char nm[96]; snprintf(nm, sizeof nm, "compressor prefill == decode (D=%d R=%d rotate=%d) err=%.2g", c.D, c.R, (int)c.rotate, e); chk(nm, shape && e < 1e-9);
  }
  // yarn: without original_seq_len the frequencies are plain 1/base^(2i/dim)
  { auto f = yarn_inv_freq(64, 10000.0, 0, 16.0, 32, 1); chk("rope inv_freq plain (no yarn) first and last", std::fabs(f[0] - 1.0) < 1e-9 && std::fabs(f[31] - std::pow(10000.0, -62.0 / 64.0)) < 1e-9); }
  { vd x = {1.0, 2.0, 3.0, 4.0}, y = x; float f[2] = {0.5f, 0.1f}; rope_pairs(y.data(), 2, 7.0, f, false); rope_pairs(y.data(), 2, 7.0, f, true); double e = 0; for (int i = 0; i < 4; i++) e = std::max(e, std::fabs(x[i] - y[i])); chk("rope then inverse rope is the identity", e < 1e-6); }
  printf(fails ? "REFERENCE SELFCHECK FAILED (%d)\n" : "REFERENCE SELFCHECK ALL PASS\n", fails); return fails ? 1 : 0;
}
