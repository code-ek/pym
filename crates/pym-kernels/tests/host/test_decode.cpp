// Mac/CPU test: the unit decoders used by the CUDA kernels versus golden dequantisation from the public gguf python package.
// build+run:  tests/host/run_host_tests.sh
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <cmath>
#include "../../cuda/pym_quant.h"

static std::vector<uint8_t> rd(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> v(n); if (fread(v.data(), 1, n, f) != (size_t)n) exit(2); fclose(f); return v;
}

template <int F> static int check(const char* name, const std::string& dir) {
  auto blocks = rd(dir + "/" + name + ".blocks"); auto deqb = rd(dir + "/" + name + ".deq");
  const float* deq = (const float*)deqb.data();
  const int BK = PQ<F>::BK, BB = PQ<F>::BB, UPB = PQ<F>::UPB;
  int nb = (int)(blocks.size() / BB); PymTbl T = pym_host_tables();
  double worst = 0, amax = 0; for (size_t i = 0; i < deqb.size() / 4; i++) amax = std::fmax(amax, std::fabs(deq[i]));
  std::vector<int> seen(BK, 0); int bad = 0;
  std::vector<uint8_t> soa;                      // Q8_0_SOA repack of the same data
  if (F == PQ_Q8_0_SOA) { soa.resize((size_t)nb * 34); for (int b = 0; b < nb; b++) { memcpy(&soa[(size_t)b * 32], &blocks[(size_t)b * 34 + 2], 32); memcpy(&soa[(size_t)nb * 32 + 2 * b], &blocks[(size_t)b * 34], 2); } }
  for (int b = 0; b < nb; b++) {
    for (int u = 0; u < UPB; u++) {
      PymU8 o;
      if (F == PQ_Q8_0_SOA) pym_decode8<F>(&soa[(size_t)b * 32], &soa[(size_t)nb * 32 + 2 * b], u, T, o);
      else pym_decode8<F>(&blocks[(size_t)b * BB], nullptr, u, T, o);
      for (int wd = 0; wd < 2; wd++) for (int i = 0; i < 4; i++) {
        int pos = (wd ? o.ao1 : o.ao0) + i; if (pos < 0 || pos >= BK) { bad++; continue; }
        seen[pos]++;
        double e = std::fabs((double)pym_unit_val(o, wd, i) - (double)deq[(size_t)b * BK + pos]);
        if (e > worst) worst = e;
      }
    }
  }
  int cover = 0; for (int p = 0; p < BK; p++) if (seen[p] == nb) cover++;   // every position decoded exactly once per block
  bool ok = bad == 0 && cover == BK && worst <= 2e-6 * amax + 1e-30;
  printf("%-9s blocks=%4d worst_abs_err=%.3g (max|w|=%.3g) positions_exact_once=%d/%d  %s\n", name, nb, worst, amax, cover, BK, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

// table sanity: the 8th sign bit really is the parity of the stored 7 bits
static int check_ksigns() {
  int bad = 0; for (int i = 0; i < 128; i++) if (pym_ksigns(i) != pym_ksigns_iq2xs[i]) bad++;
  printf("ksigns parity rule vs ggml table: %s\n", bad ? "FAIL" : "PASS"); return bad ? 1 : 0;
}
static int check_signmask() {
  int bad = 0; for (uint32_t b = 0; b < 16; b++) { uint32_t m = pym_signmask4(b); for (int k = 0; k < 4; k++) { uint32_t byte = (m >> (8 * k)) & 255; if (byte != ((b >> k) & 1 ? 255u : 0u)) bad++; } }
  printf("signmask4: %s\n", bad ? "FAIL" : "PASS"); return bad ? 1 : 0;
}
static int check_lut() {   // 16 entry lookup against a plain loop, all byte values
  int bad = 0; PymTbl T = pym_host_tables();
  for (int tb = 0; tb < 2; tb++) {
    const uint32_t* t = tb ? T.t_fp4 : T.t_iq4nl; const int8_t* tab = tb ? pym_kvalues_fp4 : pym_kvalues_iq4nl;
    for (uint32_t w = 0; w < (1u << 20); w++) { uint32_t ww = w * 4093u + (w << 12) * 31u, lo, hi; pym_lut16x8(ww, t, lo, hi);
      for (int k = 0; k < 4; k++) { uint32_t by = (ww >> (8 * k)) & 255; if ((int8_t)((lo >> (8 * k)) & 255) != tab[by & 15] || (int8_t)((hi >> (8 * k)) & 255) != tab[by >> 4]) bad++; } }
  }
  printf("lut16x8 (iq4_nl and fp4 tables, 2M random words): %s\n", bad ? "FAIL" : "PASS"); return bad ? 1 : 0;
}
static int check_act_quant() {
  float x[32]; int8_t q[32]; float d; unsigned s = 7; int bad = 0;
  for (int it = 0; it < 2000; it++) {
    for (int i = 0; i < 32; i++) { s = s * 1664525u + 1013904223u; x[i] = ((int)(s >> 8) % 20001 - 10000) * (0.0003f * (1 + it % 7)); }
    pym_act_quant_block32(x, q, &d);
    float amax = 0; for (int i = 0; i < 32; i++) amax = std::fmax(amax, std::fabs(x[i]));
    for (int i = 0; i < 32; i++) if (std::fabs((float)q[i] * d - x[i]) > 0.5f * d * 1.0001f + 1e-12f) bad++;
    (void)amax;
  }
  printf("act quant error bound (half a step): %s\n", bad ? "FAIL" : "PASS"); return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "golden"; int fail = 0;
  fail += check_ksigns(); fail += check_signmask(); fail += check_lut(); fail += check_act_quant();
  fail += check<PQ_Q8_0>("q8_0", dir); fail += check<PQ_Q8_0_SOA>("q8_0", dir); fail += check<PQ_Q2_K>("q2_k", dir); fail += check<PQ_Q6_K>("q6_k", dir);
  fail += check<PQ_IQ4_NL>("iq4_nl", dir); fail += check<PQ_MXFP4>("mxfp4", dir);
  fail += check<PQ_IQ2_XXS>("iq2_xxs", dir); fail += check<PQ_IQ2_XS>("iq2_xs", dir); fail += check<PQ_IQ2_S>("iq2_s", dir);
  fail += check<PQ_IQ3_XXS>("iq3_xxs", dir); fail += check<PQ_IQ3_S>("iq3_s", dir);
  printf(fail ? "HOST DECODE TESTS FAILED (%d)\n" : "HOST DECODE TESTS ALL PASS\n", fail);
  return fail ? 1 : 0;
}
