// LEGACY NOTE: the compressor and indexer helpers in this header follow the V4-Flash variant (overlap, ape, Hadamard). The V4.1 GPU tests use the reference fixtures instead (cuda/pym_fixture_tests.cuh). Kept for the host selfcheck only.
// pym_ref.h - plain C++ (double precision where it helps) reference implementations of the non-matmul operations, written from the
// official DeepSeek-V4 inference/model.py and kernel.py. Used by the CUDA test program and by the Mac host tests. No CUDA needed.
#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace pref {
typedef std::vector<double> vd;

inline double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double softplus(double x) { return x > 20 ? x : std::log1p(std::exp(x)); }

// ---- FP8 E4M3 and FP4 E2M1 round trips by enumeration of the representable values (independent of the kernels' bit tricks)
inline double fp8_round(double v) {
  static std::vector<double> vals; if (vals.empty()) { vals.push_back(0.0);
    for (int m = 1; m < 8; m++) vals.push_back(m * std::ldexp(1.0, -9));                       // subnormals
    for (int e = -6; e <= 8; e++) for (int m = 0; m < 8; m++) { double x = (1.0 + m / 8.0) * std::ldexp(1.0, e); if (x <= 448.0) vals.push_back(x); } }
  double a = std::fabs(v); if (a > 448.0) a = 448.0; size_t bi = 0; double bd = 1e300;
  for (size_t i = 0; i < vals.size(); i++) { double d = std::fabs(vals[i] - a); if (d < bd - 1e-300 || (std::fabs(d - bd) <= 1e-300 && (i & 1) == 0)) { bd = d; bi = i; } }
  // ties: pick the even index (even mantissa code) - indices follow the code order of the format
  return v < 0 ? -vals[bi] : vals[bi];
}
inline double fp4_round(double v) {
  static const double vals[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6}; double a = std::fabs(v); if (a > 6) a = 6; int bi = 0; double bd = 1e300;
  for (int i = 0; i < 8; i++) { double d = std::fabs(vals[i] - a); if (d < bd || (d == bd && (i & 1) == 0)) { bd = d; bi = i; } }
  return v < 0 ? -vals[bi] : vals[bi];
}
inline double pow2_ceil(double x) { return std::ldexp(1.0, (int)std::ceil(std::log2(x))); }
// act_quant(x[:, :n], 64, ue8m0 rounding, inplace) on one row
inline void fp8_sim_row(double* x, int n, int blk) {
  for (int b = 0; b < n; b += blk) { double am = 0; for (int i = 0; i < blk; i++) am = std::max(am, std::fabs(x[b + i])); am = std::max(am, 1e-4); double s = pow2_ceil(am / 448.0);
    for (int i = 0; i < blk; i++) x[b + i] = fp8_round(std::min(448.0, std::max(-448.0, x[b + i] / s))) * s; }
}
inline void fp4_sim_row(double* x, int n, int blk) {
  for (int b = 0; b < n; b += blk) { double am = 0; for (int i = 0; i < blk; i++) am = std::max(am, std::fabs(x[b + i])); am = std::max(am, 6.0 * std::ldexp(1.0, -126)); double s = pow2_ceil(am / 6.0);
    for (int i = 0; i < blk; i++) x[b + i] = fp4_round(std::min(6.0, std::max(-6.0, x[b + i] / s))) * s; }
}
inline void hadamard(double* x, int n) {                     // orthonormal Walsh-Hadamard, natural order
  for (int h = 1; h < n; h <<= 1) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; j++) { double a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
  double sc = 1.0 / std::sqrt((double)n); for (int i = 0; i < n; i++) x[i] *= sc;
}
inline void rope_pairs(double* x, int npairs, double pos, const float* inv_freq, bool inverse) {   // x holds 2*npairs values
  for (int j = 0; j < npairs; j++) { double ang = (double)(float)(pos * inv_freq[j]); double c = std::cos(ang), s = std::sin(ang); double a = x[2 * j], b = x[2 * j + 1];
    if (!inverse) { x[2 * j] = a * c - b * s; x[2 * j + 1] = a * s + b * c; } else { x[2 * j] = a * c + b * s; x[2 * j + 1] = b * c - a * s; } }
}
// YaRN inverse frequencies (model.py precompute_freqs_cis): dim=64 -> 32 values
inline std::vector<float> yarn_inv_freq(int dim, double base, int original_seq_len, double factor, double beta_fast, double beta_slow) {
  std::vector<float> f(dim / 2); for (int i = 0; i < dim / 2; i++) f[i] = (float)(1.0 / std::pow(base, (2.0 * i) / dim));
  if (original_seq_len > 0) {
    auto fcd = [&](double rot) { return dim * std::log(original_seq_len / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    double low = std::max(std::floor(fcd(beta_fast)), 0.0), high = std::min(std::ceil(fcd(beta_slow)), (double)dim - 1);
    double mx = high; if (low == mx) mx += 0.001;
    for (int i = 0; i < dim / 2; i++) { double ramp = std::min(1.0, std::max(0.0, (i - low) / (mx - low))); double smooth = 1.0 - ramp; f[i] = (float)(f[i] / factor * (1 - smooth) + f[i] * smooth); }
  }
  return f;
}

// ---- hyper connections
inline void sinkhorn(const double* mix, const float* sc, const float* base, double eps, int iters, double* pre, double* post, double* comb) {
  for (int j = 0; j < 4; j++) { pre[j] = sigm(mix[j] * sc[0] + base[j]) + eps; post[j] = 2 * sigm(mix[4 + j] * sc[1] + base[4 + j]); }
  double c[4][4]; for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) c[j][k] = mix[8 + j * 4 + k] * sc[2] + base[8 + j * 4 + k];
  for (int j = 0; j < 4; j++) { double m = *std::max_element(c[j], c[j] + 4), s = 0; for (int k = 0; k < 4; k++) { c[j][k] = std::exp(c[j][k] - m); s += c[j][k]; } for (int k = 0; k < 4; k++) c[j][k] = c[j][k] / s + eps; }
  for (int k = 0; k < 4; k++) { double s = 0; for (int j = 0; j < 4; j++) s += c[j][k]; for (int j = 0; j < 4; j++) c[j][k] /= (s + eps); }
  for (int it = 1; it < iters; it++) {
    for (int j = 0; j < 4; j++) { double s = 0; for (int k = 0; k < 4; k++) s += c[j][k]; for (int k = 0; k < 4; k++) c[j][k] /= (s + eps); }
    for (int k = 0; k < 4; k++) { double s = 0; for (int j = 0; j < 4; j++) s += c[j][k]; for (int j = 0; j < 4; j++) c[j][k] /= (s + eps); }
  }
  for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) comb[j * 4 + k] = c[j][k];
}

// ---- router
inline void route(const double* logits, const float* bias, int E, int topk, double scale, std::vector<int>& idx, std::vector<double>& w) {
  vd sc(E), sel(E); for (int e = 0; e < E; e++) { sc[e] = std::sqrt(softplus(logits[e])); sel[e] = sc[e] + (bias ? bias[e] : 0.0); }
  std::vector<int> order(E); for (int e = 0; e < E; e++) order[e] = e;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
  idx.assign(order.begin(), order.begin() + topk); w.resize(topk); double s = 0; for (int r = 0; r < topk; r++) s += sc[idx[r]]; for (int r = 0; r < topk; r++) w[r] = sc[idx[r]] / s * scale;
}

// ---- compressor (model.py Compressor): prefill path (start_pos == 0, whole sequence) and decode path, both on raw kv/score rows
struct CompCfg { int D, R; bool overlap, rotate; vd nw; std::vector<float> ape; std::vector<float> inv_freq; double eps; };
inline vd comp_post(vd v, const CompCfg& c, int pos0) {
  double ss = 0; for (double x : v) ss += x * x; double r = 1.0 / std::sqrt(ss / c.D + c.eps); for (int i = 0; i < c.D; i++) v[i] = v[i] * r * c.nw[i];
  rope_pairs(&v[c.D - 64], 32, pos0, c.inv_freq.data(), false);
  if (c.rotate) { hadamard(v.data(), c.D); fp4_sim_row(v.data(), c.D, 32); } else fp8_sim_row(v.data(), c.D - 64, 64);
  return v;
}
// raw kv/score: [seq][coff*D] (score without ape). returns rows of D (one per full group)
inline std::vector<vd> comp_prefill(const std::vector<vd>& kv, const std::vector<vd>& sc, const CompCfg& c) {
  int seq = (int)kv.size(), R = c.R, D = c.D, ng = seq / R; std::vector<vd> out; int coff = c.overlap ? 2 : 1;
  for (int g = 0; g < ng; g++) {
    std::vector<vd> K, S;                                                   // rows entering the softmax pool
    if (c.overlap) { for (int r = 0; r < R; r++) { vd k(D, 0.0), s(D, -INFINITY); if (g > 0) for (int d = 0; d < D; d++) { k[d] = kv[(g - 1) * R + r][d]; s[d] = sc[(g - 1) * R + r][d] + c.ape[r * coff * D + d]; } K.push_back(k); S.push_back(s); } }
    for (int r = 0; r < R; r++) { vd k(D), s(D); int o = c.overlap ? D : 0; for (int d = 0; d < D; d++) { k[d] = kv[g * R + r][o + d]; s[d] = sc[g * R + r][o + d] + c.ape[r * coff * D + o + d]; } K.push_back(k); S.push_back(s); }
    vd v(D); for (int d = 0; d < D; d++) { double m = -INFINITY; for (auto& s : S) m = std::max(m, s[d]); double z = 0, a = 0; for (size_t i = 0; i < K.size(); i++) { double e = std::exp(S[i][d] - m); z += e; a += e * K[i][d]; } v[d] = a / z; }
    out.push_back(comp_post(v, c, g * R));
  }
  return out;
}
struct CompState { std::vector<vd> kv, sc; };
inline void comp_state_init(CompState& s, const CompCfg& c) { int coff = c.overlap ? 2 : 1; s.kv.assign(coff * c.R, vd(coff * c.D, 0.0)); s.sc.assign(coff * c.R, vd(coff * c.D, -INFINITY)); }
// one decode step at position p, returns true and fills row when a group completes
inline bool comp_decode(CompState& s, const vd& kv, const vd& sc, int p, const CompCfg& c, vd& row) {
  int R = c.R, D = c.D, coff = c.overlap ? 2 : 1, r = p % R, rr = (c.overlap ? R : 0) + r;
  s.kv[rr] = kv; for (int i = 0; i < coff * D; i++) s.sc[rr][i] = sc[i] + c.ape[r * coff * D + i];
  if ((p + 1) % R != 0) return false;
  std::vector<vd> K, S;
  if (c.overlap) { for (int q = 0; q < R; q++) { vd k(D), z(D); for (int d = 0; d < D; d++) { k[d] = s.kv[q][d]; z[d] = s.sc[q][d]; } K.push_back(k); S.push_back(z); }
                   for (int q = 0; q < R; q++) { vd k(D), z(D); for (int d = 0; d < D; d++) { k[d] = s.kv[R + q][D + d]; z[d] = s.sc[R + q][D + d]; } K.push_back(k); S.push_back(z); } }
  else for (int q = 0; q < R; q++) { K.push_back(s.kv[q]); S.push_back(s.sc[q]); }
  vd v(D); for (int d = 0; d < D; d++) { double m = -INFINITY; for (auto& z : S) m = std::max(m, z[d]); double zz = 0, a = 0; for (size_t i = 0; i < K.size(); i++) { double e = std::exp(S[i][d] - m); zz += e; a += e * K[i][d]; } v[d] = a / zz; }
  if (c.overlap) { for (int q = 0; q < R; q++) { s.kv[q] = s.kv[R + q]; s.sc[q] = s.sc[R + q]; } }
  row = comp_post(v, c, p + 1 - R); return true;
}

// ---- attention for one query token: q[nh][512] (already roped), keys as a list of 512 vectors, sink per head. returns o[nh][512] with the inverse rope applied
inline void attn_one(const std::vector<vd>& q, const std::vector<const double*>& keys, const std::vector<float>& sink, double scale, double pos, const float* inv_freq, std::vector<vd>& o) {
  int nh = (int)q.size(); o.assign(nh, vd(512, 0.0));
  for (int h = 0; h < nh; h++) {
    vd s(keys.size()); double m = -INFINITY; for (size_t j = 0; j < keys.size(); j++) { double a = 0; for (int d = 0; d < 512; d++) a += q[h][d] * keys[j][d]; s[j] = a * scale; m = std::max(m, s[j]); }
    m = std::max(m, (double)sink[h]); double z = std::exp((double)sink[h] - m); vd acc(512, 0.0);
    for (size_t j = 0; j < keys.size(); j++) { double e = std::exp(s[j] - m); z += e; for (int d = 0; d < 512; d++) acc[d] += e * keys[j][d]; }
    for (int d = 0; d < 512; d++) o[h][d] = acc[d] / z;
    rope_pairs(&o[h][448], 32, pos, inv_freq, true);
  }
}
}  // namespace pref
