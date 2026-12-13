// pym_fixture_tests.cuh - tests of the V4.1 operators against the reference agent's fixtures (engine/reference/FIXTURES.md), included by pym_test.cu.
// Fixtures are packed by tools/pack_fixtures.py into <fixtures>/<scale>_<op>/<array>.bin + meta.txt. Reference outputs are float64 from the exact float32 inputs.
// Tolerances: quantisers must match exactly. Paths that store FP16 (q, kv rows, indexer keys) are compared with rel L2 about 1e-3 because FP16 holds 11 bits.
// Nothing here has run on a GPU yet. 
#pragma once
#include <sstream>
#include <fstream>

static std::string g_fix;
struct Fx {
  std::string dir; bool ok = false; std::map<std::string, double> p; std::map<std::string, std::string> dt; std::map<std::string, std::vector<long long>> shp;
  explicit Fx(const std::string& scale, const std::string& op) {
    dir = g_fix + "/" + scale + "_" + op; std::ifstream f(dir + "/meta.txt"); if (!f) return; ok = true; std::string line;
    while (std::getline(f, line)) { std::istringstream is(line); std::string k; is >> k;
      if (k == "P") { std::string n; double v; is >> n >> v; p[n] = v; }
      else if (k == "A") { std::string n, t; int nd; is >> n >> t >> nd; std::vector<long long> d(nd); for (auto& x : d) is >> x; dt[n] = t; shp[n] = d; } }
  }
  size_t count(const char* n) const { size_t c = 1; for (auto d : shp.at(n)) c *= (size_t)d; return c; }
  long long dim(const char* n, int i) const { return shp.at(n)[i]; }
  std::vector<double> d(const char* n) const {
    const std::string& t = dt.at(n); size_t c = count(n); std::vector<double> o(c); std::vector<uint8_t> raw = rdfile(dir + "/" + n + ".bin");
    for (size_t i = 0; i < c; i++) {
      if (t == "float64") { double v; memcpy(&v, &raw[i * 8], 8); o[i] = v; } else if (t == "float32") { float v; memcpy(&v, &raw[i * 4], 4); o[i] = v; }
      else if (t == "int64") { long long v; memcpy(&v, &raw[i * 8], 8); o[i] = (double)v; } else if (t == "int32") { int v; memcpy(&v, &raw[i * 4], 4); o[i] = v; }
      else if (t == "uint8") o[i] = raw[i]; else { fprintf(stderr, "fixture dtype %s not handled\n", t.c_str()); exit(2); }
    }
    return o;
  }
  std::vector<long long> ll(const char* n) const { size_t c = count(n); std::vector<long long> o(c); std::vector<uint8_t> raw = rdfile(dir + "/" + n + ".bin"); memcpy(o.data(), raw.data(), c * 8); return o; }   // exact int64 (doubles lose bits above 2^53)
  std::vector<float> f(const char* n) const { auto v = d(n); return std::vector<float>(v.begin(), v.end()); }
  std::vector<int> i(const char* n) const { auto v = d(n); std::vector<int> o(v.size()); for (size_t k = 0; k < v.size(); k++) o[k] = (int)v[k]; return o; }
};
static double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
  double num = 0, den = 0; for (size_t i = 0; i < ref.size(); i++) { if (!std::isfinite(ref[i])) continue; if (!std::isfinite(got[i])) return 1e30; double e = got[i] - ref[i]; num += e * e; den += ref[i] * ref[i]; }
  return std::sqrt(num / std::max(den, 1e-300));
}
static std::vector<double> dbl(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
static std::vector<double> dblh(const std::vector<__half>& v) { std::vector<double> o(v.size()); for (size_t i = 0; i < v.size(); i++) o[i] = __half2float(v[i]); return o; }
static std::vector<__half> toh(const std::vector<float>& v) { std::vector<__half> o(v.size()); for (size_t i = 0; i < v.size(); i++) o[i] = __float2half_rn(v[i]); return o; }
static void host_rope_tail(double* x, int dim, double pos, const std::vector<double>& inv, bool inverse) {
  for (int j = 0; j < 32; j++) { double a = pos * inv[j], c = std::cos(a), s = std::sin(a), x0 = x[dim - 64 + 2 * j], x1 = x[dim - 64 + 2 * j + 1];
    x[dim - 64 + 2 * j] = inverse ? x0 * c + x1 * s : x0 * c - x1 * s; x[dim - 64 + 2 * j + 1] = inverse ? x1 * c - x0 * s : x0 * s + x1 * c; }
}
static void host_rmsnorm(double* x, const float* w, int n, double eps) { double ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i]; double r = 1.0 / std::sqrt(ss / n + eps); for (int i = 0; i < n; i++) x[i] = x[i] * r * (w ? w[i] : 1.0); }
static std::string fxname(const char* t, const std::string& scale) { return std::string(t) + "_" + scale; }
static std::vector<double> yarn_table() { Fx f("geom", "rope_tables"); if (!f.ok) { fprintf(stderr, "fixtures missing in %s\n", g_fix.c_str()); exit(2); } return f.d("out_inv_freq_yarn"); }

// ---------------------------------------------------------------- the three QAT quantisers (exact match required)
static void fx_quant() {
  for (const char* sc : {"toy", "geom"}) {
    struct Q { const char* op; int kind; };
    for (Q q : {Q{"fp8_act_quant", 0}, Q{"fp4_quant_e8m0_b32", 1}, Q{"fp4_quant_e4m3_b16", 2}}) {
      std::string nm = fxname(q.op, sc); if (!want(nm)) continue; Fx f(sc, q.op); if (!f.ok) { skip(nm, "fixture missing"); continue; }
      auto x = f.f("in_x"); auto ref = f.d("out_dequant"); int w = (int)f.dim("in_x", 1), rows = (int)f.dim("in_x", 0); Dev<float> dx, dy(x.size()); dx.up(x);
      CK((cudaError_t)pym_fake_quant(q.kind, dx.p, dy.p, rows, w, 0)); sync(); auto y = dy.down(); int bad = 0; for (size_t i = 0; i < y.size(); i++) if ((double)y[i] != ref[i]) bad++;
      report(nm, bad == 0, bad, 0);
    }
  }
}
// ---------------------------------------------------------------- rotary on the last 64 of 512 dims, forward (q_post) and inverse (attention merge)
static void fx_rope() {
  std::string nm = "fx_rope_q_post_and_inverse_geom"; if (!want(nm)) return; Fx f("geom", "rope_apply"); if (!f.ok) { skip(nm, "fixture missing"); return; }
  auto inv = yarn_table(); auto x = f.f("in_x"); auto pos = f.i("in_positions"); auto fwd = f.d("out_fwd"); int T = (int)f.dim("in_x", 0), H = (int)f.dim("in_x", 1);
  Dev<float> dx; dx.up(x); Dev<__half> dq((size_t)T * H * 512); Dev<int> dpos; dpos.up(pos); Dev<double> dinv; dinv.up(inv);
  CK((cudaError_t)pym_q_post(dx.p, dq.p, dpos.p, dinv.p, H, T, 0)); sync(); double e = rel_l2(dblh(dq.down()), fwd); report("fx_rope_q_post_geom", e < 1e-3, e, 1e-3, "FP16 output");
  // inverse: feed the forward result as the single split partial (m = 0, l = 1, sink -> 0 weight), the merge must undo the rotation and return in_x
  std::vector<float> pa(fwd.begin(), fwd.end()); std::vector<float> ml((size_t)T * H * 2); for (size_t i = 0; i < ml.size(); i += 2) { ml[i] = 0.f; ml[i + 1] = 1.f; } std::vector<float> sink(H, -1e30f);
  Dev<float> dpa, dml, dsink, dout((size_t)T * H * 512); dpa.up(pa); dml.up(ml); dsink.up(sink);
  CK((cudaError_t)pym_attn_merge(dpa.p, dml.p, dsink.p, dpos.p, dinv.p, dout.p, nullptr, nullptr, H, 1, 0, T, 0)); sync(); e = rel_l2(dbl(dout.down()), dbl(x)); report("fx_rope_inverse_in_merge_geom", e < 1e-5, e, 1e-5);
}
// ---------------------------------------------------------------- window kv row and indexer q/k posts (host references written from DIFFERENCES.md, quantisers checked above)
static void fx_posts() {
  if (!want("fx_posts")) return; Lcg r(77); auto inv = yarn_table(); Dev<double> dinv; dinv.up(inv); const int nt = 3; std::vector<int> pos = {0, 300, 70001}; Dev<int> dpos; dpos.up(pos);
  std::vector<float> kv((size_t)nt * 512), nw(512), kr((size_t)nt * 128), nw2(128); for (auto& v : kv) v = r.nrm() * 3; for (auto& v : nw) v = 0.5f + r.uni(); for (auto& v : kr) v = r.nrm(); for (auto& v : nw2) v = 0.5f + r.uni();
  Dev<float> dkv, dnw, dkr, dnw2; dkv.up(kv); dnw.up(nw); dkr.up(kr); dnw2.up(nw2);
  // ring 0 and base = pos gives row 0, so every token writes its own single row buffer
  Dev<__half> c0(512), c1(512), c2(512); __half* cs[3] = {c0.p, c1.p, c2.p};
  for (int t = 0; t < nt; t++) { CK((cudaError_t)pym_kv_post(dkv.p + (size_t)t * 512, dnw.p, cs[t], dpos.p + t, dinv.p, 1e-20f, 0, pos[t], 0, 1, 0)); } sync();
  double e = 0; for (int t = 0; t < nt; t++) { std::vector<double> v(kv.begin() + (size_t)t * 512, kv.begin() + (size_t)(t + 1) * 512); host_rmsnorm(v.data(), nw.data(), 512, 1e-20); host_rope_tail(v.data(), 512, pos[t], inv, false);
    std::vector<__half> got(512); CK(cudaMemcpy(got.data(), cs[t], 1024, cudaMemcpyDeviceToHost)); e = std::max(e, rel_l2(dblh(got), v)); }
  report("fx_kv_post_norm_rope_fp32profile", e < 1e-3, e, 1e-3);
  // qat profile at position 0 (rope identity): must equal the fp8 b32 fake quantiser of the normed row
  { Dev<__half> c(512); int p0 = 0; Dev<int> dp0; dp0.up(std::vector<int>{p0}); CK((cudaError_t)pym_kv_post(dkv.p, dnw.p, c.p, dp0.p, dinv.p, 1e-20f, 0, 0, 1, 1, 0));
    std::vector<double> v(kv.begin(), kv.begin() + 512); host_rmsnorm(v.data(), nw.data(), 512, 1e-20); std::vector<float> vf(v.begin(), v.end()); Dev<float> dv, dq(512); dv.up(vf); CK((cudaError_t)pym_fake_quant(0, dv.p, dq.p, 1, 512, 0)); sync();
    auto a = dblh(c.down()); auto b = dq.down(); int bad = 0; for (int i = 0; i < 512; i++) if (std::fabs(a[i] - b[i]) > 1e-3 * std::fabs(b[i])) bad++; report("fx_kv_post_fp8_b32_all_512_dims", bad <= 2, bad, 2, "fp8 tie flips tolerated up to 2"); }
  // indexer key: rmsnorm(weight) + rope at the group position, FP16
  { Dev<__half> keys((size_t)nt * 128); CK((cudaError_t)pym_idx_k_post(dkr.p, dnw2.p, dpos.p, dinv.p, keys.p, 0, 1e-20f, 0, nt, 0)); sync(); auto got = dblh(keys.down()); double ek = 0;
    for (int t = 0; t < nt; t++) { std::vector<double> v(kr.begin() + (size_t)t * 128, kr.begin() + (size_t)(t + 1) * 128); host_rmsnorm(v.data(), nw2.data(), 128, 1e-20); host_rope_tail(v.data(), 128, pos[t], inv, false);
      std::vector<double> g(got.begin() + (size_t)t * 128, got.begin() + (size_t)(t + 1) * 128); ek = std::max(ek, rel_l2(g, v)); } report("fx_idx_k_post_norm_rope", ek < 1e-3, ek, 1e-3); }
  // indexer q at position 0 with qat: equals the fp4 e8m0 b32 fixture (checked exactly), no Hadamard in V4.1
  { Fx f("geom", "fp4_quant_e8m0_b32"); if (f.ok) { auto x = f.f("in_x"); auto ref = f.d("out_dequant"); int nh = (int)f.dim("in_x", 0); Dev<float> dx; dx.up(x); Dev<__half> dq((size_t)nh * 128); Dev<int> dp0; dp0.up(std::vector<int>{0});
      CK((cudaError_t)pym_idx_q_post(dx.p, dq.p, dp0.p, dinv.p, nh, 1, 1, 0)); sync(); auto got = dblh(dq.down()); int bad = 0, skipped = 0; for (size_t i = 0; i < got.size(); i++) { const double a = std::fabs(ref[i]); if (a != 0 && (a < 6.2e-5 || a > 65000)) { skipped++; continue; } if (got[i] != ref[i]) bad++; } report("fx_idx_q_post_fp4_matches_fixture", bad == 0, bad, 0, skipped ? "values outside the FP16 range skipped" : ""); } }
}
// ---------------------------------------------------------------- mHC (hyper connections) with the shifted pre
static void fx_hc() {
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_hc_mixes_sinkhorn", sc); if (!want(nm)) continue; Fx f(sc, "hc_mixes"); if (!f.ok) { skip(nm, "fixture missing"); continue; }
    auto x = f.f("in_x"); auto fn = f.f("w_fn"), hs = f.f("w_scale"), hb = f.f("w_base"); int nt = (int)f.dim("in_x", 0), D = (int)f.dim("in_x", 2);
    Dev<float> dx, dfn, dhs, dhb, dmix((size_t)nt * 24), dpost((size_t)nt * 4), dcomb((size_t)nt * 16), dpre((size_t)nt * 4); dx.up(x); dfn.up(fn); dhs.up(hs); dhb.up(hb);
    CK((cudaError_t)pym_hc_mixes(dx.p, dfn.p, dmix.p, D, 24, 1e-20f, nt, 0)); CK((cudaError_t)pym_hc_pre(dx.p, dmix.p, dhs.p, dhb.p, nullptr, dpost.p, dcomb.p, nullptr, nullptr, nullptr, D, 1e-20f, 1e-6f, 20, 0, nullptr, dpre.p, nt, 0)); sync();
    double e1 = rel_l2(dbl(dpre.down()), f.d("out_pre")), e2 = rel_l2(dbl(dpost.down()), f.d("out_post")), e3 = rel_l2(dbl(dcomb.down()), f.d("out_comb")); double e = std::max(e1, std::max(e2, e3));
    report(nm, e < 1e-4, e, 1e-4);
    std::string nm2 = fxname("fx_hc_collapse_with_given_pre_and_post", sc); Fx g(sc, "hc_pre_post"); if (!g.ok) { skip(nm2, "fixture missing"); continue; }
    auto gx = g.f("in_x"), gpre = g.f("in_pre"), gy = g.f("in_y"), gpo = g.f("in_post"), gcb = g.f("in_comb"); int T = (int)g.dim("in_x", 0), D2 = (int)g.dim("in_x", 2);
    Dev<float> ax, apre, ay, apo, acb, mix0((size_t)T * 24), xn((size_t)T * D2), po2((size_t)T * 4), cb2((size_t)T * 16), out((size_t)T * 4 * D2); ax.up(gx); apre.up(gpre); ay.up(gy); apo.up(gpo); acb.up(gcb);
    std::vector<float> hs1 = {1.f, 1.f, 1.f}, hb1(24, 0.f); Dev<float> dhs1, dhb1; dhs1.up(hs1); dhb1.up(hb1);
    CK((cudaError_t)pym_hc_pre(ax.p, mix0.p, dhs1.p, dhb1.p, nullptr, po2.p, cb2.p, xn.p, nullptr, nullptr, D2, 1e-20f, 1e-6f, 20, 0, apre.p, nullptr, T, 0));
    CK((cudaError_t)pym_hc_post(ay.p, ax.p, apo.p, acb.p, out.p, D2, T, 0)); sync();
    auto ref_pre = g.d("out_hc_pre"); for (int t = 0; t < T; t++) host_rmsnorm(&ref_pre[(size_t)t * D2], nullptr, D2, 1e-20);
    double ea = rel_l2(dbl(xn.down()), ref_pre), eb = rel_l2(dbl(out.down()), g.d("out_hc_post")); report(nm2, ea < 1e-5 && eb < 1e-5, std::max(ea, eb), 1e-5);
  }
}
// ---------------------------------------------------------------- router: sqrt(softplus), biased pick, unbiased weights, eps 1e-20, scale
static void fx_gate() {
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_moe_gate", sc); if (!want(nm)) continue; Fx f(sc, "moe_gate"); if (!f.ok) { skip(nm, "fixture missing"); continue; }
    auto lg = f.f("out_logits"), bias = f.f("w_bias"); auto ridx = f.i("out_idx"); auto rw = f.d("out_weights"); int T = (int)f.dim("out_logits", 0), E = (int)f.dim("out_logits", 1), K = (int)f.dim("out_idx", 1); float scale = (float)f.p["route_scale"];
    Dev<float> dl, db, dw((size_t)T * K); Dev<int> de((size_t)T * K); dl.up(lg); db.up(bias);
    CK((cudaError_t)pym_route_topk(dl.p, db.p, nullptr, nullptr, scale, E, K, de.p, dw.p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, 0)); sync();
    auto ei = de.down(); int bad = 0; for (size_t i = 0; i < ei.size(); i++) if (ei[i] != ridx[i]) bad++; double e = rel_l2(dbl(dw.down()), rw);
    report(nm, bad == 0 && e < 1e-5, bad + e, 1e-5, bad ? "expert ids differ" : "");
  }
}
// ---------------------------------------------------------------- sparse attention over an explicit slot list (geom: 64 heads x 512), sink, -1 slots, empty row
static void fx_sparse_attn() {
  std::string nm = "fx_sparse_attn_geom"; if (!want(nm)) return; Fx f("geom", "sparse_attn"); if (!f.ok) { skip(nm, "fixture missing"); return; }
  auto q = f.f("in_q"), kv = f.f("in_kv"), sink = f.f("w_sink"); auto idx = f.i("in_idx"); auto ref = f.d("out_o"); int T = (int)f.dim("in_q", 0), H = (int)f.dim("in_q", 1), N = (int)f.dim("in_kv", 0), J = (int)f.dim("in_idx", 1);
  const int nsplit = 2; Dev<__half> dq, dkv; dq.up(toh(q)); dkv.up(toh(kv)); Dev<int> dpos, dcidx; dpos.up(std::vector<int>(T, 0)); dcidx.up(idx); Dev<float> dsink, pa((size_t)T * H * nsplit * 512), pml((size_t)T * H * nsplit * 2), out((size_t)T * H * 512);
  Dev<double> dinv; dinv.up(std::vector<double>(32, 0.0)); dsink.up(sink);
  PymAttnC a; memset(&a, 0, sizeof a); a.q = dq.p; a.kv_win = dkv.p; a.kv_cmp = dkv.p; a.pos = dpos.p; a.cidx = dcidx.p; a.cidx_ld = J; a.ncidx = J; a.ratio = 1; a.ncomp_max = N; a.ring = 0; a.win_base = 0; a.window = 0;
  a.sink = dsink.p; a.scale = (float)f.p["scale"]; a.nh = H; a.nsplit = nsplit; a.part_acc = pa.p; a.part_ml = pml.p;
  CK((cudaError_t)pym_attn(&a, T, 0)); CK((cudaError_t)pym_attn_merge(pa.p, pml.p, dsink.p, dpos.p, dinv.p, out.p, nullptr, nullptr, H, nsplit, 0, T, 0)); sync();
  double e = rel_l2(dbl(out.down()), ref); report(nm, e < 3e-3, e, 3e-3, "q and kv rounded to FP16 (fixture tolerance 2e-5 is for FP32)");
}
// ---------------------------------------------------------------- compressor ratio 2 and 1, prefill, chunked prefill with a pending token, decode
static void fx_compress() {
  std::string nm = "fx_compress_geom"; if (!want(nm)) return; Fx f("geom", "compress_pool"); if (!f.ok) { skip(nm, "fixture missing"); return; }
  auto inv = yarn_table(); Dev<double> dinv; dinv.up(inv); Lcg r(5); std::vector<float> nw(512); for (auto& v : nw) v = 0.5f + r.uni(); Dev<float> dnw; dnw.up(nw);
  auto kv2 = f.f("in_kv_r2"), sc2 = f.f("in_score_r2"), kv1 = f.f("in_kv_r1"); auto lat2 = f.d("out_latent_r2"); int n2 = (int)f.dim("in_kv_r2", 0), n1 = (int)f.dim("in_kv_r1", 0), G = n2 / 2;
  // host truth: rmsnorm(pooled latent) then rope at the first token of the group
  std::vector<double> hl((size_t)G * 512), hr = hl; for (int g = 0; g < G; g++) { std::vector<double> v(lat2.begin() + (size_t)g * 512, lat2.begin() + (size_t)(g + 1) * 512); host_rmsnorm(v.data(), nw.data(), 512, 1e-20);
    for (int c = 0; c < 512; c++) hl[(size_t)g * 512 + c] = v[c]; host_rope_tail(v.data(), 512, 2.0 * g, inv, false); for (int c = 0; c < 512; c++) hr[(size_t)g * 512 + c] = v[c]; }
  Dev<float> dkv, dsc, dlat((size_t)G * 512), sk(512), ss(512); dkv.up(kv2); dsc.up(sc2); Dev<__half> rows((size_t)G * 512), rows2((size_t)G * 512), rows3((size_t)G * 512);
  CK((cudaError_t)pym_comp_prefill(dkv.p, dsc.p, nullptr, nullptr, dnw.p, dinv.p, rows.p, dlat.p, 2, 0, 1e-20f, 0, G, 0)); sync();
  double e1 = rel_l2(dbl(dlat.down()), hl), e2 = rel_l2(dblh(rows.down()), hr); report("fx_compress_r2_prefill_latent", e1 < 1e-5, e1, 1e-5); report("fx_compress_r2_prefill_rope_row_fp16", e2 < 2e-3, e2, 2e-3);
  // decode token by token must give the same bits as the prefill
  { std::vector<int> pos(n2); for (int i = 0; i < n2; i++) pos[i] = i; Dev<int> dp; dp.up(pos); CK((cudaError_t)pym_comp_decode(dkv.p, dsc.p, sk.p, ss.p, dnw.p, dinv.p, rows2.p, nullptr, dp.p, n2, 2, 1e-20f, 0, 0)); sync();
    auto a = rows.down(), b = rows2.down(); int bad = 0; for (size_t i = 0; i < a.size(); i++) if (__half2float(a[i]) != __half2float(b[i])) bad++; report("fx_compress_r2_decode_equals_prefill", bad == 0, bad, 0); }
  // chunked prefill: tokens 0..2 then 3..8 (second chunk starts on an odd position and pairs with the pending token 2)
  { Dev<float> sk2(512), ss2(512); CK((cudaError_t)pym_comp_prefill(dkv.p, dsc.p, nullptr, nullptr, dnw.p, dinv.p, rows3.p, nullptr, 2, 0, 1e-20f, 0, 1, 0)); CK((cudaError_t)pym_comp_state_save(dkv.p, dsc.p, sk2.p, ss2.p, 3, 0, 0));
    CK((cudaError_t)pym_comp_prefill(dkv.p + 3 * 512, dsc.p + 3 * 512, sk2.p, ss2.p, dnw.p, dinv.p, rows3.p, nullptr, 2, 3, 1e-20f, 0, 3, 0)); sync();
    auto a = rows.down(), b = rows3.down(); int bad = 0; for (size_t i = 0; i < a.size(); i++) if (__half2float(a[i]) != __half2float(b[i])) bad++; report("fx_compress_r2_chunked_with_pending_token", bad == 0, bad, 0); }
  // ratio 1: no pooling
  { Dev<float> d1; d1.up(kv1); Dev<float> dl1((size_t)n1 * 512); Dev<__half> rw((size_t)n1 * 512); CK((cudaError_t)pym_comp_prefill(d1.p, nullptr, nullptr, nullptr, dnw.p, dinv.p, rw.p, dl1.p, 1, 0, 1e-20f, 0, n1, 0)); sync();
    std::vector<double> h1((size_t)n1 * 512), h1r = h1; for (int g = 0; g < n1; g++) { std::vector<double> v(kv1.begin() + (size_t)g * 512, kv1.begin() + (size_t)(g + 1) * 512); host_rmsnorm(v.data(), nw.data(), 512, 1e-20);
      for (int c = 0; c < 512; c++) h1[(size_t)g * 512 + c] = v[c]; host_rope_tail(v.data(), 512, g, inv, false); for (int c = 0; c < 512; c++) h1r[(size_t)g * 512 + c] = v[c]; }
    double a = rel_l2(dbl(dl1.down()), h1), b = rel_l2(dblh(rw.down()), h1r); report("fx_compress_r1_latent", a < 1e-5, a, 1e-5); report("fx_compress_r1_rope_row_fp16", b < 2e-3, b, 2e-3); }
  // qat profile sanity: fp4 b16 e4m3 storage stays close to the clean row
  { Dev<__half> rq((size_t)G * 512); CK((cudaError_t)pym_comp_prefill(dkv.p, dsc.p, nullptr, nullptr, dnw.p, dinv.p, rq.p, nullptr, 2, 0, 1e-20f, 1, G, 0)); sync(); double e = rel_l2(dblh(rq.down()), hr);
    report("fx_compress_r2_qat_fp4_b16_close_to_clean", e < 0.25 && e > 0.0, e, 0.25, "fp4 has about 12 percent relative error by design"); }
}
// ---------------------------------------------------------------- indexer: scores, candidate pool, top-k sorted by position with offset
static void fx_indexer() {
  std::string nm = "fx_indexer_geom"; if (!want(nm)) return; Fx f("geom", "indexer_topk"); if (!f.ok) { skip(nm, "fixture missing"); return; }
  auto q = f.f("in_q"), k = f.f("in_k"), w = f.f("in_w"); auto clen = f.i("in_compress_len"); auto rs = f.d("out_scores"); auto rm = f.d("out_candidate_mask"); auto rfull = f.i("out_idx_full"), rcand = f.i("out_idx_candidates");
  int T = (int)f.dim("in_q", 0), NH = (int)f.dim("in_q", 1), N = (int)f.dim("in_k", 0), K = (int)f.p["topk"], CB = (int)f.p["candidate_blocks"], off = (int)f.p["offset"]; const int ld = 64;
  Dev<__half> dq, dk; dq.up(toh(q)); dk.up(toh(k)); Dev<float> dw, dsc((size_t)T * ld); Dev<int> dn; dw.up(w); dn.up(clen);
  CK((cudaError_t)pym_idx_scores(NH, dq.p, dw.p, dk.p, dn.p, N, dsc.p, ld, T, 0)); sync(); auto sc = dsc.down(); std::vector<double> sg, sr; int visbad = 0;
  for (int t = 0; t < T; t++) for (int n = 0; n < N; n++) { float v = sc[(size_t)t * ld + n]; if (rs[(size_t)t * N + n] <= -1e29) { if (!(v == -INFINITY)) visbad++; } else { sg.push_back(v); sr.push_back(rs[(size_t)t * N + n]); } }
  double e = rel_l2(sg, sr); report("fx_indexer_scores_fp16_mma", e < 3e-3 && visbad == 0, e, 3e-3, "q,k rounded to FP16");
  // full selection
  Dev<int> di((size_t)T * K); Dev<float> dv((size_t)T * K); CK((cudaError_t)pym_topk(dsc.p, ld, dn.p, N, K, di.p, dv.p, K, T, 0)); CK((cudaError_t)pym_idx_sort_pos(di.p, K, K, dn.p, off, T, 0)); sync();
  auto got = di.down(); int bad = 0; for (size_t i = 0; i < got.size(); i++) if (got[i] != rfull[i]) bad++; report("fx_indexer_topk_sorted_offset_unreachable_minus1", bad <= 2, bad, 2, "FP16 scores may flip near equal neighbours");
  // candidate pool: block max with pin, best CB blocks, mask, then top-k
  { const int nblk = (N + 7) / 8; Dev<float> bs((size_t)T * nblk); Dev<int> bi((size_t)T * CB); Dev<float> bv((size_t)T * CB); CK((cudaError_t)pym_idx_block_max(dsc.p, ld, dn.p, N, bs.p, nblk, T, 0));
    CK((cudaError_t)pym_topk(bs.p, nblk, nullptr, nblk, CB, bi.p, bv.p, CB, T, 0)); CK((cudaError_t)pym_idx_pool_mask(dsc.p, ld, bi.p, bv.p, CB, N, T, 0));
    CK((cudaError_t)pym_topk(dsc.p, ld, dn.p, N, K, di.p, dv.p, K, T, 0)); CK((cudaError_t)pym_idx_sort_pos(di.p, K, K, dn.p, off, T, 0)); sync(); auto g2 = di.down(); auto m = dsc.down(); int mb = 0, ib = 0;
    for (int t = 0; t < T; t++) for (int n = 0; n < N; n++) { bool kept = m[(size_t)t * ld + n] > -INFINITY; bool refk = rm[(size_t)t * N + n] != 0; if (n < clen[t] && kept != refk) mb++; }
    for (size_t i = 0; i < g2.size(); i++) if (g2[i] != rcand[i]) ib++;
    report("fx_indexer_candidate_mask", mb <= 2, mb, 2, "reachable positions only"); report("fx_indexer_topk_in_candidates", ib <= 2, ib, 2); }
}
// synthetic pool test at a size the fixture does not reach: 5000 positions, blocks of 8, best 100 blocks, pinned newest block, top 64 sorted by position
static void fx_pool_synthetic() {
  if (!want("fx_pool_synthetic")) return; const int T = 3, N = 5000, B = 100, K = 64, off = 7, ld = 5000, nblk = (N + 7) / 8; Lcg r(9); std::vector<float> sc((size_t)T * ld); std::vector<int> nv = {5000, 3000, 17};
  for (auto& v : sc) v = r.nrm() + 1e-4f * (r.u() & 1023);
  Dev<float> dsc; dsc.up(sc); Dev<int> dn; dn.up(nv); Dev<float> bs((size_t)T * nblk), bv((size_t)T * B), kv((size_t)T * K); Dev<int> bi((size_t)T * B), ki((size_t)T * K);
  CK((cudaError_t)pym_idx_block_max(dsc.p, ld, dn.p, N, bs.p, nblk, T, 0)); CK((cudaError_t)pym_topk(bs.p, nblk, nullptr, nblk, B, bi.p, bv.p, B, T, 0)); CK((cudaError_t)pym_idx_pool_mask(dsc.p, ld, bi.p, bv.p, B, N, T, 0));
  CK((cudaError_t)pym_topk(dsc.p, ld, dn.p, N, K, ki.p, kv.p, K, T, 0)); CK((cudaError_t)pym_idx_sort_pos(ki.p, K, K, dn.p, off, T, 0)); sync(); auto got = ki.down(); int bad = 0;
  for (int t = 0; t < T; t++) {
    std::vector<double> b(nblk, -INFINITY); for (int j = 0; j < nblk; j++) { double m = -INFINITY; for (int i = 0; i < 8; i++) { int n = j * 8 + i; if (n < N && n < nv[t]) m = std::max(m, (double)sc[(size_t)t * ld + n]); } b[j] = (j * 8 < nv[t]) ? m : -INFINITY; }
    if (nv[t] > 0) b[(nv[t] - 1) / 8] = INFINITY; std::vector<int> ord(nblk); for (int j = 0; j < nblk; j++) ord[j] = j; std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return b[x] > b[y]; });
    std::vector<char> keep(nblk, 0); for (int j = 0; j < std::min(B, nblk); j++) if (b[ord[j]] > -INFINITY) keep[ord[j]] = 1;
    std::vector<int> pos; for (int n = 0; n < nv[t]; n++) if (keep[n / 8]) pos.push_back(n); std::stable_sort(pos.begin(), pos.end(), [&](int x, int y) { return sc[(size_t)t * ld + x] > sc[(size_t)t * ld + y]; });
    std::vector<int> top(pos.begin(), pos.begin() + std::min((size_t)K, pos.size())); std::sort(top.begin(), top.end()); std::vector<int> exp(K, -1); for (size_t i = 0; i < top.size(); i++) exp[i] = top[i] + off;
    for (int i = 0; i < K; i++) if (got[(size_t)t * K + i] != exp[i]) bad++;
  }
  report("fx_pool_synthetic_5000_positions", bad == 0, bad, 0, "rows with 17 and 3000 reachable positions included");
}

// ---------------------------------------------------------------- Engram: hash ids (exact), gate and add
static std::vector<long long> to_ll(const std::vector<double>& v) { std::vector<long long> o(v.size()); for (size_t i = 0; i < v.size(); i++) o[i] = (long long)v[i]; return o; }
static void fx_engram() {
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_engram_hash", sc); if (!want(nm)) continue; Fx lay(sc, "engram_layout"), hs(sc, "engram_hash"); if (!lay.ok || !hs.ok) { skip(nm, "fixture missing"); continue; }
    auto primes = lay.ll("out_primes"), offs = lay.ll("out_offsets"), mult = lay.ll("out_multipliers"), ids = hs.ll("in_compressed_ids"), ref = hs.ll("out_hash_ids");
    int L = (int)lay.dim("out_primes", 0), N = (int)lay.dim("out_primes", 1) + 1, H = (int)lay.dim("out_primes", 2), T = (int)ids.size(), C = (N - 1) * H; long long pad = (long long)hs.p["pad_id"];
    Dev<long long> dh, dp, dof, dm, out((size_t)T * L * C); dh.up(ids); dp.up(primes); dof.up(offs); dm.up(mult);
    CK((cudaError_t)pym_engram_hash(dh.p, 0, T, L, N, H, dm.p, dp.p, dof.p, pad, out.p, 0)); sync(); auto got = out.down(); int bad = 0; for (size_t i = 0; i < got.size(); i++) if (got[i] != ref[i]) bad++;
    report(nm, bad == 0, bad, 0);
    // decode style: only the last 5 tokens, history before them already in the array
    Dev<long long> out2((size_t)5 * L * C); CK((cudaError_t)pym_engram_hash(dh.p, T - 5, 5, L, N, H, dm.p, dp.p, dof.p, pad, out2.p, 0)); sync(); auto g2 = out2.down(); int bad2 = 0;
    for (size_t i = 0; i < g2.size(); i++) if (g2[i] != ref[(size_t)(T - 5) * L * C + i]) bad2++; report(fxname("fx_engram_hash_tail_chunk", sc), bad2 == 0, bad2, 0);
  }
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_engram_gate_add", sc); if (!want(nm)) continue; Fx f(sc, "engram_gate_add"); if (!f.ok) { skip(nm, "fixture missing"); continue; }
    auto h = f.f("in_h"), key = f.f("in_key"), val = f.f("in_value"), qw = f.f("w_q_weight"), kw = f.f("w_k_weight"); int T = (int)f.dim("in_h", 0), hc = (int)f.dim("in_h", 1), D = (int)f.dim("in_h", 2);
    Dev<float> dh, dk, dv, dq, dkw, dg((size_t)T * hc); dh.up(h); dk.up(key); dv.up(val); dq.up(qw); dkw.up(kw);
    CK((cudaError_t)pym_engram_gate(dh.p, dk.p, dv.p, dq.p, dkw.p, nullptr, dg.p, D, hc, 1e-20f, 1e-6f, T, 0)); sync();
    double e1 = rel_l2(dbl(dh.down()), f.d("out_h")), e2 = rel_l2(dbl(dg.down()), f.d("out_gate")); report(nm, e1 < 1e-5 && e2 < 1e-5, std::max(e1, e2), 1e-5);
  }
}
// ---------------------------------------------------------------- DSpark drafter helpers and window index lists (exact)
static void fx_drafter_windows() {
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_dspark_markov_conf", sc); if (want(nm)) { Fx f(sc, "dspark_markov_conf"); if (!f.ok) skip(nm, "fixture missing"); else {
      auto lg = f.f("in_logits"), me = f.f("w_markov_embed"), mh = f.f("w_markov_head"), x = f.f("in_x"), cw = f.f("w_conf"); auto prev = f.i("in_prev"); int B = (int)f.dim("in_logits", 0), V = (int)f.dim("in_logits", 1), r = (int)f.dim("w_markov_embed", 1), D = (int)f.dim("in_x", 1);
      Dev<float> dl, dme, dmh, dx, dcw, dc(B); Dev<int> dp; dl.up(lg); dme.up(me); dmh.up(mh); dx.up(x); dcw.up(cw); dp.up(prev);
      CK((cudaError_t)pym_markov_bias(dl.p, dme.p, dmh.p, dp.p, V, r, B, 0)); CK((cudaError_t)pym_markov_conf(dx.p, dme.p, dcw.p, dp.p, dc.p, D, r, B, 0)); sync();
      double e1 = rel_l2(dbl(dl.down()), f.d("out_logits")), e2 = rel_l2(dbl(dc.down()), f.d("out_conf")); report(nm, e1 < 1e-5 && e2 < 1e-5, std::max(e1, e2), 1e-5); } }
    Fx w(sc, "window_idxs"); std::string nmw = fxname("fx_window_idxs", sc); if (want(nmw)) { if (!w.ok) skip(nmw, "fixture missing"); else {
      const int win = (int)w.p["window"]; int bad = 0, n = 0; Dev<int> dummy(8);
      for (auto& kv : w.shp) { const std::string& a = kv.first; auto ref = w.i(a.c_str()); const int rows = (int)kv.second[0], wd = (int)kv.second[1]; Dev<int> out((size_t)rows * wd); n++;
        if (a.rfind("out_ring_prefill_T", 0) == 0) { int T = atoi(a.c_str() + 18); CK((cudaError_t)pym_window_idx(dummy.p, 1, win, T, out.p, 0)); }
        else if (a.rfind("out_ring_decode_pos", 0) == 0) { int sp = atoi(a.c_str() + 19); Dev<int> dp; dp.up(std::vector<int>{sp}); CK((cudaError_t)pym_window_idx(dp.p, 2, win, 1, out.p, 0)); sync(); }
        else { std::vector<int> p(rows); for (int i = 0; i < rows; i++) p[i] = i; Dev<int> dp; dp.up(p); CK((cudaError_t)pym_window_idx(dp.p, 0, win, rows, out.p, 0)); sync(); }
        sync(); auto got = out.down(); for (size_t i = 0; i < got.size(); i++) if (got[i] != ref[i]) bad++; }
      report(nmw, bad == 0 && n > 0, bad, 0); } }
    Fx d(sc, "dspark_block_idxs"); std::string nmd = fxname("fx_dspark_block_rows", sc); if (want(nmd)) { if (!d.ok || !w.ok) skip(nmd, "fixture missing"); else {
      const int win = (int)w.p["window"]; int bad = 0;
      for (auto& kv : d.shp) { auto ref = d.i(kv.first.c_str()); int sp = atoi(kv.first.c_str() + 12); int nmain = std::min(sp + 1, win), nb = (int)ref.size() - nmain; Dev<int> out(ref.size());
        CK((cudaError_t)pym_dspark_rows(sp, win, nb, out.p, 0)); sync(); auto got = out.down(); for (size_t i = 0; i < got.size(); i++) if (got[i] != ref[i]) bad++; }
      report(nmd, bad == 0, bad, 0); } }
  }
}
// ---------------------------------------------------------------- grouped output projection (block diagonal wo_a): float weights through the group pointer-free matvec, then the group major int8 layout of the merge
static void fx_grouped_o() {
  for (const char* sc : {"toy", "geom"}) {
    std::string nm = fxname("fx_grouped_o_proj", sc); if (!want(nm)) continue; Fx f(sc, "grouped_o_proj"); if (!f.ok) { skip(nm, "fixture missing"); continue; }
    auto o = f.f("in_o"), w = f.f("w_wo_a"); int T = (int)f.dim("in_o", 0), H = (int)f.dim("in_o", 1), d = (int)f.dim("in_o", 2), G = (int)f.p["groups"], ol = (int)f.p["o_lora"], K = H * d / G;
    Dev<float> dx, dw, dy((size_t)T * G * ol); dx.up(o); dw.up(w);
    for (int t = 0; t < T; t++) CK((cudaError_t)pym_mvf(PQ_F32, (const uint8_t*)dw.p, (size_t)ol * K * 4, nullptr, dx.p + (size_t)t * H * d, K, 1, dy.p + (size_t)t * G * ol, ol, ol, K, 1, G, 0)); sync();
    double e = rel_l2(dbl(dy.down()), f.d("out_y")); report(nm, e < 1e-5, e, 1e-5);
  }
  std::string nm = "fx_merge_group_major_int8_layout"; if (!want(nm)) return; Fx f("geom", "grouped_o_proj"); if (!f.ok) { skip(nm, "fixture missing"); return; }
  auto o = f.f("in_o"); int T = (int)f.dim("in_o", 0), H = (int)f.dim("in_o", 1), hpg = H / 8; std::vector<float> ml((size_t)T * H * 2); for (size_t i = 0; i < ml.size(); i += 2) { ml[i] = 0.f; ml[i + 1] = 1.f; } std::vector<float> sink(H, -1e30f);
  Dev<float> pa, pml, dsink, d1((size_t)T * H * 16), d2((size_t)T * H * 16); pa.up(o); pml.up(ml); dsink.up(sink); Dev<int8_t> q1((size_t)T * H * 512), q2((size_t)T * H * 512); Dev<int> dpos; dpos.up(std::vector<int>(T, 0)); Dev<double> dinv; dinv.up(std::vector<double>(32, 0.0));
  CK((cudaError_t)pym_attn_merge(pa.p, pml.p, dsink.p, dpos.p, dinv.p, nullptr, q1.p, d1.p, H, 1, 0, T, 0)); CK((cudaError_t)pym_attn_merge(pa.p, pml.p, dsink.p, dpos.p, dinv.p, nullptr, q2.p, d2.p, H, 1, hpg, T, 0)); sync();
  auto a = q1.down(), b = q2.down(); auto sa = d1.down(), sb = d2.down(); int bad = 0;
  for (int t = 0; t < T; t++) for (int h = 0; h < H; h++) { int g = h / hpg, hl = h % hpg; for (int i = 0; i < 512; i++) if (a[((size_t)t * H + h) * 512 + i] != b[(((size_t)g * T + t) * hpg + hl) * 512 + i]) bad++;
    for (int i = 0; i < 16; i++) if (sa[((size_t)t * H + h) * 16 + i] != sb[(((size_t)g * T + t) * hpg + hl) * 16 + i]) bad++; }
  report(nm, bad == 0, bad, 0);
}
static void run_fixture_tests() { fx_quant(); fx_rope(); fx_posts(); fx_hc(); fx_gate(); fx_sparse_attn(); fx_compress(); fx_indexer(); fx_pool_synthetic(); fx_engram(); fx_drafter_windows(); fx_grouped_o(); }
