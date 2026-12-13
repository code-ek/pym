// pym_api.h - the C interface of pym-kernels (what Rust or any other host calls). All pointers are device pointers unless noted.
// All functions return 0 on success or a CUDA error code (cudaError_t) and launch asynchronously on `stream` (void* = cudaStream_t, 0 = default stream).
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

// layout shared with Rust (#[repr(C)]) and with the kernels
typedef struct PymMvC {
  const uint8_t* wbase; size_t wstride;
  const uint8_t* const* wptrs;
  const uint8_t* const* wptrs2;
  const int8_t* xq; const float* xd;
  long long xq_ms, xd_ms; int xdiv;
  float* y; long long y_ms;
  const float* rw; int rw_ts, rw_ms;
  float limit;
  int rows, K, nt;
} PymMvC;

typedef struct PymAttnC {
  const void* q; const void* kv_win; const void* kv_cmp; const int* pos; const int* cidx; int cidx_ld; int ncidx; int ratio, ncomp_max; int ring, win_base, window;
  const float* sink; float scale; int nh, nsplit; float* part_acc; float* part_ml;
} PymAttnC;

typedef struct PymDeviceInfo { char name[256]; int sm_major, sm_minor, sm_count; size_t total_mem; int mem_clock_khz, bus_width_bits; double peak_gbps; } PymDeviceInfo;

int  pym_abi_version(void);
int  pym_device_info(int dev, PymDeviceInfo* out);
int  pym_sm(void);                                                                      // 10*major+minor of the current device

// quantised matrix products. fmt = GGUF type id (see PymQ). epi: 0 none, 1 swiglu (needs wptrs2), 2 scale by routing weights. nt >= 1
int  pym_quant_act(const float* x, int8_t* q, float* d, int K, int nt, long long x_ts, void* stream);
int  pym_quant_act_masked(const float* x, int8_t* q, float* d, int K, int max_nt, const int* d_nrows, long long x_ts, void* stream);
int  pym_quant_act_ptrs(const float* x, int8_t* q, float* d, int K, int nt, const uint8_t* const* wptrs, long long x_ts, void* stream);
int  pym_quant_act_groups(const float* x, int8_t* q, float* d, int ng, int rpg, int nt, void* stream);
int  pym_signal_flag(unsigned* dev_flag, unsigned val, void* stream);
int  pym_mean4(const float* h, float* out, int D, int out_stride, int slot_off, int nt, void* stream);
int  pym_mv(int fmt, int epi, const PymMvC* p, int nmat, void* stream);
int  pym_mv_grouped(int fmt, int epi, const PymMvC* p, const int* u_off, const int* u_cnt, const int* u_toks, int nmat, void* stream);
int  pym_mvf(int wt, const uint8_t* wbase, size_t wstride, const uint8_t* const* wptrs, const float* x, long long x_ms, int xdiv, float* y, long long y_ms, int rows, int K, int nt, int nmat, void* stream);
int  pym_dequant(int fmt, const uint8_t* W, void* out, int rows, int K, int out_half, void* stream);
int  pym_gemm_f16(int fmt, const uint8_t* W, const float* X, float* Y, int rows, int K, int nt, void* stream);
int  pym_gemm_f16_swiglu(int fmt_g, const uint8_t* Wg, int fmt_u, const uint8_t* Wu, const float* X, float* Y_gu_scratch, float* Y_out, int inter, int K, int nt, float limit, void* stream);
int  pym_cublas_warmup(void);

// small ops
int  pym_rmsnorm(const float* x, const float* w, float* y, int8_t* q, float* d, int n, float eps, long long x_ts, long long y_ts, int nt, void* stream);
int  pym_embed(int fmt, const uint8_t* W, const int* ids, float* out, int D, int hc, int nt, void* stream);
int  pym_hc_mixes(const float* x, const float* fn, float* mixes, int D, int nmix, float eps, int nt, void* stream);
int  pym_hc_mixes_wt(const float* x, const void* fn, int fn_wt, float* mixes, int D, int nmix, float eps, int nt, void* stream);
int  pym_hc_pre(const float* x, const float* mixes, const float* hscale, const float* hbase, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                int D, float norm_eps, float hc_eps, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* stream);
int  pym_hc_mixes_pre(const float* x, const float* fn, float* mixes, const float* hscale, const float* hbase, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                      int D, int nmix, float norm_eps, float hc_eps, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* stream);
int  pym_hc_mixes_pre_wt(const float* x, const void* fn, int fn_wt, float* mixes, const float* hscale, const float* hbase, const float* nw, float* post, float* comb, float* xn, int8_t* q, float* dsc,
                         int D, int nmix, float norm_eps, float hc_eps, int iters, int mode, const float* pre_given, float* pre_out, int nt, void* stream);
int  pym_hc_post(const float* x, const float* res, const float* post, const float* comb, float* out, int D, int nt, void* stream);
int  pym_route_topk(const float* logits, const float* bias, const int* tid2eid, const int* ids, float scale, int E, int topk, int* eidx, float* ew,
                    const uint8_t* const* tg, const uint8_t* const* tu, const uint8_t* const* td, const uint8_t** og, const uint8_t** ou, const uint8_t** od, unsigned* miss, int nt, void* stream);
int  pym_moe_combine(const float* yslots, const uint8_t* const* og, const float* shared_out, const float* extra, float* out, int D, int ns, int nt, void* stream);
int  pym_moe_combine_dedup(const float* yslots, const int* hit_pos, const float* ew, const float* shared_out, const float* extra, float* out, int D, int ns, int nt, void* stream);
int  pym_dedup_hits(const int* eidx, const uint8_t* const* og, const uint8_t* const* ou, const uint8_t* const* od, const uint8_t** ug, const uint8_t** uu, const uint8_t** ud, int* u_off, int* u_cnt, int* u_toks, int* hit_pos, int* d_nhits, int tk, int topk, void* stream);
int  pym_tp2_reduce(const float* local_in, float* my_mapped, const float* peer_mapped, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* stream);
int  pym_tp2_reduce_hc_post(const float* local_in, float* my_mapped, const float* peer_mapped, const float* res, const float* post, const float* comb, float* out, float* fallback_sub_out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int D, int nt, void* stream);
int  pym_tp2_moe_reduce_hc_post(const float* yslots, const uint8_t* const* og, const float* shared_out, const float* extra, int ns, float* my_mapped, const float* peer_mapped, const float* res, const float* post, const float* comb, float* out, float* fallback_partial, float* fallback_sub_out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int D, int nt, void* stream);
int  pym_tp2_reduce_dma(const float* local_in, float* my_host, const float* peer_host, float* peer_tmp_dev, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* stream);
int  pym_tp2_reduce_dma_pipe(const float* local_in, float* my_host, const float* peer_host, float* peer_tmp_dev, float* out, unsigned* my_flag, const unsigned* peer_flag, unsigned seq, int n_floats, void* stream, void* copy_stream);
int  pym_topk(const float* sc, long long ld, const int* nvalid, int N, int k, int* oidx, float* oval, int out_ld, int rows, void* stream);
int  pym_sample(const int* cand_idx, const float* cand_val, int kc, float temperature, float top_p, unsigned long long seed, unsigned long long step, int* out_token, float* out_prob, int nseq, void* stream);
int  pym_pull(const void* src, void* dst, size_t bytes, int blocks, void* stream);

// attention path (FP16 KV rows)
int  pym_q_post(const float* q_raw, void* q_out, const int* pos, const double* inv_freq, int nh, int nt, void* stream);
int  pym_kv_post(const float* kv_raw, const float* nw, void* cache, const int* pos, const double* inv_freq, float eps, int ring, int base, int qat, int nt, void* stream);
int  pym_idx_q_post(const float* q_raw, void* q_out, const int* pos, const double* inv_freq, int nhi, int qat, int nt, void* stream);
int  pym_idx_k_post(const float* k_raw, const float* nw, const int* gpos, const double* inv_freq, void* keys, int row0, float eps, int qat, int n, void* stream);
int  pym_comp_prefill(const float* raw_kv, const float* raw_sc, const float* st_kv, const float* st_sc, const float* nw, const double* inv_freq, void* cache_rows, float* lat_out,
                      int R, int pos_base, float eps, int qat, int ngroups, void* stream);
int  pym_comp_state_save(const float* raw_kv, const float* raw_sc, float* st_kv, float* st_sc, int nt, int pos_base, void* stream);
int  pym_comp_decode(const float* kv_raw, const float* sc_raw, float* st_kv, float* st_sc, const float* nw, const double* inv_freq, void* cache_rows, float* lat_out,
                     const int* pos, int nt, int R, float eps, int qat, void* stream);
int  pym_idx_block_max(const float* scores, long long ld, const int* nvis, int Nc, float* bs, long long bld, int rows, void* stream);
int  pym_idx_pool_mask(float* scores, long long ld, const int* blk, const float* bval, int nb, int Nc, int rows, void* stream);
int  pym_fake_quant(int kind, const float* x, float* y, int rows, int width, void* stream);          // test hook: 0 fp8 b32, 1 fp4 e8m0 b32, 2 fp4 e4m3 b16
int  pym_idx_sort_pos(int* idx, int ld, int k, const int* nvis, int offset, int rows, void* stream);
int  pym_idx_scores(int NH, const void* q, const float* w, const void* keys, const int* ncomp, int Nc, float* scores, long long ld, int nt, void* stream);
int  pym_attn(const PymAttnC* a, int nt, void* stream);                                 // split kernel only
int  pym_attn_tc(const PymAttnC* a, int nt, void* stream);                              // sm_80+ FP16 Tensor Core split kernel (fallback to pym_attn)
int  pym_attn_merge(const float* part_acc, const float* part_ml, const float* sink, const int* pos, const double* inv_freq, float* out_f, int8_t* q8, float* d8, int nh, int nsplit, int hpg, int nt, void* stream);   // hpg = heads per group for the group major int8 layout, 0 = token major
int  pym_attn_merge_gm(const float* part_acc, const float* part_ml, const float* sink, const int* pos, const double* inv_freq, float* out_f, int8_t* q8, float* d8, int nh, int nsplit, int hpg, int nt, void* stream); // group-major out_f [group][token][hpg*512]

// Engram, drafter, window lists
int  pym_engram_hash(const long long* hist, int start, int T, int L, int N, int H, const long long* mult, const long long* primes, const long long* offsets, long long pad_id, long long* out, void* stream);
int  pym_engram_gate(float* h, const float* key, const float* value, const float* qw, const float* kw, const unsigned char* tmask, float* gate_out, int D, int hc, float eps, float clampv, int nt, void* stream);
int  pym_engram_gate_strided(float* h, const float* key, const float* value, long long kv_stride, const float* qw, const float* kw, const unsigned char* tmask, float* gate_out, int D, int hc, float eps, float clampv, int nt, void* stream);
int  pym_markov_bias(float* logits, const float* embed, const float* head, const int* prev, int V, int r, int n, void* stream);
int  pym_markov_argmax(const float* logits, const float* embed, const float* head, const int* prev_ptr, int V, int r, float* scratch_val, int* scratch_idx, int* out_tok, void* stream);
int  pym_markov_argmax_bf16(const float* logits, const uint16_t* embed, const uint16_t* head, const int* prev_ptr, int V, int r, float* scratch_val, int* scratch_idx, int* out_tok, void* stream);
int  pym_markov_argmax_bf16_partial(const float* logits, const uint16_t* embed, const uint16_t* head, const int* prev_ptr, int V, int r, int idx_offset, float* scratch_val, int* scratch_idx, float* out_val, int* out_idx, void* stream);
int  pym_markov_conf(const float* x, const float* embed, const float* w, const int* prev, float* out, int D, int r, int n, void* stream);
int  pym_dspark_rows(int sp, int win, int nblock, int* out, void* stream);
int  pym_window_idx(const int* p, int mode, int win, int T, int* out, void* stream);

// Breakthrough #3 (Roofline-Split Hybrid Prefill) & Breakthrough #1 (Cauchy-Schwarz Exact LM Head)
int  pym_gather_rows_f32(const float* src, const int* toks, float* dst, int K, int m, void* stream);
int  pym_swiglu_pair_f32(const float* gate, const float* up, float* out, int n, float limit, void* stream);
int  pym_scatter_add_weighted_f32(const float* src, const int* toks, const float* weights, float* dst, int D, int m, void* stream);
int  pym_add_inplace_f32(float* dst, const float* src, int n, void* stream);
int  pym_transpose_groups_f32(const float* src, float* dst, int ng, int rpg, int nt, void* stream);
int  pym_comp_snap_even(const float* comp_kv, const float* comp_sc, float* snap_kv, float* snap_sc, int start, int nt, int hd, int ring, void* stream);
int  pym_comp_compact_lat(const float* src, float* dst, int start, int nt, int ratio, int old_n, int hd, void* stream);
int  pym_combine_add3_f32(const float* a, const float* b, const float* c, float* out, int n, void* stream);
int  pym_cs_bounds_filter(const float* x_proj, const float* c_mat, const float* r_norm, float x_res_norm, int V, int R, float eps_margin, float* ub_buf, int* d_max_lb_int, int* out_idx, int* out_count, int max_out, void* stream);
int  pym_mv_gather_rows(int fmt, const uint8_t* W, const int8_t* xq, const float* xd, const int* row_idx, const int* d_nrows, int max_rows, float* out_vals, int total_rows, int K, void* stream);

// host memory helpers (call from the host, not the GPU)
int  pym_host_alloc_mapped(void** host_ptr, size_t bytes);                              // cudaHostAlloc portable+mapped
int  pym_host_register(void* ptr, size_t bytes);                                        // cudaHostRegister portable+mapped of an existing allocation
int  pym_host_unregister(void* ptr);
int  pym_host_free(void* ptr);
int  pym_host_device_ptr(void** dev_ptr, void* host_ptr);

// host utilities used by tests and loaders
void pym_repack_q8_0_soa(const uint8_t* nat, uint8_t* soa, int rows, int K);            // CPU: natural Q8_0 rows -> SoA layout
size_t pym_row_bytes_c(int fmt, int K);
#ifdef __cplusplus
}
#endif
