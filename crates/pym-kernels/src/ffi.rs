//! Raw C interface of cuda/pym_api.cu (see cuda/pym_api.h for the contract). Only compiled with the `cuda` feature.
//! All pointers are device pointers unless the name says host. `stream` is a cudaStream_t (null = default stream).
#![allow(non_camel_case_types, clippy::too_many_arguments)]
use std::os::raw::{c_char, c_int, c_longlong, c_uint, c_ulonglong, c_void};

pub type stream_t = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PymMv {
    pub wbase: *const u8,
    pub wstride: usize,
    pub wptrs: *const *const u8,
    pub wptrs2: *const *const u8,
    pub xq: *const i8,
    pub xd: *const f32,
    pub xq_ms: c_longlong,
    pub xd_ms: c_longlong,
    pub xdiv: c_int,
    pub y: *mut f32,
    pub y_ms: c_longlong,
    pub rw: *const f32,
    pub rw_ts: c_int,
    pub rw_ms: c_int,
    pub limit: f32,
    pub rows: c_int,
    pub k: c_int,
    pub nt: c_int,
}
impl Default for PymMv {
    fn default() -> Self {
        // all zero, except xdiv which defaults to "one shared activation block"
        let mut z: PymMv = unsafe { std::mem::zeroed() };
        z.xdiv = 1 << 30;
        z
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PymAttn {
    pub q: *const c_void,
    pub kv_win: *const c_void,
    pub kv_cmp: *const c_void,
    pub pos: *const c_int,
    pub cidx: *const c_int,
    pub cidx_ld: c_int,
    pub ncidx: c_int,
    pub ratio: c_int,
    pub ncomp_max: c_int,
    pub ring: c_int,
    pub win_base: c_int,
    pub window: c_int,
    pub sink: *const f32,
    pub scale: f32,
    pub nh: c_int,
    pub nsplit: c_int,
    pub part_acc: *mut f32,
    pub part_ml: *mut f32,
}

#[repr(C)]
pub struct PymDeviceInfo {
    pub name: [c_char; 256],
    pub sm_major: c_int,
    pub sm_minor: c_int,
    pub sm_count: c_int,
    pub total_mem: usize,
    pub mem_clock_khz: c_int,
    pub bus_width_bits: c_int,
    pub peak_gbps: f64,
}

extern "C" {
    pub fn pym_abi_version() -> c_int;
    pub fn pym_device_info(dev: c_int, out: *mut PymDeviceInfo) -> c_int;
    pub fn pym_sm() -> c_int;
    pub fn pym_quant_act(x: *const f32, q: *mut i8, d: *mut f32, k: c_int, nt: c_int, x_ts: c_longlong, s: stream_t) -> c_int;
    pub fn pym_quant_act_masked(x: *const f32, q: *mut i8, d: *mut f32, k: c_int, max_nt: c_int, d_nrows: *const c_int, x_ts: c_longlong, s: stream_t) -> c_int;
    pub fn pym_quant_act_ptrs(x: *const f32, q: *mut i8, d: *mut f32, k: c_int, nt: c_int, wptrs: *const *const u8, x_ts: c_longlong, s: stream_t) -> c_int;
    pub fn pym_quant_act_groups(x: *const f32, q: *mut i8, d: *mut f32, ng: c_int, rpg: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_signal_flag(dev_flag: *mut c_uint, val: c_uint, s: stream_t) -> c_int;
    pub fn pym_mean4(h: *const f32, out: *mut f32, d: c_int, out_stride: c_int, slot_off: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_mv(fmt: c_int, epi: c_int, p: *const PymMv, nmat: c_int, s: stream_t) -> c_int;
    pub fn pym_mv_grouped(fmt: c_int, epi: c_int, p: *const PymMv, u_off: *const c_int, u_cnt: *const c_int, u_toks: *const c_int, nmat: c_int, s: stream_t) -> c_int;
    pub fn pym_mvf(wt: c_int, wbase: *const u8, wstride: usize, wptrs: *const *const u8, x: *const f32, x_ms: c_longlong, xdiv: c_int, y: *mut f32, y_ms: c_longlong, rows: c_int, k: c_int, nt: c_int, nmat: c_int, s: stream_t) -> c_int;
    pub fn pym_dequant(fmt: c_int, w: *const u8, out: *mut c_void, rows: c_int, k: c_int, out_half: c_int, s: stream_t) -> c_int;
    pub fn pym_gemm_f16(fmt: c_int, w: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_gemm_f16_swiglu(
        fmt_g: c_int,
        wg: *const u8,
        fmt_u: c_int,
        wu: *const u8,
        x: *const f32,
        y_gu_scratch: *mut f32,
        y_out: *mut f32,
        inter: c_int,
        k: c_int,
        nt: c_int,
        limit: f32,
        s: stream_t,
    ) -> c_int;
    pub fn pym_cublas_warmup() -> c_int;
    pub fn pym_rmsnorm(x: *const f32, w: *const f32, y: *mut f32, q: *mut i8, d: *mut f32, n: c_int, eps: f32, x_ts: c_longlong, y_ts: c_longlong, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_embed(fmt: c_int, w: *const u8, ids: *const c_int, out: *mut f32, d: c_int, hc: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_mixes(x: *const f32, f: *const f32, mixes: *mut f32, d: c_int, nmix: c_int, eps: f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_mixes_wt(x: *const f32, f: *const c_void, fn_wt: c_int, mixes: *mut f32, d: c_int, nmix: c_int, eps: f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_pre(x: *const f32, mixes: *const f32, hscale: *const f32, hbase: *const f32, nw: *const f32, post: *mut f32, comb: *mut f32, xn: *mut f32, q: *mut i8, dsc: *mut f32, d: c_int, norm_eps: f32, hc_eps: f32, iters: c_int, mode: c_int, pre_given: *const f32, pre_out: *mut f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_mixes_pre(x: *const f32, f: *const f32, mixes: *mut f32, hscale: *const f32, hbase: *const f32, nw: *const f32, post: *mut f32, comb: *mut f32, xn: *mut f32, q: *mut i8, dsc: *mut f32, d: c_int, nmix: c_int, norm_eps: f32, hc_eps: f32, iters: c_int, mode: c_int, pre_given: *const f32, pre_out: *mut f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_mixes_pre_wt(x: *const f32, f: *const c_void, fn_wt: c_int, mixes: *mut f32, hscale: *const f32, hbase: *const f32, nw: *const f32, post: *mut f32, comb: *mut f32, xn: *mut f32, q: *mut i8, dsc: *mut f32, d: c_int, nmix: c_int, norm_eps: f32, hc_eps: f32, iters: c_int, mode: c_int, pre_given: *const f32, pre_out: *mut f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_hc_post(x: *const f32, res: *const f32, post: *const f32, comb: *const f32, out: *mut f32, d: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_route_topk(logits: *const f32, bias: *const f32, tid2eid: *const c_int, ids: *const c_int, scale: f32, e: c_int, topk: c_int, eidx: *mut c_int, ew: *mut f32, tg: *const *const u8, tu: *const *const u8, td: *const *const u8, og: *mut *const u8, ou: *mut *const u8, od: *mut *const u8, miss: *mut c_uint, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_moe_combine(ys: *const f32, og: *const *const u8, shared_out: *const f32, extra: *const f32, out: *mut f32, d: c_int, ns: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_moe_combine_dedup(ys: *const f32, hit_pos: *const c_int, ew: *const f32, shared_out: *const f32, extra: *const f32, out: *mut f32, d: c_int, ns: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_dedup_hits(eidx: *const c_int, og: *const *const u8, ou: *const *const u8, od: *const *const u8, ug: *mut *const u8, uu: *mut *const u8, ud: *mut *const u8, u_off: *mut c_int, u_cnt: *mut c_int, u_toks: *mut c_int, hit_pos: *mut c_int, d_nhits: *mut c_int, tk: c_int, topk: c_int, s: stream_t) -> c_int;
    pub fn pym_tp2_reduce(local_in: *const f32, my_mapped: *mut f32, peer_mapped: *const f32, out: *mut f32, my_flag: *mut c_uint, peer_flag: *const c_uint, seq: c_uint, n_floats: c_int, s: stream_t) -> c_int;
    pub fn pym_tp2_reduce_hc_post(local_in: *const f32, my_mapped: *mut f32, peer_mapped: *const f32, res: *const f32, post: *const f32, comb: *const f32, out: *mut f32, fallback_sub_out: *mut f32, my_flag: *mut c_uint, peer_flag: *const c_uint, seq: c_uint, d: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_tp2_moe_reduce_hc_post(yslots: *const f32, og: *const *const u8, shared_out: *const f32, extra: *const f32, ns: c_int, my_mapped: *mut f32, peer_mapped: *const f32, res: *const f32, post: *const f32, comb: *const f32, out: *mut f32, fallback_partial: *mut f32, fallback_sub_out: *mut f32, my_flag: *mut c_uint, peer_flag: *const c_uint, seq: c_uint, d: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_tp2_reduce_dma(local_in: *const f32, my_host: *mut f32, peer_host: *const f32, peer_tmp_dev: *mut f32, out: *mut f32, my_flag: *mut c_uint, peer_flag: *const c_uint, seq: c_uint, n_floats: c_int, s: stream_t) -> c_int;
    pub fn pym_tp2_reduce_dma_pipe(local_in: *const f32, my_host: *mut f32, peer_host: *const f32, peer_tmp_dev: *mut f32, out: *mut f32, my_flag: *mut c_uint, peer_flag: *const c_uint, seq: c_uint, n_floats: c_int, s: stream_t, copy_s: stream_t) -> c_int;
    pub fn pym_topk(sc: *const f32, ld: c_longlong, nvalid: *const c_int, n: c_int, k: c_int, oidx: *mut c_int, oval: *mut f32, out_ld: c_int, rows: c_int, s: stream_t) -> c_int;
    pub fn pym_sample(cand_idx: *const c_int, cand_val: *const f32, kc: c_int, temperature: f32, top_p: f32, seed: c_ulonglong, step: c_ulonglong, out_token: *mut c_int, out_prob: *mut f32, nseq: c_int, s: stream_t) -> c_int;
    pub fn pym_pull(src: *const c_void, dst: *mut c_void, bytes: usize, blocks: c_int, s: stream_t) -> c_int;
    pub fn pym_q_post(q_raw: *const f32, q_out: *mut c_void, pos: *const c_int, inv_freq: *const f64, nh: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_kv_post(kv_raw: *const f32, nw: *const f32, cache: *mut c_void, pos: *const c_int, inv_freq: *const f64, eps: f32, ring: c_int, base: c_int, qat: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_idx_q_post(q_raw: *const f32, q_out: *mut c_void, pos: *const c_int, inv_freq: *const f64, nhi: c_int, qat: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_idx_k_post(k_raw: *const f32, nw: *const f32, gpos: *const c_int, inv_freq: *const f64, keys: *mut c_void, row0: c_int, eps: f32, qat: c_int, n: c_int, s: stream_t) -> c_int;
    pub fn pym_comp_prefill(raw_kv: *const f32, raw_sc: *const f32, st_kv: *const f32, st_sc: *const f32, nw: *const f32, inv_freq: *const f64, cache_rows: *mut c_void, lat_out: *mut f32, r: c_int, pos_base: c_int, eps: f32, qat: c_int, ngroups: c_int, s: stream_t) -> c_int;
    pub fn pym_comp_state_save(raw_kv: *const f32, raw_sc: *const f32, st_kv: *mut f32, st_sc: *mut f32, nt: c_int, pos_base: c_int, s: stream_t) -> c_int;
    pub fn pym_comp_decode(kv_raw: *const f32, sc_raw: *const f32, st_kv: *mut f32, st_sc: *mut f32, nw: *const f32, inv_freq: *const f64, cache_rows: *mut c_void, lat_out: *mut f32, pos: *const c_int, nt: c_int, r: c_int, eps: f32, qat: c_int, s: stream_t) -> c_int;
    pub fn pym_idx_block_max(scores: *const f32, ld: c_longlong, nvis: *const c_int, nc: c_int, bs: *mut f32, bld: c_longlong, rows: c_int, s: stream_t) -> c_int;
    pub fn pym_idx_pool_mask(scores: *mut f32, ld: c_longlong, blk: *const c_int, bval: *const f32, nb: c_int, nc: c_int, rows: c_int, s: stream_t) -> c_int;
    pub fn pym_idx_sort_pos(idx: *mut c_int, ld: c_int, k: c_int, nvis: *const c_int, offset: c_int, rows: c_int, s: stream_t) -> c_int;
    pub fn pym_fake_quant(kind: c_int, x: *const f32, y: *mut f32, rows: c_int, width: c_int, s: stream_t) -> c_int;
    pub fn pym_engram_hash(hist: *const c_longlong, start: c_int, t: c_int, l: c_int, n: c_int, h: c_int, mult: *const c_longlong, primes: *const c_longlong, offsets: *const c_longlong, pad_id: c_longlong, out: *mut c_longlong, s: stream_t) -> c_int;
    pub fn pym_engram_gate(h: *mut f32, key: *const f32, value: *const f32, qw: *const f32, kw: *const f32, tmask: *const u8, gate_out: *mut f32, d: c_int, hc: c_int, eps: f32, clampv: f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_engram_gate_strided(h: *mut f32, key: *const f32, value: *const f32, kv_stride: c_longlong, qw: *const f32, kw: *const f32, tmask: *const u8, gate_out: *mut f32, d: c_int, hc: c_int, eps: f32, clampv: f32, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_markov_bias(logits: *mut f32, embed: *const f32, head: *const f32, prev: *const c_int, v: c_int, r: c_int, n: c_int, s: stream_t) -> c_int;
    pub fn pym_markov_argmax(logits: *const f32, embed: *const f32, head: *const f32, prev_ptr: *const c_int, v: c_int, r: c_int, scratch_val: *mut f32, scratch_idx: *mut c_int, out_tok: *mut c_int, s: stream_t) -> c_int;
    pub fn pym_markov_argmax_bf16(logits: *const f32, embed: *const u16, head: *const u16, prev_ptr: *const c_int, v: c_int, r: c_int, scratch_val: *mut f32, scratch_idx: *mut c_int, out_tok: *mut c_int, s: stream_t) -> c_int;
    pub fn pym_markov_argmax_bf16_partial(logits: *const f32, embed: *const u16, head: *const u16, prev_ptr: *const c_int, v: c_int, r: c_int, idx_offset: c_int, scratch_val: *mut f32, scratch_idx: *mut c_int, out_val: *mut f32, out_idx: *mut c_int, s: stream_t) -> c_int;
    pub fn pym_markov_conf(x: *const f32, embed: *const f32, w: *const f32, prev: *const c_int, out: *mut f32, d: c_int, r: c_int, n: c_int, s: stream_t) -> c_int;
    pub fn pym_dspark_rows(sp: c_int, win: c_int, nblock: c_int, out: *mut c_int, s: stream_t) -> c_int;
    pub fn pym_window_idx(p: *const c_int, mode: c_int, win: c_int, t: c_int, out: *mut c_int, s: stream_t) -> c_int;
    pub fn pym_idx_scores(nh: c_int, q: *const c_void, w: *const f32, keys: *const c_void, ncomp: *const c_int, nc: c_int, scores: *mut f32, ld: c_longlong, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_attn(a: *const PymAttn, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_attn_tc(a: *const PymAttn, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_attn_merge(part_acc: *const f32, part_ml: *const f32, sink: *const f32, pos: *const c_int, inv_freq: *const f64, out_f: *mut f32, q8: *mut i8, d8: *mut f32, nh: c_int, nsplit: c_int, hpg: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_attn_merge_gm(part_acc: *const f32, part_ml: *const f32, sink: *const f32, pos: *const c_int, inv_freq: *const f64, out_f: *mut f32, q8: *mut i8, d8: *mut f32, nh: c_int, nsplit: c_int, hpg: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_gather_rows_f32(src: *const f32, toks: *const c_int, dst: *mut f32, k: c_int, m: c_int, s: stream_t) -> c_int;
    pub fn pym_swiglu_pair_f32(gate: *const f32, up: *const f32, out: *mut f32, n: c_int, limit: f32, s: stream_t) -> c_int;
    pub fn pym_scatter_add_weighted_f32(src: *const f32, toks: *const c_int, weights: *const f32, dst: *mut f32, d: c_int, m: c_int, s: stream_t) -> c_int;
    pub fn pym_add_inplace_f32(dst: *mut f32, src: *const f32, n: c_int, s: stream_t) -> c_int;
    pub fn pym_transpose_groups_f32(src: *const f32, dst: *mut f32, ng: c_int, rpg: c_int, nt: c_int, s: stream_t) -> c_int;
    pub fn pym_comp_snap_even(comp_kv: *const f32, comp_sc: *const f32, snap_kv: *mut f32, snap_sc: *mut f32, start: c_int, nt: c_int, hd: c_int, ring: c_int, s: stream_t) -> c_int;
    pub fn pym_comp_compact_lat(src: *const f32, dst: *mut f32, start: c_int, nt: c_int, ratio: c_int, old_n: c_int, hd: c_int, s: stream_t) -> c_int;
    pub fn pym_combine_add3_f32(a: *const f32, b: *const f32, c: *const f32, out: *mut f32, n: c_int, s: stream_t) -> c_int;
    pub fn pym_cs_bounds_filter(x_proj: *const f32, c_mat: *const f32, r_norm: *const f32, x_res_norm: f32, v: c_int, r: c_int, eps_margin: f32, ub_buf: *mut f32, d_max_lb_int: *mut c_int, out_idx: *mut c_int, out_count: *mut c_int, max_out: c_int, s: stream_t) -> c_int;
    pub fn pym_mv_gather_rows(fmt: c_int, w: *const u8, xq: *const i8, xd: *const f32, row_idx: *const c_int, d_nrows: *const c_int, max_rows: c_int, out_vals: *mut f32, total_rows: c_int, k: c_int, s: stream_t) -> c_int;
    pub fn pym_host_alloc_mapped(host_ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn pym_host_register(ptr: *mut c_void, bytes: usize) -> c_int;
    pub fn pym_host_unregister(ptr: *mut c_void) -> c_int;
    pub fn pym_host_free(ptr: *mut c_void) -> c_int;
    pub fn pym_host_device_ptr(dev_ptr: *mut *mut c_void, host_ptr: *mut c_void) -> c_int;
    pub fn pym_repack_q8_0_soa(nat: *const u8, soa: *mut u8, rows: c_int, k: c_int);
    pub fn pym_row_bytes_c(fmt: c_int, k: c_int) -> usize;
}
