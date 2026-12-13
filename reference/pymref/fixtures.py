"""Per-operator test vector generator.

    python3 -m pymref.fixtures --out fixtures --scale toy        # tiny shapes, committed, fast
    python3 -m pymref.fixtures --out fixtures --scale geom       # REAL V4.1 geometry (head 512, 64 heads, hc 4, dim 5120 ...), short sequences

Every fixture is   <name>.npz   (arrays: in_*, w_*, out_*)   +   <name>.json   (params, shapes, tolerance, meaning)
and a raw copy   raw/<name>/<array>.bin   (little endian, no header) described by the json "arrays" table, for readers
that have no npz support (CUDA tests, C, Rust without extra crates).
Inputs are float32 (what a kernel receives) or integer codes. Reference outputs are computed in float64 from exactly those inputs.
Tolerance kinds
  exact : integers, codes, scales, indices. Must match bit for bit.
  norm  : floats. rel_l2 = |got-ref|/|ref| must be <= rel_l2 and every value finite. (accumulation order may differ)
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from . import numerics as nm
from . import ops
from . import engram as en
from .config import ModelConfig

REGISTRY: List[tuple] = []


def fixture(name: str, scales=("toy", "geom")):
    def deco(fn):
        REGISTRY.append((name, tuple(scales), fn))
        return fn
    return deco


@dataclass
class Dims:
    scale: str
    D: int
    hd: int
    rd: int
    H: int
    hc: int
    q_lora: int
    o_groups: int
    o_lora: int
    idx_h: int
    idx_d: int
    inter: int
    E: int
    K: int
    win: int
    T: int
    cfg: ModelConfig


def dims_for(scale: str) -> Dims:
    if scale == "toy":
        c = ModelConfig.toy()
        return Dims("toy", c.dim, c.head_dim, c.rope_head_dim, c.n_heads, c.hc_mult, c.q_lora_rank, c.o_groups, c.o_lora_rank,
                    c.index_n_heads, c.index_head_dim, c.moe_inter_dim, c.n_routed_experts, c.n_activated_experts, c.window_size, 6, c)
    c = ModelConfig.real()
    # o_lora_rank is shrunk for the geometry set only (wo_a would be 134 MB), all other dims are the real ones
    return Dims("geom", c.dim, c.head_dim, c.rope_head_dim, c.n_heads, c.hc_mult, c.q_lora_rank, c.o_groups, 16,
                c.index_n_heads, c.index_head_dim, c.moe_inter_dim, c.n_routed_experts, c.n_activated_experts, c.window_size, 4, c)


def f32(a):
    return np.asarray(a, np.float32)


def rng_for(name: str, scale: str) -> np.random.Generator:
    return np.random.default_rng(abs(hash_str(name + scale)) % (2 ** 32))


def hash_str(s: str) -> int:
    h = 1469598103934665603
    for ch in s.encode():
        h = ((h ^ ch) * 1099511628211) % (1 << 63)
    return h


NORM = {"kind": "norm", "rel_l2": 1e-5}
EXACT = {"kind": "exact"}


# =============================================================== number formats
@fixture("fmt_tables")
def _(d, r):
    return ({"meaning": "decode tables: e4m3 byte -> value (NaN at 0x7f 0xff), fp4 nibble -> value, e8m0 byte -> value"},
            {}, {"out_e4m3": nm.E4M3_VALUES, "out_fp4": nm.FP4_VALUES, "out_e8m0": nm.e8m0_decode(np.arange(256))}, EXACT)


@fixture("bf16_round")
def _(d, r):
    x = f32(r.normal(size=(64, 33)) * 10.0 ** r.integers(-6, 6, size=(64, 33)))
    x[0, :6] = [0, -0.0, 1.0, 3.0e38, 1e-39, np.float32(1.00390625)]
    tie = np.array([1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, 1.0 + 2.0 ** -9], np.float32)  # exact ties for round to even
    x[1, :3] = tie
    return ({"meaning": "round float32 to bfloat16, ties to even. output = uint16 bit patterns"},
            {"in_x": x}, {"out_bits": nm.bf16_bits(x)}, EXACT)


@fixture("fp8_act_quant")
def _(d, r):
    N = 32 * 5
    x = f32(r.normal(size=(7, N)) * 3.0)
    x[0] = 0.0
    x[1] = 1e-8
    x[2, :32] = 1e4          # saturates
    x[3, 32:64] = r.normal(size=32) * 1e-3
    x[4, 5] = 448.0
    codes, s = nm.act_quant_fp8(x.astype(np.float64), 32)
    return ({"block": 32, "scale_rule": "scale = 2^ceil(log2(max(amax,1e-4)/448)), codes = e4m3_rne(clamp(x/scale))",
             "meaning": "official act_quant(x, 32, ue8m0) used before every fp8/fp4 GEMM"},
            {"in_x": x}, {"out_codes": codes, "out_scale_e8m0": nm.e8m0_encode_pow2(s),
                          "out_dequant": nm.fake_quant_fp8(x.astype(np.float64), 32)}, EXACT)


@fixture("fp4_quant_e8m0_b32")
def _(d, r):
    N = 128
    x = f32(r.normal(size=(9, N)) * 2.0)
    x[0] = 0.0
    x[1, :32] = 1e-30
    nib, s = nm.fp4_quant(x.astype(np.float64), 32, "e8m0")
    return ({"block": 32, "scale_rule": "scale = 2^ceil(log2(max(amax,6*2^-126)/6)), nibble = e2m1_rne(clamp(x/scale))",
             "meaning": "indexer q and k quantisation (fp4_act_quant default)"},
            {"in_x": x}, {"out_nibbles": nib, "out_packed": nm.pack_fp4(nib), "out_scale_e8m0": nm.e8m0_encode_pow2(s),
                          "out_dequant": nm.fake_quant_fp4(x.astype(np.float64), 32, "e8m0")}, EXACT)


@fixture("fp4_quant_e4m3_b16")
def _(d, r):
    N = d.hd
    x = f32(r.normal(size=(9, N)) * 2.0)
    x[0] = 0.0
    nib, s = nm.fp4_quant(x.astype(np.float64), 16, "e4m3")
    return ({"block": 16, "scale_rule": "scale = e4m3_round(max(amax,6*2^-9)/6), nibble = e2m1_rne(clamp(x/scale))",
             "meaning": "compressed main KV (global KV cache) quantisation"},
            {"in_x": x}, {"out_nibbles": nib, "out_packed": nm.pack_fp4(nib), "out_scale": s,
                          "out_dequant": nm.fake_quant_fp4(x.astype(np.float64), 16, "e4m3")}, EXACT)


@fixture("dequant_fp8_weight")
def _(d, r):
    o, i = (2 * 32 + 9, 3 * 32) if d.scale == "toy" else (96, d.D)
    w = r.normal(size=(o, i)) / np.sqrt(i)
    codes, sc = nm.quantize_weight_fp8(w)
    return ({"layout": "weight [out,in] e4m3 codes, scale [ceil(out/32), ceil(in/32)] e8m0 bytes, value = code * 2^(byte-127)"},
            {"w_codes": codes, "w_scale": sc}, {"out_dense": nm.dequantize_weight_fp8(codes, sc)}, EXACT)


@fixture("dequant_fp4_weight")
def _(d, r):
    o, i = (64, 128) if d.scale == "toy" else (64, d.D)
    w = r.normal(size=(o, i)) / np.sqrt(i)
    packed, sc = nm.quantize_weight_fp4(w)
    return ({"layout": "expert weight [out,in] packed [out,in/2]: element 2j LOW nibble, 2j+1 HIGH nibble. scale [out,in/32] e8m0 bytes. real files call this dtype I8"},
            {"w_packed": packed, "w_scale": sc}, {"out_dense": nm.dequantize_weight_fp4(packed, sc)}, EXACT)


# =============================================================== linear
@fixture("linear_fp8_block")
def _(d, r):
    o, i = (96, 128) if d.scale == "toy" else (96, d.D)
    x = f32(r.normal(size=(d.T, i)))
    w = r.normal(size=(o, i)) / np.sqrt(i)
    codes, sc = nm.quantize_weight_fp8(w)
    wd = nm.dequantize_weight_fp8(codes, sc)
    xq = nm.fake_quant_fp8(x.astype(np.float64), 32)
    return ({"meaning": "official linear() with fp8 weight: out = fake_quant_fp8(x, 32) @ dequant(W).T. out_plain skips the activation quantisation (the FP32 reference profile)",
             "rounding": "official output is bf16, this fixture keeps float64"},
            {"in_x": x, "w_codes": codes, "w_scale": sc}, {"out_actquant": xq @ wd.T, "out_plain": x.astype(np.float64) @ wd.T}, NORM)


@fixture("linear_fp4_expert")
def _(d, r):
    o, i = (64, 128) if d.scale == "toy" else (64, d.D)
    x = f32(r.normal(size=(d.T, i)))
    w = r.normal(size=(o, i)) / np.sqrt(i)
    packed, sc = nm.quantize_weight_fp4(w)
    wd = nm.dequantize_weight_fp4(packed, sc)
    xq = nm.fake_quant_fp8(x.astype(np.float64), 32)
    return ({"meaning": "routed expert GEMM: fp8 activation (block 32) x fp4 weight (1x32 scales)"},
            {"in_x": x, "w_packed": packed, "w_scale": sc}, {"out_actquant": xq @ wd.T, "out_plain": x.astype(np.float64) @ wd.T}, NORM)


# =============================================================== norm / rope
@fixture("rmsnorm")
def _(d, r):
    x = f32(r.normal(size=(d.T, d.D)) * 3)
    w = f32(1 + 0.1 * r.normal(size=d.D))
    return ({"eps": 1e-20}, {"in_x": x, "w_weight": w}, {"out_y": ops.rmsnorm(x.astype(np.float64), w.astype(np.float64), 1e-20)}, NORM)


@fixture("rmsnorm_eps6")
def _(d, r):
    x = f32(r.normal(size=(d.T, d.hd)) * 1e-4)
    w = f32(1 + 0.1 * r.normal(size=d.hd))
    return ({"eps": 1e-6, "meaning": "small input where the eps matters"}, {"in_x": x, "w_weight": w},
            {"out_y": ops.rmsnorm(x.astype(np.float64), w.astype(np.float64), 1e-6)}, NORM)


@fixture("rope_tables")
def _(d, r):
    c = d.cfg
    out, params = {}, {"rd": d.rd, "meaning": "inverse frequencies and cos/sin. angle = pos * inv_freq formed in float64"}
    pos = np.array([0, 1, 7, 127, 128, 1000, 65535, 65536, 65537, 200000, 1048575 if d.scale == "geom" else 255])
    for tag, (base, orig) in {"swa": (c.rope_theta, 0), "yarn": (c.compress_rope_theta, c.original_seq_len)}.items():
        inv = ops.rope_inv_freq(d.rd, base, orig, c.rope_factor, c.beta_fast, c.beta_slow)
        co, si = ops.rope_cos_sin(pos, inv)
        out[f"out_inv_freq_{tag}"], out[f"out_cos_{tag}"], out[f"out_sin_{tag}"] = inv, co, si
        params[tag] = {"base": base, "original_seq_len": orig, "factor": c.rope_factor, "beta_fast": c.beta_fast, "beta_slow": c.beta_slow}
    return params, {"in_positions": pos.astype(np.int64)}, out, {"kind": "norm", "rel_l2": 1e-12}


@fixture("rope_apply")
def _(d, r):
    c = d.cfg
    inv = ops.rope_inv_freq(d.rd, c.compress_rope_theta, c.original_seq_len, c.rope_factor, c.beta_fast, c.beta_slow)
    pos = np.array([0, 3, 129, 70000, 70001, 70002][: d.T + 2])
    co, si = ops.rope_cos_sin(pos, inv)
    x = f32(r.normal(size=(len(pos), d.H if d.scale == "toy" else 4, d.hd)))
    y = ops.apply_rope_tail(x.astype(np.float64), co, si, d.rd)
    return ({"rd": d.rd, "meaning": "rotate the LAST rd values of every head as adjacent pairs, inverse removes it"},
            {"in_x": x, "in_positions": pos.astype(np.int64)},
            {"out_fwd": y, "out_inv_of_fwd": ops.apply_rope_tail(y, co, si, d.rd, inverse=True)}, NORM)


# =============================================================== hyper connections
@fixture("hc_split_sinkhorn")
def _(d, r):
    hc = d.hc
    mixes = f32(r.normal(size=(d.T * 4, (2 + hc) * hc)))
    scale = f32([1.0, 0.8, 1.2])
    base = f32(r.normal(size=(2 + hc) * hc) * 0.5)
    pre, post, comb = ops.hc_split_sinkhorn(mixes.astype(np.float64), scale.astype(np.float64), base.astype(np.float64), hc, 20, 1e-6)
    return ({"hc": hc, "iters": 20, "eps": 1e-6, "layout": "mixes[:hc]=pre, [hc:2hc]=post, [2hc:]=comb row-major [from, to]"},
            {"in_mixes": mixes, "w_scale": scale, "w_base": base}, {"out_pre": pre, "out_post": post, "out_comb": comb}, {"kind": "norm", "rel_l2": 1e-5})


@fixture("hc_mixes")
def _(d, r):
    hc, D = d.hc, d.D
    x = f32(r.normal(size=(d.T, hc, D)))
    fn = f32(r.normal(size=((2 + hc) * hc, hc * D)) * 0.02)
    scale, base = f32([1.0, 1.0, 1.0]), f32(r.normal(size=(2 + hc) * hc) * 0.3)
    pre, post, comb = ops.hc_mixes(x.astype(np.float64), fn.astype(np.float64), scale.astype(np.float64), base.astype(np.float64), hc, 20, 1e-6, 1e-20)
    return ({"meaning": "rms normalise the flattened [hc*D] stream (eps 1e-20), project with hc_fn, then hc_split_sinkhorn"},
            {"in_x": x, "w_fn": fn, "w_scale": scale, "w_base": base}, {"out_pre": pre, "out_post": post, "out_comb": comb}, {"kind": "norm", "rel_l2": 1e-5})


@fixture("hc_pre_post")
def _(d, r):
    hc, D = d.hc, d.D
    x = f32(r.normal(size=(d.T, hc, D)))
    pre = f32(r.uniform(size=(d.T, hc)))
    y = f32(r.normal(size=(d.T, D)))
    post = f32(r.uniform(0, 2, size=(d.T, hc)))
    comb = f32(r.uniform(size=(d.T, hc, hc)))
    return ({"meaning": "hc_pre: y=sum_c pre[c]*x[c].  hc_post: out[j]=post[j]*y + sum_a comb[a,j]*x[a]"},
            {"in_x": x, "in_pre": pre, "in_y": y, "in_post": post, "in_comb": comb},
            {"out_hc_pre": ops.hc_pre(x.astype(np.float64), pre.astype(np.float64)),
             "out_hc_post": ops.hc_post(y.astype(np.float64), x.astype(np.float64), post.astype(np.float64), comb.astype(np.float64))}, NORM)


# =============================================================== moe
@fixture("moe_gate")
def _(d, r):
    E, K, D = d.E, d.K, d.D
    x = f32(r.normal(size=(d.T * 3, D)))
    w = f32(r.normal(size=(E, D)) / np.sqrt(D))
    bias = f32(r.normal(size=E) * 0.3)
    wt, idx, sc, lg = ops.gate(x.astype(np.float64), w.astype(np.float64), bias.astype(np.float64), K, "sqrtsoftplus", 1.0, True, 1.5)
    return ({"topk": K, "route_scale": 1.5, "rule": "scores=sqrt(softplus(x W^T)), pick top-k of scores+bias (lower index wins ties), weights = scores at picks / (sum+1e-20) * route_scale"},
            {"in_x": x, "w_gate": w, "w_bias": bias},
            {"out_logits": lg, "out_scores": sc, "out_idx": idx.astype(np.int64), "out_weights": wt}, {"kind": "mixed", "exact": ["out_idx"], "rel_l2": 1e-5})


@fixture("swiglu_clamp")
def _(d, r):
    g = f32(r.normal(size=(8, 64)) * 8)
    u = f32(r.normal(size=(8, 64)) * 8)
    return ({"limit": 10.0, "rule": "up clamped to [-L, L], gate clamped to <= L only, out = silu(gate)*up"},
            {"in_gate": g, "in_up": u}, {"out_y": ops.swiglu(g.astype(np.float64), u.astype(np.float64), 10.0)}, NORM)


@fixture("expert_ffn")
def _(d, r):
    D, I = (d.D, d.inter) if d.scale == "toy" else (d.D, 256)   # geom: real model dim, intermediate shrunk 2304 -> 256 for file size
    n = 3
    x = f32(r.normal(size=(n, D)))
    ws = {}
    dense = {}
    for nme, shp in (("w1", (I, D)), ("w3", (I, D)), ("w2", (D, I))):
        packed, sc = nm.quantize_weight_fp4(r.normal(size=shp) / np.sqrt(shp[1]) * (1.6 if nme != "w2" else 1.0))
        ws[f"w_{nme}_packed"], ws[f"w_{nme}_scale"] = packed, sc
        dense[nme] = nm.dequantize_weight_fp4(packed, sc)
    rw = f32(r.uniform(0.1, 1.5, size=n))
    L = d.cfg.swiglu_limit
    h = ops.swiglu(x.astype(np.float64) @ dense["w1"].T, x.astype(np.float64) @ dense["w3"].T, L)
    y = (rw[:, None] * h) @ dense["w2"].T
    return ({"limit": L, "meaning": "one routed expert (fp4 weights, dequantised) in the FP32 profile, routing weight applied before w2"},
            {"in_x": x, "in_route_w": rw, **ws}, {"out_y": y}, NORM)


# =============================================================== attention pieces
@fixture("sparse_attn")
def _(d, r):
    T, H, hd = d.T, d.H, d.hd
    N = 40 if d.scale == "toy" else 300
    K = 12 if d.scale == "toy" else 140
    q = f32(r.normal(size=(T, H, hd)))
    kv = f32(r.normal(size=(N, hd)))
    sink = f32(r.normal(size=H) * 0.5)
    idx = np.stack([r.permutation(N)[:K] for _ in range(T)]).astype(np.int32)
    idx[0, -3:] = -1
    idx[1, :] = -1                      # a row with nothing visible: output must be zeros
    idx[2, :] = -1
    idx[2, 5] = 7                       # exactly one visible key
    out = ops.sparse_attn(q.astype(np.float64), kv.astype(np.float64), sink.astype(np.float64), idx, hd ** -0.5)
    return ({"scale": hd ** -0.5, "rule": "softmax over the valid slots plus one extra logit `sink` with a zero value row, all slots invalid -> zeros"},
            {"in_q": q, "in_kv": kv, "w_sink": sink, "in_idx": idx}, {"out_o": out}, {"kind": "norm", "rel_l2": 2e-5})


@fixture("window_idxs")
def _(d, r):
    win = d.win
    out = {}
    for T in (1, win - 3, win, win + 5):
        out[f"out_ring_prefill_T{T}"] = ops.window_idxs_ring_prefill(T, win)
    for sp in (0, 3, win - 1, win, 3 * win + 2):
        out[f"out_ring_decode_pos{sp}"] = ops.window_idxs_ring_decode(sp, win)
    out["out_positions_0_to_win_plus_2"] = ops.window_idxs_positions(np.arange(win + 3), win)
    return ({"window": win, "meaning": "which cache slots / positions a query reads. -1 = empty. ring layout = official ring buffer, positions layout = this reference's"},
            {}, out, EXACT)


@fixture("compress_pool")
def _(d, r):
    hd = d.hd
    out, inp = {}, {}
    for ratio, T in ((2, 9), (1, 5)):
        kv = f32(r.normal(size=(T, hd)))
        sc = f32(r.normal(size=(T, hd)) * 2)
        inp[f"in_kv_r{ratio}"], inp[f"in_score_r{ratio}"] = kv, sc
        if ratio == 1:
            out[f"out_latent_r{ratio}"] = kv.astype(np.float64)
        else:
            out[f"out_latent_r{ratio}"] = ops.compress_pool(kv.astype(np.float64), sc.astype(np.float64), ratio)
    return ({"rule": "ratio r>1: per channel softmax over the r tokens of a group of the score, weighted sum of kv. ratio 1: no pooling. 9 tokens at ratio 2 give 4 groups, the 9th waits in state, RMSNorm and rope are applied AFTER (see compressor in model.py)"},
            inp, out, NORM)


@fixture("indexer_topk")
def _(d, r):
    Hi, di = d.idx_h, d.idx_d
    ratio = 2
    T = 12 if d.scale == "toy" else 24
    N = T // ratio
    q = f32(r.normal(size=(T, Hi, di)))
    k = f32(r.normal(size=(N, di)))
    w = f32(r.uniform(0, 1, size=(T, Hi)) / np.sqrt(Hi * di))
    score = ops.indexer_scores(q.astype(np.float64), k.astype(np.float64), w.astype(np.float64))
    clen = (np.arange(T) + 1) // ratio
    score = np.where(np.arange(N)[None, :] >= clen[:, None], -np.inf, score)
    cblocks, bsz = (3, 2) if d.scale == "toy" else (4, 8)
    cand = ops.select_candidate_blocks(score, clen, cblocks, bsz)
    kk = 4 if d.scale == "toy" else 6
    idx_full = ops.topk_positions(score, clen, kk, 1000)
    idx_cand = ops.topk_positions(np.where(cand, score, -np.inf), clen, kk, 1000)
    return ({"ratio": ratio, "topk": kk, "candidate_blocks": cblocks, "block_size": bsz, "offset": 1000,
             "rule": "score[t,n]=sum_h relu(q_h.k_n)*w_h, positions n >= (pos+1)//ratio are -inf, candidate blocks = best blocks by max score with the newest block pinned, final top-k sorted by position, unreachable -> -1, others + offset. No score ties in this data.",
             "tie_break": "lower index wins (implementation defined in the real kernel)"},
            {"in_q": q, "in_k": k, "in_w": w, "in_compress_len": clen.astype(np.int64)},
            {"out_scores": np.where(np.isfinite(score), score, -1e30), "out_candidate_mask": cand.astype(np.uint8),
             "out_idx_full": idx_full, "out_idx_candidates": idx_cand}, {"kind": "mixed", "exact": ["out_candidate_mask", "out_idx_full", "out_idx_candidates"], "rel_l2": 1e-5})


@fixture("grouped_o_proj")
def _(d, r):
    T, H, hd, G, ol = d.T, d.H, d.hd, d.o_groups, d.o_lora
    o = f32(r.normal(size=(T, H, hd)))
    w = f32(r.normal(size=(G * ol, H * hd // G)) / np.sqrt(H * hd // G))
    return ({"groups": G, "o_lora": ol, "rule": "heads split into G consecutive groups. group g: out[g] = wo_a[g*ol:(g+1)*ol] @ o_g (block diagonal)"},
            {"in_o": o, "w_wo_a": w}, {"out_y": ops.grouped_o_projection(o.astype(np.float64), w.astype(np.float64), G, ol)}, NORM)


# =============================================================== engram
@fixture("engram_layout")
def _(d, r):
    c = ModelConfig.real() if d.scale == "geom" else d.cfg
    lay = en.EngramLayout.from_config(c)
    mult = en.hash_multipliers(lay.layer_ids, lay.max_ngram_size, c.engram_compressed_vocab_size)
    return ({"meaning": "prime bucket sizes per (layer, ngram size, head), row offsets, table rows, and the per layer hash multipliers (numpy PCG64, must be READ not regenerated). geom = the real model",
             "layer_ids": list(lay.layer_ids), "num_embeddings": list(lay.num_embeddings)},
            {}, {"out_primes": lay.prime_array(), "out_offsets": lay.offsets(), "out_multipliers": mult}, EXACT)


@fixture("engram_hash")
def _(d, r):
    c = ModelConfig.real() if d.scale == "geom" else d.cfg
    lay = en.EngramLayout.from_config(c)
    cv = c.engram_compressed_vocab_size
    T = 14
    comp = r.integers(0, cv, size=T).astype(np.int64)
    ident = np.arange(cv, dtype=np.int64)
    cfg2 = ModelConfig.from_dict(c.to_dict())
    h = en.NgramHasher(cfg2, lay, ident, T + 2)
    h.pad_id = int(c.engram_pad_id)    # pad id passes through the identity map
    # chunked: prefill 9 then decode one at a time must equal one shot (state carried by position)
    one = h(comp, 0)
    h2 = en.NgramHasher(cfg2, lay, ident, T + 2)
    parts = [h2(comp[:9], 0)] + [h2(comp[i:i + 1], i) for i in range(9, T)]
    assert np.array_equal(one, np.concatenate(parts, 0))
    return ({"rule": "ids are already COMPRESSED ids. history before position 0 is the pad id. hash of the (i+1)-gram ending here = (c0*m0 ^ c1*m1 ^ ...) % prime + offset",
             "pad_id": int(c.engram_pad_id)},
            {"in_compressed_ids": comp}, {"out_hash_ids": one}, EXACT)


@fixture("engram_gate_add")
def _(d, r):
    hc, D = d.hc, d.D
    T = d.T
    h = f32(r.normal(size=(T, hc, D)))
    key = f32(r.normal(size=(T, hc, D)))
    value = f32(r.normal(size=(T, D)))
    qw = f32(1 + 0.2 * r.normal(size=(hc, D)))
    kw = f32(1 + 0.2 * r.normal(size=(hc, D)))
    eps = 1e-20
    kv = np.concatenate([key.reshape(T, -1), value], 1).astype(np.float64)
    # same math as engram_forward after the wkv projection (kv is the projection output)
    hh, kk, vv = h.astype(np.float64), key.astype(np.float64), value.astype(np.float64)
    weight = qw.astype(np.float64) * kw.astype(np.float64)
    rstd = 1 / np.sqrt(np.mean(hh * hh, -1) + eps) / np.sqrt(np.mean(kk * kk, -1) + eps)
    dot = np.sum(hh * weight[None] * kk, -1) * rstd * D ** -0.5
    gate = ops.sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
    out = hh + gate[..., None] * vv[:, None, :]
    return ({"rule": "dot=sum_d(h*qw*kw*key)*rstd/sqrt(D), rstd = rsqrt(mean h^2+eps)*rsqrt(mean key^2+eps) per copy, gate=sigmoid(sign(dot)*sqrt(max(|dot|,1e-6))), h += gate*value"},
            {"in_h": h, "in_key": key, "in_value": value, "w_q_weight": qw, "w_k_weight": kw}, {"out_h": out, "out_gate": gate}, NORM)


# =============================================================== dspark
@fixture("dspark_block_idxs")
def _(d, r):
    B, win = d.cfg.dspark_block_size, d.win
    out = {}
    for sp in (1, win - 2, win + 9):
        out[f"out_rows_pos{sp}"] = np.concatenate([np.arange(max(0, sp - win + 1), sp + 1), 10_000_000 + np.arange(B)])
    return ({"meaning": "kv rows a draft block reads at decode position sp: the last `win` main kv rows by position, plus all block rows (10000000+i = block row i). Draft rows are NOT causal inside the block"},
            {}, out, EXACT)


@fixture("dspark_markov_conf")
def _(d, r):
    B, D, V = d.cfg.dspark_block_size, d.D, 97
    rank = 16 if d.scale == "toy" else d.cfg.dspark_markov_rank
    logits = f32(r.normal(size=(B, V)))
    me = f32(r.normal(size=(V, rank)))
    mh = f32(r.normal(size=(V, rank)) * 0.3)
    prev = r.integers(0, V, size=B).astype(np.int64)
    x = f32(r.normal(size=(B, D)))
    cw = f32(r.normal(size=(1, D + rank)) / np.sqrt(D + rank))
    out = logits.astype(np.float64) + me[prev].astype(np.float64) @ mh.astype(np.float64).T
    conf = np.concatenate([x, me[prev]], -1).astype(np.float64) @ cw.astype(np.float64).T
    return ({"rule": "logits[i] += markov_embed[prev_i] @ markov_head^T (prev_i = token chosen at i-1, sequential), confidence = proj(cat(hidden, markov_embed))"},
            {"in_logits": logits, "in_prev": prev, "in_x": x, "w_markov_embed": me, "w_markov_head": mh, "w_conf": cw},
            {"out_logits": out, "out_conf": conf[:, 0]}, NORM)


# =============================================================== runner
def _tolerance(t):
    return dict(t)


def generate(out_dir: str, scale: str, only=None, raw=True) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    d = dims_for(scale)
    made = []
    for name, scales, fn in REGISTRY:
        if scale not in scales or (only and name not in only):
            continue
        r = rng_for(name, scale)
        params, inputs, outputs, tol = fn(d, r)
        arrays = {}
        for k, v in list(inputs.items()) + list(outputs.items()):
            a = np.asarray(v)
            if a.dtype == np.float64 and k.startswith("in_"):
                a = a.astype(np.float32)
            arrays[k] = a
        full = f"{scale}_{name}"
        np.savez_compressed(os.path.join(out_dir, full + ".npz"), **arrays)
        meta = {"name": full, "op": name, "scale": scale, "params": params, "tolerance": _tolerance(tol),
                "arrays": {k: {"dtype": str(a.dtype), "shape": list(a.shape)} for k, a in arrays.items()}}
        with open(os.path.join(out_dir, full + ".json"), "w") as f:
            json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        if raw:
            rd = os.path.join(out_dir, "raw", full)
            os.makedirs(rd, exist_ok=True)
            for k, a in arrays.items():
                np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"))).tofile(os.path.join(rd, k + ".bin"))
        made.append(full)
    with open(os.path.join(out_dir, f"MANIFEST_{scale}.json"), "w") as f:
        json.dump({"scale": scale, "fixtures": made}, f, indent=1)
    return made


def load(out_dir: str, full_name: str):
    z = np.load(os.path.join(out_dir, full_name + ".npz"))
    meta = json.load(open(os.path.join(out_dir, full_name + ".json")))
    return {k: z[k] for k in z.files}, meta


def compare(got: Dict[str, np.ndarray], expected: Dict[str, np.ndarray], tol: dict) -> Dict[str, dict]:
    """Python helper to check an implementation: returns {array: {ok, rel_l2, max_abs}}"""
    rep = {}
    for k, ref in expected.items():
        if not k.startswith("out_") or k not in got:
            continue
        g = np.asarray(got[k])
        exact = tol["kind"] == "exact" or (tol["kind"] == "mixed" and k in tol.get("exact", []))
        if ref.dtype.kind in "iub" or exact:
            ok = bool(np.array_equal(g.astype(ref.dtype) if g.shape == ref.shape else g, ref, equal_nan=True)) if g.shape == ref.shape else False
            rep[k] = {"ok": ok, "exact": True}
        else:
            if g.shape != ref.shape:
                rep[k] = {"ok": False, "reason": f"shape {g.shape} vs {ref.shape}"}
                continue
            ref64, g64 = ref.astype(np.float64), g.astype(np.float64)
            fin = np.isfinite(ref64)
            den = np.linalg.norm(ref64[fin]) + 1e-300
            l2 = float(np.linalg.norm((g64 - ref64)[fin]) / den)
            ok = bool(np.isfinite(g64[fin]).all() and l2 <= tol.get("rel_l2", 1e-5))
            rep[k] = {"ok": ok, "rel_l2": l2, "max_abs": float(np.abs(g64 - ref64)[fin].max()) if fin.any() else 0.0}
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fixtures")
    ap.add_argument("--scale", default="toy", choices=["toy", "geom"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--raw", action="store_true", help="also write raw .bin copies for the geom set (off by default, big)")
    a = ap.parse_args()
    names = generate(os.path.join(a.out, a.scale), a.scale, a.only, (a.scale == "toy" or a.raw) and not a.no_raw)
    print(f"wrote {len(names)} fixtures to {os.path.join(a.out, a.scale)}")
