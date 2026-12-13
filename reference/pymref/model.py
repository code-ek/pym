"""Whole V4.1 Flash forward pass, slow and plain (numpy). Config driven: the real geometry or the toy.

Structure (all from the official minimal inference code, MIT, plus DeepInfer, Apache-2.0, see DIFFERENCES.md)
  embed -> repeat to hc_mult copies -> [engram] -> 40 x block -> hc_pre -> RMSNorm -> head (fp32 logits)
  block: hyper connection mixes, attn (sliding window + compressed sparse part, one shared K=V head), MoE with a shared expert.
  dspark: block drafter (stored as mtp.* tensors) reading the attention inputs of layers 37..39.

State lives in a `Session` (per layer window KV, compressor tails, compressed KV, index keys, engram history).
Positions are ABSOLUTE everywhere: the window cache is a plain array indexed by position (the official ring buffer is
an equivalent storage, tested in tests/test_ops.py). Rows that were never computed hold NaN so that an illegal read
poisons the output instead of silently passing.

Numerics profiles
  FP32      = clean math on dequantised weights (the truth for engine comparisons, matches testbench "REF")
  OFFICIAL  = additionally emulates fp8 activation quantisation before every quantised GEMM, fp8/fp4 KV quantisation
              and bf16 rounding at tensor boundaries, like the official GPU path. Emulation only, NOT validated on a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from . import numerics as nm
from . import ops
from .config import ModelConfig
from .engram import EngramLayout, NgramHasher, engram_forward, toy_token_map
from .weights import WeightStore


# ====================================================================== numerics profile
@dataclass(frozen=True)
class Numerics:
    name: str
    act_quant: bool     # fp8 (block 32, ue8m0) fake quantisation of the input of every fp8 / fp4 GEMM
    kv_quant: bool      # window KV fp8, compressed KV fp4 (block 16, e4m3 scale), indexer q/k fp4 (block 32, e8m0 scale)
    bf16: bool          # round to bfloat16 where the official code materialises a bf16 tensor


FP32 = Numerics("fp32", False, False, False)
OFFICIAL = Numerics("official", True, True, True)


# ====================================================================== dump
class Dumper:
    """Writes L<layer>_<stage>.f32 raw float32 files (see DUMP_FORMAT in FIXTURES.md). Shapes go to manifest.json."""

    CORE = ("embed", "hc_in", "attn_norm", "attn_out", "ffn_norm", "router_logits", "router_topk_ids",
            "moe_out", "layer_out", "final_norm", "logits")

    def __init__(self, directory: str, level: str = "core", expert_ids=None):
        import os, json
        os.makedirs(directory, exist_ok=True)
        self.dir = directory
        self.level = level
        self.expert_ids = expert_ids          # None = all experts that were hit
        self.manifest: Dict[str, dict] = {}

    def put(self, layer: int, stage: str, arr: np.ndarray, extended: bool = False):
        if extended and self.level != "extended":
            return
        a = np.ascontiguousarray(np.asarray(arr, np.float64).astype(np.float32))
        name = f"L{layer}_{stage}.f32"
        a.tofile(f"{self.dir}/{name}")
        self.manifest[name] = {"shape": list(a.shape), "dtype": "float32"}

    def close(self):
        import json
        with open(f"{self.dir}/manifest.json", "w") as f:
            json.dump(self.manifest, f, indent=1, sort_keys=True)


# ====================================================================== session state
class Session:
    def __init__(self, model: "Model", max_len: int):
        cfg = model.cfg
        self.max_len = max_len
        hd = cfg.head_dim
        self.win_kv = {}          # layer -> [max_len, hd] post rope, post quant
        self.comp_kv = {}         # kv source layer -> [max_len // ratio, hd]
        self.index_k = {}         # kv source layer -> [max_len // ratio, idx_hd]
        self.comp_n = {}          # kv source layer -> number of emitted groups
        self.pend_kv = {}         # kv source layer -> pending (kv, score) rows of the unfinished group
        self.pend_score = {}
        for l in range(cfg.n_layers):
            self.win_kv[l] = np.full((max_len, hd), np.nan)
            if cfg.is_kv_source(l):
                r = cfg.ratio(l)
                self.comp_kv[l] = np.full((max_len // r + 1, hd), np.nan)
                self.index_k[l] = np.full((max_len // r + 1, cfg.index_head_dim), np.nan)
                self.comp_n[l] = 0
                self.pend_kv[l] = np.zeros((0, hd))
                self.pend_score[l] = np.zeros((0, hd))
        # dspark window caches (main model kv of each stage, by position)
        self.mtp_win = {i: np.full((max_len, hd), np.nan) for i in range(cfg.n_mtp_layers)} if cfg.dspark_block_size else {}
        layout = model.engram_layout
        self.hasher = (NgramHasher(cfg, layout, model.token_map, max_len) if layout is not None else None)
        self.pos = 0
        self.cached_upto = 0      # positions below this already live in the global KV (replay after a prefix cache hit)
        # per forward call slots that attention layers hand down the stack
        self.shared: dict = {}


def clone_global_only(src: "Session", model: "Model", upto: int) -> "Session":
    """A session that holds only what the persistent (global) KV cache holds after `upto` tokens: compressed KV, index keys, the
    unfinished compressor group, engram history. The sliding window KV is MISSING (that is what a prefix cache hit looks like).
    Feed it with forward(..., window_floor=s, replay=True) to rebuild the window by bounded replay."""
    dst = Session(model, src.max_len)
    for l in src.comp_kv:
        dst.comp_kv[l][:] = src.comp_kv[l]
        dst.index_k[l][:] = src.index_k[l]
        dst.comp_n[l] = src.comp_n[l]
        dst.pend_kv[l] = src.pend_kv[l].copy()
        dst.pend_score[l] = src.pend_score[l].copy()
    if dst.hasher is not None:
        dst.hasher.cache[:] = src.hasher.cache
    dst.cached_upto = upto
    dst.pos = upto
    return dst


# ====================================================================== the model
class Model:
    def __init__(self, cfg: ModelConfig, weights: WeightStore, numerics: Numerics = FP32, token_map=None):
        cfg.validate()
        self.cfg = cfg
        self.W = weights
        self.num = numerics
        self.engram_layout = EngramLayout.from_config(cfg)
        if token_map is None:
            token_map = toy_token_map(cfg.vocab_size, cfg.engram_compressed_vocab_size)
        self.token_map = np.asarray(token_map, np.int64)
        # rope tables per layer role: layers that compress use yarn + compress theta, window only layers the base theta
        self.inv_freq_swa = ops.rope_inv_freq(cfg.rope_head_dim, cfg.rope_theta)
        self.inv_freq_comp = ops.rope_inv_freq(cfg.rope_head_dim, cfg.compress_rope_theta, cfg.original_seq_len,
                                               cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)
        # consumer half = the layers that can use bounded replay (yoco). kv sources there must start the half.
        for s in cfg.kv_source_layers:
            if s > cfg.n_prefill_layer and cfg.ratio(s) == 1:
                raise NotImplementedError("kv source after the first consumer layer needs the shared hidden (see DIFFERENCES.md)")

    # ---------------------------------------------------------- numerics helpers
    def r(self, x):
        """bf16 rounding point"""
        return nm.to_bf16(x) if self.num.bf16 else x

    def fq8(self, x):
        return nm.fake_quant_fp8(x, 32) if self.num.act_quant else x

    def lin(self, x, name):
        """x @ W^T with the activation quantisation of the official `linear()` for fp8 / fp4 weights."""
        kind = self.W.q(name).kind
        if kind in ("fp8", "fp4"):
            x = self.fq8(x)
        y = x @ self.W.get(name).T
        return self.r(y) if kind in ("fp8", "fp4") or kind == "bf16" else y

    def lin_plain(self, x, name):
        """bf16 weight linear with no activation quantisation"""
        return self.r(x @ self.W.get(name).T)

    def norm(self, x, name, eps=None):
        return self.r(ops.rmsnorm(x, self.W.get(name), self.cfg.norm_eps if eps is None else eps))

    def new_session(self, max_len: Optional[int] = None) -> Session:
        return Session(self, max_len or self.cfg.max_seq_len)

    # ---------------------------------------------------------- rope
    def _inv(self, l):
        return self.inv_freq_comp if (l < self.cfg.n_layers and self.cfg.ratio(l) > 0) else self.inv_freq_swa

    def _cs(self, l, pos):
        return ops.rope_cos_sin(pos, self._inv(l))

    # ---------------------------------------------------------- compressor
    def _compress_step(self, st: Session, l, x_all, pos_all):
        """Feed rows of layer l's (attn normed) input to the compressor. Returns (pre rope latents [n,hd], first group index)
        for the groups completed by these rows, or (None, g0)."""
        cfg = self.cfg
        r = cfg.ratio(l)
        a = f"layers.{l}.attn.compressor"
        g0 = st.comp_n[l]
        fresh = np.asarray(pos_all) >= st.cached_upto          # replayed rows are already in the global KV
        if not fresh.all():
            x_all = x_all[fresh]
            if x_all.shape[0] == 0:
                return None, g0
        if r == 1:
            lat = ops.rmsnorm(self.r(x_all @ self.W.get(f"{a}.wkv.weight").T), self.W.get(f"{a}.norm.weight"), cfg.norm_eps)
            lat = self.r(lat)
            st.comp_n[l] += lat.shape[0]
            return lat, g0
        kv = x_all @ self.W.get(f"{a}.wkv.weight").T       # fp32 projections in the official code
        sc = x_all @ self.W.get(f"{a}.wgate.weight").T
        kv = np.concatenate([st.pend_kv[l], kv], 0)
        sc = np.concatenate([st.pend_score[l], sc], 0)
        n = kv.shape[0] // r
        st.pend_kv[l], st.pend_score[l] = kv[n * r:], sc[n * r:]
        if n == 0:
            return None, g0
        lat = ops.compress_pool(kv[: n * r], sc[: n * r], r)
        lat = self.r(ops.rmsnorm(self.r(lat), self.W.get(f"{a}.norm.weight"), cfg.norm_eps))
        st.comp_n[l] += n
        return lat, g0

    # ---------------------------------------------------------- indexer
    def _indexer(self, st, l, x, qr, lat, g0, pos, offset):
        cfg = self.cfg
        r = cfg.ratio(l)
        a = f"layers.{l}.attn.indexer"
        rd = cfg.rope_head_dim
        T = x.shape[0]
        end = int(pos[-1]) + 1
        if cfg.is_kv_source(l):
            if lat is not None:
                k = self.norm(self.lin_plain(lat, f"{a}.wk.weight"), f"{a}.k_norm.weight")
                gp = (g0 + np.arange(lat.shape[0])) * r            # group j takes the position of its first token
                c, s = ops.rope_cos_sin(gp, self._inv(l))
                k = ops.apply_rope_tail(k, c, s, rd)
                if self.num.kv_quant:
                    k = nm.fake_quant_fp4(k, 32, "e8m0")
                st.index_k[l][g0:g0 + k.shape[0]] = k
            st.shared["index_k"] = st.index_k[l]
        q = self.lin(qr, f"{a}.wq_b.weight").reshape(T, cfg.index_n_heads, cfg.index_head_dim)
        c, s = self._cs(l, pos)
        q = ops.apply_rope_tail(q, c, s, rd)
        if self.num.kv_quant:
            q = nm.fake_quant_fp4(q, 32, "e8m0")
        nk = end // r
        clen = (pos + 1) // r
        if nk == 0:
            return np.zeros((T, 0), np.int64)
        index_k = st.shared["index_k"][:nk]
        w = self.lin_plain(x, f"{a}.weights_proj.weight") * (cfg.index_head_dim ** -0.5 * cfg.index_n_heads ** -0.5)
        score = ops.indexer_scores(q, index_k, w)
        score = np.where(np.arange(nk)[None, :] >= clen[:, None], -np.inf, score)
        if l == cfg.candidate_source_layer:
            st.shared["candidates"] = ops.select_candidate_blocks(score, clen, cfg.candidate_topk_blocks, cfg.candidate_block_size)
        elif 0 <= cfg.candidate_source_layer < l:
            score = np.where(st.shared["candidates"], score, -np.inf)
        return ops.topk_positions(score, clen, cfg.index_topk, offset)

    # ---------------------------------------------------------- attention
    def attention(self, st: Session, l: int, x, pos, full=None, rect_lo=0, mtp_stage=None):
        """x [T,D] attn normed rows, pos [T] absolute positions. full = (x_all, pos_all) when only a suffix of the rows is
        computed (bounded replay), used by the kv source layer that needs every row. rect_lo = first position that is
        visible to window attention (bounded replay), 0 when off."""
        cfg = self.cfg
        pre = f"layers.{l}.attn" if mtp_stage is None else f"mtp.{mtp_stage}.attn"
        rd, hd, H = cfg.rope_head_dim, cfg.head_dim, cfg.n_heads
        T = x.shape[0]
        c, s = self._cs(l, pos)
        qr = self.norm(self.lin(x, f"{pre}.wq_a.weight"), f"{pre}.q_norm.weight")
        q = self.lin(qr, f"{pre}.wq_b.weight").reshape(T, H, hd)
        q = ops.apply_rope_tail(q, c, s, rd)
        kv = self.norm(self.lin(x, f"{pre}.wkv.weight"), f"{pre}.kv_norm.weight")
        kv = ops.apply_rope_tail(kv, c, s, rd)
        if self.num.kv_quant:
            kv = nm.fake_quant_fp8(kv, 32)
        kv = self.r(kv)
        win = st.win_kv[l]
        win[pos] = kv
        end = int(pos[-1]) + 1
        widx = ops.window_idxs_positions(pos, cfg.window_size)
        if rect_lo > 0:
            widx = np.where(widx < rect_lo, -1, widx)
        kv_all, idxs = win[:end], widx
        r = cfg.ratio(l)
        if r:
            offset = end
            lat, g0 = None, 0
            if cfg.is_kv_source(l):
                xa, pa = full if full is not None else (x, pos)
                lat, g0 = self._compress_step(st, l, xa, pa)
                st.shared["compress_kv"] = st.comp_kv[l]
            if cfg.is_index_source(l):
                cidx = self._indexer(st, l, x, qr, lat, g0, pos, offset)
                st.shared["topk_idxs"] = cidx
            else:
                cidx = st.shared["topk_idxs"]
            if lat is not None:
                gp = (g0 + np.arange(lat.shape[0])) * r
                cc, ss = ops.rope_cos_sin(gp, self._inv(l))
                lat = ops.apply_rope_tail(lat, cc, ss, rd)
                if self.num.kv_quant:
                    lat = nm.fake_quant_fp4(lat, 16, "e4m3")
                st.comp_kv[l][g0:g0 + lat.shape[0]] = lat
            ccount = end // r
            kv_all = np.concatenate([win[:end], st.shared["compress_kv"][:ccount]], 0)
            idxs = np.concatenate([widx, cidx], 1)
        o = ops.sparse_attn(q, kv_all, self.W.get(f"{pre}.attn_sink"), idxs, hd ** -0.5)
        o = self.r(o)
        o = ops.apply_rope_tail(o, c, s, rd, inverse=True)
        o = self.fq8(o.reshape(T, -1)).reshape(T, H, hd)
        o = self.r(ops.grouped_o_projection(o, self.W.get(f"{pre}.wo_a.weight"), cfg.o_groups, cfg.o_lora_rank))
        return self.lin(o, f"{pre}.wo_b.weight")

    # ---------------------------------------------------------- moe
    def expert(self, x, name, weights=None):
        cfg = self.cfg
        g = self.lin(x, f"{name}.w1.weight")
        u = self.lin(x, f"{name}.w3.weight")
        h = ops.swiglu(g, u, cfg.swiglu_limit)
        if weights is not None:
            h = weights[:, None] * h
        return self.lin(self.r(h), f"{name}.w2.weight")

    def moe(self, l, x, image_mask=None, prefix=None, dump: Optional[Dumper] = None, dump_layer=None):
        cfg = self.cfg
        p = prefix or f"layers.{l}"
        E, K = cfg.moe_shape(l)
        bias = self.W.get(f"{p}.ffn.gate.bias")
        if image_mask is not None and f"{p}.ffn.gate.bias_vl" in self.W:
            bias_t = np.where(image_mask[:, None], self.W.get(f"{p}.ffn.gate.bias_vl")[None], bias[None])
        else:
            bias_t = np.broadcast_to(bias, (x.shape[0], E))
        logits = (x @ self.W.get(f"{p}.ffn.gate.weight").T) / cfg.gate_temp
        if cfg.score_func == "softmax":
            scores = ops.softmax(logits)
        elif cfg.score_func == "sigmoid":
            scores = ops.sigmoid(logits)
        else:
            scores = np.sqrt(ops.softplus(logits))
        idx = np.argsort(-(scores + bias_t), axis=-1, kind="stable")[:, :K]
        w = np.take_along_axis(scores, idx, 1)
        if cfg.norm_topk_prob and K > 1:
            w = w / (w.sum(-1, keepdims=True) + 1e-20)
        w = w * cfg.route_scale
        y = np.zeros_like(x, dtype=np.float64)
        for e in np.unique(idx):
            rows, slot = np.nonzero(idx == e)
            out = self.expert(x[rows], f"{p}.ffn.experts.{int(e)}", w[rows, slot])
            y[rows] += out
            if dump is not None and dump_layer is not None and (dump.expert_ids is None or int(e) in dump.expert_ids):
                dump.put(dump_layer, f"expert_{int(e)}_out", out)
                dump.put(dump_layer, f"expert_{int(e)}_rows", rows, extended=True)
        shared = self.expert(x, f"{p}.ffn.shared_experts")
        if dump is not None and dump_layer is not None:
            dump.put(dump_layer, "router_logits", logits)
            dump.put(dump_layer, "router_topk_ids", idx)
            dump.put(dump_layer, "router_topk_w", w, extended=True)
            dump.put(dump_layer, "shared_out", shared, extended=True)
        return self.r(y + shared)

    # ---------------------------------------------------------- block
    def block(self, st, l, h, pre_mix, pos, image_mask=None, dump=None, prefix=None, mtp_stage=None, attn_extra=None,
              dump_layer=None, full=None, rect_lo=0):
        """One block. h [T,hc,D]. pre_mix [T,hc] is the shifted input mix produced by the previous block's ffn hc_mixes.
        Returns (h_out, ffn_pre) ."""
        cfg = self.cfg
        p = prefix or f"layers.{l}"
        hc = cfg.hc_mult
        dl = l if dump_layer is None else dump_layer
        residual = h
        a_pre, a_post, a_comb = ops.hc_mixes(h, self.W.get(f"{p}.hc_attn_fn"), self.W.get(f"{p}.hc_attn_scale"),
                                             self.W.get(f"{p}.hc_attn_base"), hc, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.norm_eps)
        x = self.r(ops.hc_pre(h, pre_mix))
        xn = self.norm(x, f"{p}.attn_norm.weight")
        full_n = None
        if full is not None:   # bounded replay: the first consumer layer also needs the attn normed hidden of every row
            h_full, pm_full, pos_full = full
            xf = self.norm(self.r(ops.hc_pre(h_full, pm_full)), f"{p}.attn_norm.weight")
            full_n = (xf, pos_full)
        if dump is not None:
            dump.put(dl, "hc_in", h)
            dump.put(dl, "attn_norm", xn)
            dump.put(dl, "hc_attn_pre", a_pre, extended=True)
            dump.put(dl, "hc_attn_post", a_post, extended=True)
            dump.put(dl, "hc_attn_comb", a_comb, extended=True)
        if mtp_stage is None:
            y = self.attention(st, l, xn, pos, full=full_n, rect_lo=rect_lo)
        else:
            y = self.dspark_attention(st, mtp_stage, xn, pos, attn_extra)
        if dump is not None:
            dump.put(dl, "attn_out", y)
        h = self.r(ops.hc_post(y, residual, a_post, a_comb))
        residual = h
        f_pre, f_post, f_comb = ops.hc_mixes(h, self.W.get(f"{p}.hc_ffn_fn"), self.W.get(f"{p}.hc_ffn_scale"),
                                             self.W.get(f"{p}.hc_ffn_base"), hc, cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.norm_eps)
        x = self.r(ops.hc_pre(h, a_pre))
        xn = self.norm(x, f"{p}.ffn_norm.weight")
        if dump is not None:
            dump.put(dl, "ffn_norm", xn)
        y = self.moe(l, xn, image_mask, prefix=p, dump=dump, dump_layer=dl)
        if dump is not None:
            dump.put(dl, "moe_out", y)
        h = self.r(ops.hc_post(y, residual, f_post, f_comb))
        if dump is not None:
            dump.put(dl, "layer_out", h)
            dump.put(dl, "pre_mix_out", f_pre, extended=True)
        return h, f_pre

    # ---------------------------------------------------------- engram
    def _engram(self, st, l, h, hash_ids, token_mask):
        cfg = self.cfg
        lay = self.engram_layout
        li = lay.layer_ids.index(l)
        p = f"layers.{l}.engram"
        rows = self.W.q(f"{p}.embed.weight").rows(hash_ids[:, li, :].reshape(-1)).reshape(h.shape[0], lay.n_hash_cols, lay.head_dim)
        rows = self.r(rows)
        wkv = self.W.get(f"{p}.wkv.weight")
        return engram_forward(h, rows, wkv, self.W.get(f"{p}.q_weight"), self.W.get(f"{p}.k_weight"), cfg.hc_mult, cfg.dim,
                              cfg.norm_eps, token_mask)

    # ---------------------------------------------------------- vision
    def encode_image(self, patches, n_h, n_w):
        from . import vision
        return vision.encode_image(self, patches, n_h, n_w)

    # ---------------------------------------------------------- main forward
    def forward(self, st: Session, ids, start_pos: int = 0, images=None, token_types=None, yoco_keep: Optional[int] = None,
                dump: Optional[Dumper] = None, all_logits: bool = False, window_floor: int = 0):
        """Run one chunk. Returns dict(logits, main_hidden, rows). logits: [T,V] if all_logits else [1,V] (last row).
        window_floor: SWA bounded replay after a prefix cache hit (tech report 3.2.2). Window attention of every layer only sees
        keys at positions >= window_floor. Use with a session from clone_global_only(): rows below st.cached_upto are replayed
        (they feed the window KV and the deeper layers but are not added to the global KV again).
        yoco_keep: bounded replay. Only valid for a prompt chunk with start_pos 0. The decoder half (layers >= n_prefill_layer)
        then runs only for the last `yoco_keep` rows and window attention there cannot see earlier rows."""
        cfg = self.cfg
        ids = np.asarray(ids, np.int64)
        T = len(ids)
        pos = np.arange(start_pos, start_pos + T)
        assert pos[-1] < st.max_len
        image_mask = None if token_types is None else (np.asarray(token_types) >= 0)
        engram_mask = None if image_mask is None else ~image_mask
        hashes = st.hasher(ids, start_pos, engram_mask) if st.hasher is not None else None
        h = self.r(self.W.get("embed.weight")[ids])
        if images:
            assert start_pos == 0
            h = self._merge_images(h, images)
        if dump is not None:
            dump.put(0, "embed", h)
        h = np.repeat(h[:, None, :], cfg.hc_mult, axis=1)
        pre_mix = np.zeros((T, cfg.hc_mult))
        pre_mix[:, 0] = 1.0
        main_hiddens = []
        main_pos_rows = None
        st.shared = {}
        npl = cfg.n_prefill_layer
        use_yoco = yoco_keep is not None and npl < cfg.n_layers and T > yoco_keep
        if yoco_keep is not None:
            assert start_pos == 0, "bounded replay applies to a whole prompt in one chunk"
            assert yoco_keep >= cfg.window_size, "keep must cover the sliding window"
        cur_pos, cur_mask, rect_lo = pos, image_mask, 0
        assert not (window_floor and use_yoco), "combine the two replays in a later version" 
        full = None
        for l in range(cfg.n_layers):
            if use_yoco and l == npl:
                r0 = T - yoco_keep
                full = (h, pre_mix, pos)
                keep = slice(r0, T)
                h, pre_mix, cur_pos = h[keep], pre_mix[keep], pos[keep]
                cur_mask = None if image_mask is None else image_mask[keep]
                rect_lo = int(pos[r0])
            blk_full = full if (use_yoco and l == npl) else None
            if self.engram_layout is not None and l in self.engram_layout.layer_ids:
                assert not (use_yoco and l >= npl), "engram in the consumer half is not supported by bounded replay"
                h = self._engram(st, l, h, hashes, engram_mask)
            if l in cfg.dspark_target_layer_ids:
                if main_pos_rows is not None:
                    assert len(cur_pos) == len(main_pos_rows), "dspark target layers must all be on one side of the replay boundary"
                main_pos_rows = cur_pos
                main_hiddens.append(h.mean(axis=1))
            h, pre_mix = self.block(st, l, h, pre_mix, cur_pos, cur_mask, dump=dump, full=blk_full,
                                    rect_lo=max(window_floor, rect_lo if (use_yoco and l >= npl) else 0))
        hf = self.r(ops.hc_pre(h, pre_mix))
        hn = self.norm(hf, "norm.weight")
        rows = hn if all_logits else hn[-1:]
        logits = rows @ self.W.get("head.weight").T
        if dump is not None:
            dump.put(cfg.n_layers, "final_norm", hn)
            dump.put(cfg.n_layers, "logits", logits)
        st.pos = start_pos + T
        return {"logits": logits,
                "main_hidden": (np.concatenate(main_hiddens, -1) if main_hiddens else None),
                "rows": cur_pos, "main_pos": main_pos_rows}

    def _merge_images(self, h, images):
        """images: list of dict(start, patches [n, 3, p, p], n_vit_h, n_vit_w, types [m])"""
        h = h.copy()
        for im in images:
            types = np.asarray(im["types"])
            s = im["start"]
            span = h[s:s + len(types)]
            span[types == 0] = self.W.get("image_start")
            span[types == 3] = self.W.get("image_end")
            span[types == 2] = self.W.get("image_newline")
            span[types == 1] = self.r(self.encode_image(im["patches"], im["n_vit_h"], im["n_vit_w"]))
            h[s:s + len(types)] = span
        return h

    # ---------------------------------------------------------- generation helpers
    def generate_greedy(self, ids, n_new, max_len=None, yoco_keep=None):
        st = self.new_session(max_len or (len(ids) + n_new + 4))
        out = self.forward(st, ids, 0, yoco_keep=yoco_keep)
        toks = []
        for _ in range(n_new):
            t = int(np.argmax(out["logits"][-1]))
            toks.append(t)
            out = self.forward(st, [t], st.pos)
        return toks

    # ================================================================== dspark (block drafter)
    def dspark_attention(self, st, stage, x, pos, extra):
        """x [block, D] normed draft rows. extra = (main_x [Tm, D], main_pos [Tm], prefill flag).
        Prefill (extra.prefill) only seeds the window kv. Decode: the block attends (non causal inside the block) to the
        last `window` main kv rows plus the block's own kv."""
        cfg = self.cfg
        main_x, main_pos, prefill = extra
        l = cfg.n_layers + stage
        pre = f"mtp.{stage}.attn"
        rd, hd, H = cfg.rope_head_dim, cfg.head_dim, cfg.n_heads
        win = st.mtp_win[stage]
        c, s = self._cs(l, main_pos)
        mkv = self.norm(self.lin(main_x, f"{pre}.wkv.weight"), f"{pre}.kv_norm.weight")
        mkv = ops.apply_rope_tail(mkv, c, s, rd)
        if self.num.kv_quant:
            mkv = nm.fake_quant_fp8(mkv, 32)
        win[main_pos] = self.r(mkv)
        if prefill:
            return None
        B = x.shape[0]
        c, s = self._cs(l, pos)
        qr = self.norm(self.lin(x, f"{pre}.wq_a.weight"), f"{pre}.q_norm.weight")
        q = ops.apply_rope_tail(self.lin(qr, f"{pre}.wq_b.weight").reshape(B, H, hd), c, s, rd)
        kv = self.norm(self.lin(x, f"{pre}.wkv.weight"), f"{pre}.kv_norm.weight")
        kv = ops.apply_rope_tail(kv, c, s, rd)
        if self.num.kv_quant:
            kv = nm.fake_quant_fp8(kv, 32)
        kv = self.r(kv)
        last = int(main_pos[-1])
        lo = max(0, last - cfg.window_size + 1)
        wpos = np.arange(lo, last + 1)
        kv_all = np.concatenate([win[wpos], kv], 0)
        idx = np.tile(np.arange(len(kv_all)), (B, 1))
        o = ops.sparse_attn(q, kv_all, self.W.get(f"{pre}.attn_sink"), idx, hd ** -0.5)
        o = self.r(o)
        o = ops.apply_rope_tail(o, c, s, rd, inverse=True)
        o = self.fq8(o.reshape(B, -1)).reshape(B, H, hd)
        o = self.r(ops.grouped_o_projection(o, self.W.get(f"{pre}.wo_a.weight"), cfg.o_groups, cfg.o_lora_rank))
        return self.lin(o, f"{pre}.wo_b.weight")

    def spec_forward(self, st: Session, next_token: int, main_hidden, start_pos: int, dump: Optional[Dumper] = None,
                     prefill: Optional[bool] = None, main_pos=None):
        """Draft one block. next_token = token the main model just predicted for position start_pos+1 (for prefill: the one after
        the prompt). main_hidden [Tm, n_targets*D] from forward()['main_hidden'] (all prompt rows at prefill, one row at decode).
        start_pos 0 / prefill: seeds the window caches, returns None. Else returns dict(ids [block+1], logits [block,V], confidence [block])."""
        cfg = self.cfg
        prefill = (start_pos == 0) if prefill is None else prefill
        B = cfg.dspark_block_size
        Tm = main_hidden.shape[0]
        if main_pos is None:
            main_pos = np.arange(start_pos, start_pos + Tm) if not prefill else np.arange(Tm)
        main_pos = np.asarray(main_pos)
        mx = self.norm(self.lin(main_hidden, "mtp.0.main_proj.weight"), "mtp.0.main_norm.weight")
        ids = np.full(B, cfg.dspark_noise_token_id)
        ids[0] = next_token
        x = self.r(self.W.get("embed.weight")[ids])
        h = np.repeat(x[:, None, :], cfg.hc_mult, axis=1)
        pre_mix = np.zeros((B, cfg.hc_mult))
        pre_mix[:, 0] = 1.0
        bpos = np.arange(int(main_pos[-1]) + 1, int(main_pos[-1]) + 1 + B)
        for i in range(cfg.n_mtp_layers):
            l = cfg.n_layers + i
            if prefill:
                # official: attention only seeds the window cache, activations stay untouched
                xn = self.norm(self.r(ops.hc_pre(h, pre_mix)), f"mtp.{i}.attn_norm.weight")
                self.dspark_attention(st, i, xn, bpos, (mx, main_pos, True))
                continue
            h, pre_mix = self.block(st, l, h, pre_mix, bpos, None, prefix=f"mtp.{i}", mtp_stage=i, attn_extra=(mx, main_pos, False),
                                    dump=dump, dump_layer=l)
        if prefill:
            return None
        last = cfg.n_mtp_layers - 1
        xh = self.r(ops.hc_pre(h, pre_mix))
        logits = self.norm(xh, f"mtp.{last}.norm.weight") @ self.W.get("head.weight").T
        out_ids = np.zeros(B + 1, np.int64)
        out_ids[0] = next_token
        memb = []
        mw_e = self.W.get(f"mtp.{last}.markov_head.embed.weight")
        mw_h = self.W.get(f"mtp.{last}.markov_head.head.weight")
        for i in range(B):
            e = mw_e[out_ids[i]]
            logits[i] = logits[i] + e @ mw_h.T
            memb.append(e)
            out_ids[i + 1] = int(np.argmax(logits[i]))
        conf = np.concatenate([xh, np.stack(memb)], -1) @ self.W.get(f"mtp.{last}.confidence_head.proj.weight").T
        return {"ids": out_ids, "logits": logits, "confidence": conf[:, 0]}
