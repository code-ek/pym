"""Differential test against the OFFICIAL minimal inference code (deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py).

The official file needs CUDA tile kernels, so here its `kernel` module is replaced by plain torch float implementations
(no quantisation) written from the kernel sources. Everything else (Attention, Compressor, Indexer, Block, MoE, Engram, DSpark,
Transformer, vision) is the unmodified official code, run on CPU in float32 with the toy weights dequantised.
Needs torch, sympy, pillow. Run: python tests/official_diff.py [--official-dir DIR]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
DEFAULT_OFFICIAL = os.path.join(ROOT, "_upstream", "hf_flash_1017", "inference")


def install_stub_kernel():
    import torch

    k = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=None, inplace=False):
        assert inplace, "quantised GEMM path is not exercised in float mode"
        return x

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=None):
        assert inplace
        return x

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        m = mixes.float()
        hc = hc_mult
        pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
        post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
        comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
        comb = comb.softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        b, m, h, d = q.shape
        idx = topk_idxs.long()
        valid = idx >= 0
        bi = torch.arange(b)[:, None, None]
        g = kv[bi, idx.clamp(min=0)]                                   # [b,m,K,d]
        s = torch.einsum("bmhd,bmkd->bmhk", q.float(), g.float()) * softmax_scale
        s = s.masked_fill(~valid[:, :, None, :], float("-inf"))
        sink = attn_sink.float().view(1, 1, h, 1).expand(b, m, h, 1)
        p = torch.cat([s, sink], -1).softmax(-1)[..., :-1]
        return torch.einsum("bmhk,bmkd->bmhd", p, g.float()).to(q.dtype)

    def _unused(*a, **kw):
        raise RuntimeError("quantised gemm not available in float mode")

    k.act_quant, k.fp4_act_quant, k.hc_split_sinkhorn, k.sparse_attn = act_quant, fp4_act_quant, hc_split_sinkhorn, sparse_attn
    k.fp4_gemm = k.fp8_gemm = _unused
    sys.modules["kernel"] = k


def load_official(official_dir):
    install_stub_kernel()
    sys.path.insert(0, official_dir)
    import importlib
    import torch
    torch.set_default_dtype(torch.float32)
    om = importlib.import_module("model")
    return om


def to_model_args(om, cfg, layout_rows):
    d = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.name in om.ModelArgs.__dataclass_fields__}
    d.update(dtype="bf16", expert_dtype=None, max_batch_size=1, max_seq_len=cfg.max_seq_len, temperature=0,
             engram_num_embeddings=tuple(layout_rows))
    for k, v in list(d.items()):
        if isinstance(v, list):
            d[k] = tuple(v)
    return om.ModelArgs(**d)


def build_official(om, cfg, W, token_map):
    import torch
    import engram as oeng
    from pymref.engram import EngramLayout
    layout = EngramLayout.from_config(cfg)
    # the official map builder needs the real tokenizer: hand it the toy map instead
    oeng.build_compressed_token_map = lambda tok: (list(map(int, token_map)), int(np.max(token_map)) + 1)
    args = to_model_args(om, cfg, layout.num_embeddings if layout else ())
    torch.manual_seed(0)
    model = om.Transformer(args, tokenizer=object())
    model.float()
    sd = model.state_dict()
    missing, used = [], set()
    with torch.no_grad():
        for name, p in sd.items():
            if name.startswith("mtp.") and name.split(".", 2)[-1] in ("embed.weight", "head.weight"):
                continue  # tied
            if ".engram.embed." in name:
                q = W.q(name.rsplit(".", 1)[0] + ".weight")
                if name.endswith(".weight"):
                    p.copy_(torch.from_numpy(q.data.copy()).view(torch.float8_e4m3fn))
                else:
                    p.copy_(torch.from_numpy(q.scale.copy()).view(torch.float8_e8m0fnu))
                used.add(name)
                continue
            if name in W:
                a = W.get(name)
                if tuple(a.shape) != tuple(p.shape):
                    raise AssertionError(f"shape {name}: {a.shape} vs {tuple(p.shape)}")
                p.copy_(torch.from_numpy(a).to(p.dtype))
                used.add(name)
            else:
                missing.append(name)
    for layer in model.layers:
        if layer.engram is not None:   # the official lookup casts to bf16 (exact for fp8 * 2^k values), widen again for float mode
            layer.engram.embed.forward = (lambda idx, f=layer.engram.embed.forward: f(idx).float())
    return model, missing


def run(official_dir=DEFAULT_OFFICIAL, verbose=True):
    import torch
    from pymref import ModelConfig, Model, toy_weights, FP32, Dumper
    import tempfile
    cfg = ModelConfig.toy()
    W = toy_weights(cfg)
    m = Model(cfg, W, FP32)
    om = load_official(official_dir)
    ref, missing = build_official(om, cfg, W, m.token_map)
    if verbose:
        print("official params without a toy tensor:", missing)
    assert not missing, missing
    # hooks to catch layer outputs
    caps = {}
    for i, layer in enumerate(ref.layers):
        layer.register_forward_hook(lambda mod, inp, out, i=i: caps.__setitem__(i, out[0].detach().double().numpy()[0]))
    rng = np.random.default_rng(123)
    results = {}
    with torch.inference_mode():
        for T in (20, 21, 9):
            ids = rng.integers(3, 500, size=T)
            st = m.new_session(64)
            with tempfile.TemporaryDirectory() as d:
                dump = Dumper(d)
                mine = m.forward(st, ids, 0, dump=dump, all_logits=True)
                dump.close()
                stage_rows = {l: np.fromfile(f"{d}/L{l}_layer_out.f32", np.float32).reshape(T, cfg.hc_mult, cfg.dim) for l in range(cfg.n_layers)}
            ref_ids, ref_logits, ref_main = ref(torch.from_numpy(ids)[None, :], 0)
            for l in range(cfg.n_layers):
                e = np.abs(caps[l] - stage_rows[l]).max() / (np.abs(caps[l]).max() + 1e-12)
                results[f"T{T}_prefill_layer{l}"] = e
            results[f"T{T}_prefill_logits"] = np.abs(ref_logits.double().numpy()[0] - mine["logits"][-1]).max() / np.abs(mine["logits"][-1]).max()
            results[f"T{T}_main_hidden"] = np.abs(ref_main.double().numpy()[0] - mine["main_hidden"]).max() / (np.abs(mine["main_hidden"]).max())
            # dspark prefill seed then decode steps
            ref.forward_spec(ref_ids, ref_main, 0)
            tok = int(ref_ids[0])
            m.spec_forward(st, tok, mine["main_hidden"], 0, prefill=True, main_pos=mine["main_pos"])
            for step in range(6):
                pos = T + step
                ref_ids, ref_logits, ref_main = ref(torch.tensor([[tok]]), pos)
                o = m.forward(st, [tok], pos)
                results[f"T{T}_decode{step}_logits"] = np.abs(ref_logits.double().numpy()[0] - o["logits"][-1]).max() / np.abs(o["logits"][-1]).max()
                nxt = int(ref_ids[0])
                assert nxt == int(np.argmax(o["logits"][-1])), (T, step, nxt, int(np.argmax(o["logits"][-1])))
                rs = ref.forward_spec(ref_ids, ref_main, pos)
                ms = m.spec_forward(st, nxt, o["main_hidden"], pos)
                results[f"T{T}_spec{step}_logits"] = np.abs(rs[1].double().numpy()[0] - ms["logits"]).max() / np.abs(ms["logits"]).max()
                results[f"T{T}_spec{step}_conf"] = np.abs(rs[2].double().numpy()[0] - ms["confidence"]).max() / (np.abs(ms["confidence"]).max() + 1e-12)
                assert list(rs[0][0].numpy()) == list(ms["ids"]), (T, step, rs[0], ms["ids"])
                tok = nxt
    results.update(run_image_case(m, ref, om, cfg, caps))
    return results


def run_image_case(m, ref, om, cfg, caps):
    """image span in the prompt: vision tower, aligner, separate router bias for image tokens, engram mask"""
    import torch
    import tempfile
    from pymref import Dumper
    res = {}
    rng = np.random.default_rng(7)
    n_vit_h, n_vit_w = 6, 4
    r = cfg.vision_downsample_ratio
    n_llm_h, n_llm_w = -(-n_vit_h // r), -(-n_vit_w // r)
    types = np.array([0] + ([1] * n_llm_w + [2]) * n_llm_h + [3])
    patches = rng.normal(size=(n_vit_h * n_vit_w, 3, cfg.vision_patch_size, cfg.vision_patch_size)) * 0.6
    start = 3
    T = 26
    ids = rng.integers(3, 500, size=T)
    ids[start:start + len(types)] = cfg.image_token_id
    ttypes = np.full(T, -1)
    ttypes[start:start + len(types)] = types
    st = m.new_session(64)
    with tempfile.TemporaryDirectory() as d:
        dump = Dumper(d)
        mine = m.forward(st, ids, 0, images=[dict(start=start, patches=patches, n_vit_h=n_vit_h, n_vit_w=n_vit_w, types=types)],
                         token_types=ttypes, dump=dump, all_logits=True)
        dump.close()
        mine_layers = {l: np.fromfile(f"{d}/L{l}_layer_out.f32", np.float32).reshape(T, cfg.hc_mult, cfg.dim) for l in range(cfg.n_layers)}
    import image_processor as _ip
    oim = _ip.ImageInput(start=start, patches=torch.from_numpy(patches).float(), n_vit_h=n_vit_h, n_vit_w=n_vit_w,
                        types=torch.from_numpy(types))
    with torch.inference_mode():
        _, ref_logits, _ = ref(torch.from_numpy(ids)[None], 0, images=[[oim]], token_types=torch.from_numpy(ttypes)[None])
    for l in range(cfg.n_layers):
        res[f"image_layer{l}"] = np.abs(caps[l] - mine_layers[l]).max() / np.abs(caps[l]).max()
    res["image_logits"] = np.abs(ref_logits.double().numpy()[0] - mine["logits"][-1]).max() / np.abs(mine["logits"][-1]).max()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-dir", default=DEFAULT_OFFICIAL)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = run(a.official_dir)
    worst = max(res.values())
    for k, v in res.items():
        if v > a.tol or a.all:
            print(f"{k:34s} rel err {v:.3e}")
    print(f"WORST rel err {worst:.3e} over {len(res)} comparisons (tolerance {a.tol:g})")
    sys.exit(0 if worst <= a.tol else 1)
