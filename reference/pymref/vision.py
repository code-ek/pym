"""Vision tower: DeepSeek-ViT (full bidirectional attention, 2D rope) and the 3x3 aligner.
Written from the official vision.py (MIT). Patches are [n, 3, p, p] already normalised to (x-0.5)/0.5."""
from __future__ import annotations
import numpy as np
from . import ops


def vision_cos_sin(n_h, n_w, dim, theta):
    inv = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    hpos = np.repeat(np.arange(n_h)[:, None], n_w, 1).reshape(-1)
    wpos = np.repeat(np.arange(n_w)[None, :], n_h, 0).reshape(-1)
    freqs = np.stack([hpos, wpos], -1)[:, :, None].astype(np.float64) * inv      # [n, 2, dim/2]
    freqs = freqs.reshape(len(hpos), -1)                                        # [n, dim]
    return np.cos(freqs)[:, None, :], np.sin(freqs)[:, None, :]


def apply_rotary_halves(x, cos, sin):
    """neox style: x split into two halves (x1, x2), out = (x1 cos - x2 sin, x2 cos + x1 sin)"""
    x1, x2 = np.split(x, 2, axis=-1)
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def vit(model, patches, n_h, n_w):
    cfg, W = model.cfg, model.W
    vd, nh = cfg.vision_dim, cfg.vision_n_heads
    hd = vd // nh
    x = patches.reshape(patches.shape[0], -1) @ W.get("vision.patch_embed.proj.weight").T + W.get("vision.patch_embed.proj.bias")
    cos, sin = vision_cos_sin(n_h, n_w, hd // 2, cfg.vision_rope_theta)
    n = x.shape[0]
    for i in range(cfg.vision_n_layers):
        b = f"vision.blocks.{i}"
        h = ops.rmsnorm(x, W.get(f"{b}.norm1.weight"), 1e-6)
        qkv = h @ W.get(f"{b}.attn.wqkv.weight").T + W.get(f"{b}.attn.wqkv.bias")
        q, k, v = (t.reshape(n, nh, hd) for t in np.split(qkv, 3, axis=-1))
        q, k = apply_rotary_halves(q, cos, sin), apply_rotary_halves(k, cos, sin)
        s = np.einsum("qhd,khd->hqk", q, k) * hd ** -0.5
        o = np.einsum("hqk,khd->qhd", ops.softmax(s, -1), v).reshape(n, -1)
        x = x + o @ W.get(f"{b}.attn.wo.weight").T + W.get(f"{b}.attn.wo.bias")
        h = ops.rmsnorm(x, W.get(f"{b}.norm2.weight"), 1e-6)
        g, u = np.split(h @ W.get(f"{b}.mlp.w1.weight").T, 2, axis=-1)
        x = x + (ops.silu(g) * u) @ W.get(f"{b}.mlp.w2.weight").T
    return ops.rmsnorm(x, W.get("vision.norm.weight"), 1e-6)


def aligner(model, x, n_h, n_w):
    """x [n_h*n_w, vd] -> [ceil(n_h/r)*ceil(n_w/r), D]. Windows r x r, flattened channel major (c, kh, kw) like F.unfold."""
    cfg, W = model.cfg, model.W
    r = cfg.vision_downsample_ratio
    c = x.shape[-1]
    g = x.reshape(n_h, n_w, c).transpose(2, 0, 1)                     # [c, h, w]
    g = np.pad(g, ((0, 0), (0, -n_h % r), (0, -n_w % r)))
    H, Wd = g.shape[1] // r, g.shape[2] // r
    g = g.reshape(c, H, r, Wd, r).transpose(1, 3, 0, 2, 4).reshape(H * Wd, c * r * r)
    y = g @ W.get("aligner.w1.weight").T + W.get("aligner.w1.bias")
    return ops.gelu_exact(y) @ W.get("aligner.w2.weight").T + W.get("aligner.w2.bias")


def encode_image(model, patches, n_h, n_w):
    return aligner(model, vit(model, patches, n_h, n_w), n_h, n_w)
