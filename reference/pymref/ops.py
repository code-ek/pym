"""Pure operators of the V4.1 forward pass (numpy). One function per kernel-sized piece of math.

Every function here is also a fixture source (see fixtures.py), so keep them small, pure and free of model state.
Shapes use T for tokens, D for model dim, H for heads, C for the hyper connection copies (hc_mult).
The math follows the official minimal inference code (MIT) and was cross checked against DeepInfer (Apache-2.0),
written out again in our own structure. Tie breaking rule used everywhere: lower index wins.
"""
from __future__ import annotations

import math
import numpy as np

NEG_INF = -np.inf


# ====================================================================== norms and activations
def rmsnorm(x, weight, eps):
    """y = weight * x / sqrt(mean(x^2) + eps), statistics over the last axis (official computes it in fp32)."""
    x = np.asarray(x)
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    return weight * (x / np.sqrt(var + eps))


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x, threshold=20.0):
    """torch.nn.functional.softplus(beta=1, threshold=20): linear above the threshold."""
    x = np.asarray(x)
    return np.where(x > threshold, x, np.log1p(np.exp(np.minimum(x, threshold))))


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu_exact(x):
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


# ====================================================================== rotary embedding
def rope_inv_freq(dim, base, original_seq_len=0, factor=1.0, beta_fast=32, beta_slow=1):
    """Inverse frequencies [dim/2]. With original_seq_len > 0 this is YaRN as used by the model:
    dims whose wavelength fits the training context keep their frequency, dims far beyond it are divided by `factor`,
    a linear ramp between beta_fast and beta_slow blends them. No attention mscale is applied (DeepInfer: mscale False)."""
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / max(high - low, 1e-3), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


def rope_cos_sin(positions, inv_freq):
    """cos, sin of position * inv_freq, shapes [len(positions), dim/2]. Angles are formed in float64."""
    ang = np.asarray(positions, np.float64)[:, None] * inv_freq[None, :]
    return np.cos(ang), np.sin(ang)


def apply_rope_tail(x, cos, sin, rd, inverse=False):
    """Rotate the LAST rd entries of x as adjacent pairs (x[2i], x[2i+1]) = complex number, multiply by e^{i theta_i}.
    x: [T, ..., d]. cos/sin: [T, rd/2]. inverse=True conjugates (removes the rotation). Returns a new array."""
    x = np.array(x, copy=True)
    t = x[..., -rd:]
    extra = x.ndim - 2
    c = cos.reshape((cos.shape[0],) + (1,) * extra + (rd // 2,))
    s = sin.reshape((sin.shape[0],) + (1,) * extra + (rd // 2,))
    if inverse:
        s = -s
    a = t[..., 0::2].copy()
    b = t[..., 1::2].copy()
    t[..., 0::2] = a * c - b * s
    t[..., 1::2] = a * s + b * c
    x[..., -rd:] = t
    return x


# ====================================================================== hyper connections
def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc=4, iters=20, eps=1e-6):
    """mixes [T, (2+hc)*hc] -> pre [T,hc], post [T,hc], comb [T,hc,hc].
    pre  = sigmoid(m[:hc]*scale0 + base[:hc]) + eps
    post = 2*sigmoid(m[hc:2hc]*scale1 + base[hc:2hc])
    comb = m[2hc:].reshape(hc,hc)*scale2 + base[2hc:], softmax over the last axis, +eps, then
           column normalise (divide by col sum + eps), then (iters-1) times: row normalise, column normalise."""
    mixes = np.asarray(mixes)
    pre = sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * sigmoid(mixes[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[:, 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).reshape(-1, hc, hc)
    comb = softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre, post, comb


def hc_mixes(x, hc_fn, hc_scale, hc_base, hc, iters, eps, norm_eps):
    """x [T, hc, D] (the residual stream copies). Normalise the flattened hc*D vector, project with hc_fn [(2+hc)*hc, hc*D]."""
    T = x.shape[0]
    xf = x.reshape(T, -1)
    rstd = 1.0 / np.sqrt(np.mean(np.square(xf), -1, keepdims=True) + norm_eps)
    mixes = (xf @ hc_fn.T) * rstd
    return hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, iters, eps)


def hc_pre(x, pre):
    """collapse the copies: y = sum_c pre[c] * x[c]. x [T,hc,D], pre [T,hc] -> [T,D]"""
    return np.sum(pre[..., None] * x, axis=1)


def hc_post(y, residual, post, comb):
    """expand a sublayer output back to hc copies: out[j] = post[j]*y + sum_a comb[a,j]*residual[a].
    y [T,D], residual [T,hc,D], post [T,hc], comb [T,hc,hc] (comb[a,j] = weight from old copy a to new copy j)."""
    return post[..., None] * y[:, None, :] + np.einsum("taj,tad->tjd", comb, residual)


# ====================================================================== MoE
def router_topk(scores, bias, k):
    """indices of the k largest (scores + bias) per row, lower index wins ties. Returns [T,k]."""
    sel = scores + bias
    order = np.argsort(-sel, axis=-1, kind="stable")
    return order[:, :k]


def gate(x, weight, bias, topk, score_func="sqrtsoftplus", gate_temp=1.0, norm_topk_prob=True, route_scale=1.0):
    """x [T,D] (fp32), weight [E,D], bias [E] -> (weights [T,k], indices [T,k], scores [T,E], logits [T,E]).
    The bias only steers WHICH experts are picked. The weights come from the unbiased scores."""
    logits = (x @ weight.T) / gate_temp
    if score_func == "softmax":
        scores = softmax(logits, -1)
    elif score_func == "sigmoid":
        scores = sigmoid(logits)
    else:
        scores = np.sqrt(softplus(logits))
    idx = router_topk(scores, bias, topk)
    w = np.take_along_axis(scores, idx, axis=1)
    if norm_topk_prob and topk > 1:
        w = w / (w.sum(-1, keepdims=True) + 1e-20)
    return w * route_scale, idx, scores, logits


def swiglu(gate_pre, up_pre, limit):
    """SwiGLU with the training clamps: up clamped on both sides, gate only from above (only when limit > 0)."""
    if limit and limit > 0:
        up_pre = np.clip(up_pre, -limit, limit)
        gate_pre = np.minimum(gate_pre, limit)
    return silu(gate_pre) * up_pre


# ====================================================================== sparse attention
def sparse_attn(q, kv, sink, idxs, scale):
    """Attention of every query row over an explicit list of key rows of ONE shared K=V head.
    q [T,H,d], kv [N,d], sink [H], idxs [T,K] int (-1 = empty slot). Output [T,H,d].
    score_j = scale * q.kv[idx_j], softmax over the valid slots PLUS one extra logit `sink[h]` whose value row is zero:
        o = sum_j exp(s_j - m) kv_j / (sum_j exp(s_j - m) + exp(sink - m)),  m = max_j s_j
    A row with no valid slot returns zeros (the kernel's finite -1e30 convention)."""
    T, H, d = q.shape
    out = np.zeros((T, H, d), q.dtype)
    for t in range(T):
        ix = idxs[t]
        valid = ix >= 0
        if not valid.any():
            continue
        kvt = kv[ix[valid]]                                # [n,d]
        s = np.einsum("hd,nd->hn", q[t], kvt) * scale      # [H,n]
        m = s.max(-1, keepdims=True)
        e = np.exp(s - m)
        den = e.sum(-1, keepdims=True) + np.exp(sink[:, None] - m)
        out[t] = (e / den) @ kvt
    return out


def window_idxs_positions(positions, win):
    """For absolute query positions p (array), the absolute key positions p-win+1..p clipped at 0 (padded with -1 at the front)."""
    positions = np.asarray(positions)
    ar = positions[:, None] - (win - 1) + np.arange(win)[None, :]
    return np.where(ar < 0, -1, ar).astype(np.int64)


def window_idxs_ring_prefill(seqlen, win):
    """Official ring layout, prefill from position 0: row t lists slot indices (== positions, the chunk is the cache)."""
    end = np.arange(seqlen)[:, None]
    idxs = np.clip(end - win + 1, 0, None) + np.arange(min(seqlen, win))[None, :]
    return np.where(idxs > end, -1, idxs).astype(np.int64)


def window_idxs_ring_decode(start_pos, win):
    """Official ring layout, one decode query at absolute position start_pos: all `win` slots listed oldest first,
    slots not yet written marked -1. Slot s holds position p with p % win == s and p <= start_pos."""
    oldest = start_pos % win + 1
    idxs = np.concatenate([np.arange(oldest, win), np.arange(oldest)])
    idxs = np.where(idxs > start_pos, -1, idxs)
    return idxs.astype(np.int64)[None, :]


def grouped_o_projection(o, wo_a, n_groups, o_lora):
    """o [T, H, d]  -> heads are split into n_groups consecutive groups, group g only sees its own heads.
    wo_a [n_groups*o_lora, H*d/n_groups]. Returns [T, n_groups*o_lora]."""
    T = o.shape[0]
    og = o.reshape(T, n_groups, -1)
    w = wo_a.reshape(n_groups, o_lora, -1)
    return np.einsum("tgd,grd->tgr", og, w).reshape(T, -1)


# ====================================================================== compressor
def compress_pool(kv, score, ratio):
    """Learned softmax pooling of `ratio` consecutive tokens into one latent, per channel.
    kv, score [n*ratio, d] -> [n, d]:  out[g,c] = sum_t kv[g*ratio+t,c] * softmax_t(score[g*ratio+t,c])"""
    n = kv.shape[0] // ratio
    k = kv[: n * ratio].reshape(n, ratio, -1)
    s = score[: n * ratio].reshape(n, ratio, -1)
    return np.sum(k * softmax(s, axis=1), axis=1)


# ====================================================================== indexer
def indexer_scores(q, k, weights):
    """q [T,Hi,di], k [N,di], weights [T,Hi] (already scaled) -> scores [T,N] = sum_h relu(q_h . k_n) * w_h"""
    s = np.einsum("thd,nd->thn", q, k)
    return np.sum(np.maximum(s, 0.0) * weights[:, :, None], axis=1)


def select_candidate_blocks(scores, compress_lens, topk_blocks, block_size):
    """Level one of the hierarchical indexer. scores [T,N] with unreachable positions already -inf.
    compress_lens [T] = number of reachable compressed positions of each query.
    Each block of `block_size` consecutive positions is scored by its best position, the block holding the query's
    newest position is pinned in (score +inf), the best `topk_blocks` blocks are kept. Returns bool mask [T,N]."""
    T, N = scores.shape
    pad = (-N) % block_size
    sp = np.concatenate([scores, np.full((T, pad), NEG_INF)], axis=1)
    bs = sp.reshape(T, -1, block_size).max(-1)                       # [T, nb]
    nb = bs.shape[1]
    last = (np.asarray(compress_lens) - 1) // block_size
    bs = np.where(np.arange(nb)[None, :] == last[:, None], np.inf, bs)
    k = min(topk_blocks, nb)
    order = np.argsort(-bs, axis=1, kind="stable")[:, :k]
    keep = np.zeros((T, nb), bool)
    rows = np.arange(T)[:, None]
    ok = np.take_along_axis(bs, order, 1) > NEG_INF
    keep[rows, order] = ok
    return np.repeat(keep, block_size, axis=1)[:, :N]


def topk_positions(scores, compress_lens, k, offset):
    """Final level: k best scores per row, re-sorted by position. Slots whose position is not reachable
    (>= compress_lens) become -1, the rest are shifted by `offset` (the row index of the first compressed key in the kv list)."""
    T, N = scores.shape
    k = min(k, N)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    order = np.sort(order, axis=1)
    cl = np.asarray(compress_lens)[:, None]
    return np.where(order < cl, order + offset, -1).astype(np.int64)
