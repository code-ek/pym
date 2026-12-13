"""Engram: n-gram hash lookups added into the residual stream (layers 1 and 14 of the real model).

Pieces
  1. token map: token id -> compressed id (tokens that normalise alike collapse). Real map needs the tokenizer
     (build_compressed_token_map, optional `tokenizers` package). The toy uses a fixed modulo map.
  2. layout: for every engram layer and every (n-gram size 2..N, head) a distinct PRIME bucket count, drawn in order
     starting above engram_vocab_size, never reused. Table rows per layer = sum of that layer's primes.
  3. hash: id of the n-gram ending at a position = ((c0*m0) xor (c1*m1) xor ... ) mod prime + offset,
     where c_k is the compressed id k positions back and m_k a per layer odd multiplier from a seeded PRNG.
  4. gate + add into the residual stream (Engram forward).
Written from the official engram.py / model.py (MIT) in our own words and checked against the real
`engram_num_embeddings` of the shipped config (see tests).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import ops

# ---------------------------------------------------------------- primes
def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24 (bases below are enough for 64 bit)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(start: int, seen: set) -> int:
    """smallest prime strictly above start that has not been handed out yet"""
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


@dataclass(frozen=True)
class EngramLayout:
    layer_ids: tuple
    max_ngram_size: int
    n_heads: int
    head_dim: int
    primes: tuple          # [layer][ngram-1][head] bucket count
    num_embeddings: tuple  # rows per layer = sum of its primes

    @property
    def n_hash_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    @classmethod
    def from_config(cls, cfg):
        ids = tuple(cfg.engram_layer_ids)
        if not ids:
            return None
        seen: set = set()
        primes = []
        for _ in ids:
            per_ngram = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                cur, sizes = cfg.engram_vocab_size - 1, []
                for _ in range(cfg.engram_n_heads):
                    cur = next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        rows = tuple(sum(sum(g) for g in layer) for layer in primes)
        return cls(ids, cfg.engram_max_ngram_size, cfg.engram_n_heads, cfg.engram_head_dim, tuple(primes), rows)

    def offsets(self) -> np.ndarray:
        """[layer, n_hash_cols] start row of each (ngram, head) bucket range inside the layer's table"""
        out = []
        for layer in self.primes:
            flat = [p for g in layer for p in g]
            out.append(np.concatenate([[0], np.cumsum(flat[:-1])]))
        return np.array(out, np.int64)

    def prime_array(self) -> np.ndarray:
        """[layer, ngram-1, heads]"""
        return np.array(self.primes, np.int64)


# ---------------------------------------------------------------- multipliers
def _numpy_default_rng_multipliers(seed, size, high):
    return np.random.default_rng(seed).integers(low=0, high=high, size=(size,), dtype=np.int64)


def hash_multipliers(layer_ids, max_ngram_size, compressed_vocab) -> np.ndarray:
    """[layer, max_ngram_size] odd int64. Official: numpy default_rng(10007 * layer_id).integers(0, bound), *2+1,
    bound = max(1, (int64max // compressed_vocab) // 2) so token * multiplier cannot overflow.
    NOTE this uses numpy's PCG64 stream. Rust / CUDA ports must read the table from the fixtures, not regenerate it."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    rows = [_numpy_default_rng_multipliers(10007 * l, max_ngram_size, bound) * 2 + 1 for l in layer_ids]
    return np.stack(rows)


# ---------------------------------------------------------------- token map
def toy_token_map(vocab_size: int, compressed: int) -> np.ndarray:
    return (np.arange(vocab_size, dtype=np.int64) * 7 + 3) % compressed


def build_compressed_token_map(tokenizer_json_path: str):
    """Real token map from tokenizer.json (needs the `tokenizers` package). Returns (lookup list, compressed vocab size).
    Tokens whose decoded text is identical after NFKC, NFD, strip accents, lowercase, whitespace collapse, strip share an id.
    A token that decodes to a partial utf-8 byte (contains U+FFFD) keeps its own raw token string as key."""
    from tokenizers import Tokenizer, Regex, normalizers
    tok = Tokenizer.from_file(tokenizer_json_path)
    sentinel = ""
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " "),
    ])
    n = tok.get_vocab_size(with_added_tokens=True)
    key_to_new, lookup = {}, [0] * n
    for tid in range(n):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid)
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


# ---------------------------------------------------------------- hashing
class NgramHasher:
    """Stateful over a whole sequence (prefill then decode). Holds the compressed id history by absolute position."""
    DEAD = -1

    def __init__(self, cfg, layout: EngramLayout, token_map: np.ndarray, max_len: int):
        self.layout = layout
        self.token_map = np.asarray(token_map, np.int64)
        cvocab = int(self.token_map.max()) + 1
        self.pad_id = int(self.token_map[cfg.engram_pad_id])
        self.multipliers = hash_multipliers(layout.layer_ids, layout.max_ngram_size, max(cvocab, cfg.engram_compressed_vocab_size))
        self.offsets = layout.offsets()
        self.primes = layout.prime_array()
        self.cache = np.full(max_len, self.DEAD, np.int64)

    def __call__(self, input_ids: np.ndarray, start_pos: int, token_mask=None) -> np.ndarray:
        """input_ids [T] -> hash ids [T, n_layers, n_hash_cols] int64. token_mask [T] bool False = image token (takes no part)."""
        ids = np.asarray(input_ids, np.int64)
        T = len(ids)
        comp = self.token_map[ids]
        if token_mask is not None:
            comp = np.where(token_mask, comp, self.DEAD)
        self.cache[start_pos:start_pos + T] = comp
        pos = np.arange(start_pos, start_pos + T)
        blocked = np.zeros(T, bool)
        toks = []
        for shift in range(self.layout.max_ngram_size):
            src = self.cache[np.clip(pos - shift, 0, None)]
            blocked = blocked | (pos < shift) | (src == self.DEAD)
            toks.append(np.where(blocked, self.pad_id, src))
        toks = np.stack(toks, -1)                                       # [T, N]
        prod = toks[:, None, :] * self.multipliers[None, :, :]          # [T, L, N] int64
        rolling = prod[..., 0]
        outs = []
        for i in range(1, self.layout.max_ngram_size):
            rolling = np.bitwise_xor(rolling, prod[..., i])
            outs.append(rolling[..., None] % self.primes[None, :, i - 1, :])   # [T, L, heads]
        return np.concatenate(outs, -1) + self.offsets[None]


# ---------------------------------------------------------------- forward
def engram_forward(h, hash_rows, wkv, q_weight, k_weight, hc, dim, eps, token_mask=None, clamp_value=1e-6):
    """h [T, hc, D] residual stream. hash_rows [T, n_hash_cols, head_dim] = dequantised table rows (already looked up).
    wkv [dim*(hc+1), n_hash_cols*head_dim]. Returns the stream with the memory added.
      kv = wkv @ flatten(rows),  key = kv[:hc*D] reshaped [hc, D],  value = kv[hc*D:] [D]
      for every token and every copy c:  rstd = rsqrt(mean(h_c^2)+eps) * rsqrt(mean(key_c^2)+eps)
        dot = sum_d(h_c * q*k_weight_c * key_c) * rstd / sqrt(D)
        gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))          (signed sqrt, then sigmoid)
      h_c += gate * value
    Positions with token_mask False (image tokens) get gate 0."""
    T = h.shape[0]
    kv = hash_rows.reshape(T, -1) @ wkv.T
    key = kv[:, :hc * dim].reshape(T, hc, dim)
    value = kv[:, hc * dim:]
    weight = q_weight * k_weight
    rstd = 1.0 / np.sqrt(np.mean(h * h, -1) + eps) / np.sqrt(np.mean(key * key, -1) + eps)     # [T, hc]
    dot = np.sum(h * weight[None] * key, -1) * rstd * dim ** -0.5
    gate = ops.sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), clamp_value)), dot))
    if token_mask is not None:
        gate = np.where(token_mask[:, None], gate, 0.0)
    return h + gate[..., None] * value[:, None, :]
