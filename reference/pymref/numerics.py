"""Low precision number formats, written from their definitions (numpy only).

Formats used by the V4.1 checkpoint and kernels:
  bf16      : 8 bit exponent, 7 bit mantissa (round to nearest even from float32)
  fp8 e4m3fn: 1-4-3, bias 7, max 448, no infinity, NaN = S.1111.111  (activations, dense weights, KV window)
  e8m0      : unsigned exponent only, value 2^(byte-127), byte 255 = NaN (all block scales)
  fp4 e2m1  : 1-2-1, magnitudes {0,.5,1,1.5,2,3,4,6}, packed two per byte, LOW nibble = even element
              (routed expert weights, indexer q/k, compressed main KV)

Every encoder rounds to nearest, ties to the even code, and saturates (clamps) instead of overflowing.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ code tables
def _e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float64)
    for code in range(256):
        s = -1.0 if code & 0x80 else 1.0
        e = (code >> 3) & 0xF
        m = code & 0x7
        if e == 0xF and m == 0x7:
            t[code] = np.nan
        elif e == 0:
            t[code] = s * (m / 8.0) * 2.0 ** (1 - 7)
        else:
            t[code] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3_VALUES = _e4m3_table()                      # [256], float64, index = byte
E4M3_MAX = 448.0
FP4_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float64)  # [16], index = nibble
FP4_MAX = 6.0
_E4M3_POS_CODES = np.arange(0, 127)              # finite non-negative codes 0x00..0x7E
_E4M3_POS_VALUES = E4M3_VALUES[_E4M3_POS_CODES]
_FP4_POS_VALUES = FP4_VALUES[:8]


def _round_to_table(mag: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """index of nearest table value for non-negative magnitudes, ties to even index."""
    mag = np.asarray(mag, np.float64)
    hi = np.searchsorted(vals, mag, side="left")           # first vals[hi] >= mag
    hi = np.clip(hi, 0, len(vals) - 1)
    lo = np.clip(hi - 1, 0, len(vals) - 1)
    dlo = mag - vals[lo]
    dhi = vals[hi] - mag
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0))
    idx = np.where(pick_hi, hi, lo)
    idx = np.where(mag >= vals[-1], len(vals) - 1, idx)    # saturate
    return idx


# ------------------------------------------------------------------ bf16
def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float values to the nearest bfloat16 (ties to even), return them as the same float dtype."""
    x32 = np.asarray(x, np.float32)
    b = x32.view(np.uint32).astype(np.uint64)
    finite = np.isfinite(x32)
    rounding = ((b >> 16) & 1) + 0x7FFF
    out = ((b + rounding) >> 16) << 16
    out = np.where(finite, out, b & 0xFFFF0000).astype(np.uint32)
    res = out.view(np.float32)
    return res.astype(np.asarray(x).dtype if np.asarray(x).dtype in (np.float32, np.float64) else np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """uint16 bit patterns of bf16(x)."""
    r = to_bf16(np.asarray(x, np.float32)).astype(np.float32)
    return (r.view(np.uint32) >> 16).astype(np.uint16)


def bf16_from_bits(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------------ fp8 e4m3
def encode_e4m3(x: np.ndarray) -> np.ndarray:
    """float -> uint8 code, saturating at +-448, NaN stays NaN (0x7F)."""
    x = np.asarray(x, np.float64)
    sign = np.signbit(x)
    idx = _round_to_table(np.abs(np.nan_to_num(x, nan=0.0)), _E4M3_POS_VALUES)
    code = _E4M3_POS_CODES[idx].astype(np.uint8)
    code = np.where(sign, code | 0x80, code).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), code)


def decode_e4m3(code: np.ndarray) -> np.ndarray:
    return E4M3_VALUES[np.asarray(code, np.uint8)]


def round_e4m3(x: np.ndarray) -> np.ndarray:
    return decode_e4m3(encode_e4m3(x))


# ------------------------------------------------------------------ e8m0 scale
def e8m0_decode(byte: np.ndarray) -> np.ndarray:
    b = np.asarray(byte, np.uint8).astype(np.int32)
    v = np.exp2((b - 127).astype(np.float64))
    return np.where(b == 255, np.nan, v)


def round_scale_pow2(amax: np.ndarray, max_inv: float) -> np.ndarray:
    """The kernels' `fast_round_scale`: 2^ceil(log2(amax * max_inv)) computed on float32 bits.
    Returns the power-of-two scale as float64. Exactly what ue8m0 stores."""
    v = (np.asarray(amax, np.float64) * max_inv).astype(np.float32)
    bits = v.view(np.uint32)
    exp = ((bits >> 23) & 0xFF).astype(np.int64)
    man = (bits & ((1 << 23) - 1)).astype(np.int64)
    e = exp - 127 + (man != 0)
    return np.exp2(e.astype(np.float64))


def e8m0_encode_pow2(scale: np.ndarray) -> np.ndarray:
    """power of two float -> e8m0 byte."""
    e = np.round(np.log2(np.asarray(scale, np.float64))).astype(np.int64) + 127
    return np.clip(e, 0, 254).astype(np.uint8)


# ------------------------------------------------------------------ fp4 e2m1
def encode_fp4(x: np.ndarray) -> np.ndarray:
    """float -> nibble (uint8 0..15), saturating at +-6."""
    x = np.asarray(x, np.float64)
    sign = np.signbit(x)
    idx = _round_to_table(np.abs(x), _FP4_POS_VALUES).astype(np.uint8)
    return np.where(sign, idx | 8, idx).astype(np.uint8)


def decode_fp4(nib: np.ndarray) -> np.ndarray:
    return FP4_VALUES[np.asarray(nib, np.uint8)]


def pack_fp4(nibbles: np.ndarray) -> np.ndarray:
    """[..., n] nibbles -> [..., n/2] bytes, element 2j in the low nibble, 2j+1 in the high nibble."""
    n = np.asarray(nibbles, np.uint8)
    assert n.shape[-1] % 2 == 0
    return (n[..., 0::2] | (n[..., 1::2] << 4)).astype(np.uint8)


def unpack_fp4(packed: np.ndarray) -> np.ndarray:
    p = np.asarray(packed, np.uint8)
    out = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), np.uint8)
    out[..., 0::2] = p & 0x0F
    out[..., 1::2] = p >> 4
    return out


# ------------------------------------------------------------------ block fake quantization (kernel semantics)
def act_quant_fp8(x: np.ndarray, block: int = 32, pow2_scale: bool = True):
    """Official `act_quant(x, block, scale_fmt=ue8m0)` returning (codes uint8, scale float64 [.., n/block]).
    amax is floored at 1e-4. scale = 2^ceil(log2(amax/448)) when pow2_scale else amax/448."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    assert n % block == 0
    xb = x.reshape(x.shape[:-1] + (n // block, block))
    amax = np.maximum(np.abs(xb).max(-1), 1e-4)
    s = round_scale_pow2(amax, 1.0 / E4M3_MAX) if pow2_scale else amax / E4M3_MAX
    q = np.clip(xb / s[..., None], -E4M3_MAX, E4M3_MAX)
    codes = encode_e4m3(q)
    return codes.reshape(x.shape), s


def fake_quant_fp8(x: np.ndarray, block: int = 32) -> np.ndarray:
    """quantize then dequantize (what `act_quant(..., inplace=True)` does to the values)."""
    codes, s = act_quant_fp8(x, block)
    xb = decode_e4m3(codes).reshape(codes.shape[:-1] + (-1, block))
    return (xb * s[..., None]).reshape(codes.shape).astype(np.asarray(x).dtype)


def fp4_quant(x: np.ndarray, block: int = 32, scale_kind: str = "e8m0"):
    """Official `fp4_act_quant`. scale_kind 'e8m0': scale = 2^ceil(log2(amax/6)) with amax floored at 6*2^-126 (indexer q/k).
    scale_kind 'e4m3': scale = e4m3_round(amax/6) with amax floored at 6*2^-9 (compressed main KV, block 16).
    Returns (nibbles uint8 same shape as x, scale float64 [.., n/block])."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    assert n % block == 0
    xb = x.reshape(x.shape[:-1] + (n // block, block))
    amax = np.abs(xb).max(-1)
    if scale_kind == "e4m3":
        amax = np.maximum(amax, 6 * 2.0 ** -9)
        s = round_e4m3(amax / FP4_MAX)
    else:
        amax = np.maximum(amax, 6 * 2.0 ** -126)
        s = round_scale_pow2(amax, 1.0 / FP4_MAX)
    q = np.clip(xb / s[..., None], -FP4_MAX, FP4_MAX)
    return encode_fp4(q).reshape(x.shape), s


def fake_quant_fp4(x: np.ndarray, block: int = 32, scale_kind: str = "e8m0") -> np.ndarray:
    nib, s = fp4_quant(x, block, scale_kind)
    xb = decode_fp4(nib).reshape(nib.shape[:-1] + (-1, block))
    return (xb * s[..., None]).reshape(nib.shape).astype(np.asarray(x).dtype)


# ------------------------------------------------------------------ weight formats
def quantize_weight_fp8(w: np.ndarray, block: int = 32):
    """Dense weight [out, in] -> (codes uint8 [out,in], e8m0 bytes [ceil(out/b), ceil(in/b)]). 2D block scales, pow2."""
    w = np.asarray(w, np.float64)
    o, i = w.shape
    bo, bi = -(-o // block), -(-i // block)
    wp = np.zeros((bo * block, bi * block))
    wp[:o, :i] = w
    blocks = wp.reshape(bo, block, bi, block).transpose(0, 2, 1, 3)
    amax = np.maximum(np.abs(blocks).max((-1, -2)), 1e-4)
    s = round_scale_pow2(amax, 1.0 / E4M3_MAX)
    q = np.clip(blocks / s[..., None, None], -E4M3_MAX, E4M3_MAX)
    codes = encode_e4m3(q).transpose(0, 2, 1, 3).reshape(bo * block, bi * block)[:o, :i]
    return codes, e8m0_encode_pow2(s)


def dequantize_weight_fp8(codes: np.ndarray, scale_bytes: np.ndarray, block: int = 32) -> np.ndarray:
    o, i = codes.shape
    s = e8m0_decode(scale_bytes)
    s = np.repeat(np.repeat(s, block, 0), block, 1)[:o, :i]
    return decode_e4m3(codes) * s


def quantize_weight_fp4(w: np.ndarray, block: int = 32):
    """Expert weight [out, in] -> (packed uint8 [out, in/2], e8m0 bytes [out, in/block]), 1x32 scales along in."""
    w = np.asarray(w, np.float64)
    o, i = w.shape
    assert i % block == 0 and i % 2 == 0
    wb = w.reshape(o, i // block, block)
    amax = np.maximum(np.abs(wb).max(-1), 6 * 2.0 ** -126)
    s = round_scale_pow2(amax, 1.0 / FP4_MAX)
    q = np.clip(wb / s[..., None], -FP4_MAX, FP4_MAX)
    nib = encode_fp4(q).reshape(o, i)
    return pack_fp4(nib), e8m0_encode_pow2(s)


def dequantize_weight_fp4(packed: np.ndarray, scale_bytes: np.ndarray, block: int = 32) -> np.ndarray:
    nib = unpack_fp4(packed)
    o, i = nib.shape
    s = e8m0_decode(scale_bytes)
    return (decode_fp4(nib).reshape(o, i // block, block) * s[..., None]).reshape(o, i)


def quantize_rows_fp8(w: np.ndarray, block: int = 32):
    """Engram table rows [n, d] -> (codes, e8m0 [n, d/block]) with 1x32 scales (checkpoint layout of engram.embed)."""
    w = np.asarray(w, np.float64)
    n, d = w.shape
    wb = w.reshape(n, d // block, block)
    amax = np.maximum(np.abs(wb).max(-1), 1e-4)
    s = round_scale_pow2(amax, 1.0 / E4M3_MAX)
    codes = encode_e4m3(np.clip(wb / s[..., None], -E4M3_MAX, E4M3_MAX)).reshape(n, d)
    return codes, e8m0_encode_pow2(s)


def dequantize_rows_fp8(codes: np.ndarray, scale_bytes: np.ndarray, block: int = 32) -> np.ndarray:
    n, d = codes.shape
    s = e8m0_decode(scale_bytes)
    return (decode_e4m3(codes).reshape(n, d // block, block) * s[..., None]).reshape(n, d)
