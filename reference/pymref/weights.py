"""Weights: tensor spec of the V4.1 checkpoint, a quantized weight container, a deterministic toy generator,
a reader for the real safetensors files, and npz save/load.

Tensor names are the official checkpoint names (after convert.py renames: self_attn->attn, mlp->ffn,
weight_scale_inv->scale, e_score_correction_bias->bias), e.g. `layers.7.attn.wq_a.weight`.
Storage kinds (as in the real files):
  f32   float32 values
  bf16  bfloat16 stored as uint16 bits
  fp8   e4m3 codes (uint8) + e8m0 scale bytes with 32x32 block scales  (`name.weight` and `name.scale`)
  fp4   e2m1 packed two per byte (the real files call it I8) + e8m0 scale bytes 1x32 along the input dim
  fp8r  fp8 rows with 1x32 scales (engram table)
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from . import numerics as nm
from .config import ModelConfig
from .engram import EngramLayout


# ====================================================================== container
@dataclass
class QW:
    kind: str                       # f32 bf16 fp8 fp4 fp8r
    data: np.ndarray                # f32: float32. bf16: uint16. fp8/fp8r: uint8 codes. fp4: uint8 packed
    scale: Optional[np.ndarray] = None  # e8m0 bytes for fp8 fp4 fp8r
    logical_shape: Tuple[int, ...] = ()

    def dense(self) -> np.ndarray:
        """dequantised values as float64 (exact for every format)"""
        if self.kind == "f32":
            return self.data.astype(np.float64)
        if self.kind == "bf16":
            return nm.bf16_from_bits(self.data).astype(np.float64)
        if self.kind == "fp8":
            return nm.dequantize_weight_fp8(self.data, self.scale)
        if self.kind == "fp4":
            return nm.dequantize_weight_fp4(self.data, self.scale)
        if self.kind == "fp8r":
            return nm.dequantize_rows_fp8(self.data, self.scale)
        raise ValueError(self.kind)

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """dequantised rows (used for the huge engram table so only the looked-up rows are expanded)"""
        assert self.kind == "fp8r"
        return nm.dequantize_rows_fp8(self.data[idx], self.scale[idx])

    @property
    def shape(self):
        if self.kind == "fp4":
            return (self.data.shape[0], self.data.shape[1] * 2)
        return tuple(self.data.shape)


class WeightStore:
    def __init__(self, tensors: Optional[Dict[str, QW]] = None):
        self.t: Dict[str, QW] = tensors or {}
        self._cache: Dict[str, np.ndarray] = {}

    def __contains__(self, k):
        return k in self.t

    def names(self):
        return list(self.t.keys())

    def q(self, name) -> QW:
        return self.t[name]

    def get(self, name) -> np.ndarray:
        """dequantised float64 array (cached)"""
        a = self._cache.get(name)
        if a is None:
            a = self.t[name].dense()
            self._cache[name] = a
        return a

    def drop_cache(self):
        self._cache.clear()


# ====================================================================== spec
def block_specs(cfg: ModelConfig, prefix: str, layer_id: int) -> List[Tuple[str, str, tuple]]:
    """tensors of one transformer block (attention, moe, norms, hyper connection params, engram, compressor, indexer)."""
    D, hd, H = cfg.dim, cfg.head_dim, cfg.n_heads
    hc = cfg.hc_mult
    mix = (2 + hc) * hc
    s: List[Tuple[str, str, tuple]] = []
    p = f"{prefix}.{layer_id}" if prefix else str(layer_id)
    a = f"{p}.attn"
    s += [
        (f"{a}.attn_sink", "f32", (H,)),
        (f"{a}.wq_a.weight", "fp8", (cfg.q_lora_rank, D)),
        (f"{a}.q_norm.weight", "bf16", (cfg.q_lora_rank,)),
        (f"{a}.wq_b.weight", "fp8", (H * hd, cfg.q_lora_rank)),
        (f"{a}.wkv.weight", "fp8", (hd, D)),
        (f"{a}.kv_norm.weight", "bf16", (hd,)),
        (f"{a}.wo_a.weight", "fp8", (cfg.o_groups * cfg.o_lora_rank, H * hd // cfg.o_groups)),
        (f"{a}.wo_b.weight", "fp8", (D, cfg.o_groups * cfg.o_lora_rank)),
    ]
    backbone = layer_id < cfg.n_layers and prefix == "layers"
    if backbone and cfg.is_kv_source(layer_id):
        r = cfg.ratio(layer_id)
        s += [(f"{a}.compressor.wkv.weight", "bf16", (hd, D)), (f"{a}.compressor.norm.weight", "bf16", (hd,))]
        if r > 1:
            s += [(f"{a}.compressor.wgate.weight", "bf16", (hd, D))]
    if backbone and cfg.is_index_source(layer_id):
        s += [(f"{a}.indexer.wq_b.weight", "fp8", (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)),
              (f"{a}.indexer.weights_proj.weight", "bf16", (cfg.index_n_heads, D))]
        if cfg.is_kv_source(layer_id):
            s += [(f"{a}.indexer.wk.weight", "bf16", (cfg.index_head_dim, hd)),
                  (f"{a}.indexer.k_norm.weight", "bf16", (cfg.index_head_dim,))]
    s += [(f"{p}.attn_norm.weight", "bf16", (D,)), (f"{p}.ffn_norm.weight", "bf16", (D,))]
    for sub in ("attn", "ffn"):
        s += [(f"{p}.hc_{sub}_fn", "f32", (mix, hc * D)), (f"{p}.hc_{sub}_base", "f32", (mix,)),
              (f"{p}.hc_{sub}_scale", "f32", (3,))]
    E, _ = cfg.moe_shape(layer_id)
    f = f"{p}.ffn"
    s += [(f"{f}.gate.weight", "bf16", (E, D)), (f"{f}.gate.bias", "f32", (E,))]
    if cfg.vision_enabled:
        s += [(f"{f}.gate.bias_vl", "f32", (E,))]
    for e in range(E):
        s += [(f"{f}.experts.{e}.w1.weight", "fp4", (cfg.moe_inter_dim, D)),
              (f"{f}.experts.{e}.w2.weight", "fp4", (D, cfg.moe_inter_dim)),
              (f"{f}.experts.{e}.w3.weight", "fp4", (cfg.moe_inter_dim, D))]
    s += [(f"{f}.shared_experts.w1.weight", "fp8", (cfg.moe_inter_dim, D)),
          (f"{f}.shared_experts.w2.weight", "fp8", (D, cfg.moe_inter_dim)),
          (f"{f}.shared_experts.w3.weight", "fp8", (cfg.moe_inter_dim, D))]
    layout = EngramLayout.from_config(cfg)
    if backbone and layout is not None and layer_id in layout.layer_ids:
        li = layout.layer_ids.index(layer_id)
        en = f"{p}.engram"
        s += [(f"{en}.embed.weight", "fp8r", (layout.num_embeddings[li], layout.head_dim)),
              (f"{en}.wkv.weight", "fp8", (D * (hc + 1), layout.n_hash_cols * layout.head_dim)),
              (f"{en}.q_weight", "bf16", (hc, D)), (f"{en}.k_weight", "bf16", (hc, D))]
    return s


def tensor_specs(cfg: ModelConfig, include_experts_of_layers: Optional[Iterable[int]] = None) -> List[Tuple[str, str, tuple]]:
    """(name, kind, logical shape) for the whole model. `.scale` companions are implied by kind fp8/fp4/fp8r."""
    D, V = cfg.dim, cfg.vocab_size
    s: List[Tuple[str, str, tuple]] = [("embed.weight", "bf16", (V, D)), ("head.weight", "bf16", (V, D)),
                                       ("norm.weight", "bf16", (D,))]
    for l in range(cfg.n_layers):
        s += block_specs(cfg, "layers", l)
    if cfg.dspark_block_size:
        nt = len(cfg.dspark_target_layer_ids)
        for i in range(cfg.n_mtp_layers):
            s += block_specs(cfg, "mtp", cfg.n_layers + i)  # placeholder names fixed below
    # fix mtp names: official names use mtp.<stage> not mtp.<layer_id>
    out = []
    for name, kind, shape in s:
        if name.startswith("mtp."):
            parts = name.split(".")
            parts[1] = str(int(parts[1]) - cfg.n_layers)
            name = ".".join(parts)
        out.append((name, kind, shape))
    s = out
    if cfg.dspark_block_size:
        nt = len(cfg.dspark_target_layer_ids)
        s += [("mtp.0.main_proj.weight", "fp8", (D, D * nt)), ("mtp.0.main_norm.weight", "bf16", (D,))]
        last = cfg.n_mtp_layers - 1
        s += [(f"mtp.{last}.norm.weight", "bf16", (D,)),
              (f"mtp.{last}.markov_head.embed.weight", "bf16", (V, cfg.dspark_markov_rank)),
              (f"mtp.{last}.markov_head.head.weight", "bf16", (V, cfg.dspark_markov_rank)),
              (f"mtp.{last}.confidence_head.proj.weight", "bf16", (1, D + cfg.dspark_markov_rank))]
    if cfg.vision_enabled:
        vd, p = cfg.vision_dim, cfg.vision_patch_size
        s += [("vision.patch_embed.proj.weight", "bf16", (vd, 3 * p * p)), ("vision.patch_embed.proj.bias", "bf16", (vd,))]
        for i in range(cfg.vision_n_layers):
            b = f"vision.blocks.{i}"
            s += [(f"{b}.norm1.weight", "bf16", (vd,)), (f"{b}.attn.wqkv.weight", "bf16", (3 * vd, vd)),
                  (f"{b}.attn.wqkv.bias", "bf16", (3 * vd,)), (f"{b}.attn.wo.weight", "bf16", (vd, vd)),
                  (f"{b}.attn.wo.bias", "bf16", (vd,)), (f"{b}.norm2.weight", "bf16", (vd,)),
                  (f"{b}.mlp.w1.weight", "bf16", (2 * cfg.vision_inter_dim, vd)),
                  (f"{b}.mlp.w2.weight", "bf16", (vd, cfg.vision_inter_dim))]
        r2 = cfg.vision_downsample_ratio ** 2
        s += [("vision.norm.weight", "bf16", (vd,)),
              ("aligner.w1.weight", "bf16", (D, vd * r2)), ("aligner.w1.bias", "bf16", (D,)),
              ("aligner.w2.weight", "bf16", (D, D)), ("aligner.w2.bias", "bf16", (D,)),
              ("image_start", "bf16", (D,)), ("image_end", "bf16", (D,)), ("image_newline", "bf16", (D,))]
    return s


# ====================================================================== deterministic RNG (portable, no numpy stream dependence)
_M64 = (1 << 64) - 1
_GAMMA = np.uint64(0x9E3779B97F4A7C15)


def _fnv1a64(s: str) -> int:
    h = 0xCBF29CE484222325
    for ch in s.encode():
        h ^= ch
        h = (h * 0x100000001B3) & _M64
    return h


def _splitmix_array(key: int, n: int) -> np.ndarray:
    """n outputs of splitmix64 seeded with key (state advances by the golden gamma each step)."""
    with np.errstate(over="ignore"):
        i = np.arange(1, n + 1, dtype=np.uint64)
        z = np.uint64(key) + i * _GAMMA
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def det_normal(name: str, shape, seed: int = 0) -> np.ndarray:
    """Standard normal floats from splitmix64 + Box-Muller. Same on every machine up to libm rounding of log/cos.
    A Rust or CUDA port can regenerate the toy weights from (name, seed) with ~20 lines."""
    n = int(np.prod(shape))
    key = (_fnv1a64(name) ^ (seed * 0x9E3779B97F4A7C15)) & _M64
    z = _splitmix_array(key, 2 * n)
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    u1, u2 = u[0::2], u[1::2]
    g = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return g.reshape(shape)


# ====================================================================== toy generation
def _toy_values(cfg: ModelConfig, name: str, shape: tuple, seed: int) -> np.ndarray:
    """float values for one toy tensor, scaled so activations stay O(1) and routing has clear gaps."""
    g = det_normal(name, shape, seed)
    D = cfg.dim
    last = name.split(".")[-1]
    if name.endswith("norm.weight") or name.endswith("k_norm.weight"):
        return 1.0 + 0.1 * g
    if name == "embed.weight":
        return 0.7 * g
    if name == "head.weight":
        return g * (2.5 / np.sqrt(D))
    if name.endswith("attn_sink"):
        return 0.5 * g
    if "hc_" in name and name.endswith("_fn"):
        return 0.04 * g
    if "hc_" in name and name.endswith("_scale"):
        return np.array([1.0, 1.0, 1.0]) + 0.05 * g
    if "hc_" in name and name.endswith("_base"):
        hc = cfg.hc_mult
        base = 0.3 * g
        base[hc:2 * hc] += 0.0
        comb = np.zeros((hc, hc)) + 2.5 * np.eye(hc)
        base[2 * hc:] += comb.reshape(-1)
        return base
    if name.endswith("gate.bias") or name.endswith("gate.bias_vl"):
        return 0.15 * g
    if name.endswith("q_weight") or name.endswith("k_weight"):
        return 1.0 + 0.2 * g
    if name.endswith("engram.embed.weight"):
        return 0.8 * g
    if name.startswith("image_") or name.endswith("proj.bias") or name.endswith(".bias"):
        return 0.1 * g
    if "markov_head" in name:
        return 0.5 * g
    if "confidence_head" in name:
        return g / np.sqrt(shape[-1])
    fan_in = shape[-1]
    gain = 1.0
    if ".experts." in name or "shared_experts" in name:
        gain = 1.6 if name.endswith("w1.weight") or name.endswith("w3.weight") else 1.0
    if name.endswith("gate.weight"):
        gain = 1.3
    if name.endswith("wgate.weight"):
        gain = 1.0
    return gain * g / np.sqrt(fan_in)


def build_weight(kind: str, values: np.ndarray) -> QW:
    if kind == "f32":
        return QW("f32", values.astype(np.float32), logical_shape=values.shape)
    if kind == "bf16":
        return QW("bf16", nm.bf16_bits(values), logical_shape=values.shape)
    if kind == "fp8":
        codes, sc = nm.quantize_weight_fp8(values)
        return QW("fp8", codes, sc, values.shape)
    if kind == "fp4":
        packed, sc = nm.quantize_weight_fp4(values)
        return QW("fp4", packed, sc, values.shape)
    if kind == "fp8r":
        codes, sc = nm.quantize_rows_fp8(values)
        return QW("fp8r", codes, sc, values.shape)
    raise ValueError(kind)


def toy_weights(cfg: Optional[ModelConfig] = None, seed: int = 1) -> WeightStore:
    cfg = cfg or ModelConfig.toy()
    store: Dict[str, QW] = {}
    for name, kind, shape in tensor_specs(cfg):
        store[name] = build_weight(kind, _toy_values(cfg, name, shape, seed))
    return WeightStore(store)


# ====================================================================== npz io
def save_npz(store: WeightStore, path: str):
    arrs = {}
    meta = {}
    for k, w in store.t.items():
        arrs[k + "::data"] = w.data
        if w.scale is not None:
            arrs[k + "::scale"] = w.scale
        meta[k] = {"kind": w.kind, "shape": list(w.logical_shape)}
    arrs["__meta__"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(path, **arrs)


def load_npz(path: str) -> WeightStore:
    z = np.load(path)
    meta = json.loads(bytes(z["__meta__"]).decode())
    t = {}
    for k, m in meta.items():
        t[k] = QW(m["kind"], z[k + "::data"], z[k + "::scale"] if (k + "::scale") in z.files else None, tuple(m["shape"]))
    return WeightStore(t)


# ====================================================================== real safetensors reader (no extra packages)
_ST_DTYPES = {"F32": np.float32, "BF16": np.uint16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "I8": np.uint8, "U8": np.uint8,
              "F16": np.float16, "I32": np.int32, "I64": np.int64}


class SafetensorsFile:
    """Minimal reader: 8 byte header length, JSON header, raw little endian data."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def keys(self):
        return list(self.header.keys())

    def info(self, name):
        h = self.header[name]
        return h["dtype"], tuple(h["shape"])

    def raw(self, name) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            buf = f.read(b - a)
        return np.frombuffer(buf, _ST_DTYPES[h["dtype"]]).reshape(h["shape"])


def write_safetensors(path: str, tensors: Dict[str, Tuple[str, np.ndarray]]):
    """Writer used by the tests (dtype string, array). Not needed for the real checkpoint."""
    header, off, blobs = {}, 0, []
    for k, (dt, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def qw_from_safetensors(files: Dict[str, SafetensorsFile], name: str, kind: str) -> QW:
    """Build a QW for tensor `name` from the shard dict {tensor name -> file}. fp8/fp4/fp8r read `name` and its `.scale`."""
    f = files[name]
    dt, shape = f.info(name)
    data = f.raw(name)
    if kind == "f32":
        assert dt == "F32", (name, dt)
        return QW("f32", data, logical_shape=shape)
    if kind == "bf16":
        assert dt == "BF16", (name, dt)
        return QW("bf16", data, logical_shape=shape)
    sname = name[: -len("weight")] + "scale"
    sc = files[sname].raw(sname)
    if kind == "fp8":
        assert dt == "F8_E4M3", (name, dt)
        return QW("fp8", data, sc, shape)
    if kind == "fp8r":
        assert dt == "F8_E4M3"
        return QW("fp8r", data, sc, shape)
    if kind == "fp4":
        assert dt in ("I8", "U8"), (name, dt)
        return QW("fp4", data, sc, (shape[0], shape[1] * 2))
    raise ValueError(kind)


# ====================================================================== load a checkpoint folder (real or synthetic)
_KIND_DT = {"f32": "F32", "bf16": "BF16", "fp8": "F8_E4M3", "fp8r": "F8_E4M3", "fp4": "I8"}


def load_checkpoint(ckpt_dir: str, cfg: ModelConfig, layers: Optional[Iterable[int]] = None, include_embed_head: bool = True,
                    include_mtp: bool = False, include_vision: bool = False, only_experts: Optional[Iterable[int]] = None) -> WeightStore:
    """Read tensors of a HF style folder (model.safetensors.index.json + shards) into a WeightStore.
    layers: backbone layer ids to load (default all). only_experts: restrict routed experts (the real model is 760 GB).
    Tensor names and kinds come from tensor_specs(cfg), shapes are checked against the file headers."""
    import os
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    opened: Dict[str, SafetensorsFile] = {}

    def get(name) -> SafetensorsFile:
        sh = wm[name]
        if sh not in opened:
            opened[sh] = SafetensorsFile(os.path.join(ckpt_dir, sh))
        return opened[sh]

    want_layers = set(range(cfg.n_layers)) if layers is None else set(layers)
    exp = None if only_experts is None else set(only_experts)
    out: Dict[str, QW] = {}
    for name, kind, shape in tensor_specs(cfg):
        parts = name.split(".")
        if parts[0] == "layers" and int(parts[1]) not in want_layers:
            continue
        if parts[0] == "mtp" and not include_mtp:
            continue
        if parts[0] in ("vision", "aligner") or parts[0].startswith("image_"):
            if not include_vision:
                continue
        if parts[0] in ("embed", "head", "norm") and not include_embed_head:
            continue
        if ".experts." in name and exp is not None and int(parts[parts.index("experts") + 1]) not in exp:
            continue
        files = {name: get(name)}
        if kind in ("fp8", "fp4", "fp8r"):
            sname = name[: -len("weight")] + "scale"
            files[sname] = get(sname)
        q = qw_from_safetensors(files, name, kind)
        if tuple(q.shape) != tuple(shape):
            raise ValueError(f"{name}: file {q.shape} vs spec {shape}")
        out[name] = q
    return WeightStore(out)


def write_checkpoint(store: WeightStore, ckpt_dir: str, shards: int = 3):
    """Write a store as a HF style folder (used by tests, and to hand the toy model to other tools)."""
    import os
    os.makedirs(ckpt_dir, exist_ok=True)
    names = sorted(store.names())
    groups = [names[i::shards] for i in range(shards)]
    wm = {}
    for i, g in enumerate(groups):
        fn = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        tensors = {}
        for n in g:
            q = store.q(n)
            tensors[n] = (_KIND_DT[q.kind], q.data)
            if q.scale is not None:
                tensors[n[: -len("weight")] + "scale"] = ("F8_E8M0", q.scale)
        write_safetensors(os.path.join(ckpt_dir, fn), tensors)
        for t in tensors:
            wm[t] = fn
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
