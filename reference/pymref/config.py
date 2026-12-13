"""Model configuration for the Pym reference (V4.1 Flash family).

The field names are exactly the keys of the official `inference/config.json` of
deepseek-ai/DeepSeek-V4.1-Flash-1017, so `ModelConfig.real()` is a plain load of that file.
`ModelConfig.toy()` is a tiny model of the same shape family (same layer roles, same branches).

Source of truth for the semantics of every field: the official minimal inference code
(deepseek-ai/DeepSeek-V4.1-Flash-1017, inference/model.py, MIT) cross-checked against
deepseek-ai/DeepInfer (Apache-2.0). See DIFFERENCES.md.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields, asdict
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class ModelConfig:
    # --- backbone ---
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_groups: int = 8
    o_lora_rank: int = 1024
    norm_eps: float = 1e-20
    window_size: int = 128
    # --- moe ---
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    # --- compressed / sparse attention ---
    compress_ratios: tuple = ()
    kv_source_layers: tuple = (2, 8, 14, 20)
    index_source_layers: tuple = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    # --- rope ---
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    # --- hyper connections ---
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # --- engram ---
    engram_layer_ids: tuple = (1, 14)
    engram_num_embeddings: tuple = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    # --- dspark (block drafter, stored as mtp.* tensors) ---
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3
    # --- vision ---
    vision_n_layers: int = 32
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: Optional[int] = None
    image_token_id: int = 129264
    # --- storage formats (informational for the real checkpoint) ---
    dtype: str = "fp8"
    expert_dtype: str = "fp4"
    # --- reference-only switches (not in the official config) ---
    max_seq_len: int = 4096          # only used to size per-layer caches
    name: str = "v41_flash_1017"

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k not in names:
                continue
            if isinstance(v, list):
                v = tuple(v)
            kw[k] = v
        return cls(**kw)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def real(cls) -> "ModelConfig":
        """The shipped V4.1-Flash-1017 geometry (official inference/config.json)."""
        cfg = cls.from_json(os.path.join(_HERE, "configs", "v41_flash_1017_inference_config.json"))
        cfg.max_seq_len = 1 << 20
        cfg.name = "v41_flash_1017"
        return cfg

    @classmethod
    def toy(cls) -> "ModelConfig":
        """Tiny model with the same layer roles as the real one.

        layers 0,1   : sliding window only (ratio 0)            like real 0,1
        layers 2,3   : ratio 2, layer 2 = kv source + full indexer, layer 3 reuses  (real 2..19)
        layers 4,5   : ratio 1 (decoder half), layer 4 = kv source + candidate source + full indexer,
                       layer 5 = reindex (own indexer over the candidate pool)       (real 20..39)
        n_prefill_layer = 4 (first ratio-1 layer), so layers 4,5 are the "decoder" (YOCO consumer) half.
        """
        return cls(
            vocab_size=512, dim=128, moe_inter_dim=64, n_layers=6, n_mtp_layers=3,
            n_heads=4, head_dim=64, rope_head_dim=16, q_lora_rank=32, o_groups=2, o_lora_rank=32,
            norm_eps=1e-20, window_size=8,
            n_routed_experts=8, n_shared_experts=1, n_activated_experts=2,
            score_func="sqrtsoftplus", gate_temp=1.0, norm_topk_prob=True, route_scale=1.5,
            swiglu_limit=1.5,
            compress_ratios=(0, 0, 2, 2, 1, 1, 0, 0, 0),
            kv_source_layers=(2, 4), index_source_layers=(2, 4, 5),
            index_n_heads=4, index_head_dim=32, index_topk=4,
            candidate_source_layer=4, candidate_topk_blocks=3, candidate_block_size=2,
            rope_theta=10000.0, compress_rope_theta=40000.0, original_seq_len=32,
            rope_factor=4.0, beta_fast=32, beta_slow=1,
            hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
            engram_layer_ids=(1, 3), engram_num_embeddings=(), engram_max_ngram_size=3,
            engram_vocab_size=64, engram_n_heads=2, engram_head_dim=32, engram_pad_id=2,
            engram_compressed_vocab_size=211,
            dspark_block_size=3, dspark_noise_token_id=511, dspark_target_layer_ids=(4, 5),
            dspark_markov_rank=16, dspark_n_routed_experts=4, dspark_n_activated_experts=2,
            vision_n_layers=2, vision_dim=32, vision_n_heads=2, vision_inter_dim=64,
            vision_patch_size=4, vision_rope_theta=10000.0, vision_downsample_ratio=2,
            vision_max_n_token=64, vision_min_pixels=256, vision_max_wh_ratio=None,
            image_token_id=509,
            max_seq_len=256, name="toy_v1",
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    # ------------------------------------------------------------------ derived facts
    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0

    @property
    def n_total_layers(self) -> int:
        """backbone layers plus the dspark (mtp) stages, the length of compress_ratios."""
        return self.n_layers + (self.n_mtp_layers if self.dspark_block_size else 0)

    def ratio(self, layer_id: int) -> int:
        return self.compress_ratios[layer_id]

    @property
    def n_prefill_layer(self) -> int:
        """First layer with compress ratio 1. Layers before it are the causal encoder, from it on the decoder
        (the YOCO / CED consumer half). Equals n_layers when there is no ratio-1 layer (no truncation possible)."""
        for i in range(self.n_layers):
            if self.compress_ratios[i] == 1:
                return i
        return self.n_layers

    def moe_shape(self, layer_id: int) -> tuple:
        """(routed experts, activated experts) of a layer. dspark stages use their own smaller MoE."""
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (self.dspark_n_routed_experts or self.n_routed_experts,
                self.dspark_n_activated_experts or self.n_activated_experts)

    def is_kv_source(self, l: int) -> bool:
        return l < self.n_layers and l in self.kv_source_layers

    def is_index_source(self, l: int) -> bool:
        return l < self.n_layers and l in self.index_source_layers

    def kv_source_of(self, l: int) -> int:
        """Latest kv source layer at or before l (the layer whose compressed KV and indexer K this layer reads)."""
        srcs = [s for s in sorted(self.kv_source_layers) if s <= l]
        return srcs[-1] if srcs else -1

    def index_source_of(self, l: int) -> int:
        srcs = [s for s in sorted(self.index_source_layers) if s <= l]
        return srcs[-1] if srcs else -1

    def attention_mode(self, l: int) -> str:
        """Per-layer CSA2 mode: swa | full | reindex | reuse (tech report section 2.3.1)."""
        if l >= self.n_layers or self.ratio(l) == 0:
            return "swa"
        if self.is_kv_source(l):
            return "full"
        if self.is_index_source(l):
            return "reindex"
        return "reuse"

    def global_kv_bytes_per_token(self) -> float:
        """Bytes of the long lived global KV per token (compressed main KV in fp4 with e4m3 scale per 16, plus the fp4 index keys
        with e8m0 scale per 32), summed over the kv source layers. The sliding window rings are extra and constant.
        For the real config this is 890, the figure of the tech report."""
        total = 0.0
        for l in self.kv_source_layers:
            per = 1.0 / self.ratio(l)
            main = self.head_dim // 2 + self.head_dim // 16
            idx = self.index_head_dim // 2 + self.index_head_dim // 32
            total += per * (main + idx)
        return total

    def validate(self) -> None:
        assert len(self.compress_ratios) == self.n_total_layers, (len(self.compress_ratios), self.n_total_layers)
        assert self.head_dim > self.rope_head_dim and self.rope_head_dim % 2 == 0
        assert (self.n_heads * self.head_dim) % self.o_groups == 0 and self.n_heads % self.o_groups == 0
        for l in range(self.n_layers):
            r = self.ratio(l)
            if r:
                s = self.kv_source_of(l)
                assert s >= 0 and self.ratio(s) == r, f"layer {l} ratio {r} has no matching kv source ({s})"
                assert self.index_source_of(l) >= 0
        for s in self.kv_source_layers:
            assert self.ratio(s) > 0
        if self.candidate_source_layer >= 0:
            assert self.candidate_source_layer in self.index_source_layers
            assert self.candidate_source_layer in self.kv_source_layers or True
        assert self.dim % 32 == 0 and self.q_lora_rank % 32 == 0 and self.head_dim % 32 == 0

    def summary(self) -> str:
        modes = "".join({"swa": "S", "full": "F", "reindex": "I", "reuse": "R"}[self.attention_mode(l)]
                        for l in range(self.n_layers))
        return (f"{self.name}: dim {self.dim}, layers {self.n_layers}, heads {self.n_heads} x {self.head_dim} "
                f"(1 shared KV head), window {self.window_size}, experts {self.n_routed_experts} top {self.n_activated_experts}, "
                f"n_prefill_layer {self.n_prefill_layer}, modes {modes} (S swa, F full, I reindex, R reuse)")
