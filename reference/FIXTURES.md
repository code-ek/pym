# Fixtures and tensor dumps: one truth for CUDA kernels, the CPU lane and the Rust crates

Plain summary (5 lines)
1. `fixtures/toy/` and `fixtures/geom/` hold one small test vector per operator: inputs, weights and the reference outputs, as `.npz` plus a `.json` description (and raw `.bin` files for the toy set).
2. `toy` uses the toy model dims (runs in milliseconds). `geom` uses the REAL V4.1 geometry (head 512, 64 heads, 4 residual copies, 384 experts, dim 5120) with short sequences, so kernels are tested at the sizes they will run at.
3. `fixtures/toy_model/` is a whole tiny model (HF style safetensors folder, same tensor names and dtypes as the real checkpoint) plus layer by layer dumps for `testbench/tools/compare_logits.py tensors`.
4. Regenerate everything with `python3 -m pymref.cli artifacts` (about 30 s, numpy only). Fixtures are deterministic, a test fails if the committed files drift.
5. Reference outputs are computed in float64 from the exact float32 inputs stored in the file. Integer outputs (codes, scales, indices) must match bit for bit, float outputs by relative L2 error.

## 1. File format

For fixture `X` at scale `S` (`toy` or `geom`):
- `S/S_X.npz` arrays named `in_*` (data), `w_*` (weights or tables), `out_*` (reference results).
- `S/S_X.json`:
  ```
  { "name", "op", "scale",
    "params": { ... meaning, constants (eps, ratio, window, limits ...) ... },
    "tolerance": { "kind": "exact" | "norm" | "mixed", "rel_l2": 1e-5, "exact": ["out_idx", ...] },
    "arrays": { "in_x": {"dtype": "float32", "shape": [6,128]}, ... } }
  ```
- `toy/raw/S_X/<array>.bin` little endian, row major, no header, dtype and shape from the json. (geom raw copies are off by default because they are large, use `--raw`.)

Tolerance kinds
- `exact`: every output array must be identical (uint8 codes, e8m0 scale bytes, int64 indices, bf16 bit patterns, mask bytes).
- `norm`: `|got - ref|_2 / |ref|_2 <= rel_l2` over all finite entries and no NaN or inf in `got`. Accumulation order may differ, that is why it is not bit exact.
- `mixed`: arrays listed in `exact` are exact, the rest `norm`.
Python helper: `pymref.fixtures.compare(got_dict, expected_dict, tolerance)`.
Use `rel_l2 = 1e-5` for fp32 kernels, expect about 1e-3 when a kernel computes in fp16 or bf16 (then also compare against the `out_actquant` variant where present).

## 2. Operators covered

Names are the `op` field (file = `<scale>_<op>`). "K" = which consumer cares.

| op | what the vectors check | consumer |
|---|---|---|
| `fmt_tables` | decode tables e4m3 byte, fp4 nibble, e8m0 byte | all dequant kernels |
| `bf16_round` | float32 to bf16 round to nearest even incl. exact ties, subnormals, huge | everything |
| `fp8_act_quant` | activation quant: e4m3 codes, e8m0 scale bytes, dequantised values. Includes zeros, 1e-8, saturation, exact 448 | GEMM prologue |
| `fp4_quant_e8m0_b32` | indexer q and k quantiser, nibbles, packed bytes (low nibble = even element), scale bytes | indexer |
| `fp4_quant_e4m3_b16` | compressed main KV quantiser (global KV cache write) | KV store |
| `dequant_fp8_weight` | dense fp8 weight with 32x32 e8m0 block scales to float | dense GEMM |
| `dequant_fp4_weight` | expert weight, packed 2 per byte, 1x32 e8m0 scales to float | expert GEMV, CPU lane |
| `linear_fp8_block`, `linear_fp4_expert` | full linear with and without the activation quantisation (`out_actquant`, `out_plain`) | GEMM and GEMV |
| `rmsnorm`, `rmsnorm_eps6` | eps 1e-20 and a small input case | norms |
| `rope_tables` | inverse frequencies plain and YaRN, cos and sin at positions up to 1,048,575 | rotary |
| `rope_apply` | tail rotation of the last 64 dims, and its inverse | q, k, o |
| `hc_split_sinkhorn` | pre, post, comb (20 Sinkhorn iterations) from raw mixes | mHC kernel |
| `hc_mixes` | rms of the flattened 4xD stream, projection, split | mHC kernel |
| `hc_pre_post` | collapse and expand of the 4 copies | mHC kernel |
| `moe_gate` | logits, sqrt softplus scores, biased top 6 (exact indices), normalised weights | router |
| `swiglu_clamp` | asymmetric clamp at 10 | experts |
| `expert_ffn` | a whole routed expert from fp4 weights | experts |
| `sparse_attn` | 64 heads x 512 dims (geom), sink, -1 slots, a row with no visible key, a row with one key | attention |
| `window_idxs` | ring layout (official) and position layout, prefill and decode edges, wrap around | SWA index math |
| `compress_pool` | softmax pooling ratio 2 and pass through ratio 1 | compressor |
| `indexer_topk` | scores, candidate block mask, final top k with offset and -1 for unreachable | indexer |
| `grouped_o_proj` | block diagonal `wo_a` (geom uses o_lora 16 instead of 1024 to keep files small) | output projection |
| `engram_layout` | prime table, row offsets, multipliers. `geom` is the REAL model (24 primes per layer, rows 384,006,168 and 384,016,682) | Engram |
| `engram_hash` | hash ids for a token sequence incl. start of sequence padding, prefill+decode equals one shot | Engram |
| `engram_gate_add` | the gate and add into the 4 copies | Engram |
| `dspark_block_idxs` | which kv rows a draft block reads | drafter |
| `dspark_markov_conf` | markov logit bias and confidence | drafter |

Not covered as separate fixtures (use the toy model dumps below): full attention layer, full MoE layer, vision tower, whole drafter.

Known gaps: top-k tie breaking is implementation defined in the real kernels, the fixtures contain no exact ties and the reference breaks ties by lower index. Online softmax block order and bf16 P of the real attention kernel are not emulated (use the `norm` tolerance).

## 3. Whole model dumps (matches `testbench/tools/compare_logits.py tensors`)

`python3 -m pymref.cli dump --out DIR [--level core|extended] [--yoco-keep K] [--tokens 1,2,3] [--numerics fp32|official]`

Files are raw float32, row major, little endian, named `L<layer>_<stage>.f32`. `manifest.json` in the same folder lists shapes (the compare tool ignores it).
T = number of prompt tokens (rows). With `--yoco-keep`, layers >= n_prefill_layer only have the kept rows (last K) and the manifest says so.

| file | shape | meaning |
|---|---|---|
| `L0_embed` | [T, D] | embedding rows (image tokens already merged) |
| `L<l>_hc_in` | [T, 4, D] | residual copies entering block l (after Engram where it applies) |
| `L<l>_attn_norm` | [T, D] | `RMSNorm(hc_pre(hc_in, pre_mix))`, the attention sublayer input |
| `L<l>_attn_out` | [T, D] | attention output after `wo_b`, before `hc_post` |
| `L<l>_ffn_norm` | [T, D] | FFN sublayer input |
| `L<l>_router_logits` | [T, E] | `x @ gate_w^T` before sqrt softplus |
| `L<l>_router_topk_ids` | [T, k] | expert ids as float32 (int32 values stored as f32, per the harness convention), best first |
| `L<l>_expert_<id>_out` | [n_e, D] | routed expert output, ALREADY multiplied by its routing weight, rows in ascending token order, only for tokens that picked expert id. File exists only for experts that were hit (toy: all hit experts, use `Dumper(expert_ids=[...])` to limit) |
| `L<l>_moe_out` | [T, D] | sum of routed outputs plus shared expert |
| `L<l>_layer_out` | [T, 4, D] | block output (residual copies) |
| `L<n_layers>_final_norm` | [T, D] | after `hc_pre` with the last FFN pre mix and the final RMSNorm |
| `L<n_layers>_logits` | [T, V] | fp32 logits (same layout as the yardstick `PREFIX.k.f32` files) |

Extended level adds: `hc_attn_pre/post/comb`, `router_topk_w`, `shared_out`, `expert_<id>_rows` (token row indices), `pre_mix_out` (the shifted mix handed to the next block). Note `compare_logits.py tensors` reports MISSING for any reference file the engine does not write, so use the core level unless the engine writes the extras.
Dspark stages dump as layers `n_layers .. n_layers+2` only when `spec_forward(..., dump=)` is used.

Recommended tolerances (from `testbench/PLAN.md`): fp32 ops rel L2 under 1e-5, fp16 paths under 1e-3, cosine at least 0.9999. The `OFFICIAL` profile is a different, noisier function of the same weights (on the toy it differs from FP32 by about 40 percent in logits because random weights make routing flip), do not compare an engine against the wrong profile.

## 4. Toy model folder `fixtures/toy_model/`

- `config.json`: the toy `ModelConfig` (keys identical to the official `inference/config.json`).
- `hf_style_checkpoint/`: `model.safetensors.index.json` plus 2 shards, tensors named like the real checkpoint (`layers.2.attn.wq_a.weight`, `.scale`, `layers.3.ffn.experts.5.w1.weight` as I8 packed fp4, ...), dtypes F32, BF16, F8_E4M3, F8_E8M0, I8, so the real loaders can be exercised on it. Loadable by `pymref.weights.load_checkpoint`.
- `dump_core_full/`: dumps of the golden prompt (24 tokens), complete forward.
- `dump_core_replay16/`: the same prompt with bounded replay keep 16 (decoder layers only have 16 rows).
- `../../golden/toy_v1_golden.npz`: prompt, all logits, main hidden, 8 greedy tokens, drafter outputs, and a weight fingerprint. `tests/test_model.py` checks determinism against it (rtol 1e-8).

Toy tensor values come from a portable generator (`det_normal`: splitmix64 plus Box-Muller keyed by tensor name). A Rust port can regenerate a tensor from (name, seed 1) and must agree up to libm rounding of log and cos, or simply read the checkpoint.

## 5. Reading the fixtures from other languages

- Python: `np.load("fixtures/toy/toy_sparse_attn.npz")`.
- Rust: `npyz` or `ndarray-npy` for `.npz`, or read `raw/<fixture>/<array>.bin` with the dtype from the json (no crate needed).
- CUDA or C tests: read the raw `.bin` files (little endian) and the json for shapes and tolerance.

## 6. Adding a fixture

Write a function in `pymref/fixtures.py` decorated with `@fixture("name")` that returns `(params, inputs, outputs, tolerance)`, run `python3 -m pymref.cli artifacts`, add a row to the table above. The test `test_toy_fixtures_regenerate_identically` guards against silent changes.
