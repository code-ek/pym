# Pym

**A Rust + CUDA inference engine for running 300+ GB Mixture-of-Experts models fast on commodity 24 GB GPUs without NVLink, without sacrificing quality.**

![Pym Benchmark Progression on 2x NVIDIA A10-24Q](./assets/benchmarks.svg)

Pym is built from scratch for hardware mainstream datacenter engines ignore: **multi-GPU machines without NVLink** (like 2x 24 GB Ampere A10 or RTX 3090 GPUs over PCIe Gen4) paired with **standard server CPUs and large host RAM**. It splits hot experts onto GPU VRAM and cold experts onto NUMA-aware host RAM without cutting corners on accuracy: zero silent expert dropping, bit-exact parity against reference dequantization for the loaded GGUF weights (not claiming zero quantization error relative to FP16/BF16), and mathematically lossless speculative decoding (`EXACT_LOSSLESS_MATCH=true` against the loaded GGUF baseline).

## Why We Built Pym: The 17.1 to 65.5 tok/s Progression

When trying to serve a `320.26 GB` `DeepSeek-V4.1-Flash` MoE checkpoint on `2x NVIDIA A10-24Q` (47.44 GiB VRAM, no NVLink) + `2x AMD EPYC 74F3` (36 physical cores, 4 NUMA nodes, 858 GB RAM), every off-the-shelf engine hit a wall. Full-VRAM engines could not load the weights, hybrid CPU/GPU engines stalled on PCIe transfers and NCCL host-SHM reductions, and even heavily patching an existing C++ engine topped out well below hardware bandwidth limits.

All rows marked **MEASURED** below were benchmarked on the exact same `2x A10-24Q` + `2x EPYC 74F3` machine and the exact same `320.26 GB` mixed `Q2_K`/`IQ2`/`IQ3` checkpoint (`batch=1`):

| Engine / Stage | Plain Decode | Speculative (DSpark) | Key Bottleneck / Notes | Source |
| :--- | :--- | :--- | :--- | :--- |
| **`vLLM` / `SGLang`** | Cannot run | Cannot run | Assumes full VRAM or NVLink (320 GB model on 47.44 GiB VRAM) | Tested |
| **`KTransformers`** | Cannot run | Cannot run | Required Blackwell / CUDA 13 for DeepSeek-V4.1 | Tested |
| **`llama.cpp` mainline** | `17.1` code / `18.3` prose | Net loss | `~295 tok/s` prefill; drafter forced KV cache cut to 12K | MEASURED |
| **`ik_llama.cpp`** | `~17-18 tok/s` | N/A | Roughly tied with `llama.cpp` mainline on DeepSeek | MEASURED |
| **Stock `maya-ds4`** | `20.6` code / `19.6` prose | `26-28` code / `20` prose | Unpatched baseline (`30.6` code on 2-node NUMA) | MEASURED |
| **`maya-ds4` (our 9-patch fork)** | `25.9 tok/s` (`31.4` TP2) | `45-47` code / `29-30` prose | Our 9 custom patches + 4-NUMA, `45%` VRAM hit, `100-150 us` host AR | MEASURED |
| **Public Rust/CUDA cousins** | `35-38 tok/s` | N/A | `xs-engine` and `bloomery` (MIT) | CLAIMED |
| **External Reviewer Ceiling** | N/A | `52-58` code / `34-38` prose | Estimated hardware ceiling on 2x A10 without NVLink | ESTIMATED |
| **Pym (First A10 Run)** | `25.04 tok/s` | `26.97 tok/s` | `76.1%` VRAM hit, `38.4 tok/s` prefill | MEASURED |
| **Pym (Current, Rust + CUDA 12.8)** | **`40.07 tok/s`** | **`65.50 tok/s`** | **`76.2%` VRAM hit**, **`8.9 us` PCIe AR**, **`55.0x` prefix TTFT**, bit-exact | MEASURED |

## How Pym Is Faster (In Plain English)

When you have a **320 GB model** (`384` experts) and only **47 GB of GPU memory** split across **two 24 GB A10 GPUs with no NVLink**, other engines either pretend your hardware is a full-VRAM NVLink cluster (so they cannot load it or stall on PCIe) or treat CPU offloading as a slow relay race (`17.1 tok/s`). Pym beats them by **2.34x** plain and **3.83x** speculative through four concrete changes:

1. **An 8.9 microsecond shortcut instead of heavy GPU networking**: Every layer, GPU 0 and GPU 1 must combine a tiny `20 KB` vector. Standard engines use NCCL over PCIe (`100-150 us`). Pym uses a tiny pinned-memory mailbox in host RAM with custom CUDA sync flags, cutting that wait to **`8.9 us`** (**11-17x faster**).
2. **Hot experts packed in VRAM, cold misses overlapped on CPU**: Pym packs the **2,445 hottest experts** (out of 15,360) tightly across both GPUs, hitting VRAM **`76.2%`** of the time (up from `45%` on patched `maya-ds4`). When a token needs a cold expert in host RAM, Pym's 4-NUMA Rust CPU pool (`pym-cpu`) computes it **at the same time** the GPUs finish the hot experts.
3. **Zero-waste, 100% lossless speculative decoding**: Pym uses a small fast drafter (`DSpark`) to propose 5 tokens ahead and verifies all 6 together. GPU-side expert deduplication (`pym_dedup_hits`) and lazy ring-buffered history eliminate duplicate loads while guaranteeing **`EXACT_LOSSLESS_MATCH=true`** (bit-exact token parity with plain decode, zero silent expert skipping), lifting throughput from `40.07` to **`65.50 tok/s`**.
4. **Exact GPU KV prefix caching for repeated prompts**: Coding and agentic workflows resend the same 10K-13K token prefix every turn. Pym reuses the exact GPU KV state directly, cutting a 13K-token wait from **`71.55s` down to `1.30s` (`55.0x` faster)**.

## Detailed Telemetry (Current Build)

All numbers below are **MEASURED** on `DeepSeek-V4.1-Flash` (`320.26 GB` mixed `Q2_K`/`IQ2`/`IQ3` GGUF, 40 layers, `D=5120`, 384 routed experts top-6, MLA KV cache, `103 GB` `IQ4_NL` Engram tables at layers `[1, 14]`, and a `7.5 GiB` `MXFP4` 3-stage DSpark block drafter, `batch=1`, `EXACT_LOSSLESS_MATCH=true`). Public reproducible benchmark scripts and download links for standard Hugging Face MoE GGUF checkpoints are tracked in Milestone 1 of [`ROADMAP.md`](./ROADMAP.md).

- **Hardware**: `2x NVIDIA A10-24Q` (`sm_86`, 47.44 GiB total VRAM, 460 GB/s measured GDDR6/GPU, **no NVLink / no P2P**, 53.4 GB/s combined PCIe Gen4 zero-copy host-mapped read) + `2x AMD EPYC 74F3` (36 physical cores, 4 NUMA nodes, AVX2+FMA+F16C, 316 GB/s DRAM, 858 GB host RAM).

| Workload | Measured Result | Key Telemetry |
| :--- | :--- | :--- |
| **Plain Decode (`t=1`, warm)** | **`40.07 tok/s`** (`24.95 ms/tok` p50) | `76.2%` VRAM expert hit rate (`2,445 / 15,360` layer-expert slots cached), `ar1=0.70 ms`, `combine_ar2=3.52 ms`, `cpu_miss=6.61 ms` overlapped |
| **Speculative Decode (`t=6`, DSpark)** | **`65.50 tok/s`** (`54.06 ms/step`) | `63.2%` acceptance rate, `5.68 ms` draft, `48.38 ms` verify (`gpu_moe=19.34 ms`, `cpu_miss=31.52 ms`), exact token parity with plain decode |
| **Cross-GPU Reduction (No NVLink)** | **`8.9 us` p50** (`11.4 us` p99) | `20 KB` FP32 (`5,120` hidden dims) host-mapped pinned reduction across both GPUs, bypassing NCCL (**11-17x faster** than host-SHM AR) |
| **1024-tok Cold Prefill** | **`448-484 tok/s`** | Hybrid Tensor Core GPU + 4-NUMA AVX2 CPU (`1.6x` faster than `llama.cpp`) |
| **13K-tok Prefix Cache TTFT** | **`1.30s` warm** vs `71.55s` cold (**`55.0x` faster**) | `13,056 / 13,075` tokens reused from exact GPU KV prefix cache, zero VRAM regression |

## Core Engineering Highlights

- **No-NVLink Host-Mapped TP=2 (`8.9 us` p50)**: Replaces NCCL host-SHM AllReduce with pinned-memory cross-GPU reductions (`20 KB` payload) and lockstep dual-stream dispatch across `2x sm_86` GPUs (`PYM_TP2=1`).
- **Hybrid GPU+CPU MoE Execution**: Keeps hot experts resident in a dynamic VRAM slab (`2,445 / 15,360` layer-expert slots across 2 GPUs, `76.2%` hit rate) while overlapping cold expert misses on a 4-NUMA AVX2/FMA/F16C CPU worker pool (`pym-cpu`) with bit-exact quantized dot kernels (`Q2_K`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `MXFP4`).
- **Exact GPU KV Prefix Cache**: Reuses multi-turn coding and agentic prompt prefixes across requests with exact token matching (`55.0x` TTFT speedup on 13K-token prompts).
- **DSpark Speculative Verification**: Lazy ring-buffered feature ingestion (`DSPARK_WIN_RING=144`), GPU-side packed CSR expert deduplication (`pym_dedup_hits`), and exact verification guaranteeing bit-exact token parity with plain decode.
- **OpenAI & Anthropic Compatible Server (`pym-server` / `pym-runtime`)**: Local HTTP/SSE server binding to `127.0.0.1:8080` by default with optional `--api-key-file` authentication.

## When NOT to Use Pym

Pym is intentionally specialized rather than a drop-in replacement for every LLM serving stack:

- **High-concurrency datacenter serving (`batch >= 16`) on H100/B200 with NVLink**: Use `vLLM` or `SGLang`. Pym is optimized for low-latency `batch=1` to small-batch local/agentic workloads where model weights exceed total VRAM.
- **Broad out-of-the-box model zoo**: Today Pym targets DeepSeek-V4.1-Flash style MoE GGUF checkpoints (multi-architecture support including Qwen MoE is tracked in [`ROADMAP.md`](./ROADMAP.md)). If you need arbitrary Hugging Face architectures today, use `llama.cpp`.
- **Non-Ampere or CPU-only production serving**: CUDA kernels are tuned for `sm_80`/`sm_86` (Ampere A100/A10/RTX 3090) with PTX forward compatibility. CPU-only mode exists for unit testing and parity verification, not standalone production speed.

## Workspace Architecture

### Crates

| Crate / Directory | Role |
| :--- | :--- |
| `crates/pym-gguf` | Zero-copy GGUF reader, quantization block definitions, tokenizer, chat templates, model config |
| `crates/pym-kernels` | Custom CUDA 12.x `sm_80`/`sm_86` kernels (`mma.sync` Tensor Core attention, quantized GEMV/GEMM, packed CSR expert dedup, host-mapped flags) and CPU reference |
| `crates/pym-cpu` | 4-NUMA AVX2+FMA+F16C CPU MoE worker pool, `RowDot2` paired kernels, bit-exact quant reference |
| `crates/pym-engine` | Hybrid TP=2 GPU/CPU forward orchestrator, VRAM expert cache, exact KV prefix cache, DSpark drafter |
| `crates/pym-runtime` | Scheduler, host-RAM KV/prefix cache, OpenAI/Anthropic-compatible API server, mock backend |
| `crates/pym-sim` | Trace-driven expert cache simulator for offline eviction and prefetch policy experiments |
| `probes/` | Standalone CUDA/CPU hardware microbenchmarks (PCIe zero-copy, cross-GPU flags, DRAM bandwidth) |
| `reference/` | Pure-NumPy reference oracle for kernel and forward-pass parity checks |

### Binaries

| Binary | Crate | Purpose |
| :--- | :--- | :--- |
| `pym-bench-model` | `pym-engine` | Real-model decode, speculative decode, prefill, and CPU/GPU parity benchmark runner |
| `pym-server` | `pym-engine` | OpenAI/Anthropic-compatible HTTP/SSE server backed by the real engine |
| `pym-serve` | `pym-runtime` | Lightweight runtime server (supports mock backend for API/scheduler testing) |
| `pym-inspect` | `pym-gguf` | Inspect GGUF headers, tensor layouts, and quantization types |
| `pym-cpu-bench` | `pym-cpu` | Standalone NUMA CPU MoE kernel microbenchmark |
| `pym-dump`, `pym-toy-convert`, `pym-trace2sim`, `pym-trace-cat` | `pym-engine` / `pym-runtime` | Offline trace conversion, weight inspection, and toy-model utilities |

## Platform & CUDA Compatibility

- **CPU-only build & unit tests**: macOS and Linux (Rust stable, Edition 2021).
- **CUDA build (`--features cuda`)**: Linux `x86_64`, CUDA Toolkit 12.x (`nvcc`), `libcudart`, `libcublas`. Default targets in `crates/pym-kernels/build.rs` are `PYM_CUDA_ARCHS="80,86"` (Ampere A100/A10/RTX 3090) plus PTX forward-compatibility for newer architectures (`sm_89`/`sm_90`). Override via `PYM_CUDA_ARCHS="86"` or `PYM_CUDA_ARCHS="89"`.
- **Type-check CUDA Rust FFI without `nvcc`**:
  ```bash
  PYM_SKIP_NVCC=1 cargo check -p pym-engine --features cuda --all-targets
  ```

## Quick Start

### 1. Run CPU Unit Tests (No GPU Required)

```bash
cargo test --workspace
```

### 2. Build with CUDA Support (Linux x86_64 + CUDA 12.x)

Because the repository root is a Cargo virtual workspace, pass `-p pym-engine` when enabling `--features cuda`:

```bash
cargo build --release -p pym-engine --features cuda
```

### 3. Run Benchmarks (`pym-bench-model`)

`pym-bench-model` takes `--gguf` for the main model shard (Engram shards are opened automatically alongside the GGUF set, and an optional DSpark drafter is auto-loaded when `maya-dspark.json` and `maya-dspark.bin` exist in the same directory as the GGUF file):

```bash
# Dual-GPU TP=2 decode, speculative decode, and prefill benchmark
PYM_TP2=1 ./target/release/pym-bench-model \
  --gguf /path/to/DeepSeek-V4.1-Flash-00001-of-00008.gguf \
  --tokens 128 \
  --ctx 8192 \
  --cpu-parts 4 \
  --cpu-threads 9 \
  --prefill-bench 1024
```

Pass `--parity` to run exact CPU-vs-GPU verification on the loaded weights. Key runtime environment variables include `PYM_TP2=1` (enable 2-GPU tensor parallelism), `PYM_MAX_WINDOW` (max prefill/verify window, default `1024`), `PYM_MAX_SEQS` (max concurrent sequences, default `1`), and `PYM_DSPARK_SLOTS` (VRAM slots reserved for DSpark experts).

### 4. Start the Local API Server (`pym-server`)

```bash
PYM_TP2=1 ./target/release/pym-server \
  --gguf /path/to/DeepSeek-V4.1-Flash-00001-of-00008.gguf \
  --listen 127.0.0.1:8080 \
  --experts cuda
```

## Active Research & Next Targets (Estimated)

All numbers below are **ESTIMATED** research targets anchored to Pym's measured `65.50 tok/s` baseline on `2x A10-24Q` (full engineering breakdown in [`ROADMAP.md`](./ROADMAP.md)). Every research track preserves exact routing and zero quality loss:

| Research Track | Mechanism | Estimated Target (Same 2x A10 Rig) |
| :--- | :--- | :--- |
| **Deferred Two-Wave Speculative Verification** | Pre-sample acceptance thresholds before Layer 0 and skip Wave 2 CPU DRAM reads unless Wave 1 accepts through the cut point | **`71-75 tok/s`** (+8-14%, exact rejection sampling) |
| **Repo-Aware Suffix & Tool-Schema Drafting** | 10-30 MB L3-resident suffix automaton over open repo files + JSON tool trie (`<0.1 ms`, zero DRAM contention) | **`82-92 tok/s`** on coding turns (`70-76%+` acceptance, combined with two-wave) |
| **Lossless Bit-Plane MLA KV + `<1 GB` Draft Head** | Lossless BF16/E5M2 bit-plane KV codec (`~1.32x`) + lightweight EAGLE-style draft head | **~6.5 GiB reclaimed VRAM** (+250+ hot expert slots) |
| **File-Level KV Tombstoning** | Mask superseded file blocks in MLA attention without shifting RoPE or invalidating the full prefix cache | **`35-55%` lower** 20-turn coding re-prefill latency (`>90%` prefix hit rate) |
| **Multi-Architecture MoE & Formats** | Add Qwen MoE families, EXL3 (`2.7-3.0 bpw`), native `Q8_K`, and public Hugging Face benchmark harnesses | Broad open-weight coverage + reproducible public benchmarks |

## Roadmap

See [`ROADMAP.md`](./ROADMAP.md) for the complete milestone-by-milestone engineering plan.

## License & Attribution

Licensed under the [MIT License](./LICENSE). See [`ATTRIBUTION.md`](./ATTRIBUTION.md) for full third-party format and library attributions, and [`SECURITY.md`](./SECURITY.md) for server security defaults.
