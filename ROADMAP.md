# Pym Roadmap

All performance targets below are **ESTIMATED** engineering goals anchored to Pym's measured baseline (`40.07 tok/s` plain decode, `65.50 tok/s` DSpark speculative decode, `448–484 tok/s` 1024-tok prefill, `1.30s` warm 13K TTFT on `2x NVIDIA A10-24Q` + `2x AMD EPYC 74F3`). Every default optimization preserves Pym's exact-routing, zero-approximation execution guarantee.

## Milestone 1: Reproducible Public Benchmarks & Speculative CPU-Miss Reduction
1. **Public Reproducible Benchmark Suite**
   - Publish raw benchmark logs, exact CLI commands, hardware topology dumps (`nvidia-smi topo -m`, `lscpu`), and head-to-head comparisons against `llama.cpp`, `ik_llama.cpp`, and `KTransformers` on publicly downloadable MoE GGUF checkpoints.
2. **Deferred Two-Wave Speculative Verification**
   - Pre-sample speculative acceptance thresholds before Layer 0 and split verification into Wave 1 (early draft tokens) and Wave 2 (tail tokens), skipping Wave 2 CPU expert DRAM reads unless Wave 1 accepts through the cut point.
   - **Target (ESTIMATED)**: `65.5 -> 71–75 tok/s` (+8–14%) with mathematically exact rejection sampling.
3. **Repository-Aware Suffix Automaton & Tool-Schema Drafting**
   - Maintain a 10–30 MB L3-resident suffix automaton over open repository files paired with a JSON tool-schema trie on the native model tokenizer (`<0.1 ms` lookup, zero DRAM contention with CPU expert misses).
   - **Target (ESTIMATED)**: Raise coding and tool-call draft acceptance from `63.2% -> 70–76%+` (`82–92 tok/s` on coding turns when combined with two-wave verification).

## Milestone 2: VRAM Capacity Amplification & Kernel Polish
1. **Lossless Bit-Plane MLA KV Compression**
   - Implement a lossless BF16/E5M2 bit-plane KV codec (`~1.32x` lossless compression, `>2 TB/s` GPU decode on `sm_86`) to reclaim ~24% of KV VRAM at 131K context for additional hot expert slots.
2. **Compact Draft Head (`<1 GB`) & Hot Super-Expert Pinning**
   - Support lightweight `<1 GB` EAGLE-style draft heads alongside DSpark to reclaim ~6.5 GiB of VRAM (~250+ extra cached expert slots) while pinning the top ~35 highest-activation experts permanently in VRAM.
3. **Host CPU & Engram Pipeline Polish**
   - Add `-mvzeroupper` on AVX2 kernels (eliminating Zen 3 AVX2-to-SSE transition stalls), 2 MB transparent hugepage hints (`MADV_HUGEPAGE`), and async 1–2 thread Engram prefetch overlapped with preceding layers.

## Milestone 3: Long-Context Agentic Serving & Multi-Model Support
1. **File-Level KV Tombstoning for Multi-Turn Coding Sessions**
   - Mask superseded file blocks in both the MLA attention kernel and sparse KV indexer without shifting RoPE positions or invalidating the full prefix cache.
   - **Target (ESTIMATED)**: Cut 20-turn coding-session re-prefill latency by `35–55%` (>90% prefix hit rate).
2. **Additional MoE Architectures & Precision Formats**
   - Add support for additional public MoE families (including Qwen MoE architectures), EXL3 (`2.7–3.0 bpw`), and native `Q8_K` checkpoints in large host RAM.
3. **Continuous Batching**
   - Multi-stream weight-reuse grouped MoE (`B=4..16`) for parallel agent workloads.
