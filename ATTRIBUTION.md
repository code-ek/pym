# Third-Party Attributions & Licenses

Pym is licensed under the [MIT License](./LICENSE). All Rust, CUDA, and Python source files in this repository are original implementations written cleanly from public format specifications and research papers. We gratefully acknowledge the following open-source projects, specifications, and dependencies:

## Format Specifications & Codebook Tables

- **ggml / llama.cpp** (MIT License, Copyright the ggml authors, https://github.com/ggml-org/llama.cpp):
  - GGUF container format, quantization block layouts (`Q2_K`, `Q6_K`, `Q8_0`, `Q8_K`, `IQ2_*`, `IQ3_*`, `IQ4_NL`, `MXFP4`), and activation quantization conventions.
  - Quantization codebook lookup tables in `crates/pym-gguf/src/quant/tables.rs` and `crates/pym-cpu/src/tables.rs` were extracted as pure format data from `ggml-common.h` via `tools/gen_tables.py`.
  - Test vectors in `crates/pym-cpu/tests/fixtures/ggml_dots.bin` were generated from synthetic random inputs using ggml's reference scalar dot arithmetic for bit-exact parity testing.
- **gguf-py** (MIT License, ggml-org):
  - Used strictly as an external verification oracle during fixture generation (`make_quant_fixtures.py`).

## Model Architecture & Tokenizer References

- **DeepSeek-V4.1-Flash** (MIT License, DeepSeek AI):
  - `crates/pym-gguf/src/chat.rs` is a clean Rust implementation of the chat message rendering and tool-call parsing specification, verified against golden test cases in `crates/pym-gguf/testdata/template_golden.json`.
  - `crates/pym-gguf/src/tokenizer.rs` implements the pre-tokenizer regex patterns for the BPE vocabulary.
  - `crates/pym-gguf/testdata/real/shard1.head.gguf` is a header-only truncated GGUF metadata file (`allow_truncated: true`, containing zero model weight tensors) used solely to unit-test tokenizer and chat-template metadata parsing.
- **DeepInfer** (Apache-2.0 License, DeepSeek AI):
  - Architectural semantics referenced when writing the pure-NumPy oracle in `reference/pymref/`.

## Systems Design Inspirations

- **xs-engine** (MIT License, VarlaAmov): `dsx.expert_rot` GGUF metadata convention and host-mapped flag handoff concept.
- **bloomery** (MIT License): grouped MoE dispatch pattern.
- **KTransformers** (Apache-2.0 License): NUMA-aware CPU worker pool inspiration.

## Direct Rust Crate Dependencies

All direct Cargo dependencies (`axum`, `bytes`, `fancy-regex`, `futures-util`, `libc`, `memmap2`, `serde`, `serde_json`, `tokio`, `tokio-stream`) are dual-licensed MIT or Apache-2.0.
