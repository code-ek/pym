# Contributing to Pym

Contributions are welcome, especially around reproducible MoE benchmarks, CUDA kernel optimizations (`sm_80`/`sm_86`/`sm_89`/`sm_90`), CPU AVX2/AVX-512 kernels, and support for additional public GGUF MoE architectures.

## Local Development Checks

Before opening a pull request, run the following checks:

```bash
# 1. CPU workspace check and unit tests (macOS or Linux)
cargo check --workspace
cargo test --workspace

# 2. Type-check CUDA Rust FFI bindings without requiring nvcc
PYM_SKIP_NVCC=1 cargo check -p pym-engine --features cuda --all-targets
```

If you have a Linux machine with CUDA 12.x installed, also run:

```bash
cargo build --release -p pym-engine --features cuda
```

## Engineering Guidelines

- **Exactness first**: Default execution paths must preserve exact routing and bit-exact parity (`--parity` / `EXACT_LOSSLESS_MATCH=true`). Any approximate or lossy optimization must be strictly opt-in behind an explicit flag.
- **License hygiene**: Pym is MIT-licensed. Do not submit GPL/AGPL code, proprietary model weights, or unattributed third-party source files.
- **Keep the repo lean**: Do not commit large binary weights, local caches, or personal environment paths.
