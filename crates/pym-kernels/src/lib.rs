//! pym-kernels: GPU kernels (CUDA, tuned for the A10 = sm_86, built for sm_75 to sm_89) and a CPU reference for the Pym engine.
//!
//! * `quant`      block geometry of every weight format the model uses (ids are the GGUF tensor type ids)
//! * `reference`  pure Rust CPU reference: dequantisation of all formats, int8 activation quantiser, matvec, RMSNorm, rope, router,
//!                hyper-connection sinkhorn, FP8/FP4 simulation, deterministic top-k. Builds and tests on any machine.
//! * `ffi`, `gpu` (feature `cuda`) the C interface of cuda/pym_api.cu and a few safe helpers.
//!
//! Nothing in the `cuda` feature has been run on a GPU by the author of this file when built with `--features cuda`.
pub mod quant;
pub mod reference;
pub mod tables;

#[cfg(feature = "cuda")]
pub mod ffi;
#[cfg(feature = "cuda")]
pub mod gpu;
