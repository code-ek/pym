//! pym-cpu: CPU expert-compute lane for the Pym engine (AMD EPYC Milan, Zen 3, AVX2, no AVX-512).
//! 
pub mod dot;
#[cfg(not(target_arch = "x86_64"))]
pub mod emu;
pub mod ffn;
#[cfg(feature = "gguf")]
pub mod gguf_adapter;
pub mod lane;
pub mod numa;
pub mod quant;
pub mod store;
pub mod tables;
