// build.rs - compiles cuda/pym_api.cu with nvcc ONLY when the `cuda` cargo feature is on.
// Environment knobs: NVCC (path), CUDA_PATH / CUDA_HOME, PYM_CUDA_ARCHS (default "80,86", sm numbers without the dot),
// PYM_SKIP_NVCC=1 (type-check the Rust side on a machine without nvcc: `PYM_SKIP_NVCC=1 cargo check --features cuda`, linking will fail later).
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("NVCC") {
        return Some(PathBuf::from(p));
    }
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(root) = env::var(var) {
            let p = PathBuf::from(root).join("bin").join("nvcc");
            if p.exists() {
                return Some(p);
            }
        }
    }
    let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if p.exists() {
        return Some(p);
    }
    if Command::new("nvcc").arg("--version").output().is_ok() {
        return Some(PathBuf::from("nvcc"));
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PYM_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=PYM_SKIP_NVCC");
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return; // CPU only build, nothing to do
    }
    let nvcc = match find_nvcc() {
        Some(n) => n,
        None => {
            if env::var("PYM_SKIP_NVCC").ok().as_deref() == Some("1") {
                println!("cargo:warning=pym-kernels: nvcc not found, PYM_SKIP_NVCC=1 set, CUDA sources NOT compiled (type check only)");
                return;
            }
            panic!("pym-kernels: feature `cuda` needs nvcc (CUDA 12.x). Set NVCC or CUDA_PATH, or use PYM_SKIP_NVCC=1 to only type check.");
        }
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let archs = env::var("PYM_CUDA_ARCHS").unwrap_or_else(|_| "80,86".to_string());
    let mut cmd = Command::new(&nvcc);
    cmd.args(["-O3", "-std=c++17", "-c", "cuda/pym_api.cu", "-o"]).arg(out.join("pym_api.o"));
    cmd.args(["-Xcompiler", "-fPIC", "-lineinfo", "--expt-relaxed-constexpr"]);
    let list: Vec<&str> = archs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    for a in &list {
        cmd.arg("-gencode").arg(format!("arch=compute_{a},code=sm_{a}"));
    }
    if let Some(last) = list.last() {
        cmd.arg("-gencode").arg(format!("arch=compute_{last},code=compute_{last}")); // PTX for newer chips
    }
    let status = cmd.status().expect("failed to run nvcc");
    assert!(status.success(), "nvcc failed, see the compiler output above");
    let ar = Command::new("ar").arg("rcs").arg(out.join("libpym_kernels.a")).arg(out.join("pym_api.o")).status().expect("ar failed");
    assert!(ar.success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=pym_kernels");
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(root) = env::var(var) {
            println!("cargo:rustc-link-search=native={root}/lib64");
        }
    }
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
