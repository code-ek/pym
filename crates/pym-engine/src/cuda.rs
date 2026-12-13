//! GPU path (feature `cuda`). COMPILE-CHECKED ON THE MAC ONLY, NEVER RUN, NEVER CLAIMED VERIFIED.
//!
//! Plain summary: `CudaExperts` is the GPU twin of `ExactExperts` and `LaneExperts`. It runs the routed experts through the
//! pym-kernels C interface (`pym_quant_act`, `pym_mv` with the SWIGLU and SCALE epilogues), the same call sequence as the
//! `moe_epilogues_*` test of pym-kernels (cuda/pym_test.cu, test_moe_epi). Everything lives in pinned, mapped host memory
//! (`HostMapped`), which the GPU reads directly over PCIe (zero copy). That is the slow but simple form of the design in
//! architect/DESIGN.md (experts in host RAM). Device resident expert caches and CUDA graphs come after the first GPU run.
//!
//! Differences to the CPU path that matter for tests:
//! - the SCALE epilogue multiplies the routing weight AFTER the down projection, the official code and the pym-cpu lane
//!   multiply h BEFORE it. Equal in exact arithmetic, different in the last rounding bits.
//! - activations are int8 per 32 values (`pym_quant_act`), like the lane.
//! - one token per launch (the epilogues need nt == 1), so a window of T tokens costs T launches.
//!
//! Check on a machine without nvcc:   PYM_SKIP_NVCC=1 cargo check -p pym-engine --features cuda
//! Verification: compare `CudaExperts` with `ExactExperts` for bit-exact parity.

use crate::experts::{ExpertCompute, Pick};
use crate::weights::Model;
use pym_kernels::ffi::{self, PymMv};
use pym_kernels::gpu::{check, device_info, DeviceInfo, HostMapped};
use std::os::raw::c_int;

extern "C" {
    fn cudaDeviceSynchronize() -> c_int;
}

const EPI_SWIGLU: c_int = 1;
const EPI_SCALE: c_int = 2;

struct Buf {
    m: HostMapped,
}

impl Buf {
    fn new(bytes: usize) -> Result<Buf, String> {
        Ok(Buf { m: HostMapped::alloc(bytes.max(64)).map_err(|e| format!("pinned alloc of {bytes} bytes failed: cuda error {}", e.0))? })
    }
    fn dev<T>(&self) -> *const T {
        self.m.device_ptr() as *const T
    }
    fn dev_mut<T>(&self) -> *mut T {
        self.m.device_ptr() as *mut T
    }
}

pub struct CudaExperts {
    pub device: DeviceInfo,
    hidden: usize,
    inter: usize,
    n_experts: usize,
    fmt: Vec<[c_int; 3]>,
    /// byte offset of (layer, expert, matrix) inside the arena
    offs: Vec<usize>,
    arena: Buf,
    x: Buf,
    xq: Buf,
    xd: Buf,
    mid: Buf,
    mq: Buf,
    md: Buf,
    ys: Buf,
    rw: Buf,
    ptrs: Buf,
    limit: f32,
}

impl CudaExperts {
    /// Copy all routed experts of `model` into one pinned mapped arena. Needs `n_used` x 3 pointer slots per launch.
    /// (For the 319 GB model the arena is registered from the mmap instead.)
    pub fn new(model: &Model, dev: i32) -> Result<CudaExperts, String> {
        let device = device_info(dev).map_err(|e| format!("cuda device {dev}: error code {}", e.0))?;
        let (hidden, inter, ne) = (model.dim(), model.cfg.moe.ffn_dim as usize, model.cfg.moe.n_experts as usize);
        let k = model.cfg.moe.n_used as usize;
        let mut offs = vec![];
        let mut total = 0usize;
        let mut fmt = vec![];
        for lw in &model.layers {
            fmt.push([lw.experts.types[0].to_u32() as c_int, lw.experts.types[1].to_u32() as c_int, lw.experts.types[2].to_u32() as c_int]);
            for e in 0..ne {
                for m in 0..3 {
                    let b = model.set.expert_data(lw.experts.refs[m], e as u64).map_err(|e| e.to_string())?;
                    offs.push(total);
                    total += b.len().div_ceil(256) * 256;
                }
            }
        }
        let mut arena = Buf::new(total)?;
        {
            let dst = arena.m.as_mut_slice();
            let mut i = 0;
            for lw in &model.layers {
                for e in 0..ne {
                    for m in 0..3 {
                        let b = model.set.expert_data(lw.experts.refs[m], e as u64).map_err(|e| e.to_string())?;
                        dst[offs[i]..offs[i] + b.len()].copy_from_slice(b);
                        i += 1;
                    }
                }
            }
        }
        Ok(CudaExperts {
            device,
            hidden,
            inter,
            n_experts: ne,
            fmt,
            offs,
            arena,
            x: Buf::new(hidden * 4)?,
            xq: Buf::new(hidden)?,
            xd: Buf::new(hidden / 32 * 4)?,
            mid: Buf::new(k * inter * 4)?,
            mq: Buf::new(k * inter)?,
            md: Buf::new(k * inter / 32 * 4)?,
            ys: Buf::new(k * hidden * 4)?,
            rw: Buf::new(k * 4)?,
            ptrs: Buf::new(3 * k * 8)?,
            limit: model.layers[0].exp_limit,
        })
    }
}

impl ExpertCompute for CudaExperts {
    fn name(&self) -> &'static str {
        "cuda via pym-kernels (compile-checked only, unverified)"
    }

    fn max_tokens(&self) -> usize {
        usize::MAX
    }

    fn run(&mut self, layer: usize, x: &[f32], t: usize, picks: &[Pick], limit: f32, out: &mut [f32], _pp: Option<&mut Vec<Vec<f32>>>) -> Result<(), String> {
        if limit != self.limit {
            return Err("the swiglu limit differs from the one the arena was built with".into());
        }
        let (d, f) = (self.hidden, self.inter);
        out.iter_mut().for_each(|v| *v = 0.0);
        for tok in 0..t {
            let mine: Vec<&Pick> = picks.iter().filter(|p| p.token == tok).collect();
            let k = mine.len();
            if k == 0 {
                continue;
            }
            unsafe {
                // activation of this token, quantised to int8 per 32 values
                std::ptr::copy_nonoverlapping(x[tok * d..].as_ptr(), self.x.host_ptr_f32(), d);
                check(ffi::pym_quant_act(self.x.dev(), self.xq.dev_mut(), self.xd.dev_mut(), d as c_int, 1, d as i64, std::ptr::null_mut())).map_err(|e| format!("quant_act: {}", e.0))?;
                // pointer tables (device addresses of the three matrices of every picked expert) and routing weights
                let tab = self.ptrs.m.host_ptr() as *mut *const u8;
                let base = self.arena.m.device_ptr();
                for (j, p) in mine.iter().enumerate() {
                    let slot = (layer * self.n_experts + p.expert) * 3;
                    for m in 0..3 {
                        *tab.add(m * k + j) = base.add(self.offs[slot + m]);
                    }
                    *self.rw.host_ptr_f32().add(j) = p.weight;
                }
                let dev_tab = self.ptrs.dev::<*const u8>();
                // gate and up with the fused SWIGLU epilogue: mid[j][r] = swiglu(gate_j x, up_j x)
                let mut p1: PymMv = PymMv::default();
                p1.wptrs = dev_tab;
                p1.wptrs2 = dev_tab.add(k);
                p1.xq = self.xq.dev();
                p1.xd = self.xd.dev();
                p1.xdiv = k as c_int;
                p1.y = self.mid.dev_mut();
                p1.y_ms = f as i64;
                p1.limit = limit;
                p1.rows = f as c_int;
                p1.k = d as c_int;
                p1.nt = 1;
                check(ffi::pym_mv(self.fmt[layer][0], EPI_SWIGLU, &p1, k as c_int, std::ptr::null_mut())).map_err(|e| format!("pym_mv swiglu: {}", e.0))?;
                // quantise the k intermediates (k rows of length f)
                check(ffi::pym_quant_act(self.mid.dev(), self.mq.dev_mut(), self.md.dev_mut(), f as c_int, k as c_int, f as i64, std::ptr::null_mut())).map_err(|e| format!("quant_act mid: {}", e.0))?;
                // down projection with the routing weight as epilogue: ys[j] = w_j * (down_j mid_j)
                let mut p2: PymMv = PymMv::default();
                p2.wptrs = dev_tab.add(2 * k);
                p2.xq = self.mq.dev();
                p2.xd = self.md.dev();
                p2.xq_ms = f as i64;
                p2.xd_ms = (f / 32) as i64;
                p2.xdiv = 1;
                p2.y = self.ys.dev_mut();
                p2.y_ms = d as i64;
                p2.rw = self.rw.dev();
                p2.rw_ts = 0;
                p2.rw_ms = 1;
                p2.rows = d as c_int;
                p2.k = f as c_int;
                p2.nt = 1;
                check(ffi::pym_mv(self.fmt[layer][2], EPI_SCALE, &p2, k as c_int, std::ptr::null_mut())).map_err(|e| format!("pym_mv scale: {}", e.0))?;
                let rc = cudaDeviceSynchronize();
                if rc != 0 {
                    return Err(format!("cudaDeviceSynchronize: {rc}"));
                }
                let ys = std::slice::from_raw_parts(self.ys.host_ptr_f32() as *const f32, k * d);
                for j in 0..k {
                    for i in 0..d {
                        out[tok * d + i] += ys[j * d + i];
                    }
                }
            }
        }
        Ok(())
    }
}

impl Buf {
    fn host_ptr_f32(&self) -> *mut f32 {
        self.m.host_ptr() as *mut f32
    }
}
