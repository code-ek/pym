//! The CPU expert lane: a persistent thread team per NUMA part, one go flag per layer.
//!
//! Protocol (one token at a time, layers in order
//!  1. The caller quantises the layer input once (`submit`), writes the job into the layer's slot and publishes
//!     a ticket with one SeqCst store to that layer's flag.
//!  2. Every worker waits on the flag of the NEXT layer in cyclic order (spin first, then park with a short timeout,
//!     the submit path unparks sleepers). Workers never scan, so there is exactly one flag per layer to watch.
//!  3. Inside a part the threads claim work with an atomic counter: first rows of gate and up for every expert
//!     (with SwiGLU), a barrier, quantisation of the intermediate vectors, a second barrier, then rows of down.
//!     With `Split::Rows` the barriers span all parts (two per layer) and the parts exchange the intermediate vector
//!     through one shared buffer. With `Split::InterBlocks` the barriers are part-local and nothing crosses nodes.
//!  4. When a thread is done it bumps its part's done counter. `wait` spins on those counters and assembles the
//!     output (row ranges for Split::Rows, a sum of partial vectors for Split::InterBlocks).
//! Submission order must be cyclic (layer 0, 1, ..., L-1, 0, ...). A layer without CPU work is submitted with no picks.

use crate::dot::{row_dot, row_dot2, row_dot_multi, Q80View, Q8KView, RowDot, RowDot2, RowDotMulti, MAX_MULTI};
use crate::ffn::swiglu;
use crate::numa::{pin_current_thread, NumaBuf, Topology};
use crate::quant::{f16_to_f32, quantize_q8_0, quantize_q8_0_block, quantize_q8_k, quantize_q8_k_block, ActKind, ActQ8K, ActQ8_0, QuantAct};
use crate::store::{ExpertStore, Mat, Split};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

pub const MAX_TOKENS: usize = 1024;
const ROWS_P1: usize = 16; // gate/up rows per claimed work item (halves atomic contention)
const ROWS_P2: usize = 32; // down rows per claimed work item (40 chunks/1280 rows -> Run 12 optimal)

#[repr(align(64))]
struct Pad<T>(T);

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}
unsafe impl<T> Send for SyncCell<T> {}
impl<T> SyncCell<T> {
    fn new(v: T) -> Self {
        SyncCell(UnsafeCell::new(v))
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self) -> &mut T {
        &mut *self.0.get()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub expert: u32,
    pub token: u16,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct LaneConfig {
    pub threads_per_part: usize,
    /// polls of the go flag before a worker parks
    pub spin_iters: u32,
    pub pin: bool,
    pub max_picks: usize,
    pub swiglu_limit: Option<f32>,
    pub force_scalar: bool,
}

impl Default for LaneConfig {
    fn default() -> Self {
        // 9 cores per NUMA node on the EPYC 74F3 node (36 physical cores, 4 nodes)
        LaneConfig { threads_per_part: 9, spin_iters: 200_000, pin: true, max_picks: 6 * MAX_TOKENS, swiglu_limit: Some(10.0), force_scalar: false }
    }
}

struct Barrier {
    n: usize,
    count: Pad<AtomicUsize>,
    gen: Pad<AtomicUsize>,
}
impl Barrier {
    fn new(n: usize) -> Barrier {
        Barrier { n, count: Pad(AtomicUsize::new(0)), gen: Pad(AtomicUsize::new(0)) }
    }
    fn wait(&self) {
        self.wait_then_n(self.n, || {});
    }
    fn wait_n(&self, n: usize) {
        self.wait_then_n(n, || {});
    }
    /// The last thread to arrive runs `f` before it releases the others.
    fn wait_then_n(&self, n: usize, f: impl FnOnce()) {
        if n <= 1 {
            f();
            return;
        }
        let g = self.gen.0.load(Acquire);
        if self.count.0.fetch_add(1, AcqRel) + 1 == n {
            f();
            self.count.0.store(0, Relaxed);
            self.gen.0.fetch_add(1, Release);
        } else {
            let mut spins = 0u32;
            while self.gen.0.load(Acquire) == g {
                spins += 1;
                if spins < 50_000 {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }
}

/// Two level barrier: threads of a part meet first, then one thread per part meets the other parts.
struct HBarrier {
    part: Vec<Barrier>,
    global: Barrier,
}
impl HBarrier {
    fn wait_n(&self, p: usize, n: usize) {
        self.part[p].wait_then_n(n, || self.global.wait());
    }
}

/// Scratch shared by all parts for Split::Rows: the full intermediate vectors and their quantised form.
struct Global {
    bar: HBarrier,
    offset: Vec<usize>, // first global thread index of each part
    total_threads: usize,
    hg: NumaBuf,  // f32 [max_picks][inter]
    qd: NumaBuf,  // block scales: f32 (Q8_K) or u16 (Q8_0) [max_picks][blocks]
    qs: NumaBuf,  // i8 [max_picks][inter]
    qbs: NumaBuf, // i16 [max_picks][inter / 16] Q8_K block sums
}

struct Job {
    layer: usize,
    tokens: usize,
    picks: Vec<Pick>,
    groups: Vec<(u32, usize, usize)>, // expert, first pick, end pick
    x_ptr: *const f32,
    parallel_quant: bool,
    yield_for_stager: bool,
    xk: ActQ8K,
    xz: ActQ8_0,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Slot {
    go: Pad<AtomicU64>,
    done: Vec<Pad<AtomicU64>>, // per part, counts finished threads
    job: SyncCell<Job>,
    out: Vec<NumaBuf>, // per part, [MAX_TOKENS][hidden] f32 partial sums
}

struct PartShared {
    threads: usize,
    inter_p: usize,
    barrier: Barrier,
    claim1: Pad<AtomicU64>,
    claim2: Pad<AtomicU64>,
    h: NumaBuf, // [max_picks][inter_p]
    hqk: Vec<SyncCell<ActQ8K>>,
    hqz: Vec<SyncCell<ActQ8_0>>,
}

struct LayerKern {
    kern: [RowDot; 3],
    kern2: [RowDot2; 3],
    kern_multi: [RowDotMulti; 3],
    same_gu_fmt: bool,
    kinds: [ActKind; 3],
    need_k: bool,
    need_0: bool,
}

#[derive(Default)]
pub struct LaneStats {
    pub parks: AtomicU64,
    pub jobs: AtomicU64,
}

struct Shared {
    store: Arc<ExpertStore>,
    cfg: LaneConfig,
    slot: Slot,
    parts: Vec<PartShared>,
    glob: Global,
    layers: Vec<LayerKern>,
    shutdown: AtomicBool,
    park_hint: AtomicBool,
    yield_for_stager: AtomicBool,
    sleepers: Pad<AtomicUsize>,
    threads: Mutex<Vec<Thread>>,
    stats: LaneStats,
}

pub struct Ticket {
    n: u64,
    tokens: usize,
}

pub struct CpuLane {
    sh: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    ticket: u64,
    waited: bool,
}

fn wait_go(sh: &Shared, flag: &AtomicU64, target: u64, fast_park: bool) -> bool {
    let spin_limit = if fast_park { 0 } else { sh.cfg.spin_iters };
    let mut i = 0u32;
    while i < spin_limit {
        if flag.load(Acquire) >= target {
            return true;
        }
        if i & 1023 == 1023 {
            if sh.shutdown.load(Relaxed) {
                return false;
            }
            if sh.park_hint.load(Relaxed) {
                break;
            }
        }
        std::hint::spin_loop();
        i += 1;
    }
    loop {
        sh.sleepers.0.fetch_add(1, SeqCst);
        if flag.load(SeqCst) >= target {
            sh.sleepers.0.fetch_sub(1, SeqCst);
            return true;
        }
        if sh.shutdown.load(SeqCst) {
            sh.sleepers.0.fetch_sub(1, SeqCst);
            return false;
        }
        sh.stats.parks.fetch_add(1, Relaxed);
        thread::park_timeout(Duration::from_micros(200));
        sh.sleepers.0.fetch_sub(1, SeqCst);
        if flag.load(Acquire) >= target {
            return true;
        }
    }
}

fn worker(sh: Arc<Shared>, part: usize, tid: usize, cpu: Option<usize>) {
    if let Some(c) = cpu {
        pin_current_thread(c);
    }
    let ps = &sh.parts[part];
    let mut round = 1u64;
    let (mut base1, mut base2) = (0u64, 0u64);
    let mut fast_park = false;
    loop {
        let slot = &sh.slot;
        if !wait_go(&sh, &slot.go.0, round, fast_park) {
            return;
        }
        let job: &Job = unsafe { &*slot.job.get() };
        fast_park = job.yield_for_stager && job.tokens >= 256 && ps.threads >= 4 && tid == ps.threads - 1;
        if !job.picks.is_empty() {
            process(&sh, ps, slot, job, job.layer, part, tid, &mut base1, &mut base2);
        }
        slot.done[part].0.fetch_add(1, Release);
        round += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn process(sh: &Shared, ps: &PartShared, slot: &Slot, job: &Job, layer: usize, part: usize, tid: usize, base1: &mut u64, base2: &mut u64) {
    let st = &*sh.store;
    let hidden = st.hidden;
    let inter = st.inter;
    let inter_p = ps.inter_p;
    let lk = &sh.layers[layer];
    let (fg, fu) = (st.format(layer, Mat::Gate), st.format(layer, Mat::Up));
    let (rbg, rbu) = (fg.row_bytes(hidden), fu.row_bytes(hidden));
    let nbx_k = hidden / 256;
    let nbx_z = hidden / 32;
    let tokens = job.tokens;
    let np = job.picks.len();
    let limit = sh.cfg.swiglu_limit;
    let rows_mode = st.split == Split::Rows;
    let (gate_row0, _) = st.part_ranges[part];
    // During large prefill (tokens >= 256), optionally yield 1 worker per NUMA part (0% CPU, excluded from
    // barriers/claims) when host-to-pinned ColdStagerPool needs 1 free physical core per NUMA node.
    let yield_count = if job.yield_for_stager && tokens >= 256 && ps.threads >= 4 { 1usize } else { 0usize };
    let active_threads = ps.threads - yield_count;
    let rows_p1 = if tokens <= 1 { ROWS_P1 } else { 32 };
    let rows_p2 = 16;
    let nchunks = inter_p.div_ceil(rows_p1);
    let n1 = (job.groups.len() * nchunks) as u64;
    let (rlo, rhi) = st.down_rows(part);
    let n2 = (rhi - rlo).div_ceil(rows_p2) as u64;
    if tid >= active_threads {
        *base1 += n1 + active_threads as u64;
        *base2 += n2 + active_threads as u64;
        return;
    }
    let active_gt = if yield_count == 0 { sh.glob.offset[part] + tid } else { part * active_threads + tid };
    let active_total = if yield_count == 0 { sh.glob.total_threads } else { sh.parts.len() * active_threads };

    // ---- phase 0: parallel activation quantisation across active worker threads
    if job.parallel_quant {
        let x_slice = unsafe { std::slice::from_raw_parts(job.x_ptr, tokens * hidden) };
        if lk.need_k {
            let nb = tokens * nbx_k;
            let d_ptr = job.xk.d.as_ptr() as *mut f32;
            let qs_ptr = job.xk.qs.as_ptr() as *mut i8;
            let bs_ptr = job.xk.bsums.as_ptr() as *mut i16;
            let mut b = active_gt;
            while b < nb {
                unsafe {
                    let qs = std::slice::from_raw_parts_mut(qs_ptr.add(b * 256), 256);
                    let bs = std::slice::from_raw_parts_mut(bs_ptr.add(b * 16), 16);
                    *d_ptr.add(b) = quantize_q8_k_block(&x_slice[b * 256..(b + 1) * 256], qs, bs);
                }
                b += active_total;
            }
        }
        if lk.need_0 {
            let nb = tokens * nbx_z;
            let d_ptr = job.xz.d.as_ptr() as *mut u16;
            let df_ptr = job.xz.df.as_ptr() as *mut f32;
            let qs_ptr = job.xz.qs.as_ptr() as *mut i8;
            let mut b = active_gt;
            while b < nb {
                unsafe {
                    let qs = std::slice::from_raw_parts_mut(qs_ptr.add(b * 32), 32);
                    let h = quantize_q8_0_block(&x_slice[b * 32..(b + 1) * 32], qs);
                    *d_ptr.add(b) = h;
                    *df_ptr.add(b) = f16_to_f32(h);
                }
                b += active_total;
            }
        }
        sh.glob.bar.wait_n(part, active_threads);
    }

    // ---- phase 1: gate and up rows of this part, SwiGLU. Rows mode writes into the shared full vector.
    let (hbuf, hstride, hcol0) = if rows_mode { (&sh.glob.hg, inter, gate_row0) } else { (&ps.h, inter_p, 0) };
    loop {
        let idx = ps.claim1.0.fetch_add(1, Relaxed) - *base1;
        if idx >= n1 {
            break;
        }
        let (g, c) = ((idx as usize) / nchunks, (idx as usize) % nchunks);
        let (expert, p0, p1) = job.groups[g];
        let gmat = st.gate(layer, expert as usize, part);
        let umat = st.up(layer, expert as usize, part);
        let (r0, r1) = (c * rows_p1, ((c + 1) * rows_p1).min(inter_p));
        let npg = p1 - p0;
        if npg == 1 {
            let pi = p0;
            let tok = job.picks[pi].token as usize;
            let w = job.picks[pi].weight;
            if lk.same_gu_fmt {
                match lk.kern2[0] {
                    RowDot2::K(f2) => {
                        let view = job.xk.view_blocks(tok * nbx_k, (tok + 1) * nbx_k);
                        for r in r0..r1 {
                            #[cfg(target_arch = "x86_64")]
                            if r + 1 < r1 {
                                unsafe {
                                    let ng = gmat.as_ptr().add((r + 1) * rbg);
                                    let nu = umat.as_ptr().add((r + 1) * rbu);
                                    std::arch::x86_64::_mm_prefetch(ng as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                    std::arch::x86_64::_mm_prefetch(nu as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                }
                            }
                            let grow = &gmat[r * rbg..(r + 1) * rbg];
                            let urow = &umat[r * rbu..(r + 1) * rbu];
                            let (gd, ud) = f2(grow, urow, &view);
                            let at = pi * hstride + hcol0 + r;
                            unsafe { hbuf.f32_slice_mut(at..at + 1)[0] = w * swiglu(gd, ud, limit) };
                        }
                    }
                    RowDot2::Z(f2) => {
                        let view = job.xz.view_blocks(tok * nbx_z, (tok + 1) * nbx_z);
                        for r in r0..r1 {
                            #[cfg(target_arch = "x86_64")]
                            if r + 1 < r1 {
                                unsafe {
                                    let ng = gmat.as_ptr().add((r + 1) * rbg);
                                    let nu = umat.as_ptr().add((r + 1) * rbu);
                                    std::arch::x86_64::_mm_prefetch(ng as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                    std::arch::x86_64::_mm_prefetch(nu as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                }
                            }
                            let grow = &gmat[r * rbg..(r + 1) * rbg];
                            let urow = &umat[r * rbu..(r + 1) * rbu];
                            let (gd, ud) = f2(grow, urow, &view);
                            let at = pi * hstride + hcol0 + r;
                            unsafe { hbuf.f32_slice_mut(at..at + 1)[0] = w * swiglu(gd, ud, limit) };
                        }
                    }
                }
            } else {
                for r in r0..r1 {
                    let grow = &gmat[r * rbg..(r + 1) * rbg];
                    let urow = &umat[r * rbu..(r + 1) * rbu];
                    let gd = match lk.kern[0] {
                        RowDot::K(f) => f(grow, &job.xk.view_blocks(tok * nbx_k, (tok + 1) * nbx_k)),
                        RowDot::Z(f) => f(grow, &job.xz.view_blocks(tok * nbx_z, (tok + 1) * nbx_z)),
                    };
                    let ud = match lk.kern[1] {
                        RowDot::K(f) => f(urow, &job.xk.view_blocks(tok * nbx_k, (tok + 1) * nbx_k)),
                        RowDot::Z(f) => f(urow, &job.xz.view_blocks(tok * nbx_z, (tok + 1) * nbx_z)),
                    };
                    let at = pi * hstride + hcol0 + r;
                    unsafe { hbuf.f32_slice_mut(at..at + 1)[0] = w * swiglu(gd, ud, limit) };
                }
            }
        } else {
            // Multi-token weight reuse: decode gate & up weight blocks ONCE per row in MAX_MULTI chunks!
            let mut g_out = [0f32; MAX_MULTI];
            let mut u_out = [0f32; MAX_MULTI];
            let mut k_views = [Q8KView { d: &[], qs: &[], bsums: &[] }; MAX_MULTI];
            let mut z_views = [Q80View { d: &[], df: &[], qs: &[] }; MAX_MULTI];
            let mut m0 = 0usize;
            while m0 < npg {
                let chunk = (npg - m0).min(MAX_MULTI);
                if lk.need_k {
                    for m in 0..chunk {
                        let tok = job.picks[p0 + m0 + m].token as usize;
                        k_views[m] = job.xk.view_blocks(tok * nbx_k, (tok + 1) * nbx_k);
                    }
                }
                if lk.need_0 {
                    for m in 0..chunk {
                        let tok = job.picks[p0 + m0 + m].token as usize;
                        z_views[m] = job.xz.view_blocks(tok * nbx_z, (tok + 1) * nbx_z);
                    }
                }
                for r in r0..r1 {
                    #[cfg(target_arch = "x86_64")]
                    if r + 1 < r1 {
                        unsafe {
                            let ng = gmat.as_ptr().add((r + 1) * rbg);
                            let nu = umat.as_ptr().add((r + 1) * rbu);
                            std::arch::x86_64::_mm_prefetch(ng as *const i8, std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(nu as *const i8, std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                    let grow = &gmat[r * rbg..(r + 1) * rbg];
                    let urow = &umat[r * rbu..(r + 1) * rbu];
                    match lk.kern_multi[0] {
                        RowDotMulti::K(f) => f(grow, &k_views[..chunk], &mut g_out[..chunk]),
                        RowDotMulti::Z(f) => f(grow, &z_views[..chunk], &mut g_out[..chunk]),
                    }
                    match lk.kern_multi[1] {
                        RowDotMulti::K(f) => f(urow, &k_views[..chunk], &mut u_out[..chunk]),
                        RowDotMulti::Z(f) => f(urow, &z_views[..chunk], &mut u_out[..chunk]),
                    }
                    for m in 0..chunk {
                        let pi = p0 + m0 + m;
                        let at = pi * hstride + hcol0 + r;
                        unsafe { hbuf.f32_slice_mut(at..at + 1)[0] = job.picks[pi].weight * swiglu(g_out[m], u_out[m], limit) };
                    }
                }
                m0 += chunk;
            }
        }
    }
    *base1 += n1 + active_threads as u64;
    if rows_mode {
        sh.glob.bar.wait_n(part, active_threads);
    } else {
        ps.barrier.wait_n(active_threads);
    }

    // ---- phase 1.5: quantise the intermediate vector of every pick
    let (blk, qk) = match lk.kinds[2] {
        ActKind::Q8K => (256usize, true),
        ActKind::Q8_0 => (32usize, false),
    };
    if rows_mode {
        let nb = inter / blk;
        let mut i = active_gt;
        while i < np * nb {
            let (pi, b) = (i / nb, i % nb);
            let x = sh.glob.hg.f32_slice(pi * inter + b * blk..pi * inter + (b + 1) * blk);
            // Safety: every (pick, block) is handled by exactly one thread
            unsafe {
                let qs = std::slice::from_raw_parts_mut((sh.glob.qs.as_mut_ptr() as *mut i8).add(pi * inter + b * blk), blk);
                if qk {
                    let bs = std::slice::from_raw_parts_mut((sh.glob.qbs.as_mut_ptr() as *mut i16).add((pi * nb + b) * 16), 16);
                    let d = quantize_q8_k_block(x, qs, bs);
                    *(sh.glob.qd.as_mut_ptr() as *mut f32).add(pi * nb + b) = d;
                } else {
                    let d = quantize_q8_0_block(x, qs);
                    *(sh.glob.qd.as_mut_ptr() as *mut f32).add(pi * nb + b) = f16_to_f32(d);
                }
            }
            i += active_total;
        }
        sh.glob.bar.wait_n(part, active_threads);
    } else {
        let mut pi = tid;
        while pi < np {
            let hv = ps.h.f32_slice(pi * inter_p..(pi + 1) * inter_p);
            unsafe {
                match lk.kinds[2] {
                    ActKind::Q8K => quantize_q8_k(hv, ps.hqk[pi].get()),
                    ActKind::Q8_0 => quantize_q8_0(hv, ps.hqz[pi].get()),
                }
            }
            pi += active_threads;
        }
        ps.barrier.wait_n(active_threads);
    }

    // ---- phase 2: down rows, weighted sum over picks
    let rbd = st.down_row_bytes(layer, part);
    let out = &slot.out[part];
    let nb_all = inter / blk;
    let mut acc_buf = std::mem::MaybeUninit::<[[f32; ROWS_P2]; MAX_TOKENS]>::uninit();
    loop {
        let idx = ps.claim2.0.fetch_add(1, Relaxed) - *base2;
        if idx >= n2 {
            break;
        }
        let (r0, r1) = (rlo + idx as usize * rows_p2, (rlo + (idx as usize + 1) * rows_p2).min(rhi));
        let acc: &mut [[f32; ROWS_P2]] = unsafe {
            let ptr = acc_buf.as_mut_ptr() as *mut [f32; ROWS_P2];
            std::ptr::write_bytes(ptr, 0, tokens);
            std::slice::from_raw_parts_mut(ptr, tokens)
        };
        // Group Phase 2 by expert so down-projection weights are decoded ONCE across all tokens sharing an expert!
        for (gi, &(expert, p0, p1)) in job.groups.iter().enumerate() {
            let dmat = st.down(layer, expert as usize, part);
            let npg = p1 - p0;
            if npg == 1 {
                let pi = p0;
                let tok = job.picks[pi].token as usize;
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    let prefetch_pair = |r_cur: usize| {
                        if r_cur + 3 < r1 {
                            let p0 = dmat.as_ptr().add((r_cur + 2 - rlo) * rbd);
                            let p1 = dmat.as_ptr().add((r_cur + 3 - rlo) * rbd);
                            std::arch::x86_64::_mm_prefetch(p0 as *const i8, std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(p1 as *const i8, std::arch::x86_64::_MM_HINT_T0);
                            if rbd > 64 {
                                std::arch::x86_64::_mm_prefetch(p0.add(64) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                std::arch::x86_64::_mm_prefetch(p1.add(64) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                            }
                        }
                    };
                    match (lk.kern2[2], lk.kern[2], rows_mode) {
                        (RowDot2::K(f2), RowDot::K(f1), false) => {
                            let view = (*ps.hqk[pi].get()).view();
                            let mut r = r0;
                            while r + 1 < r1 {
                                #[cfg(target_arch = "x86_64")]
                                prefetch_pair(r);
                                let row0 = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                let row1 = &dmat[(r + 1 - rlo) * rbd..(r + 2 - rlo) * rbd];
                                let (v0, v1) = f2(row0, row1, &view);
                                acc[tok][r - r0] += v0;
                                acc[tok][r + 1 - r0] += v1;
                                r += 2;
                            }
                            if r < r1 {
                                let row = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                acc[tok][r - r0] += f1(row, &view);
                            }
                        }
                        (RowDot2::Z(f2), RowDot::Z(f1), false) => {
                            let view = (*ps.hqz[pi].get()).view();
                            let mut r = r0;
                            while r + 1 < r1 {
                                #[cfg(target_arch = "x86_64")]
                                prefetch_pair(r);
                                let row0 = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                let row1 = &dmat[(r + 1 - rlo) * rbd..(r + 2 - rlo) * rbd];
                                let (v0, v1) = f2(row0, row1, &view);
                                acc[tok][r - r0] += v0;
                                acc[tok][r + 1 - r0] += v1;
                                r += 2;
                            }
                            if r < r1 {
                                let row = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                acc[tok][r - r0] += f1(row, &view);
                            }
                        }
                        (RowDot2::K(f2), RowDot::K(f1), true) => {
                            let d = std::slice::from_raw_parts((sh.glob.qd.as_mut_ptr() as *const f32).add(pi * nb_all), nb_all);
                            let q = std::slice::from_raw_parts((sh.glob.qs.as_mut_ptr() as *const i8).add(pi * inter), inter);
                            let bsums = std::slice::from_raw_parts((sh.glob.qbs.as_mut_ptr() as *const i16).add(pi * nb_all * 16), nb_all * 16);
                            let view = Q8KView { d, qs: q, bsums };
                            let mut r = r0;
                            while r + 1 < r1 {
                                #[cfg(target_arch = "x86_64")]
                                prefetch_pair(r);
                                let row0 = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                let row1 = &dmat[(r + 1 - rlo) * rbd..(r + 2 - rlo) * rbd];
                                let (v0, v1) = f2(row0, row1, &view);
                                acc[tok][r - r0] += v0;
                                acc[tok][r + 1 - r0] += v1;
                                r += 2;
                            }
                            if r < r1 {
                                let row = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                acc[tok][r - r0] += f1(row, &view);
                            }
                        }
                        (RowDot2::Z(f2), RowDot::Z(f1), true) => {
                            let df = std::slice::from_raw_parts((sh.glob.qd.as_mut_ptr() as *const f32).add(pi * nb_all), nb_all);
                            let q = std::slice::from_raw_parts((sh.glob.qs.as_mut_ptr() as *const i8).add(pi * inter), inter);
                            let view = Q80View { d: &[], df, qs: q };
                            let mut r = r0;
                            while r + 1 < r1 {
                                #[cfg(target_arch = "x86_64")]
                                prefetch_pair(r);
                                let row0 = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                let row1 = &dmat[(r + 1 - rlo) * rbd..(r + 2 - rlo) * rbd];
                                let (v0, v1) = f2(row0, row1, &view);
                                acc[tok][r - r0] += v0;
                                acc[tok][r + 1 - r0] += v1;
                                r += 2;
                            }
                            if r < r1 {
                                let row = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                                acc[tok][r - r0] += f1(row, &view);
                            }
                        }
                        _ => unreachable!("kern2 and kern always share ActKind"),
                    }
                }
            } else {
                let mut d_out = [0f32; MAX_MULTI];
                let mut k_views = [Q8KView { d: &[], qs: &[], bsums: &[] }; MAX_MULTI];
                let mut z_views = [Q80View { d: &[], df: &[], qs: &[] }; MAX_MULTI];
                let mut m0 = 0usize;
                while m0 < npg {
                    let chunk = (npg - m0).min(MAX_MULTI);
                    unsafe {
                        match (lk.kern_multi[2], rows_mode) {
                            (RowDotMulti::K(_), false) => {
                                for m in 0..chunk {
                                    k_views[m] = (*ps.hqk[p0 + m0 + m].get()).view();
                                }
                            }
                            (RowDotMulti::Z(_), false) => {
                                for m in 0..chunk {
                                    z_views[m] = (*ps.hqz[p0 + m0 + m].get()).view();
                                }
                            }
                            (RowDotMulti::K(_), true) => {
                                for m in 0..chunk {
                                    let pi = p0 + m0 + m;
                                    let d = std::slice::from_raw_parts((sh.glob.qd.as_mut_ptr() as *const f32).add(pi * nb_all), nb_all);
                                    let q = std::slice::from_raw_parts((sh.glob.qs.as_mut_ptr() as *const i8).add(pi * inter), inter);
                                    let bsums = std::slice::from_raw_parts((sh.glob.qbs.as_mut_ptr() as *const i16).add(pi * nb_all * 16), nb_all * 16);
                                    k_views[m] = Q8KView { d, qs: q, bsums };
                                }
                            }
                            (RowDotMulti::Z(_), true) => {
                                for m in 0..chunk {
                                    let pi = p0 + m0 + m;
                                    let df = std::slice::from_raw_parts((sh.glob.qd.as_mut_ptr() as *const f32).add(pi * nb_all), nb_all);
                                    let q = std::slice::from_raw_parts((sh.glob.qs.as_mut_ptr() as *const i8).add(pi * inter), inter);
                                    z_views[m] = Q80View { d: &[], df, qs: q };
                                }
                            }
                        }
                    }
                    for r in r0..r1 {
                        #[cfg(target_arch = "x86_64")]
                        if r + 1 < r1 {
                            unsafe {
                                let p = dmat.as_ptr().add((r + 1 - rlo) * rbd);
                                std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                if rbd > 64 {
                                    std::arch::x86_64::_mm_prefetch(p.add(64) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                                }
                            }
                        }
                        let row = &dmat[(r - rlo) * rbd..(r - rlo + 1) * rbd];
                        match lk.kern_multi[2] {
                            RowDotMulti::K(f) => f(row, &k_views[..chunk], &mut d_out[..chunk]),
                            RowDotMulti::Z(f) => f(row, &z_views[..chunk], &mut d_out[..chunk]),
                        }
                        for m in 0..chunk {
                            let tok = job.picks[p0 + m0 + m].token as usize;
                            acc[tok][r - r0] += d_out[m];
                        }
                    }
                    m0 += chunk;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = gi;
            #[cfg(target_arch = "x86_64")]
            if gi + 1 < job.groups.len() {
                let next_exp = job.groups[gi + 1].0 as usize;
                let next_dmat = st.down(layer, next_exp, part);
                let mut pr = r0;
                while pr < r1 {
                    let p = next_dmat.as_ptr().wrapping_add((pr - rlo) * rbd);
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
                    }
                    pr += 1;
                }
            }
        }
        for t in 0..tokens {
            unsafe { out.f32_slice_mut(t * hidden + r0..t * hidden + r1).copy_from_slice(&acc[t][..r1 - r0]) };
        }
    }
    *base2 += n2 + active_threads as u64;
}

impl CpuLane {
    pub fn new(store: Arc<ExpertStore>, topo: &Topology, cfg: LaneConfig) -> CpuLane {
        let nl = store.n_layers;
        let hidden = store.hidden;
        let active: Vec<usize> = (0..store.parts()).filter(|&p| store.part_inter(p) > 0 && store.down_rows(p).1 > store.down_rows(p).0).collect();
        assert_eq!(active.len(), store.parts(), "more parts than rows (or than 256-blocks for Split::InterBlocks)");
        assert!(store.inter % 256 == 0 && store.hidden % 256 == 0, "hidden and inter must be multiples of 256");
        let layers: Vec<LayerKern> = (0..nl)
            .map(|l| {
                let f = [store.format(l, Mat::Gate), store.format(l, Mat::Up), store.format(l, Mat::Down)];
                let kinds = [f[0].act_kind(), f[1].act_kind(), f[2].act_kind()];
                LayerKern {
                    kern: [row_dot(f[0], cfg.force_scalar), row_dot(f[1], cfg.force_scalar), row_dot(f[2], cfg.force_scalar)],
                    kern2: [row_dot2(f[0], cfg.force_scalar), row_dot2(f[1], cfg.force_scalar), row_dot2(f[2], cfg.force_scalar)],
                    kern_multi: [row_dot_multi(f[0], cfg.force_scalar), row_dot_multi(f[1], cfg.force_scalar), row_dot_multi(f[2], cfg.force_scalar)],
                    same_gu_fmt: f[0] == f[1],
                    kinds,
                    need_k: kinds[0] == ActKind::Q8K || kinds[1] == ActKind::Q8K,
                    need_0: kinds[0] == ActKind::Q8_0 || kinds[1] == ActKind::Q8_0,
                }
            })
            .collect();
        let parts: Vec<PartShared> = (0..store.parts())
            .map(|p| {
                let inter_p = store.part_inter(p);
                PartShared {
                    threads: cfg.threads_per_part,
                    inter_p,
                    barrier: Barrier::new(cfg.threads_per_part),
                    claim1: Pad(AtomicU64::new(0)),
                    claim2: Pad(AtomicU64::new(0)),
                    h: NumaBuf::alloc(if store.split == Split::InterBlocks { cfg.max_picks * inter_p * 4 } else { 64 }, Some(store.node_of_part[p])),
                    hqk: (0..if store.split == Split::InterBlocks { cfg.max_picks } else { 0 }).map(|_| SyncCell::new(ActQ8K::default())).collect(),
                    hqz: (0..if store.split == Split::InterBlocks { cfg.max_picks } else { 0 }).map(|_| SyncCell::new(ActQ8_0::default())).collect(),
                }
            })
            .collect();
        let max_nbk = MAX_TOKENS * (hidden / 256);
        let max_nbz = MAX_TOKENS * (hidden / 32);
        let slot = Slot {
            go: Pad(AtomicU64::new(0)),
            done: (0..store.parts()).map(|_| Pad(AtomicU64::new(0))).collect(),
            job: SyncCell::new(Job {
                layer: 0,
                tokens: 0,
                picks: Vec::with_capacity(cfg.max_picks),
                groups: Vec::with_capacity(cfg.max_picks),
                x_ptr: std::ptr::null(),
                parallel_quant: false,
                yield_for_stager: true,
                xk: ActQ8K { d: Vec::with_capacity(max_nbk), qs: Vec::with_capacity(MAX_TOKENS * hidden), bsums: Vec::with_capacity(max_nbk * 16) },
                xz: ActQ8_0 { d: Vec::with_capacity(max_nbz), df: Vec::with_capacity(max_nbz), qs: Vec::with_capacity(MAX_TOKENS * hidden) },
            }),
            out: (0..store.parts()).map(|p| NumaBuf::alloc(MAX_TOKENS * hidden * 4, Some(store.node_of_part[p]))).collect(),
        };
        let nparts = store.parts();
        let node0 = store.node_of_part[0];
        let glob = Global {
            bar: HBarrier { part: (0..nparts).map(|_| Barrier::new(cfg.threads_per_part)).collect(), global: Barrier::new(nparts) },
            offset: (0..nparts).map(|p| p * cfg.threads_per_part).collect(),
            total_threads: nparts * cfg.threads_per_part,
            hg: NumaBuf::alloc(cfg.max_picks * store.inter * 4, Some(node0)),
            qd: NumaBuf::alloc(cfg.max_picks * (store.inter / 32) * 4, Some(node0)),
            qs: NumaBuf::alloc(cfg.max_picks * store.inter, Some(node0)),
            qbs: NumaBuf::alloc(cfg.max_picks * (store.inter / 16) * 2, Some(node0)),
        };
        let sh = Arc::new(Shared { store: store.clone(), cfg: cfg.clone(), slot, parts, glob, layers, shutdown: AtomicBool::new(false), park_hint: AtomicBool::new(false), yield_for_stager: AtomicBool::new(true), sleepers: Pad(AtomicUsize::new(0)), threads: Mutex::new(vec![]), stats: LaneStats::default() });
        let mut handles = vec![];
        for p in 0..store.parts() {
            let node = topo.nodes.iter().find(|n| n.id == store.node_of_part[p]).unwrap_or(&topo.nodes[0]);
            for t in 0..cfg.threads_per_part {
                let cpu = if cfg.pin && !topo.mocked { node.cpus.get(t).copied() } else { None };
                let shc = sh.clone();
                let h = thread::Builder::new().name(format!("pym-lane-{p}-{t}")).spawn(move || worker(shc, p, t, cpu)).unwrap();
                sh.threads.lock().unwrap().push(h.thread().clone());
                handles.push(h);
            }
        }
        CpuLane { sh, handles, ticket: 0, waited: true }
    }

    pub fn stats(&self) -> &LaneStats {
        &self.sh.stats
    }

    /// Hint workers to park immediately instead of spinning while another subsystem (e.g. DSpark) uses the cores.
    pub fn set_park_hint(&self, park: bool) {
        self.sh.park_hint.store(park, Release);
    }

    /// Control whether large-prefill jobs (tokens >= 256) yield 1 core per NUMA node for ColdStagerPool.
    /// Set to `false` when direct-DMA pinned mmaps bypass ColdStagerPool so all physical cores run CPU MoE.
    pub fn set_yield_for_stager(&self, yield_core: bool) {
        self.sh.yield_for_stager.store(yield_core, Release);
    }

    fn prepare_job(&mut self, layer: usize, tokens: usize, x: &[f32], picks: &[Pick], parallel_quant: bool) -> Ticket {
        let sh = &*self.sh;
        assert!(layer < sh.store.n_layers, "layer out of range");
        assert!(self.waited, "wait() for the previous job before submitting again");
        assert!(tokens >= 1 && tokens <= MAX_TOKENS && x.len() == tokens * sh.store.hidden);
        assert!(picks.len() <= sh.cfg.max_picks, "too many picks");
        assert!(picks.iter().all(|p| (p.token as usize) < tokens && (p.expert as usize) < sh.store.n_experts));
        if picks.is_empty() {
            return Ticket { n: 0, tokens };
        }
        let slot = &sh.slot;
        let job = unsafe { slot.job.get() };
        job.layer = layer;
        job.tokens = tokens;
        job.yield_for_stager = sh.yield_for_stager.load(Acquire);
        job.picks.clear();
        job.picks.extend_from_slice(picks);
        job.picks.sort_by_key(|p| (p.expert, p.token));
        job.groups.clear();
        let mut i = 0;
        while i < job.picks.len() {
            let e = job.picks[i].expert;
            let mut j = i;
            while j < job.picks.len() && job.picks[j].expert == e {
                j += 1;
            }
            job.groups.push((e, i, j));
            i = j;
        }
        let lk = &sh.layers[layer];
        job.parallel_quant = parallel_quant;
        if parallel_quant {
            job.x_ptr = x.as_ptr();
            if lk.need_k {
                let nb = tokens * (sh.store.hidden / 256);
                job.xk.d.resize(nb, 0.0);
                job.xk.qs.resize(tokens * sh.store.hidden, 0);
                job.xk.bsums.resize(nb * 16, 0);
            }
            if lk.need_0 {
                let nb = tokens * (sh.store.hidden / 32);
                job.xz.d.resize(nb, 0);
                job.xz.df.resize(nb, 0.0);
                job.xz.qs.resize(tokens * sh.store.hidden, 0);
            }
        } else {
            job.x_ptr = std::ptr::null();
            if lk.need_k {
                quantize_q8_k(x, &mut job.xk);
            }
            if lk.need_0 {
                quantize_q8_0(x, &mut job.xz);
            }
        }
        self.ticket += 1;
        self.waited = false;
        slot.go.0.store(self.ticket, SeqCst);
        if sh.sleepers.0.load(SeqCst) > 0 {
            for t in sh.threads.lock().unwrap().iter() {
                t.unpark();
            }
        }
        sh.stats.jobs.fetch_add(1, Relaxed);
        Ticket { n: self.ticket, tokens }
    }

    /// Submit the CPU part of one layer. `x` is `tokens` input vectors of `hidden` floats.
    /// Empty picks return immediately without waking worker threads.
    pub fn submit(&mut self, layer: usize, tokens: usize, x: &[f32], picks: &[Pick]) -> Ticket {
        self.prepare_job(layer, tokens, x, picks, false)
    }

    /// Submit the CPU part of one layer with parallel activation quantisation across all worker threads.
    /// Caller MUST keep `x` alive and unmodified until `wait()` returns.
    pub fn submit_parallel(&mut self, layer: usize, tokens: usize, x: &[f32], picks: &[Pick]) -> Ticket {
        self.prepare_job(layer, tokens, x, picks, true)
    }

    /// Wait for a job and write the sum of the weighted expert outputs into `out` (tokens * hidden floats).
    pub fn wait(&mut self, t: &Ticket, out: &mut [f32]) {
        let sh = &*self.sh;
        let n = t.tokens * sh.store.hidden;
        let out = &mut out[..n];
        if t.n == 0 {
            out.fill(0.0);
            return;
        }
        let slot = &sh.slot;
        let target = t.n * sh.cfg.threads_per_part as u64;
        for p in 0..sh.store.parts() {
            let mut spins = 0u32;
            while slot.done[p].0.load(Acquire) < target {
                spins += 1;
                if spins < 100_000 {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
        self.waited = true;
        let job = unsafe { &*slot.job.get() };
        if sh.store.split == Split::Rows {
            let hidden = sh.store.hidden;
            for p in 0..sh.store.parts() {
                let (r0, r1) = sh.store.down_rows(p);
                for t in 0..job.tokens {
                    out[t * hidden + r0..t * hidden + r1].copy_from_slice(slot.out[p].f32_slice(t * hidden + r0..t * hidden + r1));
                }
            }
        } else {
            out.copy_from_slice(slot.out[0].f32_slice(0..n));
            for p in 1..sh.store.parts() {
                let o = slot.out[p].f32_slice(0..n);
                for i in 0..n {
                    out[i] += o[i];
                }
            }
        }
    }

    /// Synchronous submit + wait with parallel activation quantisation across all worker threads.
    /// Empty picks skip worker wakeups completely.
    pub fn run(&mut self, layer: usize, tokens: usize, x: &[f32], picks: &[Pick], out: &mut [f32]) {
        if picks.is_empty() {
            out[..tokens * self.sh.store.hidden].fill(0.0);
            return;
        }
        let t = self.prepare_job(layer, tokens, x, picks, true);
        self.wait(&t, out);
    }

    /// Quantise the layer input and nothing else, for timing the serial part of the protocol.
    pub fn quantise_only(&self, layer: usize, x: &[f32]) -> QuantAct {
        let lk = &self.sh.layers[layer];
        QuantAct::new(x, lk.need_k, lk.need_0)
    }
}

impl Drop for CpuLane {
    fn drop(&mut self) {
        self.sh.shutdown.store(true, SeqCst);
        for t in self.sh.threads.lock().unwrap().iter() {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffn::expert_ffn_reference;
    use crate::quant::Format;
    use crate::store::SyntheticSource;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn xvec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| (lcg(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect()
    }

    fn check(fmts: [Format; 3], parts: usize, threads: usize, tokens: usize, hidden: usize, inter: usize, limit: Option<f32>) {
        check_split(fmts, parts, threads, tokens, hidden, inter, limit, Split::InterBlocks);
        check_split(fmts, parts, threads, tokens, hidden, inter, limit, Split::Rows);
    }

    #[allow(clippy::too_many_arguments)]
    fn check_split(fmts: [Format; 3], parts: usize, threads: usize, tokens: usize, hidden: usize, inter: usize, limit: Option<f32>, split: Split) {
        let src = SyntheticSource::new(3, 6, hidden, inter, fmts, 77);
        let topo = Topology::mock(parts.max(2), 4);
        let store = Arc::new(ExpertStore::build(&src, &topo, parts, split));
        let cfg = LaneConfig { threads_per_part: threads, spin_iters: 2000, pin: false, swiglu_limit: limit, force_scalar: true, ..Default::default() };
        let mut lane = CpuLane::new(store, &topo, cfg);
        let mut seed = 5u64;
        for round in 0..3 {
            for layer in 0..3 {
                let x = xvec(tokens * hidden, 100 + layer as u64 + 10 * round);
                let mut picks = vec![];
                for t in 0..tokens {
                    let mut chosen = vec![];
                    while chosen.len() < 3 {
                        let e = (lcg(&mut seed) % 6) as u32;
                        if !chosen.contains(&e) {
                            chosen.push(e);
                        }
                    }
                    for e in chosen {
                        picks.push(Pick { expert: e, token: t as u16, weight: 0.1 + (lcg(&mut seed) % 100) as f32 / 100.0 });
                    }
                }
                let mut out = vec![0f32; tokens * hidden];
                lane.run(layer, tokens, &x, &picks, &mut out);
                // oracle
                let mut want = vec![0f32; tokens * hidden];
                for pk in &picks {
                    let y = expert_ffn_reference(&src, layer, pk.expert as usize, &x[pk.token as usize * hidden..(pk.token as usize + 1) * hidden], pk.weight, limit, true);
                    for i in 0..hidden {
                        want[pk.token as usize * hidden + i] += y[i];
                    }
                }
                let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                for i in 0..want.len() {
                    assert!((out[i] - want[i]).abs() <= 2e-4 * scale, "{fmts:?} {split:?} parts {parts} round {round} layer {layer} i {i}: {} vs {}", out[i], want[i]);
                }
            }
        }
    }

    #[test]
    fn single_part_single_thread() {
        check([Format::Iq2Xxs, Format::Iq2Xxs, Format::Iq3Xxs], 1, 1, 1, 512, 512, None);
    }

    #[test]
    fn two_parts_threads_and_tokens() {
        check([Format::Iq2Xxs, Format::Iq2Xs, Format::Iq3S], 2, 3, 3, 512, 768, None);
    }

    #[test]
    fn four_parts_with_uneven_blocks_and_limit() {
        // inter 1024 = 4 blocks, 4 parts of one block. inter 768 with 2 parts is 2+1 blocks
        check([Format::Iq2S, Format::Iq2S, Format::Iq3Xxs], 4, 2, 2, 512, 1024, Some(8.0));
        check([Format::Iq3Xxs, Format::Iq3Xxs, Format::Iq2Xxs], 2, 2, 1, 256, 768, None);
    }

    #[test]
    fn row_split_balances_shapes_the_block_split_cannot() {
        // inter 768 is 3 blocks of 256, four parts cannot share that by blocks but can share the rows (192 each).
        check_split([Format::Iq3S, Format::Iq3S, Format::Iq2S], 4, 2, 2, 512, 768, None, Split::Rows);
        check_split([Format::Mxfp4, Format::Mxfp4, Format::Iq3Xxs], 3, 2, 1, 512, 768, Some(10.0), Split::Rows);
    }

    #[test]
    fn small_block_formats_use_q8_0_path() {
        check([Format::Mxfp4, Format::Iq4Nl, Format::Q8_0], 2, 2, 2, 512, 512, None);
        check([Format::Iq2Xxs, Format::Mxfp4, Format::Iq4Nl], 1, 2, 1, 512, 512, None);
    }

    #[test]
    fn stress_many_jobs_oversubscribed() {
        // more threads than cores and a tiny spin budget: workers constantly park and wake, results must stay exact
        let (hidden, inter, nl, ne) = (256, 1024, 4, 8);
        let src = SyntheticSource::new(nl, ne, hidden, inter, [Format::Iq2Xs, Format::Iq3S, Format::Iq2Xxs], 31);
        let topo = Topology::mock(4, 4);
        let store = Arc::new(ExpertStore::build(&src, &topo, 4, Split::Rows));
        let mut lane = CpuLane::new(store, &topo, LaneConfig { threads_per_part: 4, spin_iters: 50, pin: false, swiglu_limit: None, force_scalar: true, ..Default::default() });
        let mut seed = 99u64;
        for it in 0..160 {
            let layer = it % nl;
            let x = xvec(2 * hidden, it as u64);
            let np = (lcg(&mut seed) % 5) as usize;
            let mut picks = vec![];
            for t in 0..2u16 {
                for k in 0..np {
                    picks.push(Pick { expert: ((k * 3 + t as usize + it) % ne) as u32, token: t, weight: 0.3 });
                }
            }
            let mut out = vec![0f32; 2 * hidden];
            lane.run(layer, 2, &x, &picks, &mut out);
            let mut want = vec![0f32; 2 * hidden];
            for pk in &picks {
                let y = expert_ffn_reference(&src, layer, pk.expert as usize, &x[pk.token as usize * hidden..(pk.token as usize + 1) * hidden], pk.weight, None, true);
                for i in 0..hidden {
                    want[pk.token as usize * hidden + i] += y[i];
                }
            }
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            for i in 0..want.len() {
                assert!((out[i] - want[i]).abs() <= 2e-4 * scale, "iter {it} i {i}");
            }
        }
    }

    #[test]
    fn empty_job_gives_zeros_and_keeps_protocol_in_step() {
        let src = SyntheticSource::new(2, 4, 256, 512, [Format::Iq2Xxs; 3], 1);
        let topo = Topology::mock(2, 4);
        let store = Arc::new(ExpertStore::build(&src, &topo, 2, Split::Rows));
        let mut lane = CpuLane::new(store, &topo, LaneConfig { threads_per_part: 2, spin_iters: 500, pin: false, force_scalar: true, ..Default::default() });
        let x = xvec(256, 3);
        let mut out = vec![1f32; 256];
        for _ in 0..4 {
            lane.run(0, 1, &x, &[], &mut out);
            assert!(out.iter().all(|&v| v == 0.0));
            lane.run(1, 1, &x, &[Pick { expert: 2, token: 0, weight: 1.0 }], &mut out);
            assert!(out.iter().any(|&v| v != 0.0));
        }
    }

    #[test]
    fn parking_path_works() {
        // spin_iters 0 forces every worker wait through park/unpark
        let src = SyntheticSource::new(2, 4, 256, 512, [Format::Iq2Xxs; 3], 2);
        let topo = Topology::mock(2, 4);
        let store = Arc::new(ExpertStore::build(&src, &topo, 2, Split::Rows));
        let mut lane = CpuLane::new(store, &topo, LaneConfig { threads_per_part: 2, spin_iters: 0, pin: false, force_scalar: true, ..Default::default() });
        let x = xvec(256, 4);
        let mut out = vec![0f32; 256];
        for i in 0..20 {
            lane.run(i % 2, 1, &x, &[Pick { expert: (i % 4) as u32, token: 0, weight: 0.5 }], &mut out);
            if i % 5 == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert!(lane.stats().parks.load(Relaxed) > 0);
    }

    #[test]
    fn arbitrary_layer_order_and_zero_wake_empty_picks_work() {
        let src = SyntheticSource::new(3, 4, 256, 256, [Format::Iq2Xxs; 3], 3);
        let topo = Topology::mock(2, 2);
        let store = Arc::new(ExpertStore::build(&src, &topo, 2, Split::Rows));
        let mut lane = CpuLane::new(store, &topo, LaneConfig { threads_per_part: 2, spin_iters: 100, pin: false, force_scalar: true, ..Default::default() });
        let x = xvec(256, 3);
        let mut out = vec![1f32; 256];
        lane.run(2, 1, &x, &[], &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(lane.stats().jobs.load(Relaxed), 0);
        lane.run(1, 1, &x, &[Pick { expert: 2, token: 0, weight: 1.0 }], &mut out);
        assert!(out.iter().any(|&v| v != 0.0));
        assert_eq!(lane.stats().jobs.load(Relaxed), 1);
    }

    #[test]
    fn prefill_yield_core_transitions_cleanly_to_decode() {
        let hidden = 256;
        let inter = 256;
        let src = SyntheticSource::new(2, 4, hidden, inter, [Format::Iq2Xxs; 3], 7);
        let topo = Topology::mock(2, 4);
        let store = Arc::new(ExpertStore::build(&src, &topo, 2, Split::Rows));
        let mut lane = CpuLane::new(
            store,
            &topo,
            LaneConfig { threads_per_part: 4, spin_iters: 200, pin: false, force_scalar: true, ..Default::default() },
        );
        for &tokens in &[256usize, 2usize, 256usize, 1usize] {
            let x = xvec(tokens * hidden, tokens as u64 + 11);
            let mut picks = Vec::new();
            for t in (0..tokens).step_by(if tokens >= 256 { 32 } else { 1 }) {
                picks.push(Pick { expert: (t % 4) as u32, token: t as u16, weight: 0.7 });
                picks.push(Pick { expert: ((t + 1) % 4) as u32, token: t as u16, weight: 0.3 });
            }
            let mut out = vec![0f32; tokens * hidden];
            lane.run(tokens % 2, tokens, &x, &picks, &mut out);
            let mut want = vec![0f32; tokens * hidden];
            for &pk in &picks {
                let y = crate::ffn::expert_ffn_reference(
                    &src,
                    tokens % 2,
                    pk.expert as usize,
                    &x[pk.token as usize * hidden..(pk.token as usize + 1) * hidden],
                    pk.weight,
                    Some(10.0),
                    true,
                );
                for i in 0..hidden {
                    want[pk.token as usize * hidden + i] += y[i];
                }
            }
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            for i in 0..want.len() {
                assert!(
                    (out[i] - want[i]).abs() <= 2e-4 * scale,
                    "tokens={tokens} i={i} got={} want={}",
                    out[i],
                    want[i]
                );
            }
        }
    }
}
