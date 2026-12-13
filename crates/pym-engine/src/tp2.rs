//! Design C (`PYM_TP2=1`): Tensor-Parallel 2x A10 (TP=2 Dense + EP=2 Routed MoE + Vocab-Sharded LM Head).
//!
//! Uses `pym_tp2_reduce` (8.9 us p50 host-mapped cross-GPU reduction) with a 4-slot ping-pong ring
//! to double active GPU memory bandwidth (920 GB/s vs 460 GB/s) while keeping 100% lossless parity.

use crate::gpu_forward::{set_dev, DevBuf, GpuMat, PinnedBuf, Stream};
use crate::mat::Mat;
use pym_kernels::ffi;
use pym_kernels::quant::{repack_q8_0_soa, QType};
use std::ffi::c_void;
use std::os::raw::{c_int, c_uint};

pub(crate) const TP2_RING: usize = 4;

/// Narrow `Copy + Send` handle for a single GPU's pre-reserved `reduce_one` slot,
/// avoiding blanket `Sync` on `PinnedBuf` or `Tp2Comm`.
#[derive(Clone, Copy)]
pub(crate) struct Tp2ReduceOnePlan {
    dev: i32,
    seq: u32,
    my_buf_host: usize,
    peer_buf_host: usize,
    my_buf_dev: usize,
    peer_buf_dev: usize,
    my_flag_dev: usize,
    peer_flag_dev: usize,
    max_floats: usize,
}

impl Tp2ReduceOnePlan {
    pub(crate) fn launch(
        self,
        local_in: *const f32,
        out: *mut f32,
        stream: *mut c_void,
        n_floats: usize,
        peer_tmp: Option<*mut f32>,
    ) -> Result<(), String> {
        if n_floats > self.max_floats {
            return Err(format!(
                "Tp2ReduceOnePlan::launch: n_floats={n_floats} exceeds max_floats={}",
                self.max_floats
            ));
        }
        set_dev(self.dev)?;
        let rc = if n_floats > 65536 {
            if let Some(tmp_dev) = peer_tmp {
                unsafe {
                    ffi::pym_tp2_reduce_dma(
                        local_in,
                        self.my_buf_host as *mut f32,
                        self.peer_buf_host as *const f32,
                        tmp_dev,
                        out,
                        self.my_flag_dev as *mut c_uint,
                        self.peer_flag_dev as *const c_uint,
                        self.seq as c_uint,
                        n_floats as c_int,
                        stream,
                    )
                }
            } else {
                unsafe {
                    ffi::pym_tp2_reduce(
                        local_in,
                        self.my_buf_dev as *mut f32,
                        self.peer_buf_dev as *const f32,
                        out,
                        self.my_flag_dev as *mut c_uint,
                        self.peer_flag_dev as *const c_uint,
                        self.seq as c_uint,
                        n_floats as c_int,
                        stream,
                    )
                }
            }
        } else {
            unsafe {
                ffi::pym_tp2_reduce(
                    local_in,
                    self.my_buf_dev as *mut f32,
                    self.peer_buf_dev as *const f32,
                    out,
                    self.my_flag_dev as *mut c_uint,
                    self.peer_flag_dev as *const c_uint,
                    self.seq as c_uint,
                    n_floats as c_int,
                    stream,
                )
            }
        };
        if rc != 0 {
            return Err(format!(
                "pym_tp2_reduce(dev={}, seq={}, n={n_floats}) failed: {rc}",
                self.dev, self.seq
            ));
        }
        Ok(())
    }

    pub(crate) fn launch_hc_post(
        self,
        local_in: *const f32,
        fallback_sub_out: *mut f32,
        res: *const f32,
        post: *const f32,
        comb: *const f32,
        h_out: *mut f32,
        d: usize,
        nt: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_floats = nt * d;
        if n_floats > self.max_floats {
            return Err(format!(
                "Tp2ReduceOnePlan::launch_hc_post: n_floats={n_floats} exceeds max_floats={}",
                self.max_floats
            ));
        }
        set_dev(self.dev)?;
        let rc = unsafe {
            ffi::pym_tp2_reduce_hc_post(
                local_in,
                self.my_buf_dev as *mut f32,
                self.peer_buf_dev as *const f32,
                res,
                post,
                comb,
                h_out,
                fallback_sub_out,
                self.my_flag_dev as *mut c_uint,
                self.peer_flag_dev as *const c_uint,
                self.seq as c_uint,
                d as c_int,
                nt as c_int,
                stream,
            )
        };
        if rc != 0 {
            return Err(format!(
                "pym_tp2_reduce_hc_post(dev={}, seq={}, d={d}, nt={nt}) failed: {rc}",
                self.dev, self.seq
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_hc_post(
        self,
        yslots: *const f32,
        og: *const *const u8,
        shared_out: *const f32,
        extra: *const f32,
        ns: usize,
        fallback_partial: *mut f32,
        fallback_sub_out: *mut f32,
        res: *const f32,
        post: *const f32,
        comb: *const f32,
        h_out: *mut f32,
        d: usize,
        nt: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_floats = nt * d;
        if n_floats > self.max_floats {
            return Err(format!(
                "Tp2ReduceOnePlan::launch_moe_hc_post: n_floats={n_floats} exceeds max_floats={}",
                self.max_floats
            ));
        }
        set_dev(self.dev)?;
        let rc = unsafe {
            ffi::pym_tp2_moe_reduce_hc_post(
                yslots,
                og,
                shared_out,
                extra,
                ns as c_int,
                self.my_buf_dev as *mut f32,
                self.peer_buf_dev as *const f32,
                res,
                post,
                comb,
                h_out,
                fallback_partial,
                fallback_sub_out,
                self.my_flag_dev as *mut c_uint,
                self.peer_flag_dev as *const c_uint,
                self.seq as c_uint,
                d as c_int,
                nt as c_int,
                stream,
            )
        };
        if rc != 0 {
            return Err(format!(
                "pym_tp2_moe_reduce_hc_post(dev={}, seq={}, d={d}, nt={nt}) failed: {rc}",
                self.dev, self.seq
            ));
        }
        Ok(())
    }
}

/// Ring-buffered host-mapped all-reduce communicator for 2 GPUs (`dev 0` and `dev 1`).
pub(crate) struct Tp2Comm {
    buf: [[PinnedBuf; TP2_RING]; 2],
    flag: [[PinnedBuf; TP2_RING]; 2],
    seq: u32,
    max_floats: usize,
}

impl Tp2Comm {
    pub(crate) fn new(max_floats: usize) -> Result<Self, String> {
        let buf_bytes = max_floats
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "Tp2Comm: max_floats overflow".to_string())?;

        let make_buf_ring = || -> Result<[PinnedBuf; TP2_RING], String> {
            Ok([
                PinnedBuf::new(buf_bytes)?,
                PinnedBuf::new(buf_bytes)?,
                PinnedBuf::new(buf_bytes)?,
                PinnedBuf::new(buf_bytes)?,
            ])
        };

        // 64 bytes (one cache line) per flag to prevent host false sharing.
        let make_flag_ring = || -> Result<[PinnedBuf; TP2_RING], String> {
            let mut ring = [
                PinnedBuf::new(64)?,
                PinnedBuf::new(64)?,
                PinnedBuf::new(64)?,
                PinnedBuf::new(64)?,
            ];
            for f in &mut ring {
                unsafe { std::ptr::write_bytes(f.host_mut::<u8>(), 0, 64) };
            }
            Ok(ring)
        };

        Ok(Self {
            buf: [make_buf_ring()?, make_buf_ring()?],
            flag: [make_flag_ring()?, make_flag_ring()?],
            seq: 0,
            max_floats,
        })
    }

    /// Reserve the next monotonic sequence number (`>= 1`) and ping-pong ring slot.
    #[inline]
    pub(crate) fn next_seq(&mut self) -> (u32, usize) {
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        let slot = (self.seq as usize) & (TP2_RING - 1);
        (self.seq, slot)
    }

    /// Build a `Copy + Send` launch plan for a single GPU's pre-reserved `(seq, slot)`.
    pub(crate) fn plan_reduce_one(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
    ) -> Result<Tp2ReduceOnePlan, String> {
        if dev != 0 && dev != 1 {
            return Err(format!("Tp2Comm::plan_reduce_one: invalid dev={dev}"));
        }
        let me = dev as usize;
        let peer = 1 - me;
        Ok(Tp2ReduceOnePlan {
            dev,
            seq,
            my_buf_host: self.buf[me][slot].host_mut::<f32>() as usize,
            peer_buf_host: self.buf[peer][slot].host_ptr::<f32>() as usize,
            my_buf_dev: self.buf[me][slot].dev_mut::<f32>() as usize,
            peer_buf_dev: self.buf[peer][slot].dev_ptr::<f32>() as usize,
            my_flag_dev: self.flag[me][slot].dev_mut::<c_uint>() as usize,
            peer_flag_dev: self.flag[peer][slot].dev_ptr::<c_uint>() as usize,
            max_floats: self.max_floats,
        })
    }

    /// Enqueue `pym_tp2_reduce` (or DMA-backed `pym_tp2_reduce_dma` for large payloads when `peer_tmp` is provided)
    /// on a single GPU (`dev` in `0..=1`) using a pre-reserved `(seq, slot)`.
    pub(crate) fn reduce_one_dma(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
        local_in: *const f32,
        out: *mut f32,
        stream: *mut c_void,
        n_floats: usize,
        peer_tmp: Option<*mut f32>,
    ) -> Result<(), String> {
        if dev != 0 && dev != 1 {
            return Err(format!("Tp2Comm::reduce_one: invalid dev={dev}"));
        }
        if n_floats > self.max_floats {
            return Err(format!(
                "Tp2Comm::reduce_one: n_floats={n_floats} exceeds max_floats={}",
                self.max_floats
            ));
        }
        let me = dev as usize;
        let peer = 1 - me;
        set_dev(dev)?;
        let rc = if n_floats > 65536 {
            if let Some(tmp_dev) = peer_tmp {
                unsafe {
                    ffi::pym_tp2_reduce_dma(
                        local_in,
                        self.buf[me][slot].host_mut::<f32>(),
                        self.buf[peer][slot].host_ptr::<f32>(),
                        tmp_dev,
                        out,
                        self.flag[me][slot].dev_mut::<c_uint>(),
                        self.flag[peer][slot].dev_ptr::<c_uint>(),
                        seq as c_uint,
                        n_floats as c_int,
                        stream,
                    )
                }
            } else {
                unsafe {
                    ffi::pym_tp2_reduce(
                        local_in,
                        self.buf[me][slot].dev_mut::<f32>(),
                        self.buf[peer][slot].dev_ptr::<f32>(),
                        out,
                        self.flag[me][slot].dev_mut::<c_uint>(),
                        self.flag[peer][slot].dev_ptr::<c_uint>(),
                        seq as c_uint,
                        n_floats as c_int,
                        stream,
                    )
                }
            }
        } else {
            unsafe {
                ffi::pym_tp2_reduce(
                    local_in,
                    self.buf[me][slot].dev_mut::<f32>(),
                    self.buf[peer][slot].dev_ptr::<f32>(),
                    out,
                    self.flag[me][slot].dev_mut::<c_uint>(),
                    self.flag[peer][slot].dev_ptr::<c_uint>(),
                    seq as c_uint,
                    n_floats as c_int,
                    stream,
                )
            }
        };
        if rc != 0 {
            return Err(format!(
                "pym_tp2_reduce(dev={dev}, seq={seq}, n={n_floats}) failed: {rc}"
            ));
        }
        Ok(())
    }

    pub(crate) fn reduce_one(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
        local_in: *const f32,
        out: *mut f32,
        stream: *mut c_void,
        n_floats: usize,
    ) -> Result<(), String> {
        self.reduce_one_dma(dev, seq, slot, local_in, out, stream, n_floats, None)
    }

    /// Enqueue 4-chunk full-duplex pipelined DMA all-reduce when `copy_stream` and `peer_tmp` are provided.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn reduce_one_dma_pipe(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
        local_in: *const f32,
        out: *mut f32,
        stream: *mut c_void,
        copy_stream: *mut c_void,
        n_floats: usize,
        peer_tmp: Option<*mut f32>,
    ) -> Result<(), String> {
        if dev != 0 && dev != 1 {
            return Err(format!("Tp2Comm::reduce_one_dma_pipe: invalid dev={dev}"));
        }
        if n_floats > self.max_floats {
            return Err(format!(
                "Tp2Comm::reduce_one_dma_pipe: n_floats={n_floats} exceeds max_floats={}",
                self.max_floats
            ));
        }
        let me = dev as usize;
        let peer = 1 - me;
        set_dev(dev)?;
        let rc = if n_floats > 65536 {
            if let Some(tmp_dev) = peer_tmp {
                unsafe {
                    ffi::pym_tp2_reduce_dma_pipe(
                        local_in,
                        self.buf[me][slot].host_mut::<f32>(),
                        self.buf[peer][slot].host_ptr::<f32>(),
                        tmp_dev,
                        out,
                        self.flag[me][slot].dev_mut::<c_uint>(),
                        self.flag[peer][slot].dev_ptr::<c_uint>(),
                        seq as c_uint,
                        n_floats as c_int,
                        stream,
                        copy_stream,
                    )
                }
            } else {
                unsafe {
                    ffi::pym_tp2_reduce(
                        local_in,
                        self.buf[me][slot].dev_mut::<f32>(),
                        self.buf[peer][slot].dev_ptr::<f32>(),
                        out,
                        self.flag[me][slot].dev_mut::<c_uint>(),
                        self.flag[peer][slot].dev_ptr::<c_uint>(),
                        seq as c_uint,
                        n_floats as c_int,
                        stream,
                    )
                }
            }
        } else {
            unsafe {
                ffi::pym_tp2_reduce(
                    local_in,
                    self.buf[me][slot].dev_mut::<f32>(),
                    self.buf[peer][slot].dev_ptr::<f32>(),
                    out,
                    self.flag[me][slot].dev_mut::<c_uint>(),
                    self.flag[peer][slot].dev_ptr::<c_uint>(),
                    seq as c_uint,
                    n_floats as c_int,
                    stream,
                )
            }
        };
        if rc != 0 {
            return Err(format!(
                "pym_tp2_reduce_dma_pipe(dev={dev}, seq={seq}, n={n_floats}) failed: {rc}"
            ));
        }
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn reduce_both_dma_pipe(
        &mut self,
        in0: *const f32,
        out0: *mut f32,
        s0: *mut c_void,
        cs0: *mut c_void,
        peer_tmp0: Option<*mut f32>,
        in1: *const f32,
        out1: *mut f32,
        s1: *mut c_void,
        cs1: *mut c_void,
        peer_tmp1: Option<*mut f32>,
        n_floats: usize,
    ) -> Result<(), String> {
        let (seq, slot) = self.next_seq();
        self.reduce_one_dma_pipe(0, seq, slot, in0, out0, s0, cs0, n_floats, peer_tmp0)?;
        self.reduce_one_dma_pipe(1, seq, slot, in1, out1, s1, cs1, n_floats, peer_tmp1)?;
        Ok(())
    }

    /// Symmetric lockstep all-reduce across GPU0 and GPU1 with identical `(seq, slot)`.
    pub(crate) fn reduce_both_dma(
        &mut self,
        in0: *const f32,
        out0: *mut f32,
        s0: *mut c_void,
        peer_tmp0: Option<*mut f32>,
        in1: *const f32,
        out1: *mut f32,
        s1: *mut c_void,
        peer_tmp1: Option<*mut f32>,
        n_floats: usize,
    ) -> Result<(), String> {
        let (seq, slot) = self.next_seq();
        self.reduce_one_dma(0, seq, slot, in0, out0, s0, n_floats, peer_tmp0)?;
        self.reduce_one_dma(1, seq, slot, in1, out1, s1, n_floats, peer_tmp1)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn reduce_both(
        &mut self,
        in0: *const f32,
        out0: *mut f32,
        s0: *mut c_void,
        in1: *const f32,
        out1: *mut f32,
        s1: *mut c_void,
        n_floats: usize,
    ) -> Result<(), String> {
        self.reduce_both_dma(in0, out0, s0, None, in1, out1, s1, None, n_floats)
    }

    /// Enqueue fused `pym_tp2_reduce_hc_post` on a single GPU using a pre-reserved `(seq, slot)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_one_hc_post(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
        local_in: *const f32,
        fallback_sub_out: *mut f32,
        res: *const f32,
        post: *const f32,
        comb: *const f32,
        h_out: *mut f32,
        d: usize,
        nt: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let plan = self.plan_reduce_one(dev, seq, slot)?;
        plan.launch_hc_post(local_in, fallback_sub_out, res, post, comb, h_out, d, nt, stream)
    }

    /// Enqueue fused `pym_tp2_moe_reduce_hc_post` on a single GPU using a pre-reserved `(seq, slot)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_one_moe_hc_post(
        &self,
        dev: i32,
        seq: u32,
        slot: usize,
        yslots: *const f32,
        og: *const *const u8,
        shared_out: *const f32,
        extra: *const f32,
        ns: usize,
        fallback_partial: *mut f32,
        fallback_sub_out: *mut f32,
        res: *const f32,
        post: *const f32,
        comb: *const f32,
        h_out: *mut f32,
        d: usize,
        nt: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let plan = self.plan_reduce_one(dev, seq, slot)?;
        plan.launch_moe_hc_post(yslots, og, shared_out, extra, ns, fallback_partial, fallback_sub_out, res, post, comb, h_out, d, nt, stream)
    }

    /// Symmetric lockstep fused all-reduce + `hc_post` across GPU0 and GPU1 with identical `(seq, slot)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_both_hc_post(
        &mut self,
        in0: *const f32,
        fallback0: *mut f32,
        res0: *const f32,
        post0: *const f32,
        comb0: *const f32,
        h_out0: *mut f32,
        s0: *mut c_void,
        in1: *const f32,
        fallback1: *mut f32,
        res1: *const f32,
        post1: *const f32,
        comb1: *const f32,
        h_out1: *mut f32,
        s1: *mut c_void,
        d: usize,
        nt: usize,
    ) -> Result<(), String> {
        let (seq, slot) = self.next_seq();
        self.reduce_one_hc_post(0, seq, slot, in0, fallback0, res0, post0, comb0, h_out0, d, nt, s0)?;
        self.reduce_one_hc_post(1, seq, slot, in1, fallback1, res1, post1, comb1, h_out1, d, nt, s1)?;
        Ok(())
    }
}

/// Context for DSpark's vocab-sharded `main_head` projection across GPU0 (`0..V/2`) and GPU1 (`V/2..V`).
pub(crate) struct Tp2HeadCtx<'a> {
    pub(crate) head0: &'a GpuMat,
    pub(crate) head1: &'a GpuMat,
    pub(crate) stream0: &'a Stream,
    pub(crate) sc0_xn: &'a DevBuf,
    pub(crate) sc0_xq: &'a DevBuf,
    pub(crate) sc0_xd: &'a DevBuf,
    pub(crate) sc0_logits: &'a DevBuf,
    pub(crate) sc1_logits: &'a DevBuf,
    pub(crate) h_xfer: &'a PinnedBuf,
    pub(crate) h_logits: &'a PinnedBuf,
}

pub(crate) enum MainHead<'a> {
    Single(&'a GpuMat),
    Tp2(Tp2HeadCtx<'a>),
}

impl GpuMat {
    /// Upload a contiguous row slice `[row_start .. row_start + row_count)` of `m` to `dev`.
    /// Repacks `Q8_0` slices into `Q8_0Soa`; preserves all float and quantized formats verbatim.
    pub(crate) fn upload_row_slice(
        dev: i32,
        m: &Mat,
        row_start: usize,
        row_count: usize,
    ) -> Result<Self, String> {
        if row_start.checked_add(row_count).map_or(true, |end| end > m.rows) {
            return Err(format!(
                "upload_row_slice({}): [{row_start}..+{row_count}) out of bounds for rows={}",
                m.name, m.rows
            ));
        }
        let ty_id = m.ty.to_u32() as i32;
        let qt = QType::from_ggml(ty_id)
            .ok_or_else(|| format!("upload_row_slice({}): unsupported type {}", m.name, m.ty))?;
        let src_rb = qt.row_bytes(m.cols);
        let raw = m.bytes();
        let slice = &raw[row_start * src_rb..(row_start + row_count) * src_rb];

        if qt == QType::Q8_0 {
            let repacked = repack_q8_0_soa(slice, row_count, m.cols);
            let soa_rb = QType::Q8_0Soa.row_bytes(m.cols);
            let buf = DevBuf::from_bytes(dev, &repacked)?;
            Ok(Self {
                buf,
                fmt: QType::Q8_0Soa as c_int,
                is_float: false,
                rows: row_count,
                cols: m.cols,
                row_bytes: soa_rb,
            })
        } else {
            let is_float = matches!(qt, QType::F32 | QType::F16 | QType::Bf16);
            let buf = DevBuf::from_bytes(dev, slice)?;
            Ok(Self {
                buf,
                fmt: qt as c_int,
                is_float,
                rows: row_count,
                cols: m.cols,
                row_bytes: src_rb,
            })
        }
    }

    /// Upload a block-aligned column slice `[col_start .. col_start + col_count)` of `m` to `dev`.
    /// Repacks the packed column-sliced rows into `Q8_0Soa` when `m.ty == Q8_0`.
    pub(crate) fn upload_col_slice(
        dev: i32,
        m: &Mat,
        col_start: usize,
        col_count: usize,
    ) -> Result<Self, String> {
        if col_start.checked_add(col_count).map_or(true, |end| end > m.cols) {
            return Err(format!(
                "upload_col_slice({}): [{col_start}..+{col_count}) out of bounds for cols={}",
                m.name, m.cols
            ));
        }
        let ty_id = m.ty.to_u32() as i32;
        let qt = QType::from_ggml(ty_id)
            .ok_or_else(|| format!("upload_col_slice({}): unsupported type {}", m.name, m.ty))?;
        let blk_e = m.ty.block_elems();
        let blk_b = m.ty.block_bytes();
        if col_start % blk_e != 0 || col_count % blk_e != 0 {
            return Err(format!(
                "upload_col_slice({}): [{col_start}..+{col_count}) not aligned to block_elems={blk_e} ({})",
                m.name, m.ty
            ));
        }

        let src_rb = qt.row_bytes(m.cols);
        let dst_rb = qt.row_bytes(col_count);
        let byte_off = (col_start / blk_e) * blk_b;
        let raw = m.bytes();

        let mut packed = vec![0u8; m.rows * dst_rb];
        for r in 0..m.rows {
            let s0 = r * src_rb + byte_off;
            let d0 = r * dst_rb;
            packed[d0..d0 + dst_rb].copy_from_slice(&raw[s0..s0 + dst_rb]);
        }

        if qt == QType::Q8_0 {
            let repacked = repack_q8_0_soa(&packed, m.rows, col_count);
            let soa_rb = QType::Q8_0Soa.row_bytes(col_count);
            let buf = DevBuf::from_bytes(dev, &repacked)?;
            Ok(Self {
                buf,
                fmt: QType::Q8_0Soa as c_int,
                is_float: false,
                rows: m.rows,
                cols: col_count,
                row_bytes: soa_rb,
            })
        } else {
            let is_float = matches!(qt, QType::F32 | QType::F16 | QType::Bf16);
            let buf = DevBuf::from_bytes(dev, &packed)?;
            Ok(Self {
                buf,
                fmt: qt as c_int,
                is_float,
                rows: m.rows,
                cols: col_count,
                row_bytes: dst_rb,
            })
        }
    }

    /// Upload a group slice `[group_start .. group_start + group_count)` of a grouped matrix.
    /// For `Q8_0`, each group is repacked to `Q8_0Soa` independently.
    pub(crate) fn upload_grouped_slice(
        dev: i32,
        m: &Mat,
        total_groups: usize,
        group_start: usize,
        group_count: usize,
    ) -> Result<Self, String> {
        if total_groups == 0 || m.rows % total_groups != 0 {
            return Err(format!(
                "upload_grouped_slice({}): rows={} not divisible by total_groups={total_groups}",
                m.name, m.rows
            ));
        }
        if group_start.checked_add(group_count).map_or(true, |end| end > total_groups) {
            return Err(format!(
                "upload_grouped_slice({}): groups [{group_start}..+{group_count}) out of bounds for total_groups={total_groups}",
                m.name
            ));
        }
        let ty_id = m.ty.to_u32() as i32;
        let qt = QType::from_ggml(ty_id)
            .ok_or_else(|| format!("upload_grouped_slice({}): unsupported type {}", m.name, m.ty))?;
        let rpg = m.rows / total_groups;
        let out_rows = group_count * rpg;
        let src_rb = qt.row_bytes(m.cols);
        let raw = m.bytes();

        if qt == QType::Q8_0 {
            let soa_rb = QType::Q8_0Soa.row_bytes(m.cols);
            let mut out_bytes = Vec::with_capacity(out_rows * soa_rb);
            for g in group_start..group_start + group_count {
                let g0 = g * rpg * src_rb;
                let g1 = (g + 1) * rpg * src_rb;
                let g_soa = repack_q8_0_soa(&raw[g0..g1], rpg, m.cols);
                out_bytes.extend_from_slice(&g_soa);
            }
            let buf = DevBuf::from_bytes(dev, &out_bytes)?;
            Ok(Self {
                buf,
                fmt: QType::Q8_0Soa as c_int,
                is_float: false,
                rows: out_rows,
                cols: m.cols,
                row_bytes: soa_rb,
            })
        } else {
            let row_start = group_start * rpg;
            let slice = &raw[row_start * src_rb..(row_start + out_rows) * src_rb];
            let is_float = matches!(qt, QType::F32 | QType::F16 | QType::Bf16);
            let buf = DevBuf::from_bytes(dev, slice)?;
            Ok(Self {
                buf,
                fmt: qt as c_int,
                is_float,
                rows: out_rows,
                cols: m.cols,
                row_bytes: src_rb,
            })
        }
    }
}
