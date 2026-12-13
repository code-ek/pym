//! DSpark 3-stage block drafter (DeepSeek V4.1 `mtp.0..2`, `maya-dspark.bin` + `maya-dspark.json`).
//!
//! Architecture (DIFFERENCES.md §14):
//! - Captures mean-over-4-copies attention input from main model layers 37, 38, 39 -> `main_cat[t][15360]`.
//! - `main_x = RMSNorm(main_proj(main_cat))` (`15360 -> 5120`), projected through each stage's `wkv` + `kv_norm`
//!   + SWA RoPE (`theta=10000`, no YaRN) into each stage's 128-token sliding window ring buffer (`ring = 144`).
//! - `draft_block(next_tok, pos_p)` embeds `[next_tok, 128799, 128799, 128799, 128799]`, repeats to 4 copies,
//!   runs 3 stages (SWA attention seeing last 128 main rows + all 5 block rows bidirectionally, MoE 128 MXFP4
//!   experts top-3 on 4-NUMA AVX2 `pym-cpu` overlapped with GPU `shared_expert`), projects via main `head`,
//!   and sequentially adds rank-256 `markov_head` bias to sample 5 lossless draft tokens.

use crate::gpu_forward::{
    cu, cudaEventRecord, cudaMemcpyAsync, cudaStreamWaitEvent, set_dev, CudaEvent, DevBuf, GpuHc,
    GpuMat, PinnedBuf, Stream, CUDA_MEMCPY_D2D, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D, EPI_NONE,
    EPI_SWIGLU,
};
use crate::tp2::MainHead;
use crate::weights::Model;
use memmap2::Mmap;
use pym_cpu::lane::{CpuLane, LaneConfig, Pick as LanePick, MAX_TOKENS};
use pym_cpu::numa::Topology;
use pym_cpu::quant::Format;
use pym_cpu::store::{ExpertSource, ExpertStore, Mat as CpuMat, Split};
use pym_kernels::ffi::{self, PymAttn, PymMv};
use pym_kernels::gpu::check;
use pym_kernels::quant::{repack_q8_0_soa, QType};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::raw::{c_int, c_uint};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

pub const DSPARK_BLOCK: usize = 5;
pub const DSPARK_NOISE_ID: u32 = 128799;
pub const DSPARK_WIN_RING: usize = 144; // 128 history + 5 block + slack
const DSPARK_STAGES: usize = 3;
const DSPARK_EXPERTS: usize = 128;
const DSPARK_TOPK: usize = 3;
const DSPARK_CACHE_SLOTS: usize = 28; // 28/128 MXFP4 experts/stage (~1.58 GB on GPU1, leaves +225 MB for +1 main expert/layer; overridable via PYM_DSPARK_SLOTS)

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkProfile {
    pub calls: u64,
    pub embed_us: u64,
    pub attn_us: u64,
    pub route_sync_us: u64,
    pub gpu_moe_us: u64,
    pub cpu_miss_us: u64,
    pub combine_post_us: u64,
    pub head_markov_us: u64,
    pub total_us: u64,
}

#[derive(Clone, Debug)]
struct TensorDesc {
    dtype: String,
    offset: usize,
    bytes: usize,
    shape: Vec<usize>,
}

fn bf16_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

fn f32_slice_from_bytes(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]));
    }
    out
}

fn upload_f32_tensor(dev: i32, map: &HashMap<String, TensorDesc>, bin: &[u8], name: &str) -> Result<DevBuf, String> {
    let td = map.get(name).ok_or_else(|| format!("dspark missing tensor {name}"))?;
    let raw = &bin[td.offset..td.offset + td.bytes];
    match td.dtype.as_str() {
        "F32" => DevBuf::from_bytes(dev, raw),
        "BF16" => DevBuf::from_f32(dev, &bf16_to_f32_vec(raw)),
        other => Err(format!("dspark {name}: unexpected dtype {other} for f32")),
    }
}

fn upload_markov_tensor(dev: i32, map: &HashMap<String, TensorDesc>, bin: &[u8], name: &str) -> Result<(DevBuf, bool), String> {
    let td = map.get(name).ok_or_else(|| format!("dspark missing tensor {name}"))?;
    let raw = &bin[td.offset..td.offset + td.bytes];
    match td.dtype.as_str() {
        "BF16" => Ok((DevBuf::from_bytes(dev, raw)?, true)),
        "F32" => Ok((DevBuf::from_bytes(dev, raw)?, false)),
        other => Err(format!("dspark {name}: unexpected dtype {other} for markov tensor")),
    }
}

fn upload_gpu_mat(dev: i32, map: &HashMap<String, TensorDesc>, bin: &[u8], name: &str, groups: usize) -> Result<GpuMat, String> {
    let td = map.get(name).ok_or_else(|| format!("dspark missing tensor {name}"))?;
    if td.shape.len() != 2 {
        return Err(format!("dspark {name}: expected 2D shape, got {:?}", td.shape));
    }
    let rows = td.shape[0];
    let cols = td.shape[1];
    let raw = &bin[td.offset..td.offset + td.bytes];
    match td.dtype.as_str() {
        "Q8_0" => {
            if groups > 1 && rows % groups == 0 {
                let rpg = rows / groups;
                let nat_rb = QType::Q8_0.row_bytes(cols);
                let soa_rb = QType::Q8_0Soa.row_bytes(cols);
                let mut packed = Vec::with_capacity(groups * rpg * soa_rb);
                for g in 0..groups {
                    let sl = &raw[g * rpg * nat_rb..(g + 1) * rpg * nat_rb];
                    packed.extend_from_slice(&repack_q8_0_soa(sl, rpg, cols));
                }
                let buf = DevBuf::from_bytes(dev, &packed)?;
                Ok(GpuMat { buf, fmt: QType::Q8_0Soa as c_int, is_float: false, rows, cols, row_bytes: soa_rb })
            } else {
                let soa = repack_q8_0_soa(raw, rows, cols);
                let buf = DevBuf::from_bytes(dev, &soa)?;
                Ok(GpuMat { buf, fmt: QType::Q8_0Soa as c_int, is_float: false, rows, cols, row_bytes: QType::Q8_0Soa.row_bytes(cols) })
            }
        }
        "BF16" => {
            let buf = DevBuf::from_bytes(dev, raw)?;
            Ok(GpuMat { buf, fmt: QType::Bf16 as c_int, is_float: true, rows, cols, row_bytes: cols * 2 })
        }
        "F32" => {
            let buf = DevBuf::from_bytes(dev, raw)?;
            Ok(GpuMat { buf, fmt: QType::F32 as c_int, is_float: true, rows, cols, row_bytes: cols * 4 })
        }
        other => Err(format!("dspark {name}: unsupported GPU mat dtype {other}")),
    }
}

fn upload_hc(dev: i32, map: &HashMap<String, TensorDesc>, bin: &[u8], prefix: &str) -> Result<GpuHc, String> {
    Ok(GpuHc {
        fnm: upload_f32_tensor(dev, map, bin, &format!("{prefix}_fn"))?,
        fnm_wt: 0,
        base: upload_f32_tensor(dev, map, bin, &format!("{prefix}_base"))?,
        scale: upload_f32_tensor(dev, map, bin, &format!("{prefix}_scale"))?,
    })
}

struct DsparkStageW {
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    wq_a: GpuMat,
    q_norm: DevBuf,
    wq_b: GpuMat,
    wkv: GpuMat,
    kv_norm: DevBuf,
    wo_a: GpuMat,
    wo_b: GpuMat,
    sinks: DevBuf,
    hc_attn: GpuHc,
    hc_ffn: GpuHc,
    gate: GpuMat,
    gate_bias: DevBuf,
    shared_gate: GpuMat,
    #[allow(dead_code)]
    shared_up: GpuMat,
    shared_down: GpuMat,
    shared_gu_ptrs: DevBuf,
}

struct DsparkExpertSource<'a> {
    bin: &'a [u8],
    locs: Vec<(usize, usize)>, // [(stage * 128 + e) * 3 + mat] -> (offset, bytes)
    hidden: usize,
    inter: usize,
}

impl<'a> ExpertSource for DsparkExpertSource<'a> {
    fn n_layers(&self) -> usize {
        DSPARK_STAGES
    }
    fn n_experts(&self) -> usize {
        DSPARK_EXPERTS
    }
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn format(&self, _layer: usize, _mat: CpuMat) -> Format {
        Format::Mxfp4
    }
    fn tensor(&self, layer: usize, expert: usize, mat: CpuMat) -> &[u8] {
        let (off, len) = self.locs[(layer * DSPARK_EXPERTS + expert) * 3 + mat as usize];
        &self.bin[off..off + len]
    }
}

struct DsparkStageCache {
    pool: DevBuf,
    ptrs_g: DevBuf,
    ptrs_u: DevBuf,
    ptrs_d: DevBuf,
    g_size: usize,
    u_size: usize,
    exp_stride: usize,
    slot_owner: Vec<Option<usize>>,
    exp_slot: [Option<usize>; DSPARK_EXPERTS],
    hits: [u32; DSPARK_EXPERTS],
    last_used: [u64; DSPARK_EXPERTS],
    step: u64,
}

impl DsparkStageCache {
    fn new(
        dev: i32,
        stage: usize,
        slots: usize,
        bin: &[u8],
        locs: &[(usize, usize)],
    ) -> Result<Self, String> {
        let (_, g_len) = locs[(stage * DSPARK_EXPERTS) * 3];
        let (_, u_len) = locs[(stage * DSPARK_EXPERTS) * 3 + 1];
        let (_, d_len) = locs[(stage * DSPARK_EXPERTS) * 3 + 2];
        let g_size = g_len.div_ceil(256) * 256;
        let u_size = u_len.div_ceil(256) * 256;
        let d_size = d_len.div_ceil(256) * 256;
        let exp_stride = g_size + u_size + d_size;
        let pool = DevBuf::alloc(dev, slots * exp_stride)?;
        let mut hg = vec![0u64; DSPARK_EXPERTS];
        let mut hu = vec![0u64; DSPARK_EXPERTS];
        let mut hd = vec![0u64; DSPARK_EXPERTS];
        let mut slot_owner = vec![None; slots];
        let mut exp_slot = [None; DSPARK_EXPERTS];

        // Pre-warm initial `slots` experts so GPU hit rate starts high immediately
        let init_stream = Stream::new(dev)?;
        for s_idx in 0..slots.min(DSPARK_EXPERTS) {
            let e = s_idx;
            let base = (pool.ptr as u64) + (s_idx * exp_stride) as u64;
            let (goff, glen) = locs[(stage * DSPARK_EXPERTS + e) * 3];
            let (uoff, ulen) = locs[(stage * DSPARK_EXPERTS + e) * 3 + 1];
            let (doff, dlen) = locs[(stage * DSPARK_EXPERTS + e) * 3 + 2];
            cu(unsafe { cudaMemcpyAsync(base as *mut c_void, bin[goff..goff + glen].as_ptr() as *const c_void, glen, CUDA_MEMCPY_H2D, init_stream.raw) }, "ds cache init g")?;
            cu(unsafe { cudaMemcpyAsync((base + g_size as u64) as *mut c_void, bin[uoff..uoff + ulen].as_ptr() as *const c_void, ulen, CUDA_MEMCPY_H2D, init_stream.raw) }, "ds cache init u")?;
            cu(unsafe { cudaMemcpyAsync((base + (g_size + u_size) as u64) as *mut c_void, bin[doff..doff + dlen].as_ptr() as *const c_void, dlen, CUDA_MEMCPY_H2D, init_stream.raw) }, "ds cache init d")?;
            hg[e] = base;
            hu[e] = base + g_size as u64;
            hd[e] = base + (g_size + u_size) as u64;
            slot_owner[s_idx] = Some(e);
            exp_slot[e] = Some(s_idx);
        }
        init_stream.sync()?;

        let ptrs_g = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(hg.as_ptr() as *const u8, hg.len() * 8) })?;
        let ptrs_u = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(hu.as_ptr() as *const u8, hu.len() * 8) })?;
        let ptrs_d = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(hd.as_ptr() as *const u8, hd.len() * 8) })?;

        Ok(DsparkStageCache {
            pool,
            ptrs_g,
            ptrs_u,
            ptrs_d,
            g_size,
            u_size,
            exp_stride,
            slot_owner,
            exp_slot,
            hits: [0; DSPARK_EXPERTS],
            last_used: [0; DSPARK_EXPERTS],
            step: 0,
        })
    }

    fn pick_victim(&self, cand: usize) -> Option<(usize, Option<usize>)> {
        if self.exp_slot[cand].is_some() || self.slot_owner.is_empty() {
            return None;
        }
        // Check for an empty slot first
        for (s_idx, own) in self.slot_owner.iter().enumerate() {
            if own.is_none() {
                return Some((s_idx, None));
            }
        }
        // LFU with LRU tie-breaker
        let mut best_slot = 0usize;
        let mut best_vic = self.slot_owner[0].unwrap();
        let mut best_key = (self.hits[best_vic], self.last_used[best_vic]);
        for (s_idx, own) in self.slot_owner.iter().enumerate().skip(1) {
            let v = own.unwrap();
            let key = (self.hits[v], self.last_used[v]);
            if key < best_key {
                best_key = key;
                best_slot = s_idx;
                best_vic = v;
            }
        }
        if self.hits[cand] > self.hits[best_vic] {
            Some((best_slot, Some(best_vic)))
        } else {
            None
        }
    }
}

pub(crate) struct DsparkSeqWin {
    pub(crate) win: [DevBuf; DSPARK_STAGES],
    pub(crate) pending_cat: DevBuf,
    pub(crate) pending_pos: Vec<c_int>,
}

struct Tp2Markov {
    embed_0: DevBuf,
    head_0: DevBuf,
    markov_val_0: DevBuf,
    markov_idx_0: DevBuf,
    h_prev: PinnedBuf,
    h_val0: PinnedBuf,
    h_idx0: PinnedBuf,
    h_val1: PinnedBuf,
    h_idx1: PinnedBuf,
    h_mflag: PinnedBuf,
    mflag_seq: u32,
    v0: usize,
    v1: usize,
}

pub struct DsparkDrafter {
    pub dev: i32,
    d: usize,
    inter: usize,
    hc: usize,
    nh: usize,
    hd: usize,
    o_groups: usize,
    o_lora: usize,
    vocab: usize,
    sh_inter: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn_iters: c_int,
    route_scale: f32,
    swiglu_limit: f32,
    main_proj: GpuMat,
    main_norm: DevBuf,
    stages: Vec<DsparkStageW>,
    out_norm: DevBuf,
    markov_embed: DevBuf, // [V, 256] BF16 or F32
    markov_head: DevBuf,  // [V, 256] or [v1, 256] when tp2_markov is Some
    markov_is_bf16: bool,
    markov_rank: usize,
    tp2_markov: Option<Tp2Markov>,
    d_noise_rows: DevBuf, // [(DSPARK_BLOCK-1) * hc * D] F32 pre-uploaded noise rows
    d_pre_init: DevBuf,   // [DSPARK_BLOCK * hc] F32 pre-uploaded [1,0,0,0] rows
    // VRAM MXFP4 expert cache on GPU1 + mmap backing for async LFU promotion
    _mmap: Mmap,
    exp_locs: Vec<(usize, usize)>,
    caches: Vec<DsparkStageCache>,
    // Scratch on dev (for ingest up to max_t and draft of 5 tokens)
    stream: Stream,
    copy_stream: Stream,
    promote_stream: Stream,
    ev_xn: CudaEvent,
    ev_route: CudaEvent,
    ev_promo_done: CudaEvent,
    promo_inflight: bool,
    max_ingest_t: usize,
    inv_freq_swa: DevBuf,
    ingest_pos: DevBuf,
    h_ingest_pos: PinnedBuf,
    pub(crate) main_cat: DevBuf, // [max_t][3 * D] F32 (written by main model layers 37..39)
    main_cat_q: DevBuf,
    main_cat_d: DevBuf,
    main_x_raw: DevBuf,
    main_x: DevBuf,
    main_x_q: DevBuf,
    main_x_d: DevBuf,
    h_a: DevBuf,
    h_b: DevBuf,
    pre_a: DevBuf,
    pre_b: DevBuf,
    mixes: DevBuf,
    post: DevBuf,
    comb: DevBuf,
    xn: DevBuf,
    xq: DevBuf,
    xd: DevBuf,
    pos_q: DevBuf,
    pos_attn: DevBuf,
    qr_raw: DevBuf,
    qr: DevBuf,
    qr_q: DevBuf,
    qr_d: DevBuf,
    q_raw: DevBuf,
    q_fp16: DevBuf,
    kv_raw: DevBuf,
    part_acc: DevBuf,
    part_ml: DevBuf,
    attn_q8: DevBuf,
    attn_d8: DevBuf,
    oa_raw: DevBuf,
    oa_q: DevBuf,
    oa_d: DevBuf,
    sub_out: DevBuf,
    router_logits: DevBuf,
    og: DevBuf,
    ou: DevBuf,
    od: DevBuf,
    ug: DevBuf,
    uu: DevBuf,
    ud: DevBuf,
    u_off: DevBuf,
    u_cnt: DevBuf,
    u_toks: DevBuf,
    hit_pos: DevBuf,
    d_nhits: DevBuf,
    exp_mid: DevBuf,
    exp_mq: DevBuf,
    exp_md: DevBuf,
    exp_ys: DevBuf,
    sh_mid: DevBuf,
    sh_mq: DevBuf,
    sh_md: DevBuf,
    sh_out: DevBuf,
    logits: DevBuf,       // [5][V] F32
    prev_tok: DevBuf,     // [1 + 5] i32: [next_tok, d0, d1, d2, d3, d4]
    markov_val: DevBuf,   // [576] f32 partial max
    markov_idx: DevBuf,   // [576] i32 partial argmax
    // Pinned host staging
    h_xfer: PinnedBuf,
    h_xn: PinnedBuf,
    h_extra: PinnedBuf,
    h_eidx: PinnedBuf,
    h_ew: PinnedBuf,
    h_miss: PinnedBuf,
    h_toks: PinnedBuf,    // [8] i32 (20 bytes D2H for 5 drafted tokens)
    h_meta: PinnedBuf,    // [16] i32 pinned H2D staging (pos_q[5], pos_attn[5], seed_tok[1])
    h_flag: PinnedBuf,
    h_promo: Vec<PinnedBuf>, // 1 per stage: [exp_stride + 64] for async zero-stall LFU promote
    flag_seq: u32,
    promo_rr: usize,
    freeze_promotions: bool,
    // Dedicated 4-NUMA MXFP4 CPU lane for cache misses
    cpu_lane: CpuLane,
    pub profile: DsparkProfile,
    pub draft_calls: u64,
    pub draft_us: u64,
    pub vram_hits: u64,
    pub vram_total: u64,
}

impl DsparkDrafter {
    pub fn try_load(
        model_dir: &Path,
        dev: i32,
        model: &Model,
        max_t: usize,
        cpu_parts: usize,
        cpu_threads: usize,
        tp2_mode: bool,
    ) -> Result<Option<Self>, String> {
        let json_path = model_dir.join("maya-dspark.json");
        let bin_path = model_dir.join("maya-dspark.bin");
        if !json_path.exists() || !bin_path.exists() {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let txt = std::fs::read_to_string(&json_path).map_err(|e| format!("read {}: {e}", json_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", json_path.display()))?;
        let arr = val.get("tensors").and_then(|v| v.as_array()).ok_or("dspark json missing tensors array")?;
        let mut map = HashMap::with_capacity(arr.len());
        for item in arr {
            let a = item.as_array().ok_or("dspark tensor entry not array")?;
            if a.len() < 5 {
                continue;
            }
            let name = a[0].as_str().ok_or("tensor name")?.to_string();
            let dtype = a[1].as_str().ok_or("tensor dtype")?.to_string();
            let offset = a[2].as_u64().ok_or("tensor offset")? as usize;
            let bytes = a[3].as_u64().ok_or("tensor bytes")? as usize;
            let shape: Vec<usize> = a[4]
                .as_array()
                .ok_or("tensor shape")?
                .iter()
                .filter_map(|x| x.as_u64().map(|v| v as usize))
                .collect();
            map.insert(name, TensorDesc { dtype, offset, bytes, shape });
        }

        let file = File::open(&bin_path).map_err(|e| format!("open {}: {e}", bin_path.display()))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {e}", bin_path.display()))? };
        let bin = &mmap[..];

        let d = model.dim();
        let hc = model.hc();
        let nh = model.cfg.n_heads as usize;
        let hd = model.head_dim();
        let o_groups = model.cfg.o_groups as usize;
        let o_lora = model.cfg.o_lora_rank as usize;
        let vocab = model.vocab;
        let inter = model.cfg.moe.ffn_dim as usize;

        set_dev(dev)?;
        let main_proj = upload_gpu_mat(dev, &map, bin, "mtp.0.main_proj.weight", 1)?;
        let main_norm = upload_f32_tensor(dev, &map, bin, "mtp.0.main_norm.weight")?;

        let mut stages = Vec::with_capacity(DSPARK_STAGES);
        for s in 0..DSPARK_STAGES {
            let p = format!("mtp.{s}");
            let shared_gate = upload_gpu_mat(dev, &map, bin, &format!("{p}.ffn.shared_experts.w1.weight"), 1)?;
            let shared_up = upload_gpu_mat(dev, &map, bin, &format!("{p}.ffn.shared_experts.w3.weight"), 1)?;
            let shared_down = upload_gpu_mat(dev, &map, bin, &format!("{p}.ffn.shared_experts.w2.weight"), 1)?;
            let sh_ptrs: [*const u8; 2] = [shared_gate.buf.as_ptr(), shared_up.buf.as_ptr()];
            let shared_gu_ptrs = DevBuf::from_bytes(dev, unsafe {
                std::slice::from_raw_parts(sh_ptrs.as_ptr() as *const u8, std::mem::size_of_val(&sh_ptrs))
            })?;
            stages.push(DsparkStageW {
                attn_norm: upload_f32_tensor(dev, &map, bin, &format!("{p}.attn_norm.weight"))?,
                ffn_norm: upload_f32_tensor(dev, &map, bin, &format!("{p}.ffn_norm.weight"))?,
                wq_a: upload_gpu_mat(dev, &map, bin, &format!("{p}.attn.wq_a.weight"), 1)?,
                q_norm: upload_f32_tensor(dev, &map, bin, &format!("{p}.attn.q_norm.weight"))?,
                wq_b: upload_gpu_mat(dev, &map, bin, &format!("{p}.attn.wq_b.weight"), 1)?,
                wkv: upload_gpu_mat(dev, &map, bin, &format!("{p}.attn.wkv.weight"), 1)?,
                kv_norm: upload_f32_tensor(dev, &map, bin, &format!("{p}.attn.kv_norm.weight"))?,
                wo_a: upload_gpu_mat(dev, &map, bin, &format!("{p}.attn.wo_a.weight"), o_groups)?,
                wo_b: upload_gpu_mat(dev, &map, bin, &format!("{p}.attn.wo_b.weight"), 1)?,
                sinks: upload_f32_tensor(dev, &map, bin, &format!("{p}.attn.attn_sink"))?,
                hc_attn: upload_hc(dev, &map, bin, &format!("{p}.hc_attn"))?,
                hc_ffn: upload_hc(dev, &map, bin, &format!("{p}.hc_ffn"))?,
                gate: upload_gpu_mat(dev, &map, bin, &format!("{p}.ffn.gate.weight"), 1)?,
                gate_bias: upload_f32_tensor(dev, &map, bin, &format!("{p}.ffn.gate.bias"))?,
                shared_gate,
                shared_up,
                shared_down,
                shared_gu_ptrs,
            });
        }
        let sh_inter = stages[0].shared_gate.rows;
        let q_lora = stages[0].wq_a.rows;
        let out_norm = upload_f32_tensor(dev, &map, bin, "mtp.2.norm.weight")?;
        let markov_rank = map
            .get("mtp.2.markov_head.embed.weight")
            .and_then(|td| td.shape.get(1).copied())
            .unwrap_or(256);
        let emb_td = map.get("mtp.2.markov_head.embed.weight").ok_or("dspark missing markov_head.embed.weight")?;
        let head_td = map.get("mtp.2.markov_head.head.weight").ok_or("dspark missing markov_head.head.weight")?;
        let (markov_embed, markov_head, markov_is_bf16, tp2_markov) = if tp2_mode
            && dev != 0
            && emb_td.dtype == "BF16"
            && head_td.dtype == "BF16"
        {
            let v0 = vocab / 2;
            let v1 = vocab - v0;
            let row_bytes = markov_rank * 2;
            let emb_raw = &bin[emb_td.offset..emb_td.offset + emb_td.bytes];
            let head_raw = &bin[head_td.offset..head_td.offset + head_td.bytes];
            let markov_embed = DevBuf::from_bytes(dev, emb_raw)?;
            let markov_head = DevBuf::from_bytes(dev, &head_raw[v0 * row_bytes..(v0 + v1) * row_bytes])?;
            set_dev(0)?;
            let embed_0 = DevBuf::from_bytes(0, emb_raw)?;
            let head_0 = DevBuf::from_bytes(0, &head_raw[..v0 * row_bytes])?;
            let markov_val_0 = DevBuf::alloc(0, 576 * 4)?;
            let markov_idx_0 = DevBuf::alloc(0, 576 * 4)?;
            set_dev(dev)?;
            let h_mflag = PinnedBuf::new(64)?;
            unsafe {
                *h_mflag.host_mut::<u32>().add(0) = 0;
                *h_mflag.host_mut::<u32>().add(1) = 0;
            }
            let tp2m = Tp2Markov {
                embed_0,
                head_0,
                markov_val_0,
                markov_idx_0,
                h_prev: PinnedBuf::new(64)?,
                h_val0: PinnedBuf::new(64)?,
                h_idx0: PinnedBuf::new(64)?,
                h_val1: PinnedBuf::new(64)?,
                h_idx1: PinnedBuf::new(64)?,
                h_mflag,
                mflag_seq: 0,
                v0,
                v1,
            };
            (markov_embed, markov_head, true, Some(tp2m))
        } else {
            let (markov_embed, emb_bf16) = upload_markov_tensor(dev, &map, bin, "mtp.2.markov_head.embed.weight")?;
            let (markov_head, head_bf16) = upload_markov_tensor(dev, &map, bin, "mtp.2.markov_head.head.weight")?;
            if emb_bf16 == head_bf16 {
                (markov_embed, markov_head, emb_bf16, None)
            } else {
                (
                    upload_f32_tensor(dev, &map, bin, "mtp.2.markov_head.embed.weight")?,
                    upload_f32_tensor(dev, &map, bin, "mtp.2.markov_head.head.weight")?,
                    false,
                    None,
                )
            }
        };
        let rown = model.embed.row(DSPARK_NOISE_ID as usize);
        let mut noise_buf = vec![0.0f32; (DSPARK_BLOCK - 1) * hc * d];
        for i in 0..(DSPARK_BLOCK - 1) {
            for c in 0..hc {
                noise_buf[(i * hc + c) * d..(i * hc + c + 1) * d].copy_from_slice(&rown);
            }
        }
        let d_noise_rows = DevBuf::from_f32(dev, &noise_buf)?;
        let mut pre_init = vec![0.0f32; DSPARK_BLOCK * hc];
        for i in 0..DSPARK_BLOCK {
            pre_init[i * hc] = 1.0;
        }
        let d_pre_init = DevBuf::from_f32(dev, &pre_init)?;

        // Build 4-NUMA MXFP4 CPU lane + GPU1 VRAM LFU expert cache
        let cache_slots = std::env::var("PYM_DSPARK_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DSPARK_CACHE_SLOTS)
            .clamp(1, DSPARK_EXPERTS);
        let mut locs = Vec::with_capacity(DSPARK_STAGES * DSPARK_EXPERTS * 3);
        for s in 0..DSPARK_STAGES {
            for e in 0..DSPARK_EXPERTS {
                // Mat order: Gate=w1, Up=w3, Down=w2
                for suffix in ["w1.weight", "w3.weight", "w2.weight"] {
                    let name = format!("mtp.{s}.ffn.experts.{e}.{suffix}");
                    let td = map.get(&name).ok_or_else(|| format!("dspark missing {name}"))?;
                    locs.push((td.offset, td.bytes));
                }
            }
        }
        let mut caches = Vec::with_capacity(DSPARK_STAGES);
        let mut h_promo = Vec::with_capacity(DSPARK_STAGES);
        for s_idx in 0..DSPARK_STAGES {
            let c = DsparkStageCache::new(dev, s_idx, cache_slots, bin, &locs)?;
            h_promo.push(PinnedBuf::new(c.exp_stride + 64)?);
            caches.push(c);
        }
        let topo = Topology::detect();
        let parts = cpu_parts.min(topo.nodes.len()).max(1);
        let tpp = cpu_threads.max(1);
        let split = if (inter / 256) >= parts && (inter / 256) % parts == 0 {
            Split::InterBlocks
        } else {
            Split::Rows
        };
        let src = DsparkExpertSource { bin, locs: locs.clone(), hidden: d, inter };
        let store = Arc::new(ExpertStore::build(&src, &topo, parts, split));
        let lcfg = LaneConfig {
            threads_per_part: tpp,
            spin_iters: 200_000,
            pin: true,
            max_picks: DSPARK_TOPK * MAX_TOKENS,
            swiglu_limit: Some(model.layers[0].exp_limit),
            force_scalar: false,
        };
        let cpu_lane = CpuLane::new(store, &topo, lcfg);
        cpu_lane.set_park_hint(true);

        // Scratch allocations on GPU `dev`
        let mt = max_t.max(DSPARK_BLOCK);
        let tk_max = DSPARK_BLOCK * DSPARK_TOPK;
        let h_flag = PinnedBuf::new(64)?;
        unsafe { *h_flag.host_mut::<u32>() = 0 };

        let drafter = DsparkDrafter {
            dev,
            d,
            inter,
            hc,
            nh,
            hd,
            o_groups,
            o_lora,
            vocab,
            sh_inter,
            eps: model.cfg.rms_eps,
            hc_eps: model.cfg.hyper.epsilon,
            sinkhorn_iters: model.cfg.hyper.sinkhorn_iterations as c_int,
            route_scale: model.cfg.moe.weights_scale,
            swiglu_limit: model.layers[0].exp_limit,
            main_proj,
            main_norm,
            stages,
            out_norm,
            markov_embed,
            markov_head,
            markov_is_bf16,
            markov_rank,
            tp2_markov,
            d_noise_rows,
            d_pre_init,
            _mmap: mmap,
            exp_locs: locs,
            caches,
            stream: Stream::new(dev)?,
            copy_stream: Stream::new(dev)?,
            promote_stream: Stream::new(dev)?,
            ev_xn: CudaEvent::new(dev)?,
            ev_route: CudaEvent::new(dev)?,
            ev_promo_done: CudaEvent::new(dev)?,
            promo_inflight: false,
            max_ingest_t: mt,
            inv_freq_swa: DevBuf::from_f64(dev, &model.inv_freq_swa)?,
            ingest_pos: DevBuf::alloc(dev, mt * 4)?,
            h_ingest_pos: PinnedBuf::new(DSPARK_WIN_RING * 4)?,
            main_cat: DevBuf::alloc(dev, mt * 3 * d * 4)?,
            main_cat_q: DevBuf::alloc(dev, mt * 3 * d)?,
            main_cat_d: DevBuf::alloc(dev, mt * (3 * d / 32) * 4)?,
            main_x_raw: DevBuf::alloc(dev, mt * d * 4)?,
            main_x: DevBuf::alloc(dev, mt * d * 4)?,
            main_x_q: DevBuf::alloc(dev, mt * d)?,
            main_x_d: DevBuf::alloc(dev, mt * (d / 32) * 4)?,
            h_a: DevBuf::alloc(dev, DSPARK_BLOCK * hc * d * 4)?,
            h_b: DevBuf::alloc(dev, DSPARK_BLOCK * hc * d * 4)?,
            pre_a: DevBuf::alloc(dev, DSPARK_BLOCK * hc * 4)?,
            pre_b: DevBuf::alloc(dev, DSPARK_BLOCK * hc * 4)?,
            mixes: DevBuf::alloc(dev, DSPARK_BLOCK * 24 * 4)?,
            post: DevBuf::alloc(dev, DSPARK_BLOCK * hc * 4)?,
            comb: DevBuf::alloc(dev, DSPARK_BLOCK * hc * hc * 4)?,
            xn: DevBuf::alloc(dev, DSPARK_BLOCK * d * 4)?,
            xq: DevBuf::alloc(dev, DSPARK_BLOCK * d)?,
            xd: DevBuf::alloc(dev, DSPARK_BLOCK * (d / 32) * 4)?,
            pos_q: DevBuf::alloc(dev, mt * 4)?,
            pos_attn: DevBuf::alloc(dev, DSPARK_BLOCK * 4)?,
            qr_raw: DevBuf::alloc(dev, DSPARK_BLOCK * q_lora * 4)?,
            qr: DevBuf::alloc(dev, DSPARK_BLOCK * q_lora * 4)?,
            qr_q: DevBuf::alloc(dev, DSPARK_BLOCK * q_lora)?,
            qr_d: DevBuf::alloc(dev, DSPARK_BLOCK * (q_lora / 32).max(1) * 4)?,
            q_raw: DevBuf::alloc(dev, DSPARK_BLOCK * nh * hd * 4)?,
            q_fp16: DevBuf::alloc(dev, DSPARK_BLOCK * nh * hd * 2)?,
            kv_raw: DevBuf::alloc(dev, mt * hd * 4)?,
            part_acc: DevBuf::alloc(dev, DSPARK_BLOCK * nh * 4 * hd * 4)?,
            part_ml: DevBuf::alloc(dev, DSPARK_BLOCK * nh * 4 * 2 * 4)?,
            attn_q8: DevBuf::alloc(dev, DSPARK_BLOCK * nh * hd)?,
            attn_d8: DevBuf::alloc(dev, DSPARK_BLOCK * nh * (hd / 32) * 4)?,
            oa_raw: DevBuf::alloc(dev, DSPARK_BLOCK * o_groups * o_lora * 4)?,
            oa_q: DevBuf::alloc(dev, DSPARK_BLOCK * o_groups * o_lora)?,
            oa_d: DevBuf::alloc(dev, DSPARK_BLOCK * (o_groups * o_lora / 32).max(1) * 4)?,
            sub_out: DevBuf::alloc(dev, DSPARK_BLOCK * d * 4)?,
            router_logits: DevBuf::alloc(dev, DSPARK_BLOCK * DSPARK_EXPERTS * 4)?,
            og: DevBuf::alloc(dev, tk_max * 8)?,
            ou: DevBuf::alloc(dev, tk_max * 8)?,
            od: DevBuf::alloc(dev, tk_max * 8)?,
            ug: DevBuf::alloc(dev, tk_max * 8)?,
            uu: DevBuf::alloc(dev, tk_max * 8)?,
            ud: DevBuf::alloc(dev, tk_max * 8)?,
            u_off: DevBuf::alloc(dev, tk_max * 4)?,
            u_cnt: DevBuf::alloc(dev, tk_max * 4)?,
            u_toks: DevBuf::alloc(dev, tk_max * 4)?,
            hit_pos: DevBuf::alloc(dev, tk_max * 4)?,
            d_nhits: DevBuf::alloc(dev, 64)?,
            exp_mid: DevBuf::alloc(dev, tk_max * inter * 4)?,
            exp_mq: DevBuf::alloc(dev, tk_max * inter)?,
            exp_md: DevBuf::alloc(dev, tk_max * (inter / 32).max(1) * 4)?,
            exp_ys: DevBuf::alloc(dev, tk_max * d * 4)?,
            sh_mid: DevBuf::alloc(dev, DSPARK_BLOCK * sh_inter * 4)?,
            sh_mq: DevBuf::alloc(dev, DSPARK_BLOCK * sh_inter)?,
            sh_md: DevBuf::alloc(dev, DSPARK_BLOCK * (sh_inter / 32).max(1) * 4)?,
            sh_out: DevBuf::alloc(dev, DSPARK_BLOCK * d * 4)?,
            logits: DevBuf::alloc(dev, DSPARK_BLOCK * vocab * 4)?,
            prev_tok: DevBuf::alloc(dev, 64)?,
            markov_val: DevBuf::alloc(dev, 576 * 4)?,
            markov_idx: DevBuf::alloc(dev, 576 * 4)?,
            h_xfer: PinnedBuf::new(hc * d * 4)?,
            h_xn: PinnedBuf::new(DSPARK_BLOCK * d * 4)?,
            h_extra: PinnedBuf::new(DSPARK_BLOCK * d * 4)?,
            h_eidx: PinnedBuf::new(tk_max * 4)?,
            h_ew: PinnedBuf::new(tk_max * 4)?,
            h_miss: PinnedBuf::new(DSPARK_BLOCK * 4)?,
            h_toks: PinnedBuf::new(64)?,
            h_meta: PinnedBuf::new(64)?,
            h_flag,
            h_promo,
            flag_seq: 0,
            promo_rr: 0,
            freeze_promotions: false,
            cpu_lane,
            profile: DsparkProfile::default(),
            draft_calls: 0,
            draft_us: 0,
            vram_hits: 0,
            vram_total: 0,
        };
        eprintln!(
            "[pym-dspark] Loaded 3-stage DSpark block drafter on GPU{dev} ({cache_slots}/{DSPARK_EXPERTS} MXFP4 experts/stage cached in VRAM = {:.2} GB) + 4-NUMA lane in {:.2}s (markov_rank={markov_rank}, markov_bf16={markov_is_bf16})",
            (DSPARK_STAGES * cache_slots * drafter.caches[0].exp_stride) as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        let _ = f32_slice_from_bytes; // keep helper available
        Ok(Some(drafter))
    }

    pub fn set_freeze_promotions(&mut self, freeze: bool) {
        self.freeze_promotions = freeze;
    }

    pub(crate) fn alloc_seq_win(&self) -> Result<DsparkSeqWin, String> {
        let bytes = DSPARK_WIN_RING * self.hd * 2;
        let pending_bytes = DSPARK_WIN_RING * 3 * self.d * 4;
        Ok(DsparkSeqWin {
            win: [
                DevBuf::alloc(self.dev, bytes)?,
                DevBuf::alloc(self.dev, bytes)?,
                DevBuf::alloc(self.dev, bytes)?,
            ],
            pending_cat: DevBuf::alloc(self.dev, pending_bytes)?,
            pending_pos: Vec::with_capacity(DSPARK_WIN_RING),
        })
    }

    /// Project captured `main_cat[t][3*D]` -> `main_x[t][D]` and seed all 3 stages' SWA KV ring buffers
    /// on the caller's CUDA stream `s` (same GPU `self.dev`, zero extra sync!).
    pub(crate) fn ingest_main_x(&self, seq_win: &DsparkSeqWin, pos_dev: *const c_int, t: usize, s: *mut c_void) -> Result<(), String> {
        let cat_w = 3 * self.d;
        check(unsafe {
            ffi::pym_quant_act(
                self.main_cat.as_ptr(),
                self.main_cat_q.as_mut_ptr(),
                self.main_cat_d.as_mut_ptr(),
                cat_w as c_int,
                t as c_int,
                cat_w as i64,
                s,
            )
        })
        .map_err(|e| format!("dspark main_cat quant: {}", e.0))?;
        self.main_proj.mul(
            self.main_cat.as_ptr(),
            self.main_cat_q.as_ptr(),
            self.main_cat_d.as_ptr(),
            self.main_x_raw.as_mut_ptr(),
            t,
            s,
        )?;
        check(unsafe {
            ffi::pym_rmsnorm(
                self.main_x_raw.as_ptr(),
                self.main_norm.as_ptr(),
                self.main_x.as_mut_ptr(),
                self.main_x_q.as_mut_ptr(),
                self.main_x_d.as_mut_ptr(),
                self.d as c_int,
                self.eps,
                self.d as i64,
                self.d as i64,
                t as c_int,
                s,
            )
        })
        .map_err(|e| format!("dspark main_norm: {}", e.0))?;

        for st_idx in 0..DSPARK_STAGES {
            let sw = &self.stages[st_idx];
            sw.wkv.mul(
                self.main_x.as_ptr(),
                self.main_x_q.as_ptr(),
                self.main_x_d.as_ptr(),
                self.kv_raw.as_mut_ptr(),
                t,
                s,
            )?;
            check(unsafe {
                ffi::pym_kv_post(
                    self.kv_raw.as_ptr(),
                    sw.kv_norm.as_ptr(),
                    seq_win.win[st_idx].as_mut_ptr(),
                    pos_dev,
                    self.inv_freq_swa.as_ptr(),
                    self.eps,
                    DSPARK_WIN_RING as c_int,
                    0,
                    0,
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("dspark ingest kv_post s{st_idx}: {}", e.0))?;
        }
        Ok(())
    }

    /// Drain any in-flight work on `self.stream` (defensive hygiene before dropping `DsparkSeqWin`).
    pub(crate) fn sync_ingest(&self) -> Result<(), String> {
        set_dev(self.dev)?;
        self.stream.sync()
    }

    /// Stage the last `min(t, DSPARK_WIN_RING)` rows of `self.main_cat` into `seq_win.pending_cat`
    /// on the caller's stream `s` (~0.13 us D2D for t=1). Defers `ingest_main_x` until `draft_block`
    /// actually needs the KV ring, eliminating ~92 MB/tok of GPU1 reads during plain decode.
    pub(crate) fn stage_pending_ingest(
        &self,
        seq_win: &mut DsparkSeqWin,
        start: usize,
        t: usize,
        s: *mut c_void,
    ) -> Result<(), String> {
        if t == 0 {
            return Ok(());
        }
        set_dev(self.dev)?;
        let keep = t.min(DSPARK_WIN_RING);
        let src_off = t - keep;
        let pos0 = start + src_off;
        let pos_end = pos0 + keep;
        let min_valid = pos_end.saturating_sub(DSPARK_WIN_RING);
        let row_bytes = 3 * self.d * 4;
        let slot0 = pos0 % DSPARK_WIN_RING;
        let first = keep.min(DSPARK_WIN_RING - slot0);
        let second = keep - first;
        unsafe {
            cu(
                cudaMemcpyAsync(
                    seq_win.pending_cat.ptr.add(slot0 * row_bytes) as *mut c_void,
                    self.main_cat.ptr.add(src_off * row_bytes) as *const c_void,
                    first * row_bytes,
                    CUDA_MEMCPY_D2D,
                    s,
                ),
                "ds stage pending_cat part1",
            )?;
            if second > 0 {
                cu(
                    cudaMemcpyAsync(
                        seq_win.pending_cat.ptr as *mut c_void,
                        self.main_cat.ptr.add((src_off + first) * row_bytes) as *const c_void,
                        second * row_bytes,
                        CUDA_MEMCPY_D2D,
                        s,
                    ),
                    "ds stage pending_cat part2",
                )?;
            }
        }
        if keep == DSPARK_WIN_RING {
            seq_win.pending_pos.clear();
        } else {
            seq_win.pending_pos.retain(|&p| {
                let pu = p as usize;
                pu >= min_valid && pu < pos0
            });
        }
        for i in 0..keep {
            seq_win.pending_pos.push((pos0 + i) as c_int);
        }
        Ok(())
    }

    /// Flush any staged `pending_cat` rows into `seq_win.win[0..3]` on `self.stream` before drafting.
    pub(crate) fn flush_pending_ingest(&mut self, seq_win: &mut DsparkSeqWin) -> Result<(), String> {
        if seq_win.pending_pos.is_empty() {
            return Ok(());
        }
        set_dev(self.dev)?;
        let s = self.stream.raw;
        let row_bytes = 3 * self.d * 4;
        let chunk_cap = self.max_ingest_t.min(DSPARK_WIN_RING).max(1);
        let total = seq_win.pending_pos.len();
        let mut off = 0usize;
        let res: Result<(), String> = (|| {
            while off < total {
                let n = (total - off).min(chunk_cap);
                let slice = &seq_win.pending_pos[off..off + n];
                let p0 = slice[0] as usize;
                let contiguous = slice.iter().enumerate().all(|(i, &p)| p as usize == p0 + i);
                if contiguous {
                    let slot0 = p0 % DSPARK_WIN_RING;
                    let first = n.min(DSPARK_WIN_RING - slot0);
                    let second = n - first;
                    unsafe {
                        cu(
                            cudaMemcpyAsync(
                                self.main_cat.ptr as *mut c_void,
                                seq_win.pending_cat.ptr.add(slot0 * row_bytes) as *const c_void,
                                first * row_bytes,
                                CUDA_MEMCPY_D2D,
                                s,
                            ),
                            "ds flush pending_cat part1",
                        )?;
                        if second > 0 {
                            cu(
                                cudaMemcpyAsync(
                                    self.main_cat.ptr.add(first * row_bytes) as *mut c_void,
                                    seq_win.pending_cat.ptr as *const c_void,
                                    second * row_bytes,
                                    CUDA_MEMCPY_D2D,
                                    s,
                                ),
                                "ds flush pending_cat part2",
                            )?;
                        }
                    }
                } else {
                    for (i, &p) in slice.iter().enumerate() {
                        let slot = (p as usize) % DSPARK_WIN_RING;
                        unsafe {
                            cu(
                                cudaMemcpyAsync(
                                    self.main_cat.ptr.add(i * row_bytes) as *mut c_void,
                                    seq_win.pending_cat.ptr.add(slot * row_bytes) as *const c_void,
                                    row_bytes,
                                    CUDA_MEMCPY_D2D,
                                    s,
                                ),
                                "ds flush pending_cat row",
                            )?;
                        }
                    }
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(slice.as_ptr(), self.h_ingest_pos.host_mut::<c_int>(), n);
                    cu(
                        cudaMemcpyAsync(
                            self.ingest_pos.ptr as *mut c_void,
                            self.h_ingest_pos.host_ptr::<c_int>() as *const c_void,
                            n * 4,
                            CUDA_MEMCPY_H2D,
                            s,
                        ),
                        "ds flush ingest_pos H2D",
                    )?;
                }
                self.ingest_main_x(seq_win, self.ingest_pos.as_ptr(), n, s)?;
                off += n;
                if off < total {
                    self.stream.sync()?;
                }
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = self.stream.sync();
            return res;
        }
        seq_win.pending_pos.clear();
        Ok(())
    }

    /// Draft 5 speculative tokens `[d0, d1, d2, d3, d4]` following `next_tok` at position `pos_p`
    /// (where `pos_p = seq_len - 1`, so main_x has been ingested up to `pos_p`).
    pub(crate) fn draft_block(
        &mut self,
        model: &Model,
        main_head: MainHead<'_>,
        seq_win: &DsparkSeqWin,
        next_tok: u32,
        pos_p: usize,
    ) -> Result<[u32; DSPARK_BLOCK], String> {
        let t0 = std::time::Instant::now();
        self.cpu_lane.set_park_hint(false);
        let t = DSPARK_BLOCK;
        let d = self.d;
        let hc = self.hc;
        set_dev(self.dev)?;
        let s = self.stream.raw;

        let t_emb0 = std::time::Instant::now();
        // 1. Embed row0 = next_tok on host (80 KB H2D), rows 1..4 = pre-uploaded d_noise_rows (D2D), pre_a = d_pre_init (D2D)
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.h_xfer.host_mut::<f32>(), hc * d);
            let row0 = model.embed.row(next_tok as usize);
            for c in 0..hc {
                dst[c * d..(c + 1) * d].copy_from_slice(&row0);
            }
        }
        // Bidirectional block attention trick: all 5 block tokens attend to [max(0, pos_p-127)..pos_p, pos_p+1..pos_p+5]
        let win_len = ((pos_p + 1).min(128) + DSPARK_BLOCK) as c_int;
        unsafe {
            let mp = self.h_meta.host_mut::<c_int>();
            for i in 0..DSPARK_BLOCK {
                *mp.add(i) = (pos_p + 1 + i) as c_int;
                *mp.add(DSPARK_BLOCK + i) = (pos_p + DSPARK_BLOCK) as c_int;
            }
            *mp.add(2 * DSPARK_BLOCK) = next_tok as c_int;
        }

        let row0_bytes = hc * d * 4;
        cu(unsafe { cudaMemcpyAsync(self.h_a.ptr as *mut c_void, self.h_xfer.host_ptr(), row0_bytes, CUDA_MEMCPY_H2D, s) }, "ds embed row0 H2D")?;
        cu(unsafe { cudaMemcpyAsync(self.h_a.ptr.add(row0_bytes) as *mut c_void, self.d_noise_rows.as_ptr(), (t - 1) * row0_bytes, CUDA_MEMCPY_D2D, s) }, "ds noise D2D")?;
        cu(unsafe { cudaMemcpyAsync(self.pre_a.ptr as *mut c_void, self.d_pre_init.as_ptr(), t * hc * 4, CUDA_MEMCPY_D2D, s) }, "ds pre D2D")?;
        cu(unsafe { cudaMemcpyAsync(self.pos_q.ptr as *mut c_void, self.h_meta.host_ptr::<c_int>() as *const c_void, t * 4, CUDA_MEMCPY_H2D, s) }, "ds pos_q H2D")?;
        cu(unsafe { cudaMemcpyAsync(self.pos_attn.ptr as *mut c_void, self.h_meta.host_ptr::<c_int>().add(DSPARK_BLOCK) as *const c_void, t * 4, CUDA_MEMCPY_H2D, s) }, "ds pos_attn H2D")?;
        if self.promo_inflight {
            cu(unsafe { cudaStreamWaitEvent(s, self.ev_promo_done.raw, 0) }, "ds wait promo_done")?;
        }
        self.profile.embed_us += t_emb0.elapsed().as_micros() as u64;
        let mut best_miss: [Option<usize>; DSPARK_STAGES] = [None; DSPARK_STAGES];
        let inter = self.inter;

        // 2. Run 3 DSpark stages (mtp.0..2)
        for st_idx in 0..DSPARK_STAGES {
            let t_st0 = std::time::Instant::now();
            let sw = &self.stages[st_idx];
            // HC Attn Pre
            check(unsafe { ffi::pym_hc_mixes(self.h_a.as_ptr(), sw.hc_attn.fnm.as_ptr(), self.mixes.as_mut_ptr(), d as c_int, 24, self.eps, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} hc_mixes attn: {}", e.0))?;
            check(unsafe {
                ffi::pym_hc_pre(
                    self.h_a.as_ptr(),
                    self.mixes.as_ptr(),
                    sw.hc_attn.scale.as_ptr(),
                    sw.hc_attn.base.as_ptr(),
                    sw.attn_norm.as_ptr(),
                    self.post.as_mut_ptr(),
                    self.comb.as_mut_ptr(),
                    self.xn.as_mut_ptr(),
                    self.xq.as_mut_ptr(),
                    self.xd.as_mut_ptr(),
                    d as c_int,
                    self.eps,
                    self.hc_eps,
                    self.sinkhorn_iters,
                    0,
                    self.pre_a.as_ptr(),
                    self.pre_b.as_mut_ptr(),
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} hc_pre attn: {}", e.0))?;

            // Attention Q, KV (append 5 block KV rows into win[st_idx] at pos_p+1..pos_p+5)
            let q_lora = sw.wq_a.rows;
            sw.wq_a.mul(self.xn.as_ptr(), self.xq.as_ptr(), self.xd.as_ptr(), self.qr_raw.as_mut_ptr(), t, s)?;
            check(unsafe {
                ffi::pym_rmsnorm(
                    self.qr_raw.as_ptr(),
                    sw.q_norm.as_ptr(),
                    self.qr.as_mut_ptr(),
                    self.qr_q.as_mut_ptr(),
                    self.qr_d.as_mut_ptr(),
                    q_lora as c_int,
                    self.eps,
                    q_lora as i64,
                    q_lora as i64,
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} q_norm: {}", e.0))?;
            sw.wq_b.mul(self.qr.as_ptr(), self.qr_q.as_ptr(), self.qr_d.as_ptr(), self.q_raw.as_mut_ptr(), t, s)?;
            check(unsafe { ffi::pym_q_post(self.q_raw.as_ptr(), self.q_fp16.as_mut_ptr(), self.pos_q.as_ptr(), self.inv_freq_swa.as_ptr(), self.nh as c_int, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} q_post: {}", e.0))?;

            sw.wkv.mul(self.xn.as_ptr(), self.xq.as_ptr(), self.xd.as_ptr(), self.kv_raw.as_mut_ptr(), t, s)?;
            check(unsafe {
                ffi::pym_kv_post(
                    self.kv_raw.as_ptr(),
                    sw.kv_norm.as_ptr(),
                    seq_win.win[st_idx].as_mut_ptr(),
                    self.pos_q.as_ptr(),
                    self.inv_freq_swa.as_ptr(),
                    self.eps,
                    DSPARK_WIN_RING as c_int,
                    0,
                    0,
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} kv_post: {}", e.0))?;

            // SWA Bidirectional Block Attention + Merge (un-rotate with pos_q!)
            let nsplit: c_int = 4;
            let attn_cfg = PymAttn {
                q: self.q_fp16.as_ptr(),
                kv_win: seq_win.win[st_idx].as_ptr(),
                kv_cmp: std::ptr::null(),
                pos: self.pos_attn.as_ptr(),
                cidx: std::ptr::null(),
                cidx_ld: 0,
                ncidx: 0,
                ratio: 0,
                ncomp_max: 0,
                ring: DSPARK_WIN_RING as c_int,
                win_base: 0,
                window: win_len,
                sink: sw.sinks.as_ptr(),
                scale: (self.hd as f32).powf(-0.5),
                nh: self.nh as c_int,
                nsplit,
                part_acc: self.part_acc.as_mut_ptr(),
                part_ml: self.part_ml.as_mut_ptr(),
            };
            check(unsafe { ffi::pym_attn(&attn_cfg, t as c_int, s) }).map_err(|e| format!("ds s{st_idx} attn: {}", e.0))?;
            let hpg = (self.nh / self.o_groups) as c_int;
            check(unsafe {
                ffi::pym_attn_merge(
                    self.part_acc.as_ptr(),
                    self.part_ml.as_ptr(),
                    sw.sinks.as_ptr(),
                    self.pos_q.as_ptr(),
                    self.inv_freq_swa.as_ptr(),
                    std::ptr::null_mut(),
                    self.attn_q8.as_mut_ptr(),
                    self.attn_d8.as_mut_ptr(),
                    self.nh as c_int,
                    nsplit,
                    hpg,
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} attn_merge: {}", e.0))?;

            // Grouped wo_a (single batched launch across 8 groups x 5 tokens!)
            let chunk_k = (self.nh / self.o_groups) * self.hd;
            let mut pa = PymMv::default();
            pa.wbase = sw.wo_a.buf.as_ptr();
            pa.wstride = self.o_lora * sw.wo_a.row_bytes;
            pa.xq = self.attn_q8.as_ptr();
            pa.xd = self.attn_d8.as_ptr();
            pa.xq_ms = (t * chunk_k) as i64;
            pa.xd_ms = (t * (chunk_k / 32)) as i64;
            pa.xdiv = 1;
            pa.y = self.oa_raw.as_mut_ptr();
            pa.y_ms = (t * self.o_lora) as i64;
            pa.rows = self.o_lora as c_int;
            pa.k = chunk_k as c_int;
            pa.nt = t as c_int;
            check(unsafe { ffi::pym_mv(sw.wo_a.fmt, EPI_NONE, &pa, self.o_groups as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} wo_a: {}", e.0))?;
            check(unsafe { ffi::pym_quant_act_groups(self.oa_raw.as_ptr(), self.oa_q.as_mut_ptr(), self.oa_d.as_mut_ptr(), self.o_groups as c_int, self.o_lora as c_int, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} oa quant: {}", e.0))?;
            let oa_f32 = if t == 1 { self.oa_raw.as_ptr() } else { std::ptr::null() };
            sw.wo_b.mul(oa_f32, self.oa_q.as_ptr(), self.oa_d.as_ptr(), self.sub_out.as_mut_ptr(), t, s)?;

            // HC Attn Post -> h_b
            check(unsafe { ffi::pym_hc_post(self.sub_out.as_ptr(), self.h_a.as_ptr(), self.post.as_ptr(), self.comb.as_ptr(), self.h_b.as_mut_ptr(), d as c_int, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} hc_post attn: {}", e.0))?;

            // HC FFN Pre -> xn, xq, xd, pre_a
            check(unsafe { ffi::pym_hc_mixes(self.h_b.as_ptr(), sw.hc_ffn.fnm.as_ptr(), self.mixes.as_mut_ptr(), d as c_int, 24, self.eps, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} hc_mixes ffn: {}", e.0))?;
            check(unsafe {
                ffi::pym_hc_pre(
                    self.h_b.as_ptr(),
                    self.mixes.as_ptr(),
                    sw.hc_ffn.scale.as_ptr(),
                    sw.hc_ffn.base.as_ptr(),
                    sw.ffn_norm.as_ptr(),
                    self.post.as_mut_ptr(),
                    self.comb.as_mut_ptr(),
                    self.xn.as_mut_ptr(),
                    self.xq.as_mut_ptr(),
                    self.xd.as_mut_ptr(),
                    d as c_int,
                    self.eps,
                    self.hc_eps,
                    self.sinkhorn_iters,
                    0,
                    self.pre_b.as_ptr(),
                    self.pre_a.as_mut_ptr(),
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} hc_pre ffn: {}", e.0))?;
            // Start xn D2H immediately on copy_stream overlapped with gate.mul + route_topk
            cu(unsafe { cudaEventRecord(self.ev_xn.raw, s) }, "ds ev_xn")?;
            cu(unsafe { cudaStreamWaitEvent(self.copy_stream.raw, self.ev_xn.raw, 0) }, "ds wait ev_xn")?;
            cu(unsafe { cudaMemcpyAsync(self.h_xn.host_mut(), self.xn.as_ptr(), t * d * 4, CUDA_MEMCPY_D2H, self.copy_stream.raw) }, "ds xn D2H")?;

            // Router (128 experts top-3) -> lookup GPU1 MXFP4 cache + signal flag after route_topk
            sw.gate.mul(self.xn.as_ptr(), self.xq.as_ptr(), self.xd.as_ptr(), self.router_logits.as_mut_ptr(), t, s)?;
            check(unsafe {
                ffi::pym_route_topk(
                    self.router_logits.as_ptr(),
                    sw.gate_bias.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.route_scale,
                    DSPARK_EXPERTS as c_int,
                    DSPARK_TOPK as c_int,
                    self.h_eidx.dev_mut(),
                    self.h_ew.dev_mut(),
                    self.caches[st_idx].ptrs_g.as_ptr(),
                    self.caches[st_idx].ptrs_u.as_ptr(),
                    self.caches[st_idx].ptrs_d.as_ptr(),
                    self.og.as_mut_ptr(),
                    self.ou.as_mut_ptr(),
                    self.od.as_mut_ptr(),
                    self.h_miss.dev_mut(),
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} route_topk: {}", e.0))?;

            self.profile.attn_us += t_st0.elapsed().as_micros() as u64;
            let t_rs0 = std::time::Instant::now();
            cu(unsafe { cudaEventRecord(self.ev_route.raw, s) }, "ds ev_route")?;
            cu(unsafe { cudaStreamWaitEvent(self.copy_stream.raw, self.ev_route.raw, 0) }, "ds wait ev_route")?;
            self.flag_seq = self.flag_seq.wrapping_add(1).max(1);
            let wait_val = self.flag_seq;
            check(unsafe { ffi::pym_signal_flag(self.h_flag.dev_mut(), wait_val, self.copy_stream.raw) })
                .map_err(|e| format!("ds signal_flag: {}", e.0))?;
            let t_gm0 = std::time::Instant::now();

            // Launch GPU Shared Expert AND GPU Resident MXFP4 Routed Experts BEFORE route_sync (100% GPU/CPU overlap!)
            {
                let sh_g_ptr = sw.shared_gu_ptrs.as_ptr::<*const u8>();
                let sh_u_ptr = unsafe { sh_g_ptr.add(1) };
                let mut ps = PymMv::default();
                ps.wptrs = sh_g_ptr;
                ps.wptrs2 = sh_u_ptr;
                ps.xq = self.xq.as_ptr();
                ps.xd = self.xd.as_ptr();
                ps.y = self.sh_mid.as_mut_ptr();
                ps.limit = self.swiglu_limit;
                ps.rows = self.sh_inter as c_int;
                ps.k = d as c_int;
                ps.nt = t as c_int;
                check(unsafe { ffi::pym_mv(sw.shared_gate.fmt, EPI_SWIGLU, &ps, 1, s) })
                    .map_err(|e| format!("ds s{st_idx} shared swiglu: {}", e.0))?;
                check(unsafe { ffi::pym_quant_act(self.sh_mid.as_ptr(), self.sh_mq.as_mut_ptr(), self.sh_md.as_mut_ptr(), self.sh_inter as c_int, t as c_int, self.sh_inter as i64, s) })
                    .map_err(|e| format!("ds s{st_idx} shared quant: {}", e.0))?;
                sw.shared_down.mul(self.sh_mid.as_ptr(), self.sh_mq.as_ptr(), self.sh_md.as_ptr(), self.sh_out.as_mut_ptr(), t, s)?;
            }
            {
                let tk = (t * DSPARK_TOPK) as c_int;
                check(unsafe {
                    ffi::pym_dedup_hits(
                        self.h_eidx.dev_ptr(),
                        self.og.as_ptr(),
                        self.ou.as_ptr(),
                        self.od.as_ptr(),
                        self.ug.as_mut_ptr(),
                        self.uu.as_mut_ptr(),
                        self.ud.as_mut_ptr(),
                        self.u_off.as_mut_ptr(),
                        self.u_cnt.as_mut_ptr(),
                        self.u_toks.as_mut_ptr(),
                        self.hit_pos.as_mut_ptr(),
                        self.d_nhits.as_mut_ptr(),
                        tk,
                        DSPARK_TOPK as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("ds s{st_idx} dedup_hits: {}", e.0))?;
                let mut p1 = PymMv::default();
                p1.wptrs = self.ug.as_ptr::<*const u8>();
                p1.wptrs2 = self.uu.as_ptr::<*const u8>();
                p1.xq = self.xq.as_ptr::<i8>();
                p1.xd = self.xd.as_ptr::<f32>();
                p1.xq_ms = 0;
                p1.xd_ms = 0;
                p1.xdiv = 1 << 30;
                p1.y = self.exp_mid.as_mut_ptr();
                p1.y_ms = 0;
                p1.limit = self.swiglu_limit;
                p1.rows = inter as c_int;
                p1.k = d as c_int;
                p1.nt = t as c_int;
                check(unsafe {
                    ffi::pym_mv_grouped(
                        QType::Mxfp4 as c_int,
                        EPI_SWIGLU,
                        &p1,
                        self.u_off.as_ptr(),
                        self.u_cnt.as_ptr(),
                        self.u_toks.as_ptr(),
                        tk,
                        s,
                    )
                })
                .map_err(|e| format!("ds s{st_idx} exp swiglu: {}", e.0))?;
                check(unsafe {
                    ffi::pym_quant_act_masked(
                        self.exp_mid.as_ptr(),
                        self.exp_mq.as_mut_ptr(),
                        self.exp_md.as_mut_ptr(),
                        inter as c_int,
                        tk,
                        self.d_nhits.as_ptr(),
                        inter as i64,
                        s,
                    )
                })
                .map_err(|e| format!("ds s{st_idx} exp quant: {}", e.0))?;
                let mut p2 = PymMv::default();
                p2.wptrs = self.ud.as_ptr::<*const u8>();
                p2.xq = self.exp_mq.as_ptr();
                p2.xd = self.exp_md.as_ptr();
                p2.xq_ms = 0;
                p2.xd_ms = 0;
                p2.xdiv = 1;
                p2.y = self.exp_ys.as_mut_ptr::<f32>();
                p2.y_ms = 0;
                p2.rows = d as c_int;
                p2.k = inter as c_int;
                p2.nt = t as c_int;
                check(unsafe {
                    ffi::pym_mv_grouped(
                        QType::Mxfp4 as c_int,
                        EPI_NONE,
                        &p2,
                        self.u_off.as_ptr(),
                        self.u_cnt.as_ptr(),
                        std::ptr::null(),
                        tk,
                        s,
                    )
                })
                .map_err(|e| format!("ds s{st_idx} exp down: {}", e.0))?;
            }
            self.profile.gpu_moe_us += t_gm0.elapsed().as_micros() as u64;

            // Spin-wait on mapped flag (~2.5 us)
            let t_cs0 = std::time::Instant::now();
            let flag = unsafe { AtomicU32::from_ptr(self.h_flag.host_mut::<u32>()) };
            let mut spins = 0u32;
            while flag.load(Ordering::Acquire) != wait_val {
                spins += 1;
                if spins < 20_000_000 {
                    std::hint::spin_loop();
                } else {
                    self.copy_stream.sync()?;
                    break;
                }
            }
            self.profile.route_sync_us += (t_cs0.elapsed().as_micros() as u64) + (t_gm0.duration_since(t_rs0).as_micros() as u64);

            // Run 4-NUMA MXFP4 CPU lane ONLY for cache misses!
            let t_cm0 = std::time::Instant::now();
            let eidx_s = unsafe { std::slice::from_raw_parts(self.h_eidx.host_ptr::<c_int>(), t * DSPARK_TOPK) };
            let ew_s = unsafe { std::slice::from_raw_parts(self.h_ew.host_ptr::<f32>(), t * DSPARK_TOPK) };
            let miss_s = unsafe { std::slice::from_raw_parts(self.h_miss.host_ptr::<c_uint>(), t) };
            let cache = &mut self.caches[st_idx];
            cache.step += 1;
            let cur_step = cache.step;
            let mut miss_picks = Vec::with_capacity(t * DSPARK_TOPK);
            let mut stage_best_e: Option<(usize, u32)> = None;
            for tok in 0..t {
                let mm = miss_s[tok];
                for j in 0..DSPARK_TOPK {
                    let m = tok * DSPARK_TOPK + j;
                    let e = eidx_s[m] as usize;
                    cache.hits[e] = cache.hits[e].saturating_add(1);
                    cache.last_used[e] = cur_step;
                    self.vram_total += 1;
                    if (mm & (1u32 << j)) != 0 {
                        miss_picks.push(LanePick {
                            expert: e as u32,
                            token: tok as u16,
                            weight: ew_s[m],
                        });
                        let h = cache.hits[e];
                        if stage_best_e.map_or(true, |(_, bh)| h > bh) {
                            stage_best_e = Some((e, h));
                        }
                    } else {
                        self.vram_hits += 1;
                    }
                }
            }
            if let Some((e, _)) = stage_best_e {
                best_miss[st_idx] = Some(e);
            }
            let has_cpu_misses = !miss_picks.is_empty();
            if has_cpu_misses {
                let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), t * d) };
                let extra_s = unsafe { std::slice::from_raw_parts_mut(self.h_extra.host_mut::<f32>(), t * d) };
                let tk = self.cpu_lane.submit_parallel(st_idx, t, xn_s, &miss_picks);
                self.cpu_lane.wait(&tk, extra_s);
            }
            self.profile.cpu_miss_us += t_cm0.elapsed().as_micros() as u64;

            // Combine GPU hits + shared_out + optional CPU extra -> sub_out -> HC FFN Post -> h_a
            let t_cp0 = std::time::Instant::now();
            check(unsafe {
                ffi::pym_moe_combine_dedup(
                    self.exp_ys.as_ptr(),
                    self.hit_pos.as_ptr(),
                    self.h_ew.dev_ptr(),
                    self.sh_out.as_ptr(),
                    if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                    self.sub_out.as_mut_ptr(),
                    d as c_int,
                    DSPARK_TOPK as c_int,
                    t as c_int,
                    s,
                )
            })
            .map_err(|e| format!("ds s{st_idx} moe_combine_dedup: {}", e.0))?;
            check(unsafe { ffi::pym_hc_post(self.sub_out.as_ptr(), self.h_b.as_ptr(), self.post.as_ptr(), self.comb.as_ptr(), self.h_a.as_mut_ptr(), d as c_int, t as c_int, s) })
                .map_err(|e| format!("ds s{st_idx} hc_post ffn: {}", e.0))?;
            self.profile.combine_post_us += t_cp0.elapsed().as_micros() as u64;
        }

        self.cpu_lane.set_park_hint(true);

        // 3. Final collapse + mtp.2.norm + main LM head (nt=5)
        let t_hm0 = std::time::Instant::now();
        let sw_last = &self.stages[DSPARK_STAGES - 1];
        check(unsafe {
            ffi::pym_hc_pre(
                self.h_a.as_ptr(),
                self.mixes.as_ptr(),
                sw_last.hc_ffn.scale.as_ptr(),
                sw_last.hc_ffn.base.as_ptr(),
                self.out_norm.as_ptr(),
                self.post.as_mut_ptr(),
                self.comb.as_mut_ptr(),
                self.xn.as_mut_ptr(),
                self.xq.as_mut_ptr(),
                self.xd.as_mut_ptr(),
                d as c_int,
                self.eps,
                self.hc_eps,
                1,
                0,
                self.pre_a.as_ptr(),
                std::ptr::null_mut(),
                t as c_int,
                s,
            )
        })
        .map_err(|e| format!("ds final norm: {}", e.0))?;
        let mut out = [0u32; DSPARK_BLOCK];
        let mut used_tp2_sharded_markov = false;
        match main_head {
            MainHead::Single(mh) => {
                mh.mul(self.xn.as_ptr(), self.xq.as_ptr(), self.xd.as_ptr(), self.logits.as_mut_ptr(), t, s)?;
            }
            MainHead::Tp2(ctx) => {
                let q_bytes = t * d;
                let d_bytes = t * (d / 32) * 4;
                let x_bytes = t * d * 4;
                let v0 = ctx.head0.rows;
                let v1 = ctx.head1.rows;
                let sharded = self.tp2_markov.as_ref().map_or(false, |m| m.v0 == v0 && m.v1 == v1);
                // Record event after final norm so copy_stream can D2H xq/xd while GPU1 immediately runs head1.mul!
                cu(unsafe { cudaEventRecord(self.ev_route.raw, s) }, "ds tp2 ev_route")?;
                // Launch GPU1 half on stream s immediately (zero stall!)
                ctx.head1.mul(self.xn.as_ptr(), self.xq.as_ptr(), self.xd.as_ptr(), ctx.sc1_logits.as_mut_ptr(), t, s)?;
                if !sharded {
                    for r in 0..t {
                        unsafe {
                            cu(
                                cudaMemcpyAsync(
                                    self.logits.as_mut_ptr::<f32>().add(r * self.vocab + v0) as *mut c_void,
                                    ctx.sc1_logits.as_ptr::<f32>().add(r * v1) as *const c_void,
                                    v1 * 4,
                                    CUDA_MEMCPY_D2D,
                                    s,
                                ),
                                "ds tp2 l1 D2D",
                            )?;
                        }
                    }
                }
                // Concurrently on copy_stream: wait ev_route -> D2H xq/xd -> sync copy_stream -> launch GPU0 head0.mul
                cu(unsafe { cudaStreamWaitEvent(self.copy_stream.raw, self.ev_route.raw, 0) }, "ds tp2 wait ev_route")?;
                unsafe {
                    let hp = ctx.h_xfer.host_mut::<u8>();
                    cu(cudaMemcpyAsync(hp as *mut c_void, self.xq.as_ptr(), q_bytes, CUDA_MEMCPY_D2H, self.copy_stream.raw), "ds tp2 xq D2H")?;
                    cu(cudaMemcpyAsync(hp.add(q_bytes) as *mut c_void, self.xd.as_ptr(), d_bytes, CUDA_MEMCPY_D2H, self.copy_stream.raw), "ds tp2 xd D2H")?;
                    if ctx.head0.is_float {
                        cu(cudaMemcpyAsync(hp.add(q_bytes + d_bytes) as *mut c_void, self.xn.as_ptr(), x_bytes, CUDA_MEMCPY_D2H, self.copy_stream.raw), "ds tp2 xn D2H")?;
                    }
                }
                self.copy_stream.sync()?;
                // Launch GPU0 half concurrently with GPU1's in-flight head1.mul
                set_dev(0)?;
                let s0 = ctx.stream0.raw;
                unsafe {
                    let hp = ctx.h_xfer.host_ptr::<u8>();
                    cu(cudaMemcpyAsync(ctx.sc0_xq.ptr as *mut c_void, hp as *const c_void, q_bytes, CUDA_MEMCPY_H2D, s0), "ds tp2 xq H2D")?;
                    cu(cudaMemcpyAsync(ctx.sc0_xd.ptr as *mut c_void, hp.add(q_bytes) as *const c_void, d_bytes, CUDA_MEMCPY_H2D, s0), "ds tp2 xd H2D")?;
                    if ctx.head0.is_float {
                        cu(cudaMemcpyAsync(ctx.sc0_xn.ptr as *mut c_void, hp.add(q_bytes + d_bytes) as *const c_void, x_bytes, CUDA_MEMCPY_H2D, s0), "ds tp2 xn H2D")?;
                    }
                }
                ctx.head0.mul(ctx.sc0_xn.as_ptr(), ctx.sc0_xq.as_ptr(), ctx.sc0_xd.as_ptr(), ctx.sc0_logits.as_mut_ptr(), t, s0)?;
                if let Some(ref mut tp2m) = self.tp2_markov {
                    if sharded {
                        // Zero-copy TP2 sharded Markov bias + partial argmax across GPU0 + GPU1 with zero-syscall spin-flag sync!
                        let mut cur_tok = unsafe { *self.h_meta.host_ptr::<c_int>().add(2 * DSPARK_BLOCK) };
                        let f0_atom = unsafe { &*(tp2m.h_mflag.host_ptr::<u32>().add(0) as *const std::sync::atomic::AtomicU32) };
                        let f1_atom = unsafe { &*(tp2m.h_mflag.host_ptr::<u32>().add(1) as *const std::sync::atomic::AtomicU32) };
                        for i in 0..DSPARK_BLOCK {
                            unsafe {
                                std::ptr::write_volatile(tp2m.h_prev.host_mut::<c_int>().add(i), cur_tok);
                            }
                            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                            let prev_dev_ptr = unsafe { tp2m.h_prev.dev_ptr::<c_int>().add(i) };
                            tp2m.mflag_seq = tp2m.mflag_seq.wrapping_add(1).max(1);
                            let mseq = tp2m.mflag_seq;
                            set_dev(0)?;
                            let rc0 = unsafe {
                                ffi::pym_markov_argmax_bf16_partial(
                                    ctx.sc0_logits.as_ptr::<f32>().add(i * v0),
                                    tp2m.embed_0.as_ptr(),
                                    tp2m.head_0.as_ptr(),
                                    prev_dev_ptr,
                                    v0 as c_int,
                                    self.markov_rank as c_int,
                                    0,
                                    tp2m.markov_val_0.as_mut_ptr(),
                                    tp2m.markov_idx_0.as_mut_ptr(),
                                    tp2m.h_val0.dev_mut(),
                                    tp2m.h_idx0.dev_mut(),
                                    s0,
                                )
                            };
                            check(rc0).map_err(|e| format!("ds tp2 markov_argmax0 {i}: {}", e.0))?;
                            check(unsafe { ffi::pym_signal_flag(tp2m.h_mflag.dev_mut::<u32>().add(0), mseq, s0) })
                                .map_err(|e| format!("ds tp2 markov_flag0 {i}: {}", e.0))?;
                            set_dev(self.dev)?;
                            let rc1 = unsafe {
                                ffi::pym_markov_argmax_bf16_partial(
                                    ctx.sc1_logits.as_ptr::<f32>().add(i * v1),
                                    self.markov_embed.as_ptr(),
                                    self.markov_head.as_ptr(),
                                    prev_dev_ptr,
                                    v1 as c_int,
                                    self.markov_rank as c_int,
                                    v0 as c_int,
                                    self.markov_val.as_mut_ptr(),
                                    self.markov_idx.as_mut_ptr(),
                                    tp2m.h_val1.dev_mut(),
                                    tp2m.h_idx1.dev_mut(),
                                    s,
                                )
                            };
                            check(rc1).map_err(|e| format!("ds tp2 markov_argmax1 {i}: {}", e.0))?;
                            check(unsafe { ffi::pym_signal_flag(tp2m.h_mflag.dev_mut::<u32>().add(1), mseq, s) })
                                .map_err(|e| format!("ds tp2 markov_flag1 {i}: {}", e.0))?;
                            let mut spins = 0u32;
                            while f0_atom.load(std::sync::atomic::Ordering::Acquire) != mseq
                                || f1_atom.load(std::sync::atomic::Ordering::Acquire) != mseq
                            {
                                spins = spins.wrapping_add(1);
                                if spins >= (1u32 << 23) {
                                    ctx.stream0.sync()?;
                                    self.stream.sync()?;
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            let (val0, idx0, val1, idx1) = unsafe {
                                (
                                    std::ptr::read_volatile(tp2m.h_val0.host_ptr::<f32>()),
                                    std::ptr::read_volatile(tp2m.h_idx0.host_ptr::<c_int>()),
                                    std::ptr::read_volatile(tp2m.h_val1.host_ptr::<f32>()),
                                    std::ptr::read_volatile(tp2m.h_idx1.host_ptr::<c_int>()),
                                )
                            };
                            let best = if val0 >= val1 { idx0 } else { idx1 };
                            out[i] = best as u32;
                            cur_tok = best;
                        }
                        used_tp2_sharded_markov = true;
                    }
                }
                if !used_tp2_sharded_markov {
                    cu(unsafe { cudaMemcpyAsync(ctx.h_logits.host_mut(), ctx.sc0_logits.as_ptr(), t * v0 * 4, CUDA_MEMCPY_D2H, s0) }, "ds tp2 l0 D2H")?;
                    ctx.stream0.sync()?;
                    set_dev(self.dev)?;
                    // Upload GPU0's half into self.logits[r * V .. r * V + v0] on GPU1 stream s
                    for r in 0..t {
                        unsafe {
                            cu(
                                cudaMemcpyAsync(
                                    self.logits.as_mut_ptr::<f32>().add(r * self.vocab) as *mut c_void,
                                    ctx.h_logits.host_ptr::<f32>().add(r * v0) as *const c_void,
                                    v0 * 4,
                                    CUDA_MEMCPY_H2D,
                                    s,
                                ),
                                "ds tp2 l0 H2D",
                            )?;
                        }
                    }
                }
            }
        }

        // 4. Sequential GPU-resident Markov bias + argmax for i = 0..5 (fallback when not TP2 sharded)
        if !used_tp2_sharded_markov {
            cu(unsafe { cudaMemcpyAsync(self.prev_tok.ptr as *mut c_void, self.h_meta.host_ptr::<c_int>().add(2 * DSPARK_BLOCK) as *const c_void, 4, CUDA_MEMCPY_H2D, s) }, "ds seed_tok H2D")?;
            for i in 0..DSPARK_BLOCK {
                let row_ptr = unsafe { self.logits.as_ptr::<f32>().add(i * self.vocab) };
                let prev_ptr = unsafe { self.prev_tok.as_ptr::<c_int>().add(i) };
                let out_ptr = unsafe { self.prev_tok.as_mut_ptr::<c_int>().add(i + 1) };
                let rc = if self.markov_is_bf16 {
                    unsafe {
                        ffi::pym_markov_argmax_bf16(
                            row_ptr,
                            self.markov_embed.as_ptr(),
                            self.markov_head.as_ptr(),
                            prev_ptr,
                            self.vocab as c_int,
                            self.markov_rank as c_int,
                            self.markov_val.as_mut_ptr(),
                            self.markov_idx.as_mut_ptr(),
                            out_ptr,
                            s,
                        )
                    }
                } else {
                    unsafe {
                        ffi::pym_markov_argmax(
                            row_ptr,
                            self.markov_embed.as_ptr(),
                            self.markov_head.as_ptr(),
                            prev_ptr,
                            self.vocab as c_int,
                            self.markov_rank as c_int,
                            self.markov_val.as_mut_ptr(),
                            self.markov_idx.as_mut_ptr(),
                            out_ptr,
                            s,
                        )
                    }
                };
                check(rc).map_err(|e| format!("ds markov_argmax {i}: {}", e.0))?;
            }
            cu(unsafe { cudaMemcpyAsync(self.h_toks.host_mut(), self.prev_tok.as_ptr::<c_int>().add(1) as *const c_void, DSPARK_BLOCK * 4, CUDA_MEMCPY_D2H, s) }, "ds toks D2H")?;
            self.stream.sync()?;
            let toks_s = unsafe { std::slice::from_raw_parts(self.h_toks.host_ptr::<c_int>(), DSPARK_BLOCK) };
            for i in 0..DSPARK_BLOCK {
                out[i] = toks_s[i] as u32;
            }
        }
        self.profile.head_markov_us += t_hm0.elapsed().as_micros() as u64;
        let tot_us = t0.elapsed().as_micros() as u64;
        self.profile.calls += 1;
        self.profile.total_us += tot_us;
        self.draft_calls += 1;
        self.draft_us += tot_us;
        self.promo_inflight = false;

        // 5. Async LFU promote at most 1 stage round-robin per draft_block (only when !freeze_promotions && hits >= 2)
        if !self.freeze_promotions {
            let mut promoted_any = false;
            let ps = self.promote_stream.raw;
            let bin = &self._mmap[..];
            let st_idx = self.promo_rr % DSPARK_STAGES;
            self.promo_rr = self.promo_rr.wrapping_add(1);
            if let Some(cand) = best_miss[st_idx] {
                let cache = &mut self.caches[st_idx];
                if cache.hits[cand] >= 2 {
                    if let Some((slot, victim)) = cache.pick_victim(cand) {
                        let g_size = cache.g_size;
                        let u_size = cache.u_size;
                        let exp_stride = cache.exp_stride;
                        let base_dev = (cache.pool.ptr as u64) + (slot * exp_stride) as u64;
                        let (goff, glen) = self.exp_locs[(st_idx * DSPARK_EXPERTS + cand) * 3];
                        let (uoff, ulen) = self.exp_locs[(st_idx * DSPARK_EXPERTS + cand) * 3 + 1];
                        let (doff, dlen) = self.exp_locs[(st_idx * DSPARK_EXPERTS + cand) * 3 + 2];
                        unsafe {
                            let hp = self.h_promo[st_idx].host_mut::<u8>();
                            std::ptr::copy_nonoverlapping(bin[goff..goff + glen].as_ptr(), hp, glen);
                            std::ptr::copy_nonoverlapping(bin[uoff..uoff + ulen].as_ptr(), hp.add(g_size), ulen);
                            std::ptr::copy_nonoverlapping(bin[doff..doff + dlen].as_ptr(), hp.add(g_size + u_size), dlen);
                            let ptr_slot = hp.add(exp_stride) as *mut u64;
                            *ptr_slot.add(0) = base_dev;
                            *ptr_slot.add(1) = base_dev + g_size as u64;
                            *ptr_slot.add(2) = base_dev + (g_size + u_size) as u64;
                            *ptr_slot.add(3) = 0u64;
                        }
                        cu(unsafe { cudaMemcpyAsync(base_dev as *mut c_void, self.h_promo[st_idx].host_ptr(), exp_stride, CUDA_MEMCPY_H2D, ps) }, "ds promo weights")?;
                        let ptr_src = unsafe { self.h_promo[st_idx].host_ptr::<u8>().add(exp_stride) as *const u64 };
                        if let Some(vic) = victim {
                            cache.exp_slot[vic] = None;
                            let zero_src = unsafe { ptr_src.add(3) as *const c_void };
                            cu(unsafe { cudaMemcpyAsync(cache.ptrs_g.ptr.add(vic * 8) as *mut c_void, zero_src, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo clear g")?;
                            cu(unsafe { cudaMemcpyAsync(cache.ptrs_u.ptr.add(vic * 8) as *mut c_void, zero_src, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo clear u")?;
                            cu(unsafe { cudaMemcpyAsync(cache.ptrs_d.ptr.add(vic * 8) as *mut c_void, zero_src, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo clear d")?;
                        }
                        cu(unsafe { cudaMemcpyAsync(cache.ptrs_g.ptr.add(cand * 8) as *mut c_void, ptr_src as *const c_void, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo set g")?;
                        cu(unsafe { cudaMemcpyAsync(cache.ptrs_u.ptr.add(cand * 8) as *mut c_void, ptr_src.add(1) as *const c_void, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo set u")?;
                        cu(unsafe { cudaMemcpyAsync(cache.ptrs_d.ptr.add(cand * 8) as *mut c_void, ptr_src.add(2) as *const c_void, 8, CUDA_MEMCPY_H2D, ps) }, "ds promo set d")?;
                        cache.slot_owner[slot] = Some(cand);
                        cache.exp_slot[cand] = Some(slot);
                        promoted_any = true;
                    }
                }
            }
            if promoted_any {
                cu(unsafe { cudaEventRecord(self.ev_promo_done.raw, ps) }, "ds ev_promo_done")?;
                self.promo_inflight = true;
            }
        }
        Ok(out)
    }
}
