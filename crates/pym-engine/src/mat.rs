//! Weight matrices read from GGUF through the generic quant layer of pym-gguf.
//!
//! A `Mat` is a row-major [rows][cols] matrix (GGUF dims are [cols, rows]) of ANY quantisation type pym-gguf can dequantise.
//! Nothing here knows which formats the model uses, so a higher-bit build (Q3_K, Q4_K, IQ4_XS ...) can be dropped in.
//!
//! Precision profiles (`Precision`):
//! - `Exact`: dequantise the weight row to f32, multiply with the f32 activation, accumulate in f64. The quality default
//!   and the only profile that is bit-stable against the Python reference.
//! - `Fast`: same but f32 accumulation in 8 lanes.
//! - `ActQuant`: llama.cpp style, the activation is quantised to Q8_0 / Q8_K and pym-gguf's integer block dot is used. This
//!   is what the production CPU lane does for experts. It adds activation rounding (about 1 percent relative per matrix).

use pym_gguf::gguf::{GgufSet, TensorRef};
use pym_gguf::quant::{act_format, dequantize, quantize_act, vec_dot, ActFormat};
use pym_gguf::GgmlType;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Exact,
    Fast,
    ActQuant,
}

pub struct Mat {
    pub name: String,
    set: Arc<GgufSet>,
    r: TensorRef,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// f32 copy of the whole matrix (small matrices of the toy, or when the caller asks for it)
    dense: Option<Vec<f32>>,
}

fn row_bytes(ty: GgmlType, cols: usize) -> usize {
    cols / ty.block_elems() * ty.block_bytes()
}

impl Mat {
    pub fn load(set: &Arc<GgufSet>, name: &str) -> Result<Mat, String> {
        let r = set.tensor_ref(name).ok_or_else(|| format!("tensor {name} is not in the GGUF"))?;
        let info = set.info(r);
        let (cols, rows) = match info.dims.len() {
            1 => (info.dims[0] as usize, 1),
            2 => (info.dims[0] as usize, info.dims[1] as usize),
            n => return Err(format!("{name}: expected a 1d or 2d tensor, found {n} dims")),
        };
        if !pym_gguf::quant::is_supported(info.ty) {
            return Err(format!("{name}: type {} has no dequantiser", info.ty));
        }
        if cols % info.ty.block_elems() != 0 {
            return Err(format!("{name}: row length {cols} is not a multiple of the {} block", info.ty));
        }
        Ok(Mat { name: name.to_string(), set: set.clone(), r, ty: info.ty, rows, cols, dense: None })
    }

    pub fn bytes(&self) -> &[u8] {
        self.set.data(self.r).expect("tensor data readable")
    }

    /// keep an f32 copy (memory cost rows*cols*4)
    pub fn cache_dense(&mut self) {
        if self.dense.is_none() {
            let mut v = vec![0f32; self.rows * self.cols];
            dequantize(self.ty, self.bytes(), &mut v).expect("dequantize");
            self.dense = Some(v);
        }
    }

    pub fn is_cached(&self) -> bool {
        self.dense.is_some()
    }

    /// dequantised row `i`
    pub fn row(&self, i: usize) -> Vec<f32> {
        let mut out = vec![0f32; self.cols];
        self.row_into(i, &mut out);
        out
    }

    /// dequantise row `i` directly into `dst` (len == `self.cols`) with zero heap allocation
    #[inline]
    pub fn row_into(&self, i: usize, dst: &mut [f32]) {
        assert!(i < self.rows, "{}: row {i} of {}", self.name, self.rows);
        assert_eq!(dst.len(), self.cols, "{}: dst len {} != {}", self.name, dst.len(), self.cols);
        if let Some(d) = &self.dense {
            dst.copy_from_slice(&d[i * self.cols..(i + 1) * self.cols]);
            return;
        }
        let rb = row_bytes(self.ty, self.cols);
        dequantize(self.ty, &self.bytes()[i * rb..(i + 1) * rb], dst).expect("dequantize");
    }

    pub fn to_f32(&self) -> Vec<f32> {
        if let Some(d) = &self.dense {
            return d.clone();
        }
        let mut v = vec![0f32; self.rows * self.cols];
        dequantize(self.ty, self.bytes(), &mut v).expect("dequantize");
        v
    }

    /// y[t][r - r0] = sum_c W[r][c] * x[t][c] for r in r0..r1. `x` is t rows of `cols`.
    pub fn matmul_range(&self, x: &[f32], t: usize, r0: usize, r1: usize, prec: Precision, threads: usize) -> Vec<f32> {
        assert_eq!(x.len(), t * self.cols, "{}: activation size", self.name);
        assert!(r1 <= self.rows && r0 <= r1);
        let nr = r1 - r0;
        let mut y = vec![0f32; t * nr];
        if nr == 0 || t == 0 {
            return y;
        }
        let acts: Option<(ActFormat, Vec<Vec<u8>>)> = if prec == Precision::ActQuant {
            match act_format(self.ty) {
                Ok(ActFormat::F32) | Err(_) => None,
                Ok(f) => Some((f, (0..t).map(|i| quantize_act(f, &x[i * self.cols..(i + 1) * self.cols]).expect("quantize act")).collect())),
            }
        } else {
            None
        };
        let work = nr * self.cols * t;
        let nth = if work < 1 << 22 { 1 } else { threads.max(1).min(nr) };
        let chunk = nr.div_ceil(nth);
        let mut parts: Vec<Vec<f32>> = vec![];
        std::thread::scope(|s| {
            let mut hs = vec![];
            for c in 0..nth {
                let a = r0 + c * chunk;
                let b = (a + chunk).min(r1);
                if a >= b {
                    continue;
                }
                let acts = &acts;
                hs.push(s.spawn(move || self.rows_block(x, t, a, b, prec, acts)));
            }
            for h in hs {
                parts.push(h.join().expect("matmul thread"));
            }
        });
        let mut at = 0;
        for p in parts {
            let n = p.len() / t;
            for ti in 0..t {
                y[ti * nr + at..ti * nr + at + n].copy_from_slice(&p[ti * n..(ti + 1) * n]);
            }
            at += n;
        }
        y
    }

    pub fn matmul(&self, x: &[f32], t: usize, prec: Precision, threads: usize) -> Vec<f32> {
        self.matmul_range(x, t, 0, self.rows, prec, threads)
    }

    fn rows_block(&self, x: &[f32], t: usize, a: usize, b: usize, prec: Precision, acts: &Option<(ActFormat, Vec<Vec<u8>>)>) -> Vec<f32> {
        let n = b - a;
        let mut out = vec![0f32; t * n];
        let rb = row_bytes(self.ty, self.cols);
        let mut buf = vec![0f32; self.cols];
        let bytes = if self.dense.is_none() || acts.is_some() { Some(self.bytes()) } else { None };
        for r in a..b {
            if let Some((_, aq)) = acts {
                let w = &bytes.expect("quantised matrix")[r * rb..(r + 1) * rb];
                for ti in 0..t {
                    out[ti * n + (r - a)] = vec_dot(self.ty, w, &aq[ti], self.cols).expect("vec_dot");
                }
                continue;
            }
            let wrow: &[f32] = match &self.dense {
                Some(d) => &d[r * self.cols..(r + 1) * self.cols],
                None => {
                    dequantize(self.ty, &bytes.unwrap()[r * rb..(r + 1) * rb], &mut buf).expect("dequantize");
                    &buf
                }
            };
            for ti in 0..t {
                let xr = &x[ti * self.cols..(ti + 1) * self.cols];
                out[ti * n + (r - a)] = if prec == Precision::Fast { dot_fast(wrow, xr) } else { dot_exact(wrow, xr) };
            }
        }
        out
    }
}

pub fn dot_exact(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f64;
    for i in 0..a.len() {
        s += a[i] as f64 * b[i] as f64;
    }
    s as f32
}

pub fn dot_fast(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n8 = a.len() / 8 * 8;
    for i in (0..n8).step_by(8) {
        for l in 0..8 {
            acc[l] += a[i + l] * b[i + l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n8..a.len() {
        s += a[i] * b[i];
    }
    s
}
