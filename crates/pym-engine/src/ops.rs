//! Small math pieces of the V4.1 forward pass, f32 storage with f64 inside scalar reductions.
//! One function per piece, written from reference/DIFFERENCES.md and checked against the Python oracle by the dump comparison.
//! Tie breaking everywhere: the lower index wins (same as the oracle).

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// torch softplus (beta 1, threshold 20)
pub fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// y = w * (x / sqrt(mean(x^2) + eps)), one row
pub fn rmsnorm_row(x: &[f32], w: &[f32], eps: f64, out: &mut [f32]) {
    let mut s = 0f64;
    for v in x {
        s += (*v as f64) * (*v as f64);
    }
    let d = (s / x.len() as f64 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (w[i] as f64 * (x[i] as f64 / d)) as f32;
    }
}

pub fn rmsnorm(x: &[f32], t: usize, w: &[f32], eps: f64) -> Vec<f32> {
    let n = x.len() / t.max(1);
    let mut out = vec![0f32; x.len()];
    for i in 0..t {
        rmsnorm_row(&x[i * n..(i + 1) * n], w, eps, &mut out[i * n..(i + 1) * n]);
    }
    out
}

/// YaRN (original_seq_len > 0) or plain inverse frequencies, dim/2 values, f64
pub fn rope_inv_freq(dim: usize, base: f64, original_seq_len: f64, factor: f64, beta_fast: f64, beta_slow: f64) -> Vec<f64> {
    let half = dim / 2;
    let mut freqs: Vec<f64> = (0..half).map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64)).collect();
    if original_seq_len > 0.0 {
        let cd = |rot: f64| dim as f64 * (original_seq_len / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = cd(beta_fast).floor().max(0.0);
        let high = cd(beta_slow).ceil().min((dim - 1) as f64);
        let denom = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

/// rotate the LAST `rd` entries of `x` as adjacent pairs by the angle pos*inv_freq. inverse removes the rotation.
pub fn rope_tail(x: &mut [f32], rd: usize, pos: usize, inv_freq: &[f64], inverse: bool) {
    let n = x.len();
    let tail = &mut x[n - rd..];
    for i in 0..rd / 2 {
        let ang = pos as f64 * inv_freq[i];
        let (s, c) = ang.sin_cos();
        let s = if inverse { -s } else { s };
        let (a, b) = (tail[2 * i] as f64, tail[2 * i + 1] as f64);
        tail[2 * i] = (a * c - b * s) as f32;
        tail[2 * i + 1] = (a * s + b * c) as f32;
    }
}

/// mixes [(2+hc)*hc] -> pre[hc], post[hc], comb[hc*hc] (comb[a*hc + j] = old copy a to new copy j)
pub fn hc_split_sinkhorn(mixes: &[f32], scale: &[f32], base: &[f32], hc: usize, iters: usize, eps: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let pre: Vec<f64> = (0..hc).map(|i| sigmoid(mixes[i] as f64 * scale[0] as f64 + base[i] as f64) + eps).collect();
    let post: Vec<f64> = (0..hc).map(|i| 2.0 * sigmoid(mixes[hc + i] as f64 * scale[1] as f64 + base[hc + i] as f64)).collect();
    let mut comb: Vec<f64> = (0..hc * hc).map(|i| mixes[2 * hc + i] as f64 * scale[2] as f64 + base[2 * hc + i] as f64).collect();
    for a in 0..hc {
        let row = &mut comb[a * hc..(a + 1) * hc];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut s = 0.0;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v = *v / s + eps;
        }
    }
    let col_norm = |c: &mut Vec<f64>| {
        for j in 0..hc {
            let s: f64 = (0..hc).map(|a| c[a * hc + j]).sum();
            for a in 0..hc {
                c[a * hc + j] /= s + eps;
            }
        }
    };
    let row_norm = |c: &mut Vec<f64>| {
        for a in 0..hc {
            let s: f64 = (0..hc).map(|j| c[a * hc + j]).sum();
            for j in 0..hc {
                c[a * hc + j] /= s + eps;
            }
        }
    };
    col_norm(&mut comb);
    for _ in 0..iters.saturating_sub(1) {
        row_norm(&mut comb);
        col_norm(&mut comb);
    }
    (pre, post, comb)
}

/// Top `k` of scores (higher first), lower index wins ties.
pub fn topk_desc(vals: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// SwiGLU with the training clamps: up clipped both sides, gate only from above, only when limit > 0.
pub fn swiglu(g: f32, u: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 { (g.min(limit), u.clamp(-limit, limit)) } else { (g, u) };
    (silu(g as f64) * u as f64) as f32
}

/// Level one of the hierarchical indexer: bool mask [N] for one query row.
pub fn candidate_blocks(scores: &[f64], clen: usize, topk_blocks: usize, bsz: usize) -> Vec<bool> {
    let n = scores.len();
    let nb = n.div_ceil(bsz);
    let mut bs: Vec<f64> = (0..nb).map(|b| scores[b * bsz..((b + 1) * bsz).min(n)].iter().cloned().fold(f64::NEG_INFINITY, f64::max)).collect();
    let last = (clen as i64 - 1).div_euclid(bsz as i64);
    if last >= 0 && (last as usize) < nb {
        bs[last as usize] = f64::INFINITY;
    }
    let order = topk_desc(&bs, topk_blocks.min(nb));
    let mut keep = vec![false; nb];
    for o in order {
        if bs[o] > f64::NEG_INFINITY {
            keep[o] = true;
        }
    }
    (0..n).map(|i| keep[i / bsz]).collect()
}

/// Final level: k best, re-sorted by position, unreachable (>= clen) become -1.
pub fn topk_positions(scores: &[f64], clen: usize, k: usize) -> Vec<i32> {
    let k = k.min(scores.len());
    let mut order = topk_desc(scores, k);
    order.sort_unstable();
    order.into_iter().map(|p| if p < clen { p as i32 } else { -1 }).collect()
}

/// attention of one query over an explicit key list of one shared K=V head.
/// q [H*hd], keys: slice of rows, sink [H] -> out [H*hd]
pub fn sparse_attn_row(q: &[f32], h: usize, hd: usize, keys: &[&[f32]], sink: &[f32], scale: f64, out: &mut [f32]) {
    out.iter_mut().for_each(|v| *v = 0.0);
    if keys.is_empty() {
        return;
    }
    let mut s = vec![0f64; keys.len()];
    for head in 0..h {
        let qh = &q[head * hd..(head + 1) * hd];
        let mut m = f64::NEG_INFINITY;
        for (j, kr) in keys.iter().enumerate() {
            let mut d = 0f64;
            for i in 0..hd {
                d += qh[i] as f64 * kr[i] as f64;
            }
            s[j] = d * scale;
            m = m.max(s[j]);
        }
        let mut den = (sink[head] as f64 - m).exp();
        for v in s.iter_mut() {
            *v = (*v - m).exp();
            den += *v;
        }
        let oh = &mut out[head * hd..(head + 1) * hd];
        for (j, kr) in keys.iter().enumerate() {
            let w = s[j] / den;
            for i in 0..hd {
                oh[i] += (w * kr[i] as f64) as f32;
            }
        }
    }
}
