//! CPU reference implementations (pure Rust, no dependencies). Written from the GGUF block layouts (ggml-common.h, ggml-quants.c, MIT) and the
//! official DeepSeek-V4 inference code. Meant as the oracle for the CUDA kernels and for other crates (loader, runtime tests).
use crate::quant::QType;
use crate::tables::*;

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 31) as u32;
    let m = (h & 1023) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut m2 = m;
            let mut sh = 0u32;
            while m2 & 1024 == 0 {
                m2 <<= 1;
                sh += 1;
            }
            m2 &= 1023;
            (s << 31) | ((127 - 15 - sh + 1) << 23) | (m2 << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn h16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}
fn u16le(b: &[u8], off: usize) -> u32 {
    u16::from_le_bytes([b[off], b[off + 1]]) as u32
}
fn u32le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn ksigns(i: usize) -> u8 {
    KSIGNS_IQ2XS[i]
}
fn e8m0_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 };
    f32::from_bits(bits)
}

/// Dequantise ONE block (natural GGUF layout) into `out` (block_k values). Written the straightforward way, not the way the GPU decodes.
pub fn dequant_block(t: QType, b: &[u8], out: &mut [f32]) {
    match t {
        QType::F32 => out[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        QType::F16 => out[0] = h16(b, 0),
        QType::Bf16 => out[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        QType::Q8_0 => {
            let d = h16(b, 0);
            for j in 0..32 {
                out[j] = b[2 + j] as i8 as f32 * d;
            }
        }
        QType::Q8_0Soa => panic!("Q8_0_SOA is a matrix level layout, dequantise the natural layout instead"),
        QType::Iq4Nl => {
            let d = h16(b, 0);
            for j in 0..16 {
                out[j] = d * KVALUES_IQ4NL[(b[2 + j] & 15) as usize] as f32;
                out[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
            }
        }
        QType::Mxfp4 => {
            let d = e8m0_half(b[0]);
            for j in 0..16 {
                out[j] = KVALUES_FP4[(b[1 + j] & 15) as usize] as f32 * d;
                out[j + 16] = KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
            }
        }
        QType::Q2K => {
            let d = h16(b, 80);
            let dmin = h16(b, 82);
            let mut is = 0;
            let mut y = 0;
            for n in 0..2 {
                let q = &b[16 + 32 * n..];
                for j in 0..4 {
                    let shift = 2 * j;
                    for half in 0..2 {
                        let sc = b[is];
                        is += 1;
                        let dl = d * (sc & 15) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[y] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                    }
                }
            }
        }
        QType::Q6K => {
            let d = h16(b, 208);
            for n in 0..2 {
                let ql = &b[64 * n..];
                let qh = &b[128 + 32 * n..];
                let sc = &b[192 + 8 * n..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    out[128 * n + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    out[128 * n + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    out[128 * n + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    out[128 * n + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
        QType::Iq2Xxs => {
            let d = h16(b, 0);
            for ib in 0..8 {
                let a0 = u32le(b, 2 + 8 * ib);
                let a1 = u32le(b, 6 + 8 * ib);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize].to_le_bytes();
                    let signs = ksigns(((a1 >> (7 * l)) & 127) as usize);
                    for j in 0..8 {
                        out[32 * ib + 8 * l + j] = db * grid[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        QType::Iq2Xs => {
            let d = h16(b, 0);
            for ib in 0..8 {
                let sb = b[66 + ib];
                let db = [d * (0.5 + (sb & 15) as f32) * 0.25, d * (0.5 + (sb >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16le(b, 2 + 8 * ib + 2 * l) as usize;
                    let grid = IQ2XS_GRID[q & 511].to_le_bytes();
                    let signs = ksigns(q >> 9);
                    for j in 0..8 {
                        out[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        QType::Iq2S => {
            let d = h16(b, 0);
            for ib in 0..8 {
                let sb = b[74 + ib];
                let db = [d * (0.5 + (sb & 15) as f32) * 0.25, d * (0.5 + (sb >> 4) as f32) * 0.25];
                let qh = b[66 + ib] as usize;
                for l in 0..4 {
                    let idx = b[2 + 4 * ib + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                    let grid = IQ2S_GRID[idx].to_le_bytes();
                    let signs = b[34 + 4 * ib + l];
                    for j in 0..8 {
                        out[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        QType::Iq3Xxs => {
            let d = h16(b, 0);
            for ib in 0..8 {
                let a = u32le(b, 66 + 4 * ib);
                let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = ksigns(((a >> (7 * l)) & 127) as usize);
                    let g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        out[32 * ib + 8 * l + j] = db * g1[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                        out[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        QType::Iq3S => {
            let d = h16(b, 0);
            for ib in 0..8 {
                let sb = b[106 + ib / 2];
                let db = d * (1 + 2 * ((sb >> (4 * (ib & 1))) & 15) as i32) as f32;
                let qh = b[66 + ib] as usize;
                for l in 0..4 {
                    let i1 = b[2 + 8 * ib + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                    let i2 = b[2 + 8 * ib + 2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[i1].to_le_bytes();
                    let g2 = IQ3S_GRID[i2].to_le_bytes();
                    let signs = b[74 + 4 * ib + l];
                    for j in 0..4 {
                        out[32 * ib + 8 * l + j] = db * g1[j] as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                        out[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
    }
}

/// Dequantise a whole row (or any run of whole blocks).
pub fn dequant_row(t: QType, data: &[u8], k: usize) -> Vec<f32> {
    let (bk, bb) = (t.block_k(), t.block_bytes());
    assert!(k % bk == 0 && data.len() >= k / bk * bb);
    let mut out = vec![0f32; k];
    for b in 0..k / bk {
        dequant_block(t, &data[b * bb..(b + 1) * bb], &mut out[b * bk..(b + 1) * bk]);
    }
    out
}

/// int8 activation quantiser used by the GPU matvec: one float scale per 32 values, q = round_half_even(x * 127/amax).
pub fn act_quant(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert!(x.len() % 32 == 0);
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 32];
    for (b, chunk) in x.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax > 0.0 { 127.0f32 / amax } else { 0.0 };
        for (i, v) in chunk.iter().enumerate() {
            q[b * 32 + i] = (v * id).round_ties_even() as i32 as i8;
        }
        d[b] = amax / 127.0f32;
    }
    (q, d)
}
pub fn act_dequant(q: &[i8], d: &[f32]) -> Vec<f32> {
    q.iter().enumerate().map(|(i, v)| *v as f32 * d[i / 32]).collect()
}

/// y[row] = sum_k dequant(W[row][k]) * x[k], accumulated in f64. With `quantize_act` the activations go through the int8 quantiser first (what the GPU does).
pub fn matvec(t: QType, w: &[u8], rows: usize, k: usize, x: &[f32], quantize_act: bool) -> Vec<f32> {
    let xs: Vec<f32> = if quantize_act {
        let (q, d) = act_quant(x);
        act_dequant(&q, &d)
    } else {
        x.to_vec()
    };
    let rb = t.row_bytes(k);
    (0..rows)
        .map(|r| {
            let wr = dequant_row(t, &w[r * rb..(r + 1) * rb], k);
            wr.iter().zip(&xs).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
        })
        .collect()
}

pub fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let r = 1.0 / (ss / x.len() as f64 + eps as f64).sqrt();
    x.iter().enumerate().map(|(i, v)| (*v as f64 * r * w.map_or(1.0, |w| w[i] as f64)) as f32).collect()
}

/// YaRN inverse frequencies (model.py precompute_freqs_cis). dim = 64 gives 32 values. original_seq_len = 0 disables YaRN (plain RoPE).
pub fn yarn_inv_freq(dim: usize, base: f64, original_seq_len: usize, factor: f64, beta_fast: f64, beta_slow: f64) -> Vec<f64> {
    let mut f: Vec<f64> = (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_seq_len > 0 {
        let fcd = |rot: f64| dim as f64 * (original_seq_len as f64 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = fcd(beta_fast).floor().max(0.0);
        let high = fcd(beta_slow).ceil().min(dim as f64 - 1.0);
        let mx = if low == high { high + 0.001 } else { high };
        for (i, v) in f.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / (mx - low)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *v = *v / factor * (1.0 - smooth) + *v * smooth;
        }
    }
    f
}
/// Rotate (x0,x1) pairs by pos * inv_freq. inverse = true applies the conjugate (de-rotation of the attention output).
pub fn rope(x: &mut [f32], pos: f64, inv_freq: &[f64], inverse: bool) {
    for j in 0..x.len() / 2 {
        let (s, c) = (pos * inv_freq[j]).sin_cos();   // angle formed in f64 (f32 loses about 0.06 rad at 1M positions)
        let (s, c) = (s as f32, c as f32);
        let (a, b) = (x[2 * j], x[2 * j + 1]);
        if inverse {
            x[2 * j] = a * c + b * s;
            x[2 * j + 1] = b * c - a * s;
        } else {
            x[2 * j] = a * c - b * s;
            x[2 * j + 1] = a * s + b * c;
        }
    }
}

/// MoE router: sqrt(softplus(logit)) scores, selection by score + bias, weights = score / sum * scale. Ties go to the lower index.
pub fn route_topk(logits: &[f32], bias: Option<&[f32]>, topk: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let sc: Vec<f64> = logits.iter().map(|l| { let l = *l as f64; (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt() }).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| {
        let (va, vb) = (sc[*a] + bias.map_or(0.0, |x| x[*a] as f64), sc[*b] + bias.map_or(0.0, |x| x[*b] as f64));
        vb.partial_cmp(&va).unwrap().then(a.cmp(b))
    });
    let idx: Vec<usize> = order[..topk].to_vec();
    let sum: f64 = idx.iter().map(|i| sc[*i]).sum();
    let w = idx.iter().map(|i| (sc[*i] / (sum + 1e-20) * scale as f64) as f32).collect();
    (idx, w)
}

/// Hyper-connection split: returns (pre[4], post[4], comb[16]) from the 24 mixes (kernel.py hc_split_sinkhorn).
pub fn hc_sinkhorn(mix: &[f32; 24], scale: &[f32; 3], base: &[f32; 24], eps: f32, iters: usize) -> ([f32; 4], [f32; 4], [f32; 16]) {
    let sg = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut pre = [0f32; 4];
    let mut post = [0f32; 4];
    for j in 0..4 {
        pre[j] = sg(mix[j] * scale[0] + base[j]) + eps;
        post[j] = 2.0 * sg(mix[4 + j] * scale[1] + base[4 + j]);
    }
    let mut c = [[0f32; 4]; 4];
    for j in 0..4 {
        for k in 0..4 {
            c[j][k] = mix[8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k];
        }
        let m = c[j].iter().cloned().fold(f32::MIN, f32::max);
        let mut s = 0.0;
        for k in 0..4 {
            c[j][k] = (c[j][k] - m).exp();
            s += c[j][k];
        }
        for k in 0..4 {
            c[j][k] = c[j][k] / s + eps;
        }
    }
    let colnorm = |c: &mut [[f32; 4]; 4]| {
        for k in 0..4 {
            let s: f32 = (0..4).map(|j| c[j][k]).sum();
            for j in 0..4 {
                c[j][k] /= s + eps;
            }
        }
    };
    colnorm(&mut c);
    for _ in 1..iters {
        for j in 0..4 {
            let s: f32 = c[j].iter().sum();
            for k in 0..4 {
                c[j][k] /= s + eps;
            }
        }
        colnorm(&mut c);
    }
    let mut comb = [0f32; 16];
    for j in 0..4 {
        for k in 0..4 {
            comb[j * 4 + k] = c[j][k];
        }
    }
    (pre, post, comb)
}

/// FP8 E4M3 round trip (round to nearest even, saturate at 448), by enumeration of the representable values.
pub fn fp8_e4m3_round(v: f32) -> f32 {
    let mut vals = vec![0.0f64];
    for m in 1..8 {
        vals.push(m as f64 * 2f64.powi(-9));
    }
    for e in -6..=8 {
        for m in 0..8 {
            let x = (1.0 + m as f64 / 8.0) * 2f64.powi(e);
            if x <= 448.0 {
                vals.push(x);
            }
        }
    }
    let a = (v.abs() as f64).min(448.0);
    let mut bi = 0;
    let mut bd = f64::MAX;
    for (i, x) in vals.iter().enumerate() {
        let d = (x - a).abs();
        if d < bd || (d == bd && i % 2 == 0) {
            bd = d;
            bi = i;
        }
    }
    let r = vals[bi] as f32;
    if v < 0.0 { -r } else { r }
}
/// FP4 E2M1 round trip (0, .5, 1, 1.5, 2, 3, 4, 6), ties to the even code.
pub fn fp4_e2m1_round(v: f32) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let a = v.abs().min(6.0);
    let mut bi = 0;
    let mut bd = f32::MAX;
    for (i, x) in V.iter().enumerate() {
        let d = (x - a).abs();
        if d < bd || (d == bd && i % 2 == 0) {
            bd = d;
            bi = i;
        }
    }
    if v < 0.0 { -V[bi] } else { V[bi] }
}

/// Exact top-k with the same output order as the GPU radix kernel: elements above the k-th value in index order, then ties in index order.
pub fn topk_indices(scores: &[f32], k: usize) -> Vec<usize> {
    if scores.len() <= k {
        return (0..scores.len()).collect();
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap().then(a.cmp(b)));
    let thr = scores[order[k - 1]];
    let mut out: Vec<usize> = (0..scores.len()).filter(|i| scores[*i] > thr).collect();
    let need = k - out.len();
    out.extend((0..scores.len()).filter(|i| scores[*i] == thr).take(need));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn golden(name: &str) -> Option<(Vec<u8>, Vec<f32>)> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden");
        let b = std::fs::read(dir.join(format!("{name}.blocks"))).ok()?;
        let d = std::fs::read(dir.join(format!("{name}.deq"))).ok()?;
        let f = d.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Some((b, f))
    }

    #[test]
    fn dequant_matches_gguf_python_golden() {
        let cases = [
            ("q8_0", QType::Q8_0), ("q2_k", QType::Q2K), ("q6_k", QType::Q6K), ("iq4_nl", QType::Iq4Nl), ("mxfp4", QType::Mxfp4),
            ("iq2_xxs", QType::Iq2Xxs), ("iq2_xs", QType::Iq2Xs), ("iq2_s", QType::Iq2S), ("iq3_xxs", QType::Iq3Xxs), ("iq3_s", QType::Iq3S),
        ];
        for (name, t) in cases {
            let (blocks, deq) = golden(name).expect("golden files missing, run tools/make_golden.py");
            let k = deq.len();
            let got = dequant_row(t, &blocks, k);
            let amax = deq.iter().fold(0f32, |m, v| m.max(v.abs()));
            let err = got.iter().zip(&deq).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(err <= 2e-6 * amax, "{name}: max error {err} vs max abs {amax}");
        }
    }

    #[test]
    fn act_quant_error_is_half_a_step() {
        let x: Vec<f32> = (0..320).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.173).collect();
        let (q, d) = act_quant(&x);
        let back = act_dequant(&q, &d);
        for (i, (a, b)) in x.iter().zip(&back).enumerate() {
            assert!((a - b).abs() <= 0.5001 * d[i / 32] + 1e-9);
        }
    }

    #[test]
    fn quantized_activation_matvec_is_close_to_float() {
        let (blocks, _) = golden("iq3_xxs").unwrap();
        let rb = QType::Iq3Xxs.row_bytes(512);
        let rows = 8;
        let w: Vec<u8> = blocks[..rows * rb].to_vec();
        let x: Vec<f32> = (0..512).map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.1).collect();
        let a = matvec(QType::Iq3Xxs, &w, rows, 512, &x, false);
        let b = matvec(QType::Iq3Xxs, &w, rows, 512, &x, true);
        for (u, v) in a.iter().zip(&b) {
            assert!((u - v).abs() <= 0.02 * (u.abs() + 1.0), "{u} vs {v}");
        }
    }

    #[test]
    fn sinkhorn_is_doubly_stochastic() {
        let mut mix = [0f32; 24];
        let mut base = [0f32; 24];
        for i in 0..24 {
            mix[i] = ((i as f32) * 1.3).sin() * 2.0;
            base[i] = ((i as f32) * 0.7).cos() * 0.3;
        }
        let (pre, post, comb) = hc_sinkhorn(&mix, &[0.7, 1.1, 0.9], &base, 1e-6, 20);
        assert!(pre.iter().all(|p| *p > 0.0 && *p < 1.01) && post.iter().all(|p| *p > 0.0 && *p < 2.0));
        for j in 0..4 {
            let rs: f32 = (0..4).map(|k| comb[j * 4 + k]).sum();
            let cs: f32 = (0..4).map(|k| comb[k * 4 + j]).sum();
            assert!((rs - 1.0).abs() < 1e-3 && (cs - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn router_picks_by_biased_score_and_weights_by_plain_score() {
        let logits: Vec<f32> = (0..384).map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.4).collect();
        let mut bias = vec![0f32; 384];
        bias[5] = 100.0; // forces expert 5 to be picked, but its weight must not contain the bias
        let (idx, w) = route_topk(&logits, Some(&bias), 6, 1.5);
        assert_eq!(idx[0], 5);
        assert_eq!(idx.len(), 6);
        let s: f32 = w.iter().sum();
        assert!((s - 1.5).abs() < 1e-4);
    }

    #[test]
    fn qat_roundtrips_and_topk_order() {
        assert_eq!(fp8_e4m3_round(1.0625), 1.0);
        assert_eq!(fp8_e4m3_round(1000.0), 448.0);
        assert_eq!(fp4_e2m1_round(0.75), 1.0);
        assert_eq!(fp4_e2m1_round(2.5), 2.0);
        let sc = [3.0, 1.0, 3.0, 2.0, 3.0, 2.0];
        assert_eq!(topk_indices(&sc, 4), vec![0, 2, 4, 3]); // above threshold none, ties of 3 in index order, then first 2
    }

    #[test]
    fn yarn_without_original_length_is_plain_rope() {
        let f = yarn_inv_freq(64, 10000.0, 0, 16.0, 32.0, 1.0);
        assert!((f[0] - 1.0).abs() < 1e-12);
        assert!((f[31] - 10000f64.powf(-62.0 / 64.0)).abs() < 1e-12);
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        let y0 = x;
        rope(&mut x, 7.0, &[0.5, 0.1], false);
        rope(&mut x, 7.0, &[0.5, 0.1], true);
        for i in 0..4 {
            assert!((x[i] - y0[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn rope_angle_in_f64_at_a_million_positions() {
        // YaRN table of the compressed layers, position 1,048,575: an f32 product would be off by about 0.06 rad
        let f = yarn_inv_freq(64, 160000.0, 65536, 16.0, 32.0, 1.0);
        let mut x = [1.0f32, 0.0];
        rope(&mut x, 1_048_575.0, &f[..1], false);
        let ang = 1_048_575.0f64 * f[0];
        assert!((x[0] as f64 - ang.cos()).abs() < 2e-7 && (x[1] as f64 - ang.sin()).abs() < 2e-7);
    }

    fn read_f64(path: &str) -> Option<Vec<f64>> {
        let b = std::fs::read(format!("{}/fixtures/{}", env!("CARGO_MANIFEST_DIR"), path)).ok()?;
        Some(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    #[test]
    fn yarn_tables_match_reference_fixture() {
        // fixtures/geom_rope_tables comes from engine/reference (float64 truth, tolerance 1e-12)
        let (Some(yarn), Some(swa)) = (read_f64("geom_rope_tables/out_inv_freq_yarn.bin"), read_f64("geom_rope_tables/out_inv_freq_swa.bin")) else { return };
        let a = yarn_inv_freq(64, 160000.0, 65536, 16.0, 32.0, 1.0);
        let b = yarn_inv_freq(64, 10000.0, 0, 16.0, 32.0, 1.0);
        for i in 0..32 {
            assert!((a[i] - yarn[i]).abs() <= 1e-12 * yarn[i].abs(), "yarn {i}");
            assert!((b[i] - swa[i]).abs() <= 1e-12 * swa[i].abs(), "swa {i}");
        }
    }
}
