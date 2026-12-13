//! Number formats of the official V4.1 checkpoint and a minimal safetensors reader.
//!
//! Used by the toy converter only (the real model comes as GGUF). Written from the format definitions:
//! e4m3 (fp8), e8m0 (power of two scale byte), e2m1 (fp4, two per byte, LOW nibble = even element), bf16.

use std::collections::HashMap;
use std::path::Path;

pub fn e4m3_value(code: u8) -> f32 {
    let s = if code & 0x80 != 0 { -1.0f64 } else { 1.0 };
    let e = ((code >> 3) & 0xF) as i32;
    let m = (code & 7) as f64;
    if e == 0xF && (code & 7) == 7 {
        return f32::NAN;
    }
    let v = if e == 0 { s * (m / 8.0) * 2f64.powi(1 - 7) } else { s * (1.0 + m / 8.0) * 2f64.powi(e - 7) };
    v as f32
}

/// scale byte to value 2^(b-127), 255 is NaN
pub fn e8m0_value(b: u8) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    2f64.powi(b as i32 - 127) as f32
}

pub const FP4_VALUES: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[derive(Clone, Debug)]
pub struct StInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
    pub file: usize,
}

/// All `*.safetensors` files of a folder, merged. The data stays in memory (toy sized files only).
pub struct StSet {
    pub tensors: HashMap<String, StInfo>,
    files: Vec<Vec<u8>>,
    bases: Vec<usize>,
}

impl StSet {
    pub fn open_dir(dir: &Path) -> Result<StSet, String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        names.sort();
        if names.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()));
        }
        let mut set = StSet { tensors: HashMap::new(), files: vec![], bases: vec![] };
        for p in names {
            let buf = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if buf.len() < 8 {
                return Err(format!("{}: too short", p.display()));
            }
            let n = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
            if 8 + n > buf.len() {
                return Err(format!("{}: header larger than file", p.display()));
            }
            let h: serde_json::Value = serde_json::from_slice(&buf[8..8 + n]).map_err(|e| format!("{}: {e}", p.display()))?;
            let idx = set.files.len();
            for (k, v) in h.as_object().ok_or("header is not an object")? {
                if k == "__metadata__" {
                    continue;
                }
                let offs = v["data_offsets"].as_array().ok_or("data_offsets")?;
                let (a, b) = (offs[0].as_u64().ok_or("offset")? as usize, offs[1].as_u64().ok_or("offset")? as usize);
                if 8 + n + b > buf.len() || a > b {
                    return Err(format!("{k}: data range outside the file"));
                }
                let shape = v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
                set.tensors.insert(k.clone(), StInfo { dtype: v["dtype"].as_str().unwrap_or("").to_string(), shape, start: a, end: b, file: idx });
            }
            set.bases.push(8 + n);
            set.files.push(buf);
        }
        Ok(set)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn raw(&self, name: &str) -> Result<(&StInfo, &[u8]), String> {
        let i = self.tensors.get(name).ok_or_else(|| format!("tensor {name} not in the checkpoint"))?;
        let base = self.bases[i.file];
        Ok((i, &self.files[i.file][base + i.start..base + i.end]))
    }

    pub fn f32s(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (i, b) = self.raw(name)?;
        let v = match i.dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "BF16" => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            d => return Err(format!("{name}: dtype {d} is not a float tensor")),
        };
        Ok((i.shape.clone(), v))
    }

    /// raw 16 bit patterns of a BF16 tensor
    pub fn bf16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let (i, b) = self.raw(name)?;
        if i.dtype != "BF16" {
            return Err(format!("{name}: not BF16"));
        }
        Ok((i.shape.clone(), b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()))
    }

    /// fp8 weight [o, i] with 32x32 block scales stored in `<name minus weight>scale`
    pub fn fp8_block(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (i, codes) = self.raw(name)?;
        if i.dtype != "F8_E4M3" || i.shape.len() != 2 {
            return Err(format!("{name}: expected a 2d F8_E4M3 tensor"));
        }
        let sname = format!("{}scale", &name[..name.len() - "weight".len()]);
        let (si, sb) = self.raw(&sname)?;
        let (o, n) = (i.shape[0], i.shape[1]);
        let sc = si.shape[1];
        let mut out = vec![0f32; o * n];
        for r in 0..o {
            for c in 0..n {
                let s = e8m0_value(sb[(r / 32) * sc + c / 32]);
                out[r * n + c] = e4m3_value(codes[r * n + c]) * s;
            }
        }
        Ok((i.shape.clone(), out))
    }

    /// fp8 rows with 1x32 scales (the Engram table)
    pub fn fp8_rows(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (i, codes) = self.raw(name)?;
        let sname = format!("{}scale", &name[..name.len() - "weight".len()]);
        let (si, sb) = self.raw(&sname)?;
        let (rows, d) = (i.shape[0], i.shape[1]);
        let sc = si.shape[1];
        let mut out = vec![0f32; rows * d];
        for r in 0..rows {
            for c in 0..d {
                out[r * d + c] = e4m3_value(codes[r * d + c]) * e8m0_value(sb[r * sc + c / 32]);
            }
        }
        Ok((i.shape.clone(), out))
    }

    /// fp4 expert weight: packed [o, i/2] (low nibble = even element) plus e8m0 bytes [o, i/32]. Returns (o, i, nibbles o*i, scale bytes)
    pub fn fp4(&self, name: &str) -> Result<(usize, usize, Vec<u8>, Vec<u8>), String> {
        let (i, packed) = self.raw(name)?;
        let sname = format!("{}scale", &name[..name.len() - "weight".len()]);
        let (_, sb) = self.raw(&sname)?;
        let (o, half) = (i.shape[0], i.shape[1]);
        let mut nib = vec![0u8; o * half * 2];
        for (k, b) in packed.iter().enumerate() {
            nib[2 * k] = b & 0xF;
            nib[2 * k + 1] = b >> 4;
        }
        Ok((o, half * 2, nib, sb.to_vec()))
    }
}
