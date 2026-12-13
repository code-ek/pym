//! Serve expert tensors from memory mapped GGUF files (pym-gguf) to the lane. Feature `gguf`.
//! Tensor names follow the files: blk.N.ffn_gate_exps.weight, ffn_up_exps.weight, ffn_down_exps.weight, stacked
//! [in, out, n_experts] so one expert is a contiguous row-major matrix [out rows][in cols] (blocks along `in`).

use crate::quant::Format;
use crate::store::{ExpertSource, Mat};
use pym_gguf::gguf::{GgufSet, TensorRef};
use pym_gguf::GgmlType;

pub fn format_from_ggml(t: GgmlType) -> Option<Format> {
    Some(match t {
        GgmlType::Iq2Xxs => Format::Iq2Xxs,
        GgmlType::Iq2Xs => Format::Iq2Xs,
        GgmlType::Iq2S => Format::Iq2S,
        GgmlType::Iq3Xxs => Format::Iq3Xxs,
        GgmlType::Iq3S => Format::Iq3S,
        GgmlType::Q8_0 => Format::Q8_0,
        GgmlType::Mxfp4 => Format::Mxfp4,
        GgmlType::Iq4Nl => Format::Iq4Nl,
        _ => return None,
    })
}

pub struct GgufExperts<'a> {
    set: &'a GgufSet,
    hidden: usize,
    inter: usize,
    n_experts: usize,
    refs: Vec<[TensorRef; 3]>,
    fmts: Vec<[Format; 3]>,
}

impl<'a> GgufExperts<'a> {
    /// `layers` = layers to expose (0..layers). Every one needs its three expert tensors in the set and a supported type.
    pub fn new(set: &'a GgufSet, layers: usize) -> Result<GgufExperts<'a>, String> {
        let mut refs = vec![];
        let mut fmts = vec![];
        let (mut hidden, mut inter, mut ne) = (0usize, 0usize, 0usize);
        for l in 0..layers {
            let mut r3 = vec![];
            let mut f3 = vec![];
            for (i, role) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
                let name = format!("blk.{l}.{role}.weight");
                let r = set.tensor_ref(&name).ok_or_else(|| format!("{name} not found"))?;
                let info = set.info(r);
                let f = format_from_ggml(info.ty).ok_or_else(|| format!("{name}: type {:?} has no CPU lane kernel", info.ty))?;
                if info.dims.len() != 3 {
                    return Err(format!("{name}: expected 3 dims, got {:?}", info.dims));
                }
                let (cols, rows, n) = (info.dims[0] as usize, info.dims[1] as usize, info.dims[2] as usize);
                let (h, it) = if i == 2 { (rows, cols) } else { (cols, rows) };
                if l == 0 && i == 0 {
                    hidden = h;
                    inter = it;
                    ne = n;
                }
                if (h, it, n) != (hidden, inter, ne) {
                    return Err(format!("{name}: dims {:?} do not match layer 0", info.dims));
                }
                r3.push(r);
                f3.push(f);
            }
            refs.push([r3[0], r3[1], r3[2]]);
            fmts.push([f3[0], f3[1], f3[2]]);
        }
        Ok(GgufExperts { set, hidden, inter, n_experts: ne, refs, fmts })
    }
}

impl ExpertSource for GgufExperts<'_> {
    fn n_layers(&self) -> usize {
        self.refs.len()
    }
    fn n_experts(&self) -> usize {
        self.n_experts
    }
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn format(&self, layer: usize, mat: Mat) -> Format {
        self.fmts[layer][mat as usize]
    }
    fn tensor(&self, layer: usize, expert: usize, mat: Mat) -> &[u8] {
        self.set.expert_data(self.refs[layer][mat as usize], expert as u64).expect("expert data readable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffn::expert_ffn_reference;
    use crate::store::SyntheticSource;
    use pym_gguf::gguf::{Builder, OpenOptions};

    #[test]
    fn serves_experts_from_a_gguf_file_identically() {
        // build a tiny GGUF file with 2 layers x 3 experts out of the synthetic generator and read it back through the adapter
        let (hidden, inter, ne) = (256usize, 512usize, 3usize);
        let src = SyntheticSource::new(2, ne, hidden, inter, [Format::Iq2Xxs, Format::Iq2Xxs, Format::Iq3Xxs], 4);
        let mut b = Builder::new();
        for l in 0..2 {
            for (role, mat, ty, dims) in [
                ("ffn_gate_exps", Mat::Gate, GgmlType::Iq2Xxs, [hidden as u64, inter as u64, ne as u64]),
                ("ffn_up_exps", Mat::Up, GgmlType::Iq2Xxs, [hidden as u64, inter as u64, ne as u64]),
                ("ffn_down_exps", Mat::Down, GgmlType::Iq3Xxs, [inter as u64, hidden as u64, ne as u64]),
            ] {
                let mut data = vec![];
                for e in 0..ne {
                    data.extend_from_slice(src.tensor(l, e, mat));
                }
                b = b.tensor(&format!("blk.{l}.{role}.weight"), &dims, ty, data);
            }
        }
        let dir = std::env::temp_dir().join(format!("pym_cpu_gguf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.gguf");
        std::fs::write(&path, b.build()).unwrap();
        let set = GgufSet::open_paths(&[&path], OpenOptions::default()).unwrap();
        let ex = GgufExperts::new(&set, 2).unwrap();
        assert_eq!((ex.hidden(), ex.inter(), ex.n_experts(), ex.n_layers()), (hidden, inter, ne, 2));
        for l in 0..2 {
            for e in 0..ne {
                for m in [Mat::Gate, Mat::Up, Mat::Down] {
                    assert_eq!(ex.tensor(l, e, m), src.tensor(l, e, m));
                }
            }
        }
        let x: Vec<f32> = (0..hidden).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        assert_eq!(expert_ffn_reference(&ex, 1, 2, &x, 1.0, None, true), expert_ffn_reference(&src, 1, 2, &x, 1.0, None, true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsupported_types_are_reported() {
        assert_eq!(format_from_ggml(GgmlType::Q4K), None);
        assert_eq!(format_from_ggml(GgmlType::Mxfp4), Some(Format::Mxfp4));
    }
}
