//! Weight formats of the model. The numbers are GGUF tensor type ids (also the ids used by the CUDA code).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum QType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2K = 10,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Bf16 = 30,
    Mxfp4 = 39,
    /// our own repack of Q8_0 for dense GPU weights: all int8 blocks of the matrix first, then all half scales
    Q8_0Soa = 200,
}

impl QType {
    pub fn from_ggml(id: i32) -> Option<QType> {
        use QType::*;
        Some(match id {
            0 => F32,
            1 => F16,
            8 => Q8_0,
            10 => Q2K,
            14 => Q6K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            30 => Bf16,
            39 => Mxfp4,
            200 => Q8_0Soa,
            _ => return None,
        })
    }
    /// weights per block (1 for the plain float types)
    pub fn block_k(self) -> usize {
        use QType::*;
        match self {
            F32 | F16 | Bf16 => 1,
            Q8_0 | Q8_0Soa | Iq4Nl | Mxfp4 => 32,
            _ => 256,
        }
    }
    /// bytes per block
    pub fn block_bytes(self) -> usize {
        use QType::*;
        match self {
            F32 => 4,
            F16 | Bf16 => 2,
            Q8_0 | Q8_0Soa => 34,
            Q2K => 84,
            Q6K => 210,
            Iq2Xxs => 66,
            Iq2Xs => 74,
            Iq2S => 82,
            Iq3Xxs => 98,
            Iq3S => 110,
            Iq4Nl => 18,
            Mxfp4 => 17,
        }
    }
    pub fn row_bytes(self, k: usize) -> usize {
        assert!(k % self.block_k() == 0, "row length {k} not a multiple of the block size {}", self.block_k());
        k / self.block_k() * self.block_bytes()
    }
    pub fn name(self) -> &'static str {
        use QType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Bf16 => "BF16",
            Q8_0 => "Q8_0",
            Q8_0Soa => "Q8_0_SOA",
            Q2K => "Q2_K",
            Q6K => "Q6_K",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq2S => "IQ2_S",
            Iq3Xxs => "IQ3_XXS",
            Iq3S => "IQ3_S",
            Iq4Nl => "IQ4_NL",
            Mxfp4 => "MXFP4",
        }
    }
    /// bits per weight including scales
    pub fn bits_per_weight(self) -> f64 {
        8.0 * self.block_bytes() as f64 / self.block_k() as f64
    }
}

/// Repack natural Q8_0 rows (34 byte blocks) into the SoA layout the GPU kernels read with aligned 16 byte loads.
pub fn repack_q8_0_soa(natural: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let nb = rows * (k / 32);
    assert_eq!(natural.len(), nb * 34);
    let mut out = vec![0u8; nb * 34];
    for b in 0..nb {
        out[b * 32..b * 32 + 32].copy_from_slice(&natural[b * 34 + 2..b * 34 + 34]);
        out[nb * 32 + b * 2..nb * 32 + b * 2 + 2].copy_from_slice(&natural[b * 34..b * 34 + 2]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_matches_ggml() {
        // ggml: Q2_K 84 B / 256, Q6_K 210, IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, IQ3_S 110, IQ4_NL 18 / 32, MXFP4 17 / 32, Q8_0 34 / 32
        assert_eq!(QType::Iq2Xxs.row_bytes(5120), 20 * 66);
        assert_eq!(QType::Mxfp4.row_bytes(5120), 160 * 17);
        assert!((QType::Iq2Xxs.bits_per_weight() - 2.0625).abs() < 1e-9);
        assert!((QType::Iq3S.bits_per_weight() - 3.4375).abs() < 1e-9);
        for id in [0, 1, 8, 10, 14, 16, 17, 18, 20, 21, 22, 30, 39, 200] {
            assert_eq!(QType::from_ggml(id).unwrap() as i32, id);
        }
    }
}
