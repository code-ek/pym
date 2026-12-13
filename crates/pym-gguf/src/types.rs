//! Tensor element types as numbered in the GGUF format, with their block geometry.
//!
//! A "block" is the smallest group of weights that is stored together with its own scale(s).
//! `block_elems` weights take `block_bytes` bytes. A row of `n` weights needs `n / block_elems` blocks
//! and `n` must be a multiple of `block_elems`.

use crate::error::{invalid, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Mxfp4,
    /// A type number this crate does not know. Descriptors still load, data access is refused.
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(id: u32) -> GgmlType {
        use GgmlType::*;
        match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => Bf16,
            39 => Mxfp4,
            other => Other(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        use GgmlType::*;
        match self {
            F32 => 0,
            F16 => 1,
            Q4_0 => 2,
            Q4_1 => 3,
            Q5_0 => 6,
            Q5_1 => 7,
            Q8_0 => 8,
            Q8_1 => 9,
            Q2K => 10,
            Q3K => 11,
            Q4K => 12,
            Q5K => 13,
            Q6K => 14,
            Q8K => 15,
            Iq2Xxs => 16,
            Iq2Xs => 17,
            Iq3Xxs => 18,
            Iq1S => 19,
            Iq4Nl => 20,
            Iq3S => 21,
            Iq2S => 22,
            Iq4Xs => 23,
            I8 => 24,
            I16 => 25,
            I32 => 26,
            I64 => 27,
            F64 => 28,
            Iq1M => 29,
            Bf16 => 30,
            Mxfp4 => 39,
            Other(n) => n,
        }
    }

    /// Short name as llama.cpp prints it.
    pub fn name(self) -> String {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq3Xxs => "IQ3_XXS",
            Iq1S => "IQ1_S",
            Iq4Nl => "IQ4_NL",
            Iq3S => "IQ3_S",
            Iq2S => "IQ2_S",
            Iq4Xs => "IQ4_XS",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            F64 => "F64",
            Iq1M => "IQ1_M",
            Bf16 => "BF16",
            Mxfp4 => "MXFP4",
            Other(n) => return format!("TYPE_{n}"),
        }
        .to_string()
    }

    /// Parse a name such as `iq2_xs` (case insensitive, underscores optional).
    pub fn from_name(s: &str) -> Option<GgmlType> {
        let want: String = s.chars().filter(|c| *c != '_').collect::<String>().to_ascii_uppercase();
        (0..64u32).map(GgmlType::from_u32).filter(|t| !matches!(t, GgmlType::Other(_))).find(|t| {
            t.name().chars().filter(|c| *c != '_').collect::<String>() == want
        })
    }

    /// Weights per block (1 for plain float and integer types).
    pub fn block_elems(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | Bf16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | Iq4Nl | Mxfp4 => 32,
            Q2K | Q3K | Q4K | Q5K | Q6K | Q8K | Iq2Xxs | Iq2Xs | Iq3Xxs | Iq1S | Iq3S | Iq2S | Iq4Xs | Iq1M => 256,
            Other(_) => 0,
        }
    }

    /// Bytes per block. 0 for unknown types.
    pub fn block_bytes(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | I32 => 4,
            F16 | Bf16 | I16 => 2,
            I8 => 1,
            I64 | F64 => 8,
            Q4_0 | Iq4Nl => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 36,
            Mxfp4 => 17,
            Q2K => 84,
            Q3K => 110,
            Q4K => 144,
            Q5K => 176,
            Q6K => 210,
            Q8K => 292,
            Iq2Xxs => 66,
            Iq2Xs => 74,
            Iq3Xxs => 98,
            Iq1S => 50,
            Iq1M => 56,
            Iq3S => 110,
            Iq2S => 82,
            Iq4Xs => 136,
            Other(_) => 0,
        }
    }

    pub fn is_known(self) -> bool {
        !matches!(self, GgmlType::Other(_))
    }

    /// True when this crate can dequantise the type (see `quant`).
    pub fn is_supported(self) -> bool {
        crate::quant::is_supported(self)
    }

    /// Bytes needed for a row of `n` weights.
    pub fn row_bytes(self, n: usize) -> Result<usize> {
        let be = self.block_elems();
        if be == 0 {
            return invalid(format!("unknown tensor type {}", self.name()));
        }
        if n % be != 0 {
            return invalid(format!("row of {n} weights is not a multiple of the {} block size {be}", self.name()));
        }
        Ok(n / be * self.block_bytes())
    }

    /// Average bits per weight.
    pub fn bits_per_weight(self) -> f64 {
        let be = self.block_elems();
        if be == 0 {
            return 0.0;
        }
        self.block_bytes() as f64 * 8.0 / be as f64
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_roundtrip() {
        for id in 0..64u32 {
            assert_eq!(GgmlType::from_u32(id).to_u32(), id);
        }
    }

    #[test]
    fn bits_per_weight_match_published_values() {
        // llama.cpp documents these: Q8_0 8.5, Q6_K 6.5625, IQ2_XXS 2.0625, IQ2_XS 2.3125,
        // IQ2_S 2.5625, IQ3_XXS 3.0625, IQ3_S 3.4375, IQ4_NL 4.5, MXFP4 4.25, Q2_K 2.625, Q4_K 4.5, Q5_K 5.5
        let table = [
            (GgmlType::Q8_0, 8.5),
            (GgmlType::Q6K, 6.5625),
            (GgmlType::Iq2Xxs, 2.0625),
            (GgmlType::Iq2Xs, 2.3125),
            (GgmlType::Iq2S, 2.5625),
            (GgmlType::Iq3Xxs, 3.0625),
            (GgmlType::Iq3S, 3.4375),
            (GgmlType::Iq4Nl, 4.5),
            (GgmlType::Mxfp4, 4.25),
            (GgmlType::Q2K, 2.625),
            (GgmlType::Q4K, 4.5),
            (GgmlType::Q5K, 5.5),
            (GgmlType::Bf16, 16.0),
        ];
        for (t, bpw) in table {
            assert_eq!(t.bits_per_weight(), bpw, "{t}");
        }
    }

    #[test]
    fn names_parse() {
        assert_eq!(GgmlType::from_name("iq2_xs"), Some(GgmlType::Iq2Xs));
        assert_eq!(GgmlType::from_name("Q4K"), Some(GgmlType::Q4K));
        assert_eq!(GgmlType::from_name("nope"), None);
    }

    #[test]
    fn row_bytes_checks_alignment() {
        assert_eq!(GgmlType::Q8_0.row_bytes(5120).unwrap(), 5120 / 32 * 34);
        assert!(GgmlType::Q6K.row_bytes(100).is_err());
        assert!(GgmlType::Other(77).row_bytes(32).is_err());
    }
}
