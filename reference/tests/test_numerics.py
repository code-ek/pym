import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pymref import numerics as nm

try:
    import torch
except Exception:
    torch = None


class Codecs(unittest.TestCase):
    def test_e4m3_table_extremes(self):
        self.assertEqual(nm.E4M3_VALUES[0x7E], 448.0)
        self.assertTrue(np.isnan(nm.E4M3_VALUES[0x7F]))
        self.assertEqual(nm.E4M3_VALUES[0x01], 2.0 ** -9)       # smallest subnormal
        self.assertEqual(nm.E4M3_VALUES[0x08], 2.0 ** -6)       # smallest normal

    def test_fp4_pack_order(self):
        nib = np.array([[1, 2, 15, 7]], np.uint8)
        p = nm.pack_fp4(nib)
        self.assertEqual(list(p[0]), [0x21, 0x7F])             # low nibble = even element
        self.assertTrue(np.array_equal(nm.unpack_fp4(p), nib))

    def test_roundtrip_all_codes(self):
        codes = np.arange(255, dtype=np.uint8)
        codes = codes[codes != 0x7F]
        vals = nm.decode_e4m3(codes)
        self.assertTrue(np.array_equal(nm.decode_e4m3(nm.encode_e4m3(vals)), vals))
        nib = np.arange(16, dtype=np.uint8)
        self.assertTrue(np.array_equal(nm.decode_fp4(nm.encode_fp4(nm.decode_fp4(nib))), nm.decode_fp4(nib)))

    def test_ties_to_even(self):
        # halfway between 1.0 (code 0x38) and 1.125 (0x39) -> even code 0x38 , halfway 1.125..1.25 -> 0x3A
        self.assertEqual(int(nm.encode_e4m3(np.array([1.0625]))[0]), 0x38)
        self.assertEqual(int(nm.encode_e4m3(np.array([1.1875]))[0]), 0x3A)
        # fp4: 0.25 is the tie of 0 and 0.5 -> 0 , 0.75 tie of 0.5 and 1.0 -> 1.0 (code 2) , 5.0 tie of 4 and 6 -> 4? codes 6 and 7 -> even = 6 (4.0)
        self.assertEqual(int(nm.encode_fp4(np.array([0.25]))[0]), 0)
        self.assertEqual(int(nm.encode_fp4(np.array([0.75]))[0]), 2)
        self.assertEqual(int(nm.encode_fp4(np.array([5.0]))[0]), 6)

    def test_saturation(self):
        self.assertEqual(nm.round_e4m3(np.array([1e9]))[0], 448.0)
        self.assertEqual(nm.decode_fp4(nm.encode_fp4(np.array([-100.0])))[0], -6.0)

    def test_bf16(self):
        x = np.array([1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, 3.0e38], np.float32)
        r = nm.to_bf16(x)
        self.assertEqual(r[0], 1.0)                              # tie -> even
        self.assertEqual(r[1], np.float32(1.0 + 2.0 ** -6))      # tie -> even (up)
        self.assertTrue(np.isfinite(r).all())

    def test_scale_pow2_rule(self):
        # 2^ceil(log2(amax/448))
        self.assertEqual(nm.round_scale_pow2(np.array([448.0]), 1 / 448.0)[0], 1.0)
        self.assertEqual(nm.round_scale_pow2(np.array([449.0]), 1 / 448.0)[0], 2.0)
        self.assertEqual(nm.round_scale_pow2(np.array([1e-4]), 1 / 448.0)[0], 2.0 ** -22)

    def test_quantize_weight_close(self):
        rng = np.random.default_rng(0)
        w = rng.normal(size=(70, 96))
        c, s = nm.quantize_weight_fp8(w)
        err = np.linalg.norm(nm.dequantize_weight_fp8(c, s) - w) / np.linalg.norm(w)
        self.assertLess(err, 0.04)
        p, s = nm.quantize_weight_fp4(w[:, :96])
        err = np.linalg.norm(nm.dequantize_weight_fp4(p, s) - w) / np.linalg.norm(w)
        self.assertLess(err, 0.25)


@unittest.skipIf(torch is None, "torch not installed")
class AgainstTorch(unittest.TestCase):
    """our encoders must agree with torch's own float8 / e8m0 / bf16 casts"""

    def test_e4m3_cast(self):
        rng = np.random.default_rng(1)
        x = np.concatenate([rng.normal(size=20000) * 10.0 ** rng.integers(-4, 3, size=20000), np.linspace(-500, 500, 4001)]).astype(np.float32)
        x = np.clip(x, -448, 448)                                # torch casts overflow to NaN, the kernels clamp first
        t = torch.from_numpy(x).to(torch.float8_e4m3fn).float().numpy()
        self.assertTrue(np.array_equal(t, nm.round_e4m3(x).astype(np.float32)))

    def test_bf16_cast(self):
        rng = np.random.default_rng(2)
        x = (rng.normal(size=50000) * 10.0 ** rng.integers(-8, 8, size=50000)).astype(np.float32)
        t = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
        self.assertTrue(np.array_equal(t, nm.to_bf16(x)))

    def test_e8m0_decode(self):
        b = np.arange(255, dtype=np.uint8)
        t = torch.from_numpy(b).view(torch.float8_e8m0fnu).float().numpy()
        self.assertTrue(np.array_equal(t, nm.e8m0_decode(b).astype(np.float32)))

    def test_fp4_table(self):
        if not hasattr(torch, "float4_e2m1fn_x2"):
            self.skipTest("no fp4 dtype")
        # convert.py's table is the contract: nibble -> value
        tbl = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
        self.assertTrue(np.array_equal(np.abs(nm.FP4_VALUES), np.abs(tbl)))
        self.assertTrue(np.array_equal(nm.FP4_VALUES[:8], tbl[:8]) and np.array_equal(nm.FP4_VALUES[9:], tbl[9:]))


if __name__ == "__main__":
    unittest.main()
