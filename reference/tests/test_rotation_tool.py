"""offline sanity of the Hadamard check: the statistic must tell a rotated copy from an unrotated one"""
import os, sys, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pymref import numerics as nm
try:
    import check_expert_rotation as c
except Exception:      # needs the optional `gguf` package
    c = None


@unittest.skipIf(c is None, "needs the gguf package (tools venv)")
class RotationStatistic(unittest.TestCase):
    def test_hadamard_is_orthonormal_and_involutive(self):
        x = np.random.default_rng(0).normal(size=(5, 512))
        for b in (32, 64, 256):
            y = c.hadamard_blocks(x, b)
            self.assertTrue(np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1)))
            self.assertTrue(np.allclose(c.hadamard_blocks(y, b), x))

    def test_statistic_separates_rotated_from_plain(self):
        rng = np.random.default_rng(1)
        w = rng.normal(size=(64, 512)) * (1 + 4 * (rng.random((64, 512)) > 0.98))    # a few outliers
        deq = lambda m: nm.dequantize_weight_fp4(*nm.quantize_weight_fp4(m))
        plain, rotated = deq(w), deq(c.hadamard_blocks(w, 256))
        self.assertGreater(c.cos(w, plain), 0.97)
        self.assertLess(abs(c.cos(w, rotated)), 0.2)
        self.assertGreater(c.cos(c.hadamard_blocks(w, 256), rotated), 0.97)


if __name__ == "__main__":
    unittest.main()
