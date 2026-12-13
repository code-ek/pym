import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import torch, sympy, PIL  # noqa
    HAVE = True
except Exception:
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch, sympy, pillow (venv) -
class OfficialDiff(unittest.TestCase):
    def test_against_official_model_py(self):
        import official_diff
        if not os.path.isdir(official_diff.DEFAULT_OFFICIAL):
            self.skipTest("official inference code not cloned")
        res = official_diff.run(verbose=False)
        worst = max(res.values())
        self.assertLess(worst, 2e-4, sorted(res.items(), key=lambda kv: -kv[1])[:3])
        self.assertGreater(len(res), 60)


if __name__ == "__main__":
    unittest.main()
