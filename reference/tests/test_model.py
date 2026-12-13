import json, os, subprocess, sys, tempfile, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pymref import ModelConfig, Model, toy_weights, FP32, OFFICIAL, Dumper, clone_global_only
from pymref.cli import GOLDEN, GOLDEN_PROMPT, fingerprint
from pymref import weights as wmod

CFG = ModelConfig.toy()
W = toy_weights(CFG)


def fwd(m, ids, n=64, **kw):
    st = m.new_session(n)
    return st, m.forward(st, ids, 0, all_logits=True, **kw)


class Determinism(unittest.TestCase):
    def test_same_logits_twice_bitwise(self):
        m = Model(CFG, W, FP32)
        a = fwd(m, GOLDEN_PROMPT)[1]["logits"]
        b = fwd(Model(CFG, toy_weights(CFG), FP32), GOLDEN_PROMPT)[1]["logits"]
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.isfinite(a).all())

    def test_matches_golden(self):
        g = np.load(GOLDEN)
        fp = json.loads(bytes(g["fingerprint"]).decode())
        now = fingerprint(W)
        self.assertEqual(set(fp), set(now))
        for k in fp:
            self.assertAlmostEqual(fp[k], now[k], delta=1e-8 * (1 + abs(fp[k])), msg=k)
        m = Model(CFG, W, FP32)
        out = fwd(m, list(g["prompt"]))[1]
        self.assertTrue(np.allclose(out["logits"], g["logits"], rtol=1e-8, atol=1e-8))
        self.assertTrue(np.allclose(out["main_hidden"], g["main_hidden"], rtol=1e-8, atol=1e-8))
        self.assertEqual(m.generate_greedy(list(g["prompt"]), 8), list(g["greedy"]))

    def test_weights_survive_npz(self):
        with tempfile.TemporaryDirectory() as d:
            wmod.save_npz(W, d + "/w.npz")
            W2 = wmod.load_npz(d + "/w.npz")
        for k in ("layers.2.attn.wq_b.weight", "layers.3.ffn.experts.5.w2.weight", "layers.1.engram.embed.weight", "embed.weight"):
            self.assertTrue(np.array_equal(W.get(k), W2.get(k)))

    def test_toy_covers_all_branches(self):
        """the toy must exercise: every attention mode, candidate restriction, engram, swiglu clamp, image path, dspark"""
        cfg = CFG
        self.assertEqual("".join({"swa": "S", "full": "F", "reindex": "I", "reuse": "R"}[cfg.attention_mode(l)] for l in range(cfg.n_layers)), "SSFRFI")
        self.assertTrue(cfg.candidate_topk_blocks * cfg.candidate_block_size >= cfg.index_topk)
        self.assertTrue(cfg.engram_layer_ids and cfg.vision_enabled and cfg.dspark_block_size)


class Consistency(unittest.TestCase):
    def setUp(self):
        self.m = Model(CFG, W, FP32)
        rng = np.random.default_rng(5)
        self.ids = rng.integers(3, 500, size=47)

    def test_chunked_prefill_equals_one_shot(self):
        m = self.m
        _, one = fwd(m, self.ids)
        for cuts in ([20, 27], [1, 7, 8, 31], [46, 1]):
            st = m.new_session(64)
            rows, s = [], 0
            for c in cuts:
                rows.append(m.forward(st, self.ids[s:s + c], s, all_logits=True)["logits"])
                s += c
            self.assertTrue(np.allclose(np.concatenate(rows), one["logits"], rtol=1e-9, atol=1e-9), cuts)

    def test_decode_equals_recompute(self):
        m = self.m
        _, full = fwd(m, self.ids)
        st = m.new_session(64)
        m.forward(st, self.ids[:30], 0)
        for i in range(30, len(self.ids)):
            o = m.forward(st, self.ids[i:i + 1], i)
            self.assertTrue(np.allclose(o["logits"][-1], full["logits"][i], rtol=1e-9, atol=1e-9), i)

    def test_future_tokens_do_not_change_past_logits(self):
        m = self.m
        a = fwd(m, self.ids[:30])[1]["logits"]
        b = fwd(m, self.ids)[1]["logits"][:30]
        self.assertTrue(np.allclose(a, b, rtol=1e-9, atol=1e-9))

    def test_numerics_profiles_stay_finite(self):
        o = fwd(Model(CFG, W, OFFICIAL), self.ids)[1]["logits"]
        self.assertTrue(np.isfinite(o).all())


class BoundedReplay(unittest.TestCase):
    """yoco / SWA bounded replay: the decoder half only runs for the last `keep` rows"""

    def setUp(self):
        self.m = Model(CFG, W, FP32)
        self.ids = np.random.default_rng(6).integers(3, 500, size=44)

    def test_keep_large_enough_is_exact(self):
        # consumer depth 2 layers, window 8: last row exact once keep >= (8-1)*2+1 = 15
        m = self.m
        _, full = fwd(m, self.ids)
        st = m.new_session(64)
        r = m.forward(st, self.ids, 0, all_logits=True, yoco_keep=16)
        self.assertEqual(len(r["rows"]), 16)
        self.assertTrue(np.allclose(r["logits"][-1], full["logits"][-1], rtol=1e-9, atol=1e-9))
        # the window caches that decode reads are exact too
        nxt = 17
        a = m.forward(st, [nxt], len(self.ids))["logits"][-1]
        st2 = m.new_session(64)
        m.forward(st2, self.ids, 0)
        b = m.forward(st2, [nxt], len(self.ids))["logits"][-1]
        self.assertTrue(np.allclose(a, b, rtol=1e-9, atol=1e-9))

    def test_short_keep_is_an_approximation(self):
        m = self.m
        _, full = fwd(m, self.ids)
        r = m.forward(m.new_session(64), self.ids, 0, all_logits=True, yoco_keep=8)
        self.assertFalse(np.allclose(r["logits"][-1], full["logits"][-1], rtol=1e-6, atol=1e-6))
        self.assertTrue(np.isfinite(r["logits"]).all())     # and no NaN row was ever read

    def test_encoder_rows_unchanged(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a, b = Dumper(d1), Dumper(d2)
            self.m.forward(self.m.new_session(64), self.ids, 0, dump=a, yoco_keep=16)
            self.m.forward(self.m.new_session(64), self.ids, 0, dump=b)
            a.close()
            b.close()
            for l in range(CFG.n_prefill_layer):
                x = np.fromfile(f"{d1}/L{l}_layer_out.f32", np.float32)
                y = np.fromfile(f"{d2}/L{l}_layer_out.f32", np.float32)
                self.assertTrue(np.array_equal(x, y), l)
            x = np.fromfile(f"{d1}/L{CFG.n_prefill_layer}_layer_out.f32", np.float32)
            self.assertEqual(x.size, 16 * CFG.hc_mult * CFG.dim)


class PrefixCacheReplay(unittest.TestCase):
    """SWA bounded replay after a prefix cache hit (global KV cached, window KV missing), tech report 3.2.2"""

    def setUp(self):
        self.m = Model(CFG, W, FP32)
        self.ids = np.random.default_rng(8).integers(3, 500, size=47)
        self.P = 40

    def _replay(self, s):
        m, P = self.m, self.P
        donor = m.new_session(64)
        m.forward(donor, self.ids[:P], 0)
        st = clone_global_only(donor, m, P)
        return m.forward(st, self.ids[s:], s, all_logits=True, window_floor=s), st

    def test_replay_from_zero_is_exact(self):
        _, full = fwd(self.m, self.ids)
        out, st = self._replay(0)
        self.assertTrue(np.allclose(out["logits"], full["logits"], rtol=1e-9, atol=1e-9))
        self.assertEqual(st.comp_n[2], len(self.ids) // 2)          # nothing was added to the global KV twice

    def test_dependency_cone_bound(self):
        # last row depends on rows down to T-1-(window-1)*n_layers = 4, replaying from there is exact, one row later is not
        _, full = fwd(self.m, self.ids)
        cone = len(self.ids) - 1 - (CFG.window_size - 1) * CFG.n_layers
        out, _ = self._replay(cone)
        self.assertTrue(np.allclose(out["logits"][-1], full["logits"][-1], rtol=1e-9, atol=1e-9))
        out, _ = self._replay(cone + 1)
        self.assertFalse(np.allclose(out["logits"][-1], full["logits"][-1], rtol=1e-7, atol=1e-7))
        self.assertTrue(np.isfinite(out["logits"]).all())

    def test_decode_continues_after_replay(self):
        _, full = fwd(self.m, np.concatenate([self.ids, [9]]))
        out, st = self._replay(4)
        o = self.m.forward(st, [9], len(self.ids))
        self.assertTrue(np.allclose(o["logits"][-1], full["logits"][-1], rtol=1e-9, atol=1e-9))


class DumpFormat(unittest.TestCase):
    def test_core_files_and_compare_tool(self):
        tool = os.path.abspath(os.path.join(ROOT, "..", "..", "testbench", "tools", "compare_logits.py"))
        if not os.path.exists(tool):
            self.skipTest("compare_logits.py not found")
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d, num in ((d1, FP32), (d2, FP32)):
                dump = Dumper(d)
                Model(CFG, W, num).forward(Model(CFG, W, num).new_session(64), GOLDEN_PROMPT, 0, dump=dump, all_logits=True)
                dump.close()
            names = sorted(os.listdir(d1))
            for stage in ("embed", "hc_in", "attn_norm", "attn_out", "ffn_norm", "router_logits", "router_topk_ids", "moe_out", "layer_out", "final_norm", "logits"):
                self.assertTrue(any(n.endswith(f"_{stage}.f32") for n in names), stage)
            self.assertTrue(any("_expert_" in n and n.endswith("_out.f32") for n in names))
            r = subprocess.run([sys.executable, "-I", tool, "tensors", d1, d2], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-500:])
            # a biased copy must fail
            x = np.fromfile(f"{d2}/L3_layer_out.f32", np.float32) + 1.0
            x.tofile(f"{d2}/L3_layer_out.f32")
            r = subprocess.run([sys.executable, "-I", tool, "tensors", d1, d2], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)


class Fixtures(unittest.TestCase):
    def test_toy_fixtures_regenerate_identically(self):
        from pymref import fixtures
        committed = os.path.join(ROOT, "fixtures", "toy")
        if not os.path.isdir(committed):
            self.skipTest("fixtures not generated")
        with tempfile.TemporaryDirectory() as d:
            made = fixtures.generate(d, "toy", raw=False)
            for name in made:
                a, _ = fixtures.load(d, name)
                b, meta = fixtures.load(committed, name)
                self.assertEqual(set(a), set(b), name)
                for k in a:
                    self.assertTrue(np.array_equal(a[k], b[k], equal_nan=True), (name, k))

    def test_fixtures_are_consistent_with_ops(self):
        """a fixture compared with itself passes, a perturbed output fails"""
        from pymref import fixtures
        committed = os.path.join(ROOT, "fixtures", "toy")
        arrs, meta = fixtures.load(committed, "toy_sparse_attn")
        rep = fixtures.compare(arrs, arrs, meta["tolerance"])
        self.assertTrue(all(v["ok"] for v in rep.values()))
        bad = dict(arrs)
        bad["out_o"] = arrs["out_o"] * 1.01
        self.assertFalse(all(v["ok"] for v in fixtures.compare(bad, arrs, meta["tolerance"]).values()))


class HfLoader(unittest.TestCase):
    def test_load_checkpoint_folder(self):
        with tempfile.TemporaryDirectory() as d:
            wmod.write_checkpoint(W, d)
            W2 = wmod.load_checkpoint(d, CFG, include_mtp=True, include_vision=True)
            self.assertEqual(set(W2.names()), set(W.names()))
            for k in W.names():
                self.assertTrue(np.array_equal(W.get(k), W2.get(k)), k)
            part = wmod.load_checkpoint(d, CFG, layers=[2], only_experts=[1, 3])
            self.assertTrue(any(".experts.3." in n for n in part.names()) and not any(".experts.2." in n for n in part.names()))
            m = Model(CFG, W2, FP32)      # a loaded store runs the model identically
            self.assertTrue(np.array_equal(fwd(m, GOLDEN_PROMPT)[1]["logits"], fwd(Model(CFG, W, FP32), GOLDEN_PROMPT)[1]["logits"]))

    def test_safetensors_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            q = W.q("layers.3.ffn.experts.2.w1.weight")
            s = W.q("layers.2.attn.wq_a.weight")
            wmod.write_safetensors(d + "/a.safetensors", {
                "layers.3.ffn.experts.2.w1.weight": ("I8", q.data), "layers.3.ffn.experts.2.w1.scale": ("F8_E8M0", q.scale),
                "layers.2.attn.wq_a.weight": ("F8_E4M3", s.data), "layers.2.attn.wq_a.scale": ("F8_E8M0", s.scale),
                "norm.weight": ("BF16", W.q("norm.weight").data), "layers.2.attn.attn_sink": ("F32", W.q("layers.2.attn.attn_sink").data)})
            f = wmod.SafetensorsFile(d + "/a.safetensors")
            files = {k: f for k in f.keys()}
            for name, kind in (("layers.3.ffn.experts.2.w1.weight", "fp4"), ("layers.2.attn.wq_a.weight", "fp8"), ("norm.weight", "bf16"), ("layers.2.attn.attn_sink", "f32")):
                got = wmod.qw_from_safetensors(files, name, kind)
                self.assertTrue(np.array_equal(got.dense(), W.get(name)), name)


if __name__ == "__main__":
    unittest.main()
