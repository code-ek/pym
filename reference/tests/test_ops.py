import os, sys, json, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pymref import ops, ModelConfig
from pymref.engram import EngramLayout
from pymref.weights import tensor_specs


class Ops(unittest.TestCase):
    def test_ring_equals_positions(self):
        """official ring buffer storage and absolute position storage give the same attention"""
        rng = np.random.default_rng(0)
        win, hd, H = 8, 16, 2
        kv_all = rng.normal(size=(40, hd))
        sink = rng.normal(size=H)
        for T in (3, 8, 13):                                   # prefill from 0
            q = rng.normal(size=(T, H, hd))
            a = ops.sparse_attn(q, kv_all[:T], sink, ops.window_idxs_ring_prefill(T, win), 0.25)
            b = ops.sparse_attn(q, kv_all[:T], sink, ops.window_idxs_positions(np.arange(T), win), 0.25)
            self.assertTrue(np.allclose(a, b, atol=1e-12))
        for pos in (0, 5, 7, 8, 9, 21, 39):                    # decode: ring slot = position % win
            ring = np.zeros((win, hd))
            for p in range(max(0, pos - win + 1), pos + 1):
                ring[p % win] = kv_all[p]
            q = rng.normal(size=(1, H, hd))
            a = ops.sparse_attn(q, ring, sink, ops.window_idxs_ring_decode(pos, win), 0.25)
            b = ops.sparse_attn(q, kv_all[: pos + 1], sink, ops.window_idxs_positions(np.array([pos]), win), 0.25)
            self.assertTrue(np.allclose(a, b, atol=1e-12), pos)

    def test_sink_semantics(self):
        q = np.ones((1, 1, 4))
        kv = np.stack([np.ones(4), -np.ones(4)])
        # equal to softmax over [s0, s1, sink] with the sink value being zero
        s = np.array([4.0, -4.0]) * 0.5
        for sink in (-3.0, 0.0, 5.0):
            p = np.exp(np.array([*s, sink]))
            p /= p.sum()
            exp = p[0] * kv[0] + p[1] * kv[1]
            got = ops.sparse_attn(q, kv, np.array([sink]), np.array([[0, 1]]), 0.5)[0, 0]
            self.assertTrue(np.allclose(got, exp))
        self.assertTrue(np.all(ops.sparse_attn(q, kv, np.array([0.0]), np.array([[-1, -1]]), 0.5) == 0))

    def test_hc_comb_is_doubly_stochastic(self):
        rng = np.random.default_rng(1)
        pre, post, comb = ops.hc_split_sinkhorn(rng.normal(size=(5, 24)) * 3, np.array([1., 1., 1.]), rng.normal(size=24), 4, 20, 1e-6)
        self.assertTrue(np.allclose(comb.sum(-2), 1, atol=1e-3))
        self.assertTrue(np.allclose(comb.sum(-1), 1, atol=1e-3))
        self.assertTrue(((post > 0) & (post < 2)).all() and (pre > 0).all())

    def test_rope_inverse_and_norm(self):
        rng = np.random.default_rng(2)
        inv = ops.rope_inv_freq(16, 10000.0, 32, 4.0, 32, 1)
        c, s = ops.rope_cos_sin(np.arange(5) * 1000, inv)
        x = rng.normal(size=(5, 3, 64))
        y = ops.apply_rope_tail(x, c, s, 16)
        self.assertTrue(np.allclose(ops.apply_rope_tail(y, c, s, 16, inverse=True), x))
        self.assertTrue(np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1)))
        self.assertTrue(np.array_equal(y[..., :48], x[..., :48]))      # only the tail rotates

    def test_yarn_matches_plain_when_off(self):
        a = ops.rope_inv_freq(64, 10000.0)
        b = ops.rope_inv_freq(64, 10000.0, 0, 16.0)
        self.assertTrue(np.array_equal(a, b))
        y = ops.rope_inv_freq(64, 160000.0, 65536, 16.0, 32, 1)
        self.assertTrue((y <= ops.rope_inv_freq(64, 160000.0) + 1e-18).all())
        self.assertAlmostEqual(y[-1] * 16, ops.rope_inv_freq(64, 160000.0)[-1], places=15)   # slowest dims divided by factor

    def test_compress_pool_chunk_invariance(self):
        rng = np.random.default_rng(3)
        kv, sc = rng.normal(size=(8, 5)), rng.normal(size=(8, 5))
        one = ops.compress_pool(kv, sc, 2)
        two = np.concatenate([ops.compress_pool(kv[:4], sc[:4], 2), ops.compress_pool(kv[4:], sc[4:], 2)])
        self.assertTrue(np.allclose(one, two))
        # softmax weights sum to one: pooling constant rows gives that constant
        self.assertTrue(np.allclose(ops.compress_pool(np.ones((4, 3)) * 7, sc[:4, :3], 2), 7))

    def test_candidate_blocks(self):
        scores = np.array([[5., 1., 2., 9., 0., -np.inf, -np.inf, -np.inf]])
        clen = np.array([5])
        m = ops.select_candidate_blocks(scores, clen, 2, 2)[0]
        # blocks: [5,1] [2,9] [0,-inf] [-inf,-inf], newest reachable block is index (5-1)//2 = 2 (pinned), best other = block 1 (9)
        self.assertEqual(list(m.astype(int)), [0, 0, 1, 1, 1, 1, 0, 0])
        idx = ops.topk_positions(scores, clen, 3, 100)
        self.assertEqual(list(idx[0]), [100, 102, 103])

    def test_gate_bias_steers_only_selection(self):
        rng = np.random.default_rng(4)
        x, w = rng.normal(size=(3, 6)), rng.normal(size=(5, 6))
        b0 = np.zeros(5)
        wt0, i0, sc0, _ = ops.gate(x, w, b0, 2, route_scale=1.0)
        b1 = np.zeros(5)
        b1[int(np.argmin(sc0[0]))] = 100.0
        wt1, i1, sc1, _ = ops.gate(x, w, b1, 2, route_scale=1.0)
        self.assertIn(int(np.argmin(sc0[0])), i1[0])
        self.assertTrue(np.allclose(sc0, sc1))                         # scores themselves untouched
        self.assertTrue(np.allclose(wt1.sum(-1), 1.0))                 # normalised over the picks

    def test_softplus_threshold(self):
        self.assertAlmostEqual(float(ops.softplus(np.array([25.0]))[0]), 25.0)
        self.assertAlmostEqual(float(ops.softplus(np.array([0.0]))[0]), np.log(2))


class RealGeometry(unittest.TestCase):
    """the spec built from the real config must equal the tensor shapes read from the real safetensors headers"""

    def test_tensor_specs_match_checkpoint(self):
        import re
        cfg = ModelConfig.real()
        cfg.validate()
        man = json.load(open(os.path.join(ROOT, "data", "v41_flash_1017_tensor_shapes.json")))
        real = {}
        for r in man["patterns"]:
            real.setdefault(r["pattern"], set()).add((r["dtype"], tuple(r["shape"])))
        kmap = {"f32": "F32", "bf16": "BF16", "fp8": "F8_E4M3", "fp4": "I8", "fp8r": "F8_E4M3"}
        pat = lambda n: re.sub(r"\.(\d+)\.", ".{N}.", re.sub(r"\.(\d+)\.", ".{N}.", n))
        mine = {}
        for n, k, sh in tensor_specs(cfg):
            sh = list(sh)
            if k == "fp4":
                sh[1] //= 2
            mine.setdefault(pat(n), set()).add((kmap[k], tuple(sh)))
            if k in ("fp8", "fp4", "fp8r"):
                ss = (-(-sh[0] // 32), -(-sh[1] // 32)) if k == "fp8" else (sh[0], (sh[1] * (2 if k == "fp4" else 1)) // 32)
                mine.setdefault(pat(n)[: -len("weight")] + "scale", set()).add(("F8_E8M0", ss))
        self.assertEqual(set(mine), set(real))
        for p in mine:
            self.assertEqual(mine[p], real[p], p)

    def test_engram_rows_match_config(self):
        cfg = ModelConfig.real()
        self.assertEqual(EngramLayout.from_config(cfg).num_embeddings, tuple(cfg.engram_num_embeddings))

    def test_layer_roles(self):
        cfg = ModelConfig.real()
        self.assertEqual(cfg.n_prefill_layer, 20)
        modes = [cfg.attention_mode(l) for l in range(40)]
        self.assertEqual([i for i, m in enumerate(modes) if m == "full"], [2, 8, 14, 20])
        self.assertEqual([i for i, m in enumerate(modes) if m == "reindex"], [24, 28, 32, 36])
        self.assertEqual(modes[:2], ["swa", "swa"])

    def test_token_map_file(self):
        z = np.load(os.path.join(ROOT, "data", "engram_token_map_v41_flash_1017.npz"))
        self.assertEqual(int(z["token_map"].max()) + 1, 99092)
        self.assertEqual(len(z["token_map"]), 129280)


if __name__ == "__main__":
    unittest.main()


class KvBytes(unittest.TestCase):
    def test_global_kv_is_890_bytes_per_token(self):
        # reproduces the tech report figure from the config alone: 3 ratio-2 sources + 1 ratio-1 source
        self.assertEqual(ModelConfig.real().global_kv_bytes_per_token(), 890.0)
