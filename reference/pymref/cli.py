"""Command line: python3 -m pymref.cli <run|dump|golden|check-golden> [options]"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import ModelConfig, Model, toy_weights, FP32, OFFICIAL, Dumper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(ROOT, "golden", "toy_v1_golden.npz")
GOLDEN_PROMPT = [11, 400, 37, 2, 129 % 512, 73, 300, 5, 5, 218, 9, 460, 31, 31, 88, 140, 7, 360, 12, 99, 250, 18, 3, 477]


def fingerprint(W) -> dict:
    return {k: float(np.sum(W.get(k) * (1.0 + (np.arange(W.get(k).size).reshape(W.get(k).shape) % 7)))) for k in sorted(W.names())
            if not k.endswith("engram.embed.weight")}


def make_golden(path=GOLDEN):
    cfg = ModelConfig.toy()
    W = toy_weights(cfg)
    m = Model(cfg, W, FP32)
    st = m.new_session(64)
    out = m.forward(st, GOLDEN_PROMPT, 0, all_logits=True)
    toks, cur = [], int(np.argmax(out["logits"][-1]))
    spec_ids, spec_conf = [], []
    m.spec_forward(st, cur, out["main_hidden"], 0, prefill=True, main_pos=out["main_pos"])
    for _ in range(8):
        toks.append(cur)
        o = m.forward(st, [cur], st.pos)
        pos = st.pos - 1
        nxt = int(np.argmax(o["logits"][-1]))
        s = m.spec_forward(st, nxt, o["main_hidden"], pos)
        spec_ids.append(s["ids"])
        spec_conf.append(s["confidence"])
        cur = nxt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, prompt=np.array(GOLDEN_PROMPT), logits=out["logits"], main_hidden=out["main_hidden"],
                        greedy=np.array(toks), spec_ids=np.array(spec_ids), spec_conf=np.array(spec_conf),
                        fingerprint=np.frombuffer(json.dumps(fingerprint(W)).encode(), np.uint8))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pymref")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="toy forward + greedy decode, prints timings")
    r.add_argument("--numerics", default="fp32", choices=["fp32", "official"])
    d = sub.add_parser("dump", help="write layer by layer .f32 dumps of the toy model for compare_logits.py tensors")
    d.add_argument("--out", required=True)
    d.add_argument("--level", default="core", choices=["core", "extended"])
    d.add_argument("--numerics", default="fp32", choices=["fp32", "official"])
    d.add_argument("--yoco-keep", type=int, default=None)
    d.add_argument("--tokens", default=None, help="comma separated ids (default: the golden prompt)")
    sub.add_parser("golden", help="(re)write golden/toy_v1_golden.npz")
    sub.add_parser("artifacts", help="rebuild golden, toy fixtures, geom fixtures, toy_model folder (checkpoint + layer dumps)")
    a = ap.parse_args(argv)
    cfg = ModelConfig.toy()
    if a.cmd == "golden":
        print("wrote", make_golden())
        return 0
    if a.cmd == "artifacts":
        from . import fixtures, weights as wmod
        make_golden()
        for sc in ("toy", "geom"):
            fixtures.generate(os.path.join(ROOT, "fixtures", sc), sc, raw=(sc == "toy"))
        W = toy_weights(cfg)
        d = os.path.join(ROOT, "fixtures", "toy_model")
        os.makedirs(d, exist_ok=True)
        wmod.write_checkpoint(W, d + "/hf_style_checkpoint", shards=2)
        for p in (d + "/config.json", d + "/hf_style_checkpoint/config.json"):
            json.dump(cfg.to_dict(), open(p, "w"), indent=1)
        for tag, keep in (("full", None), ("replay16", 16)):
            dump = Dumper(f"{d}/dump_core_{tag}", "core")
            m = Model(cfg, W, FP32)
            m.forward(m.new_session(64), GOLDEN_PROMPT, 0, dump=dump, all_logits=True, yoco_keep=keep)
            dump.close()
        print("artifacts rebuilt under", ROOT)
        return 0
    num = OFFICIAL if getattr(a, "numerics", "fp32") == "official" else FP32
    m = Model(cfg, toy_weights(cfg), num)
    if a.cmd == "run":
        import time
        t = time.time()
        toks = m.generate_greedy(GOLDEN_PROMPT, 8)
        print(cfg.summary())
        print("greedy tokens", toks, f"({time.time() - t:.2f}s, numerics {num.name})")
        return 0
    if a.cmd == "dump":
        ids = [int(x) for x in a.tokens.split(",")] if a.tokens else GOLDEN_PROMPT
        dump = Dumper(a.out, a.level)
        m.forward(m.new_session(64), ids, 0, dump=dump, all_logits=True, yoco_keep=a.yoco_keep)
        dump.close()
        print("wrote", len(dump.manifest), "files to", a.out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
