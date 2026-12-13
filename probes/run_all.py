#!/usr/bin/env python3
"""run_all.py - one-shot orchestrator for the Pym node probes (M0 and friends).

Builds the probes (or uses prebuilt binaries), runs them in a fixed order with per-probe time limits and one global hard
limit, writes a JSON result file, prints a PASS/FAIL table for the design decisions, and exits. Standard library only.

  python3 run_all.py --mode node   --limit-sec 1500 --out /tmp/pym_probe_results.json     (the paid 2 x A10 node)
  python3 run_all.py --mode colab  --limit-sec 900                                         (free single GPU, indicative only)
  python3 run_all.py --mode node --prebuilt bin                                            (skip the build, binaries from build.sh)

Exit code: 0 design C looks good (or colab mode finished), 1 at least one FAIL, 2 inconclusive (errors or missing data), 3 hard time limit hit.
STATUS: written on a Mac with no nvcc and never run against a real GPU. 
"""
import argparse, json, os, shutil, signal, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
CHILDREN = set()
LOCK = threading.Lock()
RESULT = {"started_unix": T0, "probes": {}, "builds": {}, "env": {}, "decisions": []}
OUT_PATH = None

# ---------------------------------------------------------------- thresholds (the bars, with their source)
BARS = {
    "reduce_p50_us": 25.0,      # architect DESIGN.md M0: wanted
    "reduce_p99_us": 50.0,      # and break-even for twin-GPU lockstep
    "reduce_breakeven_us": 50.0,
    "flag_oneway_us": 10.0,     # PERF_MODEL 4.2 estimates 3 to 7 us, 10 is generous
    "zerocopy_combined_gbs": 40.0,   # DESIGN M0 gate (pull at least 40 GB/s combined)
    "zerocopy_per_link_gbs": 20.0,
    "h2d_per_link_gbs": 20.0,   # old node measured 23 to 26 GB/s per A10 link
    "copy_retained": 0.80,
    "cpu_node_gbs": 40.0,       # old node: 56 GB/s per node on the expert pattern
    "cpu_total_gbs": 150.0,     # old node: 215 GB/s triad at 64 threads
    "cpu_gpu_flag_rt_us": 20.0, # Maya's per-layer host hand-off was 100 to 150 us
    "cpu_gpu_payload_rt_us": 40.0,
}

def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)

def save():
    if OUT_PATH:
        tmp = OUT_PATH + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(RESULT, f, indent=1)
            os.replace(tmp, OUT_PATH)
        except Exception as e:
            print("could not write result file:", e, flush=True)

def kill_all():
    with LOCK:
        for p in list(CHILDREN):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass

def run(cmd, timeout, shell=False, env=None, cwd=None):
    """returns (rc, stdout, stderr, timed_out). Kills the whole process group on timeout."""
    timeout = max(5.0, timeout)
    try:
        p = subprocess.Popen(cmd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True, env=env, cwd=cwd)
    except Exception as e:
        return 127, "", "cannot start: %s" % e, False
    with LOCK:
        CHILDREN.add(p)
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            out, err = p.communicate(timeout=10)
        except Exception:
            out, err = "", ""
        return -9, out or "", err or "", True
    finally:
        with LOCK:
            CHILDREN.discard(p)

def remaining(deadline):
    return deadline - time.time()

# ---------------------------------------------------------------- environment
def capture_env(deadline):
    env = {}
    cmds = {
        "nvidia_smi": "nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pstate,clocks.sm,clocks.max.sm --format=csv",
        "nvidia_smi_topo": "nvidia-smi topo -m",
        "nvcc": "nvcc --version || /usr/local/cuda/bin/nvcc --version",
        "lscpu": "lscpu",
        "numactl": "numactl --hardware",
        "meminfo": "head -5 /proc/meminfo",
        "uname": "uname -a",
        "cgroup_cpu": "cat /sys/fs/cgroup/cpu.max 2>/dev/null; nproc",
    }
    for k, c in cmds.items():
        rc, out, err, to = run(c, 20, shell=True)
        env[k] = (out or err).strip()[:6000]
    return env

def detect_arch(env, forced):
    if forced and forced != "auto":
        return forced
    try:
        lines = env["nvidia_smi"].splitlines()[1:]
        cc = lines[0].split(",")[2].strip().replace(".", "")
        return "sm_" + cc
    except Exception:
        return "sm_86"

# ---------------------------------------------------------------- build
def find_nvcc():
    p = shutil.which("nvcc")
    if p:
        return p
    for c in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.4/bin/nvcc"):
        if os.path.exists(c):
            return c
    return None

def build_all(bindir, arch, deadline, jobs):
    os.makedirs(bindir, exist_ok=True)
    nvcc = find_nvcc()
    cxx = shutil.which("g++") or shutil.which("c++")
    tasks = []
    if nvcc:
        home = os.path.dirname(os.path.dirname(nvcc))
        for name in ("p1_m0", "p2_zerocopy", "p3_copy", "p4b_cpu_gpu_flag", "p5_launch"):
            tasks.append((name, [nvcc, "-O2", "-std=c++17", "-arch=" + arch, "-lineinfo", "-o", os.path.join(bindir, name), os.path.join(HERE, name + ".cu")]))
        tasks.append(("p1b_streamops", [nvcc, "-O2", "-std=c++17", "-arch=" + arch, "-o", os.path.join(bindir, "p1b_streamops"), os.path.join(HERE, "p1b_streamops.cu"),
                                        "-L" + os.path.join(home, "lib64", "stubs"), "-lcuda"]))
    if cxx:
        tasks.append(("p4a_cpu_membw", [cxx, "-O3", "-march=native", "-std=c++17", "-pthread", "-o", os.path.join(bindir, "p4a_cpu_membw"), os.path.join(HERE, "p4a_cpu_membw.cpp")]))
    def one(t):
        name, cmd = t
        t1 = time.time()
        rc, out, err, to = run(cmd, min(240, remaining(deadline) - 30))
        RESULT["builds"][name] = {"rc": rc, "timed_out": to, "seconds": round(time.time() - t1, 1), "stderr_tail": err[-2500:]}
        log("build", name, "rc=%s" % rc, "%.0fs" % (time.time() - t1))
        return rc
    if not nvcc:
        RESULT["builds"]["_nvcc"] = "nvcc not found, GPU probes cannot be built"
        log("WARNING: nvcc not found")
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(one, tasks))
    save()

# ---------------------------------------------------------------- probes
def parse_json_out(out):
    for line in reversed(out.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None

def run_probe(key, bindir, exe, args, timeout, deadline):
    path = os.path.join(bindir, exe)
    if not os.path.exists(path):
        RESULT["probes"][key] = {"status": "not_built"}
        log(key, "SKIPPED (binary missing)")
        return None
    left = remaining(deadline)
    if left < 20:
        RESULT["probes"][key] = {"status": "skipped_global_time_limit"}
        log(key, "SKIPPED (global time limit)")
        return None
    t1 = time.time()
    to = min(timeout, left - 5)
    rc, out, err, timed = run([path] + args, to)
    js = parse_json_out(out)
    rec = js if js is not None else {"status": "no_json"}
    rec["_rc"] = rc; rec["_timed_out"] = timed; rec["_seconds"] = round(time.time() - t1, 1)
    if rc != 0 or js is None:
        rec["_stderr_tail"] = err[-2000:]; rec["_stdout_tail"] = out[-800:]
    RESULT["probes"][key] = rec
    log(key, "rc=%s" % rc, "status=%s" % rec.get("status"), "%.0fs" % rec["_seconds"])
    save()
    return rec

def mem_avail_gib():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                return int(l.split()[1]) / 1048576.0
    except Exception:
        pass
    return 8.0

def run_probes(mode, bindir, deadline, quick):
    avail = mem_avail_gib()
    nodes = 1
    try:
        nodes = max(1, len([d for d in os.listdir("/sys/devices/system/node") if d.startswith("node") and d[4:].isdigit()]))
    except Exception:
        pass
    big = mode == "node"
    gib_node = max(0.25, min(4.0, avail * 0.6 / nodes / 1.0))
    gib_gpu = max(0.5, min(2.0, avail * 0.15))
    q = ["--quick"] if quick else []
    run_probe("p1_m0_auto", bindir, "p1_m0", ["--place", "auto", "--limit-s", "200"] + q, 260, deadline)
    p1 = RESULT["probes"].get("p1_m0_auto") or {}
    two = p1.get("device_count", 1) >= 2
    if two and big:
        for pl in ("gpu0", "gpu1", "other"):
            run_probe("p1_m0_" + pl, bindir, "p1_m0", ["--place", pl, "--quick", "--limit-s", "60"], 90, deadline)
    run_probe("p1b_streamops", bindir, "p1b_streamops", ["--limit-s", "60"], 80, deadline)
    run_probe("p2_zerocopy", bindir, "p2_zerocopy", ["--gib", "%.2f" % gib_gpu, "--limit-s", "120"], 150, deadline)
    run_probe("p3_copy", bindir, "p3_copy", ["--limit-s", "170"], 200, deadline)
    run_probe("p4a_cpu_membw", bindir, "p4a_cpu_membw", ["--gib-per-node", "%.2f" % gib_node, "--limit-s", "100"] + q, 130, deadline)
    run_probe("p4b_cpu_gpu_flag", bindir, "p4b_cpu_gpu_flag", ["--limit-s", "80"], 100, deadline)
    run_probe("p5_launch", bindir, "p5_launch", ["--limit-s", "80"], 100, deadline)

# ---------------------------------------------------------------- evaluation
def g(d, *path, default=None):
    for p in path:
        try:
            d = d[p]
        except Exception:
            return default
    return d

def fmt(x, nd=1):
    return "n/a" if x is None else ("%.*f" % (nd, x))

def reduce_runs(p, path="host_mapped", fence=0):
    out = []
    for r in g(p, "reduce_sweep", default=[]) or []:
        if r.get("path") == path and r.get("fence_mode") == fence and g(r, "result", "ok"):
            out.append(r)
    return out

def worst_side(r, key):
    a, b = g(r, "result", "gpu0_us", key), g(r, "result", "gpu1_us", key)
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None

def evaluate(mode):
    D = []
    def add(did, q, measured, bar, result, note=""):
        D.append({"id": did, "question": q, "measured": measured, "bar": bar, "result": result, "note": note})
    P = RESULT["probes"]
    p1s = {k: v for k, v in P.items() if k.startswith("p1_m0_") and isinstance(v, dict) and v.get("status") == "ok"}
    two = any(v.get("device_count", 1) >= 2 for v in p1s.values())
    proxy = "" if two else "PROXY "
    # D1 reduction latency, best over placements and block counts, hidden 5120 floats (1 token, 20 KB)
    best = None
    for pk, p in p1s.items():
        for r in reduce_runs(p):
            if r.get("elems") == 5120:
                p50, p99 = worst_side(r, "p50"), worst_side(r, "p99")
                if p50 is not None and (best is None or p50 < best[0]):
                    best = (p50, p99, pk, r.get("blocks"))
    if best is None:
        add("D1", "One cross-card reduction (5120 floats, 1 token) through host memory", "no data", "p50<=25us, p99<=50us", "NO DATA")
    else:
        p50, p99, pk, nb = best
        if p50 <= BARS["reduce_p50_us"] and p99 <= BARS["reduce_p99_us"]:
            res = "PASS"
        elif p50 <= BARS["reduce_breakeven_us"]:
            res = "MARGINAL"
        else:
            res = "FAIL"
        add("D1", "One cross-card reduction (5120 floats, 1 token) through host memory", "p50 %s us, p99 %s us (%s, %s blocks)" % (fmt(p50), fmt(p99), pk.replace("p1_m0_", "place="), nb),
            "p50<=25 and p99<=50 us", (proxy + res) if proxy else res, "break-even for C is about 50 us")
    # D1b 4 token verify window (20480 floats)
    best4 = None
    for pk, p in p1s.items():
        for r in reduce_runs(p):
            if r.get("elems") == 20480:
                p50 = worst_side(r, "p50")
                if p50 is not None and (best4 is None or p50 < best4[0]):
                    best4 = (p50, worst_side(r, "p99"))
    if best4:
        add("D1b", "Reduction with a 4 token window (80 KB)", "p50 %s us, p99 %s us" % (fmt(best4[0]), fmt(best4[1])), "p50<=50 us", proxy + ("PASS" if best4[0] <= 50 else "FAIL"))
    # D2 flag one way
    ow = None
    for pk, p in p1s.items():
        v = g(p, "flag_pingpong", "host_mapped", "one_way_us", "p50")
        if v is not None and (ow is None or v < ow[0]):
            ow = (v, g(p, "flag_pingpong", "host_mapped", "one_way_us", "p99"))
    if ow:
        add("D2", "Flag handoff GPU to GPU through host memory, one way", "p50 %s us, p99 %s us" % (fmt(ow[0], 2), fmt(ow[1], 2)), "p50<=10 us", proxy + ("PASS" if ow[0] <= BARS["flag_oneway_us"] else "FAIL"))
    # D3 reliability
    bad = []; any_soak = False
    for pk, p in p1s.items():
        for sec in ("soak", "extra", "reduce_sweep"):
            for r in g(p, sec, default=[]) or []:
                res = r.get("result") or {}
                if sec == "soak":
                    any_soak = True
                if res.get("timeouts") or res.get("mismatches"):
                    bad.append("%s/%s t=%s m=%s" % (pk, r.get("what") or r.get("path"), res.get("timeouts"), res.get("mismatches")))
    if p1s:
        add("D3", "Polling reliable (no hang, no stale or wrong data) incl. soak", "%d problem runs" % len(bad) + ("" if any_soak else " (soak not run)"), "0 problems", proxy + ("PASS" if not bad and any_soak else ("FAIL" if bad else "PASS (no soak)")), "; ".join(bad[:3]))
    # D4 under load
    ld = None
    for pk, p in p1s.items():
        for r in g(p, "extra", default=[]) or []:
            if r.get("what") == "under_pcie_copy_load" and g(r, "result", "ok"):
                v = (worst_side(r, "p50"), worst_side(r, "p99"))
                if ld is None or v[1] < ld[1]:
                    ld = v
    if ld:
        add("D4", "Reduction latency while PCIe copies run on both cards", "p50 %s us, p99 %s us" % (fmt(ld[0]), fmt(ld[1])), "p99<=50 us", proxy + ("PASS" if ld[1] <= BARS["reduce_p99_us"] else "FAIL"))
    # D5 peer to peer
    anyp = None
    for p in p1s.values():
        if p.get("peer_enabled"):
            v = g(p, "flag_pingpong", "peer_p2p", "one_way_us", "p50")
            anyp = v
    add("D5", "Direct GPU peer access (P2P)", ("works, one way p50 %s us" % fmt(anyp, 2)) if anyp is not None else "not available on this machine", "info only", "INFO", "if available, flags could live in GPU memory")
    # D6 stream memops
    sm = P.get("p1b_streamops") or {}
    if sm.get("status") == "ok":
        add("D6", "cuStreamWaitValue32 usable (no spin kernel needed)", "wait=%s write=%s graph=%s round trip %s us" % (sm.get("wait_value32_works"), sm.get("write_value32_works"), sm.get("memops_capturable_in_graph"), fmt(sm.get("round_trip_us"))), "info only", "INFO")
    # D7 zero copy
    zc = P.get("p2_zerocopy") or {}
    bestc = None; bestl = None
    for pl in zc.get("placements", []) or []:
        for pt in pl.get("patterns", []) or []:
            if pt.get("pattern") == "sequential":
                c = pt.get("combined_gbs"); a = max([pt.get("gpu0_alone_gbs") or 0, pt.get("gpu1_alone_gbs") or 0])
                if c is not None and (bestc is None or c > bestc[0]):
                    bestc = (c, pl.get("placement"))
                if bestl is None or a > bestl[0]:
                    bestl = (a, pl.get("placement"))
    if bestc:
        add("D7", "Zero-copy reads of pinned host RAM, both cards at once", "%s GB/s combined (placement %s), best single link %s GB/s" % (fmt(bestc[0]), bestc[1], fmt(bestl[0] if bestl else None)), ">=40 GB/s combined", "PASS" if bestc[0] >= BARS["zerocopy_combined_gbs"] else "FAIL", "FAIL only disables tri-split pull, not design C")
    elif bestl:
        add("D7", "Zero-copy reads of pinned host RAM, one link", "%s GB/s (placement %s)" % (fmt(bestl[0]), bestl[1]), ">=20 GB/s per link", "PROXY PASS" if bestl[0] >= BARS["zerocopy_per_link_gbs"] else "PROXY FAIL")
    # D8 copies
    cp = P.get("p3_copy") or {}
    h2d = None
    for pl in cp.get("placements", []) or []:
        for row in pl.get("by_size", []) or []:
            if row.get("bytes") == 64 << 20:
                v = min([x for x in (row.get("gpu0_h2d_gbs"), row.get("gpu1_h2d_gbs")) if x is not None] or [0])
                if h2d is None or v > h2d[0]:
                    h2d = (v, pl.get("placement"), row.get("gpu0_d2h_gbs"))
    if h2d:
        add("D8", "Pinned host to GPU copy speed per link (64 MB chunks)", "%s GB/s (placement %s), d2h %s GB/s" % (fmt(h2d[0]), h2d[1], fmt(h2d[2])), ">=20 GB/s", "PASS" if h2d[0] >= BARS["h2d_per_link_gbs"] else "FAIL")
    kr = {r.get("kernel"): r for r in cp.get("copy_with_kernel_gpu0", []) or []}
    if kr:
        worst = min(r.get("copy_retained", 1) for r in kr.values())
        add("D9", "Copies keep their speed while kernels run", ", ".join("%s %.0f%%" % (k.split("_")[0], 100 * v.get("copy_retained", 0)) for k, v in kr.items()), ">=80% retained", "PASS" if worst >= BARS["copy_retained"] else "FAIL", "zero copy kernel and DMA share one link, a drop there is expected")
    # D10 CPU DRAM
    cm = P.get("p4a_cpu_membw") or {}
    if cm.get("status") == "ok":
        bl = cm.get("best_local_gbs_per_node") or [0]
        tot = cm.get("all_nodes_local_total_gbs")
        ok = min(bl) >= BARS["cpu_node_gbs"] and (cm.get("numa_nodes", 1) < 2 or (tot or 0) >= BARS["cpu_total_gbs"])
        add("D10", "CPU lane DRAM read speed (per NUMA node, all nodes at once)", "per node %s GB/s, total %s GB/s, nodes=%s" % ("/".join(fmt(x, 0) for x in bl), fmt(tot, 0), cm.get("numa_nodes")), ">=40 per node, >=150 total", ("PASS" if ok else "FAIL") if mode == "node" else "INFO", "old node: 56 per node, 215 total")
    # D11 CPU<->GPU flag
    cg = P.get("p4b_cpu_gpu_flag") or {}
    rt = None; pl20 = None
    for r in cg.get("results", []) or []:
        if r.get("cpu_placement") in ("cpu_on_gpu_node", "cpu_unpinned"):
            for m in r.get("modes", []) or []:
                if m.get("mode") == "gpu_initiated_round_trip" and not m.get("timeout"):
                    v = g(m, "us", "p50")
                    if v is not None and (rt is None or v < rt): rt = v
                if m.get("mode") == "gpu_initiated_with_payload" and m.get("tokens") == 1 and not m.get("timeout"):
                    v = g(m, "us", "p50")
                    if v is not None and (pl20 is None or v < pl20): pl20 = v
    if rt is not None:
        add("D11", "CPU thread and GPU kernel spin flag round trip (the lane hand-off)", "flag only p50 %s us, with 20 KB each way p50 %s us" % (fmt(rt), fmt(pl20)), "<=20 us, <=40 us with payload",
            "PASS" if rt <= BARS["cpu_gpu_flag_rt_us"] and (pl20 is None or pl20 <= BARS["cpu_gpu_payload_rt_us"]) else "FAIL", "Maya measured 100 to 150 us per layer")
    # D12 launches
    la = P.get("p5_launch") or {}
    if la.get("status") == "ok":
        pd = (la.get("per_device") or [{}])[0]
        add("D12", "Launch costs (info) and cross-GPU event handoff", "launch %s us, graph(80) %s us, event handoff %s us" % (fmt(pd.get("launch_throughput_us_per_kernel"), 2), fmt(pd.get("graph80_pipelined_us")), fmt(g(la, "cross_device", "cross_device_event_handoff_us"))), "info only", "INFO", "event handoff is the no-polling baseline the flags must beat")
    RESULT["decisions"] = D
    # verdict
    def r(i):
        for d in D:
            if d["id"] == i: return d["result"]
        return None
    d1, d3, d4 = r("D1"), r("D3"), r("D4")
    if not two:
        verdict = "NOT DECISIVE (single GPU rehearsal). Run the real M0 on the two A10 node."
    elif d1 is None or d1 == "NO DATA":
        verdict = "INCONCLUSIVE (no M0 data)"
    elif d1 == "PASS" and (d3 or "").startswith("PASS") and d4 in ("PASS", None):
        verdict = "DESIGN C (twin GPU lockstep): GO. Keep B as the layer-split mode."
    elif d1 in ("PASS", "MARGINAL") and not (d3 or "FAIL").startswith("FAIL"):
        verdict = "C MARGINAL: build B first, C behind a switch, decide with real decode numbers."
    else:
        verdict = "DESIGN B (layer split): C is not justified by these numbers."
    RESULT["verdict"] = verdict
    return D, verdict

def print_table(D, verdict):
    w = [5, 62, 58, 26, 12]
    print()
    print("=" * 170)
    print("PYM PROBE RESULTS  (elapsed %.0f s)" % (time.time() - T0))
    print("=" * 170)
    head = ["ID", "Question", "Measured", "Bar", "Result"]
    print(" | ".join(h.ljust(x) for h, x in zip(head, w)))
    print("-" * 170)
    for d in D:
        row = [d["id"], d["question"], d["measured"], d["bar"], d["result"]]
        print(" | ".join(str(c)[:x].ljust(x) for c, x in zip(row, w)))
        if d.get("note"):
            print("      note: " + d["note"])
    print("-" * 170)
    print("VERDICT: " + verdict)
    print("=" * 170)

# ---------------------------------------------------------------- main
def main():
    global OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["node", "colab", "kaggle"], default="node")
    ap.add_argument("--limit-sec", type=float, default=1500)
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "pym_probe_results.json"))
    ap.add_argument("--bindir", default=os.path.join(HERE, "bin"))
    ap.add_argument("--prebuilt", action="store_true", help="do not build, use binaries in --bindir")
    ap.add_argument("--arch", default="auto")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT_PATH = a.out
    deadline = T0 + a.limit_sec
    RESULT["mode"] = a.mode; RESULT["limit_sec"] = a.limit_sec

    def watchdog():
        while time.time() < deadline + 40:
            time.sleep(2)
        log("HARD TIME LIMIT REACHED, killing everything and exiting")
        kill_all()
        RESULT["hard_limit_hit"] = True
        save()
        print("PYM_PROBE_RESULT_JSON_BEGIN"); print(json.dumps(RESULT)); print("PYM_PROBE_RESULT_JSON_END", flush=True)
        os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()

    log("mode=%s limit=%ds out=%s" % (a.mode, a.limit_sec, a.out))
    RESULT["env"] = capture_env(deadline)
    arch = detect_arch(RESULT["env"], a.arch)
    RESULT["arch"] = arch
    log("arch", arch)
    if not a.prebuilt:
        build_all(a.bindir, arch, deadline, jobs=4 if (os.cpu_count() or 2) > 4 else 2)
    run_probes(a.mode, a.bindir, deadline, a.quick)
    D, verdict = evaluate(a.mode)
    RESULT["finished_unix"] = time.time(); RESULT["elapsed_sec"] = round(time.time() - T0, 1)
    save()
    print_table(D, verdict)
    print("PYM_PROBE_RESULT_JSON_BEGIN"); print(json.dumps(RESULT)); print("PYM_PROBE_RESULT_JSON_END")
    print("result file:", a.out)
    errs = [k for k, v in RESULT["probes"].items() if isinstance(v, dict) and v.get("status") not in ("ok", "placement_not_available")]
    if a.mode != "node":
        return 0
    if any(d["result"].endswith("FAIL") for d in D):
        return 1
    if errs or verdict.startswith("INCONCLUSIVE"):
        return 2
    return 0

if __name__ == "__main__":
    sys.exit(main())
