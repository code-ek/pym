# pym-sim FINDINGS: GPU expert cache policies replayed on routing traces

Author: cpu-lane agent, 2026-11-16. Run it yourself: `cd engine && cargo build --release -p pym-sim && ./target/release/pymsim run --quick` (3 seconds) or without `--quick` for the full grid (about 70 seconds, written to results_synthetic_full.md).

## Plain summary (5 lines)
1. The real per-token expert routing traces of the old engine were never saved. Only summaries survive (hit rates, reuse, per layer hit, next-layer guess accuracy). So every ranking below was run on a SYNTHETIC trace tuned to those summaries. It proves the simulator works, it does NOT prove which policy is best on the real model.
2. What the synthetic runs do show are mechanics that do not depend on the exact data: PCIe swap budget decides everything (an LRU style policy wants 450-600 MB per token, the link budget is about 500 MB), slow aging gives most of the hit rate for about a tenth of the bytes, prefetch only pays when the swap budget has room, and a 16-token lookahead gives nothing over LRU.
3. The layer-split layout starves the second card (hit about 15 points lower on GPU1 than GPU0, the same direction as the real BT_01 trace, 72-85 vs 42-69 percent). Letting both cards cache any layer (twin layout) evens this out and adds 2-3 points.
4. To get real answers we need one real capture, spec below (about 480 bytes per token, needs one short node job, so it needs the owner's yes). The simulator already reads that format and the old engine's own trace format.
5. All numbers are labelled MEASURED (baseline engine), SYNTHETIC (this simulator on generated data), or ESTIMATED.

## 1. What real trace data exists (searched 2026-11-16)
| item | where | what it holds | usable for replay |
|---|---|---|---|
| DS4_ROUTE_TRACE binary files | written on the node by Maya (bt_01.sh line 58 and 60, parser bp_test/ds_build/btw/bt_trace.py) | real per token, per layer picks, 348 prose decode tokens plus a prefill window | NOT SAVED. Only the summary lines in BT_01_result.txt were copied back. The file lived in /ram on the node and is gone |
| BT_01 summary (MEASURED, old engine agent) | research/BREAKTHROUGH.md section 4, friend/BT_01_result.txt | VRAM hit 63 percent at 2541 slots, per layer hit (layer 0:72, 4:85, 8:84, 12:69, 16:68, 20:56, 24:59, 28:59, 32:50, 36:42), oracle placement 80.9 percent per layer and 87.5 percent global, reuse of a pick at t+1 37.6, t+2 31.1, within 8 tokens 65.2 percent, next-layer guess accuracy by rank 94-97, 87-92, 75-83, 63-72, 48-58, 37-42, 26-28, 18-20, 15, 11-12 percent, prefill chunk histograms | used to calibrate the generator and the prefetch model, cannot be replayed |
| history_all.jsonl (MEASURED, 288 requests with hit_rate) | research/res4_data/ | per request VRAM hit under the old policy: mean 0.558, p10 0.465, p50 0.582, p90 0.627, at 1834 slots. Generated tokens per request p10 63 p50 422 p90 1414. New prompt tokens per request p10 120 p50 485 p90 2722. Long generations (500+ tokens) hit 0.586, short (under 100) 0.449 | one real number to sanity check against (tools/history_stats.py) |
| gw_requests_live.jsonl, svclog_*.txt, metrics snapshots | research/res4_data/ | request shapes, tok/s, aggregate vram_hit, expert_slots 1834, cpu_experts 13526 (so 15,360 experts = 40 layers x 384 confirmed) | request shape only, no routing |
| xs-engine and other clones | research/_clones | routing traces of other models | not our model, not used |

## 2. How the simulator works 
- 2 GPUs, real slot budgets from PERF_MODEL.md section 3: 1939 (25 GB, Maya-like), 2094 (27 GB, new with drafter in VRAM), 2752 (35.6 GB, drafter kept in host RAM). Slot size 12.9 MB (MEASURED file split average). Each card gets half.
- Layouts: LayerSplit 12/28 (the old engine, GPU0 serves layers 0-11) and Twin (both cards work on every layer, an expert lives on the card a hash picks).
- A miss is computed by the CPU lane and costs no PCIe bytes. Bytes only move when the policy COPIES an expert into VRAM (a swap), capped per token by the PCIe budget (sweep: unlimited, 80, 40, 20 swaps per token, 40 is about one expert per layer per 0.5 ms layer time on two links, PERF_MODEL 4.2 and IDEAS 16).
- Policies: static profile (frozen, built from the first 40 percent of the sessions), static oracle (profile from the evaluation data, an upper bound for any frozen set), LRU, LFU with persistent counts and an admission gate, frequency aging with half life 64, 256, 1024 decode tokens, per-layer budgets (equal, or from the profile), prompt seeding (at the start of a session keep the experts the prefill routing counted most), prefetch of the guessed next-layer experts, Belady with full future and with 16, 64, 256 token lookahead.
- Prefetch quality is MODELLED from the BT_01 rank curve, scaled so rank 1 accuracy is 0.87, 0.92 or 0.97 (the 87-97 percent range asked for). It is not recorded.
- Scoring: decode tokens of the later 60 percent of the sessions. Online policies still run over the earlier sessions to warm up. Bytes per token = swaps per token x 12.9 MB. Seeding bytes are shown separately because the prefill pass already streams those experts through VRAM, so they may be free.

## 3. Calibration of the synthetic trace (MEASURED target vs SYNTHETIC result, one 348 token session)
| metric | BT_01 MEASURED | synthetic |
|---|---|---|
| reuse at t+1 | 37.6 % | 35.7 % |
| reuse at t+2 | 31.1 % | 35.5 % |
| reuse within t+1..t+8 | 65.2 % | 69.9 % |
| oracle per layer hit | 80.9 % | 83.1 % |
| oracle global hit | 87.5 % | 85.1 % |
Cross check with the one real per request number: at 1834 slots the old engine got 55.8 percent. The synthetic static profile gets 43 percent and the synthetic online policies 72-75 percent. So the synthetic trace is MORE cache friendly than reality for online policies and less friendly for a frozen profile. This is the main reason not to trust rankings. Reproduce with `pymsim calibrate` and `pymsim calib`.

## 4. Results on SYNTHETIC data (budget 1939 slots, layer split, 40 swaps per token, the Maya-like starting point)
| policy | hit % | PCIe MB per token | CPU lane picks per token | GPU0 / GPU1 hit % |
|---|---|---|---|---|
| static profile | 44.3 | 0 | 134 | 55 / 40 |
| LRU | 76.3 | 516 | 57 | 88 / 72 |
| aging H=64 | 76.4 | 196 | 57 | 87 / 72 |
| aging H=256 | 72.6 | 55 | 66 | 84 / 68 |
| prompt seeded aging 256 | 75.0 | 51 (+11 seeding) | 60 | 85 / 71 |
| aging 256 + prefetch top2, guess acc .92 | 76.8 | 504 | 56 | 87 / 72 |
| seeded aging 256 + prefetch top2 | 79.5 | 501 (+11) | 49 | 88 / 76 |
| Belady full future (upper bound) | 89.2 | 248 | 26 | 94 / 87 |
Twin layout, same budget and cap: LRU 79.2, aging 64 78.5, aging 256 74.9, seeded plus prefetch 82.4, Belady 90.2, and both cards within 0.1 point of each other. At 2752 slots (drafter in host RAM) every online policy gains about 5-8 points (LRU 84, aging 256 79, seeded plus prefetch 85, Belady 92). Full tables for 3 budgets x 2 layouts x 4 swap caps are in results_synthetic_full.md.

## 5. What I take from it (mechanics first, numbers second)
1. The PCIe swap budget is the real design variable, not the eviction rule. Unlimited LRU copies 47 experts per token (600 MB), more than the link can spare while it also does other work. With a cap of 20 per token LRU falls from 84 to 71 percent while slow aging stays at 79-82 percent, because aging only swaps when a newcomer is really hotter than the victim. Recommendation for the runtime: score gated admission with aging (half life 64-256 tokens), never plain LRU, and make the swap cap a measured number.
2. Frequency aging is the efficient choice per byte: H=256 reaches 95 percent of the hit rate of LRU for 11 percent of the bytes (55 vs 516 MB per token at 1939 slots). H=64 matches LRU at 38 percent of the bytes. A static profile alone is far behind (44 vs 76) on this trace. On the REAL old engine a profile gave about 56 percent, so keep a profile only as the starting content, not as the policy.
3. Prefetch with top 1 or 2 guesses adds 3.7-4.2 points on top of aging 256 (72.6 to 76.3-76.8 percent at 1939 slots) but costs 300-450 MB more PCIe per token, whereas simply using half life 64 buys 3.8 points for 140 MB more. So prefetch is not the efficient first step. It also LOSES when the swap budget is small (20 per token: 75 vs 79 percent for plain aging) because guesses take the copy slots that demand misses needed. Guess accuracy 0.87 vs 0.97 changes the hit rate by only 1.8 points. So prefetch is a stage-2 experiment gated on spare PCIe, as DESIGN.md already says. Seeding plus prefetch together gave the best online result (79.5 percent at 1939 slots).
4. Prompt seeding is cheap and positive (+2.4 points over plain aging 256 at 11 MB per token, and those copies may be free because the prefill stream passes the experts through VRAM anyway). It is the safest first policy upgrade.
5. Per layer budgets (equal or from a profile) change nothing inside one card because a shared pool already gives hot layers more slots. They only matter across cards.
6. Layer split starves GPU1 (28 layers on half of the slots), twin gives each card the same hit rate and +2 to +3 points overall. This matches the real BT_01 direction. It is an argument for the twin or tri-split layout independent of the reduction latency question.
7. A 16-token lookahead (the Belady paper's claim of recovering 96 percent of the gain) gave exactly the LRU result here. Reason: with 2000-2700 slots the cache holds experts for well over 16 tokens, so the oldest resident is already outside the window and the window cannot rank anything. A 64-token window gives 88-89 percent at 2752 slots, full future 92 percent. So a speculative-draft signal (5 tokens ahead) alone will not give Belady-like gains, and the lookahead has to be long, which only a router-trained predictor could provide.
8. Upper bound reading: Belady full future gets 89-92 percent with 175-250 MB per token. The gap between the best online policy (about 80-85) and that bound is 7-10 points, worth about 17-24 fewer CPU lane picks per token out of 240. Do not expect more than that from policy work. The CPU lane side (pym-cpu) and attention matter more for tok/s.

## 6. What to capture to get REAL answers (needs the owner's yes, one short node job)
Approach A, uses the engine we already have, no new code on the node. Maya already writes the trace (the DS4_ROUTE_TRACE environment variable, ds4_model.cu rtrace_open, format in bt_trace.py).
- Example trace capture: record ~3,000 tokens each across code editing, long prose, and tool-call JSON turns (~20,000 decode tokens total).
- Trace size: 40 layers x 6 picks x 4 bytes + flags (~1.2 KB/token, or ~25 MB for 20,000 tokens).
- Convert and replay with no GPU: `pymsim convert-maya tr_d.bin real.pymt --prefill-min-t 16` then `pymsim run --maya tr_d.bin --out real_results.md`. Session boundaries are one session per file unless the marker patch below is applied, so for session level results run several files and concatenate, or apply the patch.
Approach B, a 12 line logging patch for the old engine (optional, only gives session markers): in `ds4_model.cu` next to `rtrace_open`, at the start of every request write three i32 `'S', session_id, kind` to the same `rtrace` file (`std::fwrite(hdr, 4, 3, rtrace)`), where `session_id` is a counter the server increments when the conversation key (system prompt hash plus first user message hash) changes. `Trace::from_maya_rtrace` already understands these records (tested).
Approach C, for the new runtime (pym-runtime): depend on pym-sim and call `TraceWriter::new(file, label, false, 40, 384, 6)` once, then `tw.token(session, Kind::Decode or Kind::Prefill, &ids)` once per token where `ids` is the 240 expert ids (u16, layer major) the router produced, read from the pinned router-result buffer after the step. Cost 480 bytes per token. Also log, if cheap, the next-layer guess top 10 per layer (not read by the simulator yet, add a 'G' section to PYMTR001 when the runtime has it, the prefetch model would then use recorded guesses).
What I need from the capture to decide policy: at least 3 content types, at least 5,000 decode tokens each, prefill windows of 64, 256 and 1024 tokens, and the production expert profile present (so the first tokens are not artificial).

## 7. Dead ends and caveats (journal)
- First calibration attempt (flat stickiness over the last 4 tokens) gave reuse 22 percent at t+1 and 22 at t+2, far from 37.6 and 31.1. A heavier popularity skew (zipf 1.0) and stickiness over the last 2 tokens got within 5 points. Not tuned further because the target itself comes from one 348 token trace.
- The synthetic "static oracle" is only 57-68 percent while the BT_01 oracle on one session was 87 percent. That is expected, one session has one hot set, many sessions have many. The real number across many sessions is unknown, which is exactly why a real multi-session capture matters.
- Policies are scored per pick, not per millisecond. A CPU lane pick costs about 0.092 ms (MEASURED by the old agents) so 17-24 fewer lane picks per token is worth about 1.6-2.2 ms of lane time before overlap, i.e. at most about 6-8 percent of a 28 ms token.
- Prefetch insertion evicts the lowest scored resident. A dedicated staging slot per layer might behave better and is not modelled.
- Expert sizes are uniform (12.9 MB). Real sizes are 9 MB (IQ2) to 14 MB (IQ3), so hot IQ3 experts cost slightly more to hold and to swap. A per type size column is a small change once the runtime reports the type per expert.
