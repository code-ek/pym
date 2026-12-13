# Where DeepSeek V4.1 Flash differs from a naive transformer

Plain summary (5 lines)
1. A naive transformer is: embed, N times (norm, multi head attention, residual, norm, dense FFN, residual), norm, head. V4.1 changes almost every box.
2. The big ones: 4 parallel residual streams with learned mixing (mHC), one shared K=V head of 512 dims, a sliding window of 128 plus a compressed and sparsely selected long range part, 384 experts top 6 plus a shared expert, an n-gram memory (Engram), and a block drafter (DSpark).
3. Every formula below is implemented in `pymref/ops.py` or `pymref/model.py`, and the whole forward pass was compared against the official code.
4. Numbers quoted here are MEASURED by me from the official files unless marked CLAIMED (a document says so) or ESTIMATED.
5. Notation: D = 5120, H = 64 heads, d = 512 head dim (448 plain + 64 rotary tail), C = 4 residual copies, T = tokens, p = absolute position.

Sources: official minimal inference code `deepseek-ai/DeepSeek-V4.1-Flash-1017/inference/model.py, kernel.py, engram.py, vision.py` (MIT, called HF here), the official tech report (PDF in the base repo), `deepseek-ai/DeepInfer` (Apache-2.0, called DI here), the shipped `config.json` and the safetensors headers (all 48 shards read by HTTP range request, 96,085 tensors).

## 0. The layer plan (real model, MEASURED from config.json)

| layers | window attention | compressed part | mode | what it does |
|---|---|---|---|---|
| 0, 1 | yes | none (ratio 0) | swa | window only, rotary theta 10000, no YaRN |
| 2, 8, 14 | yes | ratio 2 | Full | own compressor, own index keys, own indexer, own top 512 |
| 3-7, 9-13, 15-19 | yes | ratio 2 | Reuse | reads the compressed KV and the top-k list of the last Full layer |
| 20 | yes | ratio 1 | Full + candidate source | first decoder layer, builds the candidate pool |
| 21-23, 25-27, 29-31, 33-35, 37-39 | yes | ratio 1 | Reuse | reuse layer 20 KV and the latest top-k list |
| 24, 28, 32, 36 | yes | ratio 1 | Reindex | own indexer query, searches only the candidate pool |
| 40, 41, 42 (stored as `mtp.0..2`) | yes | none | DSpark stage | block drafter, see section 14 |

Layers 0-19 are the "causal encoder", layers 20-39 the "decoder" (tech report CED). `n_prefill_layer = 20` is the first ratio-1 layer.
The long lived global KV is only created by layers 2, 8, 14 (ratio 2) and 20 (ratio 1). Reproduced from the config alone:
(3 x 0.5 + 1 x 1) entries x 288 B (512 dims fp4 + 32 scale bytes) + indexer keys (3 x 0.5 + 1) x 68 B = 720 + 170 = **890 bytes per token**, exactly the tech report figure (test `KvBytes`).

## 1. Hyper connections (mHC) with the shifted single pass form (HC)

The residual stream is C = 4 copies `x[T,4,D]`, not one vector. The embedding is repeated 4 times. Per block, for each of the two sublayers:

```
rstd   = 1 / sqrt( mean over all 4*D values of x^2 + 1e-20 )              # one number per token, fp32
mixes  = (x_flat @ hc_fn^T) * rstd                    hc_fn [24, 4*D] fp32, x_flat [T, 4*D]
pre    = sigmoid(mixes[0:4]  * scale[0] + base[0:4])  + 1e-6               # [T,4]
post   = 2 * sigmoid(mixes[4:8] * scale[1] + base[4:8])                    # [T,4]
comb   = mixes[8:24].reshape(4,4) * scale[2] + base[8:24]                  # comb[a,j]: old copy a to new copy j
comb   = softmax(comb, last axis) + 1e-6
comb   = comb / (comb.sum(over a) + 1e-6)                                  # column normalise
repeat 19 times: comb = comb / (comb.sum(over j) + 1e-6)  then  comb = comb / (comb.sum(over a) + 1e-6)
y_in   = sum_c  pre_used[c] * x[c]                                          # [T,D], pre_used see below
out[j] = post[j] * f(y_in) + sum_a comb[a,j] * x[a]                         # new copies
```
Shift (tech report "Single-Pass mHC", eq 6): the `pre` that collapses the stream for a sublayer is NOT computed from that sublayer's own input.
Block l, attention sublayer collapses with the `pre` produced by the previous block's FFN mix. Block l, FFN sublayer collapses with `pre` from its own attention mix
(computed from the block input). The first block uses the one-hot `[1,0,0,0]`. After the last block the stream is collapsed with the last FFN `pre`, then RMSNorm, then the head.
There is no separate "hc head" parameter set in V4.1 (checked against all tensor names). Code: `ops.hc_split_sinkhorn, hc_mixes, hc_pre, hc_post`, `Model.block`.

## 2. One shared K=V head, partial rotary, learned sink

- `wkv: D -> 512` gives ONE key row per token. The same row is the value. All 64 query heads attend to it (MQA with one head).
- Query: `qr = RMSNorm(wq_a(x))` with `wq_a: D -> 1280`, then `wq_b: 1280 -> 64*512`. There is NO per head q normalisation and no qk norm (DI config `use_qnorm False`).
- Rotary only on the LAST 64 of 512 dims, on adjacent pairs (x[2i], x[2i+1]) as a complex number, `x' = x * e^(i p w_i)`. The query, the window key and the compressed key are all rotated.
- Scale is `512^-0.5`. No YaRN attention scale (mscale) is applied. This corrects `research/IDEAS.md` item 18 which listed "mscale".
- Learned sink per head, a logit with a zero value row: `o = sum_j exp(s_j - m) kv_j / (sum_j exp(s_j - m) + exp(sink - m))`. A query with no visible key outputs zeros (kernel convention, finite -1e30 floor).
- The output has the query rotation removed again (inverse rotation of the last 64 dims, `o_rope = conj rotation at the query position`) so values stay in the unrotated frame.
- Output projection is low rank and grouped: heads are cut into o_groups = 8 consecutive groups of 8 heads (4096 values each). `wo_a [8*1024, 4096]` is block diagonal (group g only reads its own heads) and kept in bf16 (the official converter dequantises it from fp8), then `wo_b: 8192 -> D`.
Code: `Model.attention`, `ops.sparse_attn, apply_rope_tail, grouped_o_projection`.

## 3. Rotary frequencies, two flavours per layer

```
inv_freq_i = base^(-2i/64),  i = 0..31
YaRN (layers with a compressed part, ratio 1 or 2):  base = 160000, original_seq_len = 65536, factor 16, beta_fast 32, beta_slow 1
   low  = max(floor(64*ln(65536/(32*2pi)) / (2 ln base)), 0),  high = min(ceil(64*ln(65536/(1*2pi)) / (2 ln base)), 63)
   ramp_i = clip((i - low) / max(high - low, 1e-3), 0, 1),  smooth = 1 - ramp
   inv_freq_i = inv_freq_i / 16 * (1 - smooth) + inv_freq_i * smooth
No YaRN (layers 0, 1 and the dspark stages): base = 10000, plain.
```
The window key, the query and the compressed key of one layer all use that layer's table. A compressed entry g takes the position of the first token of its group, `p = g * ratio`.
Angles: the official code forms `p * inv_freq` in float32, which loses precision beyond about 60K positions. The reference forms it in float64 (truth). A kernel should do the same or use a float64 table. Fixture `rope_tables` covers positions up to 1,048,575.

## 4. Sliding window plus a compressed part

Every layer sees the last 128 keys (`p-127..p`, own layer's window KV, from its own input). Layers 2..39 additionally see selected compressed keys.
The window KV is `RMSNorm(wkv(x))`, rotated, then (official) fake quantised to fp8 in blocks of 32 over all 512 dims.
The keys of one query are the concatenation `[window rows, then compressed rows]`, the index lists use -1 for empty. Official ring buffer storage and absolute position storage are equivalent (test `test_ring_equals_positions`).

## 5. The compressor (ratio 2 and ratio 1), CSA2

```
ratio 1  (layers 20..39 source):   latent_t = RMSNorm( wkv_c(x_t) )                    one entry per token, no pooling
ratio 2  (layers 2..19 sources):   kv_t = wkv_c(x_t), s_t = wgate_c(x_t)                (both fp32 projections D -> 512)
                                   group g = tokens 2g, 2g+1
                                   latent_g[c] = sum_t kv_t[c] * softmax_t( s_t[c] )     softmax over the 2 tokens, per channel
                                   latent_g = RMSNorm(latent_g)
```
No overlap between groups and no absolute position embedding (CSA2 removed both, tech report 2.3). An unfinished group waits in a state (kv and score of its tokens) and is emitted when the last token arrives.
After pooling, the latent (pre rotary) feeds the indexer key projection, then it is rotated at position `g*ratio`, quantised to fp4 in blocks of **16** with an **e4m3** scale (floor 6*2^-9), and written to the global KV.
Code: `Model._compress_step`, `ops.compress_pool`.

## 6. Three modes of sharing (Full, Reindex, Reuse) and the index keys

- `kv_source_layers = [2, 8, 14, 20]` produce compressed KV. Every other compressed layer reads the cache of the nearest earlier source (ratio always matches).
- `index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]` run an indexer and publish a top-k list. Other layers reuse the latest list.
- Index keys (indexer K) exist only at kv sources: `k = RMSNorm_128(wk(latent))` with `wk: 512 -> 128` (bf16), rotated on its last 64 dims at the group position, fp4 quantised in blocks of 32 with an e8m0 scale. Layers 24, 28, 32, 36 reuse the index keys of layer 20.

## 7. The indexer

```
q      = wq_b_idx(qr)  -> [T, 32 heads, 128]      rotate last 64 dims at the query position, fp4 quantise (block 32, e8m0)
w      = weights_proj(x) * ( 128^-0.5 * 32^-0.5 ) [T, 32]
score[t,n] = sum_h relu( q[t,h] . k[n] ) * w[t,h]
visible    : n < (p_t + 1) // ratio, others = -inf
```
Then the final selection `index_topk = 512` best scores, re-sorted by position, unreachable ones become -1.
Ties are broken by lower index here (implementation defined in the real kernel). Code: `Model._indexer`, `ops.indexer_scores, topk_positions`.

## 8. Hierarchical candidate pool (decoder only)

Layer 20 (candidate source) also builds a pool: split the scores into blocks of 8 consecutive compressed positions, block score = max score inside, the block holding the query's newest reachable position is pinned (score +inf), keep the best 2048 blocks. That is up to 16,384 candidate positions per query.
Reindex layers 24, 28, 32, 36 set the score of every position outside the pool to -inf before their own top 512. (tech report 2.3.2, test `test_candidate_blocks`).
NOTE: this corrects `research/IDEAS.md` item 18 ("top 8 per 64-block"). The shipped numbers are blocks of 8, top 2048 blocks, then top 512.

## 9. Causal Encoder-Decoder and bounded replay (the 2x prefill saving)

- Decoder global KV is projected from the hidden state at the encoder end, so a prompt can stop after layer 19 for global KV purposes (layer 20's attention input is all that layer 20 needs for its compressed entries).
- The window KV of every decoder layer still comes from that layer's own input. Computing it exactly would need the whole decoder over the last 128 x 20 tokens. Instead the engine replays only the last `keep` tokens (default **140**, DI env `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`, must be >= window + max backtracking) through layers 20..39, and a replay row at position i only sees window keys at `max(s, i-127) .. i` where s = start of the replay segment.
- This is an approximation by design and the model was post trained with the same replay (tech report 3.2.2, CLAIMED). The reference implements it as `forward(..., yoco_keep=K)`.
- MEASURED on the toy (2 decoder layers, window 8): replay is exact for the last row once K >= (window-1) x decoder_layers + 1 = 15, and an approximation below. For the real model that exact bound would be 127 x 20 + 1 = 2541 tokens, so 140 is a deliberate quality for speed trade.
- Encoder bounded replay (tech report 3.2.2): when the global KV is cached but the window KV is gone, replay the last 128 prompt tokens through ALL layers with the same truncation, without adding them to the global KV again. Reference: `clone_global_only` + `forward(..., window_floor=s)`. MEASURED on the toy: replay starting at or before `T-1-(window-1) x layers` is exact, one row later it is not (test `PrefixCacheReplay`).
- Engram layers (1, 14) must lie in the encoder half, DI asserts this.

## 10. Mixture of experts

```
logits  = x @ gate_w^T                    gate_w [384, D] bf16 on disk, fp32 math, gate_temp 1
scores  = sqrt( softplus(logits) )         softplus is linear above 20 (torch default)
pick    = top 6 of (scores + bias)         bias [384] fp32, steers the PICK only
w       = scores[pick]                     the UNBIASED scores
w       = w / (sum(w) + 1e-20) * 1.5       route_scale 1.5
expert_e(x) = w2( silu(min(w1 x, 10)) * clip(w3 x, -10, 10) )
y       = sum_e w_e * expert_e(x)  +  shared_expert(x)                   (shared: same shape, weight 1, fp8 weights)
```
- Experts: 384 per layer in all 40 layers (MEASURED by counting `experts.<n>.` names in the shard index), width 2304, fp4 weights (two per byte, 1x32 e8m0 scales), fp8 activations. The dspark stages have their own 128 experts top 3.
- The clamp is asymmetric: the gate branch is limited from above only, the up branch on both sides.
- Image tokens use a second bias vector `bias_vl` for the pick (training `noaux_tc_for_vl`).
- No hash routed layers: the official `convert.py` still lists the V4 tensor name `tid2eid`, but no such tensor exists in this checkpoint (MEASURED), every layer uses the learned gate. The official `Gate` has no capacity limit and no expert groups.
Code: `Model.moe`, `ops.gate, swiglu`.

### 10a. Exact expert FFN formula and the SwiGLU clamp (confirmed for the CPU lane)

Same `Expert` class and same `swiglu_limit = 10.0` for the 384 routed experts, the shared expert and the dspark stage experts
(official `model.py` lines 836-857 and 881-889, `config.json` key `swiglu_limit`, DI `swiglu_clamp_value`, our GGUF carries `swiglu_clamp_exp` and `swiglu_clamp_shexp` both 10.0 per the loader agent).
```
g = w1 @ x                      # gate branch, fp32 after the GEMM
u = w3 @ x                      # up branch,   fp32 after the GEMM
u = clamp(u, -10, +10)          # up: both sides
g = min(g, 10)                  # gate: upper side ONLY, no lower clamp
h = silu(g) * u                 # silu(g) = g / (1 + exp(-g))
routed:  h = route_weight * h   # weight (already normalised and times 1.5) multiplies BEFORE w2, in fp32
y = w2 @ h                      # the GEMM input is h rounded to bf16 in the official path
```
- Clamp is applied on the two GEMM outputs, before silu and before the product, in float32. It is applied only when `swiglu_limit > 0`.
- Routed experts: `y_e = w2 @ (r_e * silu(min(w1 x, 10)) * clip(w3 x, -10, 10))`, summed over the 6 picks in fp32. The route weight `r_e` is applied inside, so a kernel that scales after `w2` is equal in exact math but not in bf16 rounding.
- Shared expert: identical formula, the weight is 1 (no routing weight), fp8 weights instead of fp4, added to the routed sum in fp32, then the sum is cast to bf16.
- Where it lives in the reference: `ops.swiglu` (fixture `swiglu_clamp`, fixture `expert_ffn` includes the clamp and the routing weight), used by `Model.expert` for routed and shared experts alike.


## 11. Normalisation

RMSNorm everywhere with `eps = 1e-20` (not 1e-6). Statistics in fp32, `y = weight * x * rsqrt(mean(x^2) + eps)` (the weight multiplies after normalising).
Only the vision tower uses eps 1e-6. The final norm (eps 1e-20) and head: `logits = RMSNorm(collapse(x)) @ head^T` with fp32 head weights, vocabulary 129,280, untied from the embedding, no logit soft cap.

## 12. Engram (n-gram memory at layers 1 and 14)

```
compressed id  c = token_map[token]                       129,280 ids -> 99,092 ids (MEASURED, rebuilt from tokenizer.json)
hash cols      3 n-gram sizes (2,3,4) x 8 heads = 24 columns, each with its own PRIME bucket count > 16,000,000, never reused
id(n-gram ending at p, size k+1) = ((c_p*m_0) xor (c_{p-1}*m_1) xor ... xor (c_{p-k}*m_k)) mod prime + row_offset
        history before the sequence start is the pad id. m_k odd, from numpy default_rng(10007 * layer_id)
rows   = table[ids]  (fp8 e4m3, 1x32 e8m0 scales, 256 dims)   [T, 24, 256] -> flatten 6144
kv     = wkv @ flatten(rows)               wkv [5*5120, 6144] fp8 -> key [4, D] and value [D]
per copy c: rstd = rsqrt(mean h_c^2 + eps) * rsqrt(mean key_c^2 + eps)
            dot  = sum_d( h_c * q_weight_c * k_weight_c * key_c ) * rstd / sqrt(D)
            gate = sigmoid( sign(dot) * sqrt( max(|dot|, 1e-6) ) )
            h_c += gate * value
```
It is applied to the residual copies BEFORE the block of layers 1 and 14. The tables are huge: 384,006,168 and 384,016,682 rows x 256 fp8 = 98 GB each, CLAIMED 196B parameters in the tech report, and the row counts equal the sum of the 24 primes (MEASURED: my prime search reproduces both counts exactly).
The multiplier table comes from numpy's PCG64 stream. A Rust port must read it from fixture `engram_layout` instead of regenerating it.

## 13. Quantisation that is part of the model arithmetic (official numerics)

| where | what |
|---|---|
| input of every fp8 or fp4 GEMM | activation quantised to e4m3 in blocks of 32 with scale `2^ceil(log2(max(amax,1e-4)/448))` (ue8m0) |
| window KV | e4m3, blocks of 32 over all 512 dims, same scale rule |
| compressed main KV (global cache) | fp4 e2m1, blocks of 16, e4m3 scale = e4m3(max(amax,6*2^-9)/6) |
| indexer q and k | fp4 e2m1, blocks of 32, e8m0 scale `2^ceil(log2(max(amax,6*2^-126)/6))` |
| attention output before `wo_a` | e4m3 blocks of 32 |
| tensors between ops | bf16 |
The reference has two profiles. `FP32` skips all of this (clean math on dequantised weights, the right "truth" for engine tests). `OFFICIAL` emulates it in numpy, written from the kernel sources, NOT validated against a GPU run. DI uses the same quantisers (checked: its Hadamard option is not used by the V4.1 path, `KProj` omits it).

## 14. DSpark block drafter (stored as `mtp.0..2`, config `num_nextn_predict_layers 3`)

- Reads the attention INPUT (mean over the 4 copies, after any engram) of layers 37, 38, 39, concatenated 3 x 5120, `main_x = RMSNorm(main_proj(.))` with `main_proj: 15360 -> 5120`.
- Draft block of 5 tokens: `[next token, 4 x noise token 128799]`, embedded with the main embedding, repeated to 4 copies, run through 3 stages. Each stage is an ordinary block (own hc params, MoE 128 experts top 3, SWA only attention, rotary theta 10000 no YaRN).
- The attention of a stage: window keys are the main model's kv rows (from `main_x` through the stage's own `wkv`, last 128 positions) plus the 5 block rows. The block rows are NOT causal among themselves (all 5 see all 5). Block rows rotate at positions `p+1 .. p+5`.
- Head: `logits = RMSNorm(collapse) @ head^T`, then sequentially for i = 0..4: `logits[i] += markov_embed[prev_i] @ markov_head^T` (rank 256) and `prev_{i+1} = argmax or sample(logits[i])`. Confidence = `proj(concat(hidden_i, markov_embed_i))` (fp32, 5120+256 -> 1).
- At prefill the stages only seed their window KV from `main_x` of the prompt. Verification and acceptance logic are NOT in the official minimal code (DI has it: DSpark confidence scheduled verification).

## 15. Vision

32 layer ViT (dim 1024, 16 heads, 2D rotary on halves, SwiGLU 2816, RMSNorm 1e-6, bidirectional attention over one image), then the aligner: 3x3 patch windows flattened channel major (c, kh, kw) -> `w1: 9216 -> 5120`, exact GELU, `w2`. Image span in the prompt: `[start] + ([image] x w + [newline]) x h + [end]`, every position carries the id 129264, start, end and newline take learned embeddings, image tokens take aligner rows in reading order, image tokens are excluded from engram n-grams and use `bias_vl` for routing.

## 16. Things a naive implementation would get wrong (checklist)

1. Using the FFN's own `pre` mix instead of the shifted one (section 1).
2. Rotating all 512 dims instead of the last 64, or using half-split instead of adjacent pairs (the vision tower uses half-split, the language model adjacent pairs).
3. Forgetting to un-rotate the attention output.
4. Applying YaRN to layers 0, 1 and the dspark stages, or the wrong theta (160000 vs 10000).
5. Putting the compressed entry at the position of the last token of its group instead of the first.
6. Letting a query see a compressed group before the group is complete (`n < (p+1)//ratio`).
7. Normalising routing weights from the biased scores.
8. Clamping the gate branch from below.
9. Using eps 1e-6 in RMSNorm.
10. Sharing index keys incorrectly: reindex layers use their own query but the source's keys.
11. Treating bounded replay as exact.

## 17. Disagreements between sources and what I trust

| topic | sources | verdict |
|---|---|---|
| routed experts per layer: 256 or 384 | 256: MoE-CORE paper and `research/notes_papers_C.md`, they describe DeepSeek-V4-Flash (43 layers, hidden 4096, MTP depth 1), a different model. 384: shipped `config.json`, `inference/config.json`, DI, the llama-modchip README, and the shard index (MEASURED, 384 expert names in each of the 40 layers, 128 in each of 3 mtp stages) | **384**. The GGUF loader must still assert `expert_count` of OUR file, I could not read it here |
| indexer candidate rule "top 8 per 64-block, global top 2048" (IDEAS.md #18) | tech report 2.3.2 and config: block size 8, top 2048 blocks, then top 512 | the config and report |
| mscale in YaRN (IDEAS.md #18) | HF code and DI config (`mscale False`) apply none | no mscale |
| layer count 43 and hidden 4096 (notes_papers_C) | that is V4-Flash. V4.1 Flash is 40 layers, hidden 5120 | 40 and 5120 |
| global KV 890 bytes per token | tech report text, and my arithmetic from the config gives exactly 890 | confirmed |
| decoder kv projected from the end of the encoder (report) vs "each kv source uses its own input" (HF code) | identical in the shipped config because the only decoder kv source is layer 20 = first decoder layer. A config with a later decoder kv source would differ, the reference refuses it | same for this model |
| DI `yoco_swa_share_hidden` | default False in DI's V4.1 config, so window KV uses each layer's own input like HF | HF behaviour |
