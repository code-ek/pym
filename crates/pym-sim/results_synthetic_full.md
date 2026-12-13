Trace: SYNTHETIC calibrated to BT_01 summaries: 16 sessions x (256 prefill + 1200 decode) tokens, seed 20261116 | 40 layers, 384 experts, top-6 | 16 sessions, 19200 decode tokens | SYNTHETIC DATA, rankings are not evidence about the real model

### layer-split 12/28 | budget maya-like 25 GB (1939 slots) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static, per-layer budgets from profile | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static ORACLE (profile = eval data) | 58.5 | 57.5 | 0.0 | 0 | 0 | 100 | 72.5 | 52.5 | - |
| LRU | 79.5 | 79.5 | 49.2 | 635 | 0 | 49 | 87.5 | 76.1 | - |
| LFU (persistent counts, gate) | 52.0 | 49.7 | 0.2 | 3 | 0 | 115 | 65.9 | 46.1 | - |
| aging H=64 tokens | 76.4 | 76.3 | 15.2 | 196 | 0 | 57 | 87.0 | 71.8 | - |
| aging H=256 tokens | 72.6 | 72.3 | 4.3 | 55 | 0 | 66 | 83.8 | 67.9 | - |
| aging H=1024 tokens | 65.5 | 64.7 | 1.2 | 15 | 0 | 83 | 78.5 | 59.9 | - |
| LRU, equal slots per layer | 79.5 | 79.5 | 49.2 | 635 | 0 | 49 | 87.5 | 76.1 | - |
| LRU, profile slots per layer | 79.5 | 79.5 | 49.3 | 636 | 0 | 49 | 87.5 | 76.0 | - |
| aging256, profile slots per layer | 72.6 | 72.2 | 4.2 | 54 | 0 | 66 | 83.8 | 67.8 | - |
| prompt-seeded aging256 | 75.0 | 74.8 | 4.0 | 51 | 11 | 60 | 85.3 | 70.5 | - |
| prompt-seeded aging256, profile layers | 74.9 | 74.8 | 3.9 | 50 | 11 | 60 | 85.3 | 70.4 | - |
| aging256 + prefetch top1 (acc .92) | 76.4 | 76.1 | 28.3 | 365 | 0 | 57 | 85.9 | 72.4 | 77 |
| aging256 + prefetch top2 (acc .92) | 78.1 | 77.8 | 46.9 | 605 | 0 | 53 | 87.1 | 74.3 | 52 |
| aging256 + prefetch top3 (acc .92) | 78.2 | 78.0 | 66.6 | 860 | 0 | 52 | 87.6 | 74.2 | 32 |
| aging256 + prefetch top2 (acc .87) | 77.7 | 77.4 | 51.0 | 657 | 0 | 53 | 86.9 | 73.8 | 44 |
| aging256 + prefetch top2 (acc .97) | 78.5 | 78.2 | 42.7 | 551 | 0 | 52 | 87.4 | 74.7 | 61 |
| LRU + prefetch top2 (acc .92) | 83.6 | 83.6 | 59.9 | 773 | 0 | 39 | 90.0 | 80.8 | 48 |
| seeded aging256 + prefetch top2 | 80.0 | 79.9 | 43.8 | 566 | 11 | 48 | 88.3 | 76.5 | 52 |
| Belady, 16-token lookahead | 80.0 | 80.0 | 47.9 | 618 | 0 | 48 | 87.5 | 76.8 | - |
| Belady, 64-token lookahead | 87.5 | 87.5 | 29.6 | 382 | 0 | 30 | 87.8 | 87.4 | - |
| Belady, 256-token lookahead | 89.3 | 89.3 | 20.8 | 268 | 0 | 26 | 93.7 | 87.4 | - |
| Belady, full future (upper bound) | 89.3 | 89.3 | 19.3 | 249 | 0 | 26 | 93.7 | 87.4 | - |

### layer-split 12/28 | budget maya-like 25 GB (1939 slots) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static, per-layer budgets from profile | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static ORACLE (profile = eval data) | 58.5 | 57.5 | 0.0 | 0 | 0 | 100 | 72.5 | 52.5 | - |
| LRU | 79.5 | 79.5 | 49.2 | 634 | 0 | 49 | 87.5 | 76.0 | - |
| LFU (persistent counts, gate) | 52.0 | 49.7 | 0.2 | 3 | 0 | 115 | 65.9 | 46.1 | - |
| aging H=64 tokens | 76.4 | 76.3 | 15.2 | 196 | 0 | 57 | 87.0 | 71.8 | - |
| aging H=256 tokens | 72.6 | 72.3 | 4.3 | 55 | 0 | 66 | 83.8 | 67.9 | - |
| aging H=1024 tokens | 65.5 | 64.7 | 1.2 | 15 | 0 | 83 | 78.5 | 59.9 | - |
| LRU, equal slots per layer | 79.5 | 79.5 | 49.2 | 634 | 0 | 49 | 87.5 | 76.0 | - |
| LRU, profile slots per layer | 79.4 | 79.4 | 49.3 | 635 | 0 | 49 | 87.5 | 76.0 | - |
| aging256, profile slots per layer | 72.6 | 72.2 | 4.2 | 54 | 0 | 66 | 83.8 | 67.8 | - |
| prompt-seeded aging256 | 75.0 | 74.8 | 4.0 | 51 | 11 | 60 | 85.3 | 70.5 | - |
| prompt-seeded aging256, profile layers | 74.9 | 74.8 | 3.9 | 50 | 11 | 60 | 85.3 | 70.4 | - |
| aging256 + prefetch top1 (acc .92) | 76.4 | 76.1 | 28.3 | 365 | 0 | 57 | 85.9 | 72.4 | 77 |
| aging256 + prefetch top2 (acc .92) | 78.1 | 77.8 | 46.8 | 604 | 0 | 53 | 87.1 | 74.2 | 52 |
| aging256 + prefetch top3 (acc .92) | 78.2 | 77.8 | 65.4 | 843 | 0 | 52 | 87.6 | 74.1 | 33 |
| aging256 + prefetch top2 (acc .87) | 77.7 | 77.4 | 50.8 | 655 | 0 | 53 | 86.9 | 73.8 | 44 |
| aging256 + prefetch top2 (acc .97) | 78.5 | 78.2 | 42.6 | 550 | 0 | 52 | 87.4 | 74.7 | 61 |
| LRU + prefetch top2 (acc .92) | 83.5 | 83.5 | 59.8 | 771 | 0 | 40 | 90.0 | 80.7 | 48 |
| seeded aging256 + prefetch top2 | 80.0 | 79.9 | 43.8 | 566 | 11 | 48 | 88.3 | 76.5 | 52 |
| Belady, 16-token lookahead | 80.0 | 80.0 | 47.9 | 618 | 0 | 48 | 87.5 | 76.8 | - |
| Belady, 64-token lookahead | 87.5 | 87.4 | 29.6 | 382 | 0 | 30 | 87.8 | 87.3 | - |
| Belady, 256-token lookahead | 89.3 | 89.3 | 20.8 | 268 | 0 | 26 | 93.7 | 87.4 | - |
| Belady, full future (upper bound) | 89.3 | 89.3 | 19.3 | 249 | 0 | 26 | 93.7 | 87.4 | - |

### layer-split 12/28 | budget maya-like 25 GB (1939 slots) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static, per-layer budgets from profile | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static ORACLE (profile = eval data) | 58.5 | 57.5 | 0.0 | 0 | 0 | 100 | 72.5 | 52.5 | - |
| LRU | 76.3 | 76.3 | 40.0 | 516 | 0 | 57 | 87.5 | 71.5 | - |
| LFU (persistent counts, gate) | 52.0 | 49.7 | 0.2 | 3 | 0 | 115 | 65.9 | 46.1 | - |
| aging H=64 tokens | 76.4 | 76.3 | 15.2 | 196 | 0 | 57 | 87.0 | 71.8 | - |
| aging H=256 tokens | 72.6 | 72.3 | 4.3 | 55 | 0 | 66 | 83.8 | 67.9 | - |
| aging H=1024 tokens | 65.5 | 64.7 | 1.2 | 15 | 0 | 83 | 78.5 | 59.9 | - |
| LRU, equal slots per layer | 76.9 | 76.9 | 40.0 | 516 | 0 | 55 | 87.5 | 72.4 | - |
| LRU, profile slots per layer | 76.8 | 76.8 | 40.0 | 516 | 0 | 56 | 87.5 | 72.2 | - |
| aging256, profile slots per layer | 72.6 | 72.2 | 4.2 | 54 | 0 | 66 | 83.8 | 67.8 | - |
| prompt-seeded aging256 | 75.0 | 74.8 | 4.0 | 51 | 11 | 60 | 85.3 | 70.5 | - |
| prompt-seeded aging256, profile layers | 74.9 | 74.8 | 3.9 | 50 | 11 | 60 | 85.3 | 70.4 | - |
| aging256 + prefetch top1 (acc .92) | 76.3 | 76.0 | 27.9 | 360 | 0 | 57 | 85.9 | 72.3 | 77 |
| aging256 + prefetch top2 (acc .92) | 76.8 | 76.5 | 39.1 | 504 | 0 | 56 | 87.1 | 72.4 | 52 |
| aging256 + prefetch top3 (acc .92) | 72.1 | 71.6 | 40.0 | 516 | 0 | 67 | 87.6 | 65.5 | 35 |
| aging256 + prefetch top2 (acc .87) | 75.9 | 75.4 | 39.7 | 512 | 0 | 58 | 86.9 | 71.2 | 45 |
| aging256 + prefetch top2 (acc .97) | 77.7 | 77.3 | 37.8 | 487 | 0 | 54 | 87.4 | 73.5 | 62 |
| LRU + prefetch top2 (acc .92) | 74.5 | 74.5 | 40.0 | 516 | 0 | 61 | 90.0 | 67.8 | 49 |
| seeded aging256 + prefetch top2 | 79.5 | 79.4 | 38.9 | 501 | 11 | 49 | 88.3 | 75.7 | 53 |
| Belady, 16-token lookahead | 76.3 | 76.3 | 40.0 | 516 | 0 | 57 | 87.5 | 71.5 | - |
| Belady, 64-token lookahead | 87.3 | 87.3 | 29.5 | 381 | 0 | 30 | 87.8 | 87.1 | - |
| Belady, 256-token lookahead | 89.2 | 89.2 | 20.7 | 268 | 0 | 26 | 93.7 | 87.3 | - |
| Belady, full future (upper bound) | 89.2 | 89.2 | 19.3 | 248 | 0 | 26 | 93.7 | 87.3 | - |

### layer-split 12/28 | budget maya-like 25 GB (1939 slots) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static, per-layer budgets from profile | 44.3 | 42.5 | 0.0 | 0 | 0 | 134 | 55.1 | 39.7 | - |
| static ORACLE (profile = eval data) | 58.5 | 57.5 | 0.0 | 0 | 0 | 100 | 72.5 | 52.5 | - |
| LRU | 60.2 | 60.2 | 20.0 | 258 | 0 | 95 | 87.5 | 48.6 | - |
| LFU (persistent counts, gate) | 52.0 | 49.7 | 0.2 | 3 | 0 | 115 | 65.9 | 46.1 | - |
| aging H=64 tokens | 76.3 | 76.2 | 15.0 | 194 | 0 | 57 | 87.0 | 71.7 | - |
| aging H=256 tokens | 72.6 | 72.3 | 4.3 | 55 | 0 | 66 | 83.8 | 67.9 | - |
| aging H=1024 tokens | 65.5 | 64.7 | 1.2 | 15 | 0 | 83 | 78.5 | 59.9 | - |
| LRU, equal slots per layer | 50.5 | 50.5 | 20.0 | 258 | 0 | 119 | 87.5 | 34.6 | - |
| LRU, profile slots per layer | 50.1 | 50.1 | 20.0 | 258 | 0 | 120 | 87.4 | 34.1 | - |
| aging256, profile slots per layer | 72.6 | 72.2 | 4.2 | 54 | 0 | 66 | 83.8 | 67.8 | - |
| prompt-seeded aging256 | 75.0 | 74.8 | 4.0 | 51 | 11 | 60 | 85.3 | 70.5 | - |
| prompt-seeded aging256, profile layers | 74.9 | 74.8 | 3.9 | 50 | 11 | 60 | 85.3 | 70.4 | - |
| aging256 + prefetch top1 (acc .92) | 74.2 | 73.7 | 19.8 | 255 | 0 | 62 | 85.9 | 69.2 | 75 |
| aging256 + prefetch top2 (acc .92) | 64.9 | 64.6 | 20.0 | 258 | 0 | 84 | 87.1 | 55.4 | 52 |
| aging256 + prefetch top3 (acc .92) | 55.3 | 55.2 | 20.0 | 258 | 0 | 107 | 87.6 | 41.5 | 36 |
| aging256 + prefetch top2 (acc .87) | 61.9 | 61.5 | 20.0 | 258 | 0 | 91 | 86.9 | 51.2 | 43 |
| aging256 + prefetch top2 (acc .97) | 68.3 | 67.9 | 20.0 | 258 | 0 | 76 | 87.4 | 60.1 | 64 |
| LRU + prefetch top2 (acc .92) | 57.2 | 57.1 | 20.0 | 258 | 0 | 103 | 90.0 | 43.1 | 48 |
| seeded aging256 + prefetch top2 | 76.3 | 76.3 | 20.0 | 258 | 11 | 57 | 88.3 | 71.2 | 52 |
| Belady, 16-token lookahead | 60.2 | 60.2 | 20.0 | 258 | 0 | 95 | 87.5 | 48.6 | - |
| Belady, 64-token lookahead | 67.4 | 67.3 | 20.0 | 258 | 0 | 78 | 87.7 | 58.7 | - |
| Belady, 256-token lookahead | 87.8 | 87.8 | 19.2 | 247 | 0 | 29 | 93.7 | 85.3 | - |
| Belady, full future (upper bound) | 88.3 | 88.3 | 18.3 | 236 | 0 | 28 | 93.7 | 86.0 | - |

### layer-split 12/28 | budget new, drafter in VRAM 27 GB (2094) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static, per-layer budgets from profile | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 74.3 | 54.2 | - |
| LRU | 80.6 | 80.6 | 46.7 | 602 | 0 | 47 | 88.3 | 77.2 | - |
| LFU (persistent counts, gate) | 53.7 | 51.4 | 0.2 | 3 | 0 | 111 | 67.8 | 47.7 | - |
| aging H=64 tokens | 78.1 | 78.0 | 16.4 | 211 | 0 | 53 | 89.2 | 73.4 | - |
| aging H=256 tokens | 74.1 | 73.8 | 4.5 | 58 | 0 | 62 | 85.0 | 69.5 | - |
| aging H=1024 tokens | 67.1 | 66.4 | 1.3 | 16 | 0 | 79 | 80.0 | 61.6 | - |
| LRU, equal slots per layer | 80.5 | 80.6 | 46.7 | 602 | 0 | 47 | 88.3 | 77.2 | - |
| LRU, profile slots per layer | 80.5 | 80.5 | 46.7 | 603 | 0 | 47 | 88.3 | 77.2 | - |
| aging256, profile slots per layer | 74.1 | 73.7 | 4.4 | 57 | 0 | 62 | 84.9 | 69.4 | - |
| prompt-seeded aging256 | 76.4 | 76.3 | 4.1 | 53 | 11 | 57 | 86.3 | 72.1 | - |
| prompt-seeded aging256, profile layers | 76.3 | 76.2 | 4.1 | 53 | 11 | 57 | 86.3 | 72.0 | - |
| aging256 + prefetch top1 (acc .92) | 77.7 | 77.4 | 27.1 | 350 | 0 | 54 | 86.9 | 73.8 | 76 |
| aging256 + prefetch top2 (acc .92) | 79.4 | 79.1 | 44.9 | 579 | 0 | 49 | 88.1 | 75.6 | 52 |
| aging256 + prefetch top3 (acc .92) | 79.6 | 79.3 | 63.9 | 824 | 0 | 49 | 88.6 | 75.7 | 33 |
| aging256 + prefetch top2 (acc .87) | 79.0 | 78.7 | 48.9 | 631 | 0 | 50 | 87.9 | 75.2 | 44 |
| aging256 + prefetch top2 (acc .97) | 79.7 | 79.5 | 40.7 | 525 | 0 | 49 | 88.3 | 76.1 | 61 |
| LRU + prefetch top2 (acc .92) | 84.5 | 84.5 | 57.0 | 735 | 0 | 37 | 90.7 | 81.8 | 48 |
| seeded aging256 + prefetch top2 | 81.2 | 81.1 | 41.9 | 540 | 11 | 45 | 89.1 | 77.8 | 52 |
| Belady, 16-token lookahead | 80.6 | 80.6 | 46.6 | 602 | 0 | 47 | 88.3 | 77.3 | - |
| Belady, 64-token lookahead | 87.9 | 87.9 | 29.0 | 375 | 0 | 29 | 88.3 | 87.7 | - |
| Belady, 256-token lookahead | 89.9 | 89.9 | 19.9 | 256 | 0 | 24 | 94.1 | 88.1 | - |
| Belady, full future (upper bound) | 89.9 | 89.9 | 18.3 | 235 | 0 | 24 | 94.2 | 88.1 | - |

### layer-split 12/28 | budget new, drafter in VRAM 27 GB (2094) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static, per-layer budgets from profile | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 74.3 | 54.2 | - |
| LRU | 80.5 | 80.5 | 46.6 | 601 | 0 | 47 | 88.3 | 77.2 | - |
| LFU (persistent counts, gate) | 53.7 | 51.4 | 0.2 | 3 | 0 | 111 | 67.8 | 47.7 | - |
| aging H=64 tokens | 78.1 | 78.0 | 16.4 | 211 | 0 | 53 | 89.2 | 73.4 | - |
| aging H=256 tokens | 74.1 | 73.8 | 4.5 | 58 | 0 | 62 | 85.0 | 69.5 | - |
| aging H=1024 tokens | 67.1 | 66.4 | 1.3 | 16 | 0 | 79 | 80.0 | 61.6 | - |
| LRU, equal slots per layer | 80.5 | 80.5 | 46.6 | 602 | 0 | 47 | 88.3 | 77.2 | - |
| LRU, profile slots per layer | 80.5 | 80.5 | 46.7 | 602 | 0 | 47 | 88.3 | 77.2 | - |
| aging256, profile slots per layer | 74.1 | 73.7 | 4.4 | 57 | 0 | 62 | 84.9 | 69.4 | - |
| prompt-seeded aging256 | 76.4 | 76.3 | 4.1 | 53 | 11 | 57 | 86.3 | 72.1 | - |
| prompt-seeded aging256, profile layers | 76.3 | 76.2 | 4.1 | 53 | 11 | 57 | 86.3 | 72.0 | - |
| aging256 + prefetch top1 (acc .92) | 77.7 | 77.4 | 27.1 | 350 | 0 | 54 | 86.9 | 73.8 | 76 |
| aging256 + prefetch top2 (acc .92) | 79.4 | 79.1 | 44.8 | 578 | 0 | 50 | 88.1 | 75.6 | 52 |
| aging256 + prefetch top3 (acc .92) | 79.5 | 79.2 | 62.9 | 812 | 0 | 49 | 88.6 | 75.6 | 33 |
| aging256 + prefetch top2 (acc .87) | 79.0 | 78.7 | 48.8 | 630 | 0 | 50 | 87.9 | 75.2 | 44 |
| aging256 + prefetch top2 (acc .97) | 79.7 | 79.5 | 40.7 | 524 | 0 | 49 | 88.3 | 76.1 | 61 |
| LRU + prefetch top2 (acc .92) | 84.4 | 84.4 | 56.9 | 734 | 0 | 37 | 90.7 | 81.8 | 48 |
| seeded aging256 + prefetch top2 | 81.2 | 81.1 | 41.9 | 540 | 11 | 45 | 89.1 | 77.8 | 52 |
| Belady, 16-token lookahead | 80.5 | 80.5 | 46.6 | 601 | 0 | 47 | 88.3 | 77.2 | - |
| Belady, 64-token lookahead | 87.9 | 87.9 | 29.0 | 374 | 0 | 29 | 88.3 | 87.7 | - |
| Belady, 256-token lookahead | 89.9 | 89.9 | 19.9 | 256 | 0 | 24 | 94.1 | 88.1 | - |
| Belady, full future (upper bound) | 89.9 | 89.9 | 18.3 | 235 | 0 | 24 | 94.2 | 88.1 | - |

### layer-split 12/28 | budget new, drafter in VRAM 27 GB (2094) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static, per-layer budgets from profile | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 74.3 | 54.2 | - |
| LRU | 78.4 | 78.4 | 39.9 | 515 | 0 | 52 | 88.3 | 74.1 | - |
| LFU (persistent counts, gate) | 53.7 | 51.4 | 0.2 | 3 | 0 | 111 | 67.8 | 47.7 | - |
| aging H=64 tokens | 78.1 | 78.0 | 16.4 | 211 | 0 | 53 | 89.2 | 73.4 | - |
| aging H=256 tokens | 74.1 | 73.8 | 4.5 | 58 | 0 | 62 | 85.0 | 69.5 | - |
| aging H=1024 tokens | 67.1 | 66.4 | 1.3 | 16 | 0 | 79 | 80.0 | 61.6 | - |
| LRU, equal slots per layer | 78.7 | 78.7 | 39.8 | 514 | 0 | 51 | 88.3 | 74.6 | - |
| LRU, profile slots per layer | 78.7 | 78.7 | 39.9 | 514 | 0 | 51 | 88.3 | 74.5 | - |
| aging256, profile slots per layer | 74.1 | 73.7 | 4.4 | 57 | 0 | 62 | 84.9 | 69.4 | - |
| prompt-seeded aging256 | 76.4 | 76.3 | 4.1 | 53 | 11 | 57 | 86.3 | 72.1 | - |
| prompt-seeded aging256, profile layers | 76.3 | 76.2 | 4.1 | 53 | 11 | 57 | 86.3 | 72.0 | - |
| aging256 + prefetch top1 (acc .92) | 77.6 | 77.3 | 26.8 | 345 | 0 | 54 | 86.9 | 73.7 | 76 |
| aging256 + prefetch top2 (acc .92) | 78.4 | 78.0 | 38.6 | 498 | 0 | 52 | 88.1 | 74.2 | 52 |
| aging256 + prefetch top3 (acc .92) | 74.6 | 74.1 | 40.0 | 516 | 0 | 61 | 88.6 | 68.6 | 35 |
| aging256 + prefetch top2 (acc .87) | 77.5 | 77.1 | 39.5 | 509 | 0 | 54 | 87.9 | 73.1 | 44 |
| aging256 + prefetch top2 (acc .97) | 79.1 | 78.8 | 36.9 | 476 | 0 | 50 | 88.3 | 75.1 | 62 |
| LRU + prefetch top2 (acc .92) | 77.0 | 77.0 | 40.0 | 516 | 0 | 55 | 90.7 | 71.2 | 49 |
| seeded aging256 + prefetch top2 | 80.8 | 80.7 | 38.2 | 493 | 11 | 46 | 89.1 | 77.3 | 52 |
| Belady, 16-token lookahead | 78.4 | 78.4 | 39.9 | 515 | 0 | 52 | 88.3 | 74.1 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 28.9 | 373 | 0 | 29 | 88.3 | 87.5 | - |
| Belady, 256-token lookahead | 89.8 | 89.8 | 19.8 | 256 | 0 | 24 | 94.1 | 88.0 | - |
| Belady, full future (upper bound) | 89.9 | 89.8 | 18.2 | 235 | 0 | 24 | 94.2 | 88.0 | - |

### layer-split 12/28 | budget new, drafter in VRAM 27 GB (2094) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static, per-layer budgets from profile | 45.7 | 43.7 | 0.0 | 0 | 0 | 130 | 56.7 | 41.0 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 74.3 | 54.2 | - |
| LRU | 62.5 | 62.5 | 20.0 | 258 | 0 | 90 | 88.3 | 51.5 | - |
| LFU (persistent counts, gate) | 53.7 | 51.4 | 0.2 | 3 | 0 | 111 | 67.8 | 47.7 | - |
| aging H=64 tokens | 77.9 | 77.8 | 16.1 | 208 | 0 | 53 | 89.2 | 73.1 | - |
| aging H=256 tokens | 74.1 | 73.8 | 4.5 | 58 | 0 | 62 | 85.0 | 69.5 | - |
| aging H=1024 tokens | 67.1 | 66.4 | 1.3 | 16 | 0 | 79 | 80.0 | 61.6 | - |
| LRU, equal slots per layer | 53.2 | 53.2 | 20.0 | 258 | 0 | 112 | 88.3 | 38.2 | - |
| LRU, profile slots per layer | 52.9 | 52.9 | 20.0 | 258 | 0 | 113 | 88.3 | 37.8 | - |
| aging256, profile slots per layer | 74.1 | 73.7 | 4.4 | 57 | 0 | 62 | 84.9 | 69.4 | - |
| prompt-seeded aging256 | 76.4 | 76.3 | 4.1 | 53 | 11 | 57 | 86.3 | 72.1 | - |
| prompt-seeded aging256, profile layers | 76.3 | 76.2 | 4.1 | 53 | 11 | 57 | 86.3 | 72.0 | - |
| aging256 + prefetch top1 (acc .92) | 75.8 | 75.4 | 19.7 | 254 | 0 | 58 | 86.9 | 71.1 | 75 |
| aging256 + prefetch top2 (acc .92) | 67.2 | 66.9 | 20.0 | 258 | 0 | 79 | 88.1 | 58.2 | 52 |
| aging256 + prefetch top3 (acc .92) | 57.3 | 57.1 | 20.0 | 258 | 0 | 102 | 88.6 | 43.9 | 35 |
| aging256 + prefetch top2 (acc .87) | 63.9 | 63.5 | 20.0 | 258 | 0 | 87 | 87.9 | 53.7 | 43 |
| aging256 + prefetch top2 (acc .97) | 70.7 | 70.1 | 20.0 | 258 | 0 | 70 | 88.3 | 63.1 | 63 |
| LRU + prefetch top2 (acc .92) | 59.3 | 59.2 | 20.0 | 258 | 0 | 98 | 90.7 | 45.9 | 47 |
| seeded aging256 + prefetch top2 | 77.8 | 77.8 | 20.0 | 258 | 11 | 53 | 89.1 | 72.9 | 52 |
| Belady, 16-token lookahead | 62.5 | 62.5 | 20.0 | 258 | 0 | 90 | 88.3 | 51.5 | - |
| Belady, 64-token lookahead | 68.8 | 68.8 | 20.0 | 258 | 0 | 75 | 88.3 | 60.4 | - |
| Belady, 256-token lookahead | 88.8 | 88.7 | 18.7 | 241 | 0 | 27 | 94.1 | 86.5 | - |
| Belady, full future (upper bound) | 89.2 | 89.1 | 17.6 | 227 | 0 | 26 | 94.2 | 87.1 | - |

### layer-split 12/28 | budget new, drafter in host RAM 35.6 GB (2752) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static, per-layer budgets from profile | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static ORACLE (profile = eval data) | 66.4 | 65.4 | 0.0 | 0 | 0 | 81 | 80.5 | 60.4 | - |
| LRU | 84.1 | 84.1 | 38.1 | 491 | 0 | 38 | 90.9 | 81.3 | - |
| LFU (persistent counts, gate) | 59.9 | 57.3 | 0.3 | 3 | 0 | 96 | 74.6 | 53.6 | - |
| aging H=64 tokens | 82.5 | 82.4 | 17.1 | 220 | 0 | 42 | 91.4 | 78.6 | - |
| aging H=256 tokens | 79.2 | 78.9 | 5.4 | 70 | 0 | 50 | 88.7 | 75.1 | - |
| aging H=1024 tokens | 72.8 | 72.1 | 1.5 | 20 | 0 | 65 | 85.1 | 67.6 | - |
| LRU, equal slots per layer | 84.1 | 84.1 | 38.1 | 491 | 0 | 38 | 90.9 | 81.2 | - |
| LRU, profile slots per layer | 84.1 | 84.1 | 38.2 | 492 | 0 | 38 | 90.9 | 81.2 | - |
| aging256, profile slots per layer | 79.1 | 78.8 | 5.4 | 69 | 0 | 50 | 88.7 | 74.9 | - |
| prompt-seeded aging256 | 81.1 | 81.0 | 4.9 | 63 | 15 | 45 | 89.5 | 77.5 | - |
| prompt-seeded aging256, profile layers | 81.0 | 80.9 | 4.9 | 63 | 15 | 46 | 89.5 | 77.4 | - |
| aging256 + prefetch top1 (acc .92) | 82.0 | 81.8 | 23.1 | 298 | 0 | 43 | 90.1 | 78.6 | 73 |
| aging256 + prefetch top2 (acc .92) | 83.6 | 83.3 | 38.0 | 490 | 0 | 39 | 91.1 | 80.3 | 51 |
| aging256 + prefetch top3 (acc .92) | 83.9 | 83.7 | 54.5 | 702 | 0 | 39 | 91.6 | 80.6 | 33 |
| aging256 + prefetch top2 (acc .87) | 83.3 | 83.0 | 41.8 | 540 | 0 | 40 | 91.0 | 80.0 | 43 |
| aging256 + prefetch top2 (acc .97) | 83.9 | 83.6 | 34.0 | 438 | 0 | 39 | 91.3 | 80.7 | 62 |
| LRU + prefetch top2 (acc .92) | 87.5 | 87.5 | 47.2 | 609 | 0 | 30 | 92.8 | 85.2 | 47 |
| seeded aging256 + prefetch top2 | 85.1 | 85.0 | 35.3 | 455 | 15 | 36 | 91.7 | 82.3 | 51 |
| Belady, 16-token lookahead | 84.1 | 84.1 | 38.1 | 491 | 0 | 38 | 90.9 | 81.3 | - |
| Belady, 64-token lookahead | 88.7 | 88.7 | 27.2 | 351 | 0 | 27 | 90.9 | 87.7 | - |
| Belady, 256-token lookahead | 91.5 | 91.5 | 17.5 | 225 | 0 | 20 | 94.2 | 90.4 | - |
| Belady, full future (upper bound) | 92.0 | 92.0 | 14.9 | 192 | 0 | 19 | 95.6 | 90.4 | - |

### layer-split 12/28 | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static, per-layer budgets from profile | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static ORACLE (profile = eval data) | 66.4 | 65.4 | 0.0 | 0 | 0 | 81 | 80.5 | 60.4 | - |
| LRU | 84.1 | 84.1 | 38.0 | 491 | 0 | 38 | 90.9 | 81.2 | - |
| LFU (persistent counts, gate) | 59.9 | 57.3 | 0.3 | 3 | 0 | 96 | 74.6 | 53.6 | - |
| aging H=64 tokens | 82.5 | 82.4 | 17.1 | 220 | 0 | 42 | 91.4 | 78.6 | - |
| aging H=256 tokens | 79.2 | 78.9 | 5.4 | 70 | 0 | 50 | 88.7 | 75.1 | - |
| aging H=1024 tokens | 72.8 | 72.1 | 1.5 | 20 | 0 | 65 | 85.1 | 67.6 | - |
| LRU, equal slots per layer | 84.1 | 84.1 | 38.1 | 491 | 0 | 38 | 90.9 | 81.2 | - |
| LRU, profile slots per layer | 84.1 | 84.1 | 38.1 | 492 | 0 | 38 | 90.9 | 81.2 | - |
| aging256, profile slots per layer | 79.1 | 78.8 | 5.4 | 69 | 0 | 50 | 88.7 | 74.9 | - |
| prompt-seeded aging256 | 81.1 | 81.0 | 4.9 | 63 | 15 | 45 | 89.5 | 77.5 | - |
| prompt-seeded aging256, profile layers | 81.0 | 80.9 | 4.9 | 63 | 15 | 46 | 89.5 | 77.4 | - |
| aging256 + prefetch top1 (acc .92) | 82.0 | 81.8 | 23.1 | 298 | 0 | 43 | 90.1 | 78.6 | 73 |
| aging256 + prefetch top2 (acc .92) | 83.6 | 83.3 | 38.0 | 490 | 0 | 39 | 91.1 | 80.3 | 51 |
| aging256 + prefetch top3 (acc .92) | 83.9 | 83.6 | 54.1 | 698 | 0 | 39 | 91.6 | 80.6 | 33 |
| aging256 + prefetch top2 (acc .87) | 83.3 | 83.0 | 41.8 | 539 | 0 | 40 | 91.0 | 80.0 | 43 |
| aging256 + prefetch top2 (acc .97) | 83.9 | 83.6 | 34.0 | 438 | 0 | 39 | 91.3 | 80.7 | 62 |
| LRU + prefetch top2 (acc .92) | 87.4 | 87.4 | 47.2 | 609 | 0 | 30 | 92.8 | 85.1 | 47 |
| seeded aging256 + prefetch top2 | 85.1 | 85.0 | 35.3 | 455 | 15 | 36 | 91.7 | 82.3 | 51 |
| Belady, 16-token lookahead | 84.1 | 84.1 | 38.0 | 491 | 0 | 38 | 90.9 | 81.2 | - |
| Belady, 64-token lookahead | 88.7 | 88.7 | 27.2 | 351 | 0 | 27 | 90.9 | 87.7 | - |
| Belady, 256-token lookahead | 91.5 | 91.5 | 17.5 | 225 | 0 | 20 | 94.2 | 90.4 | - |
| Belady, full future (upper bound) | 92.0 | 92.0 | 14.9 | 192 | 0 | 19 | 95.6 | 90.4 | - |

### layer-split 12/28 | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static, per-layer budgets from profile | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static ORACLE (profile = eval data) | 66.4 | 65.4 | 0.0 | 0 | 0 | 81 | 80.5 | 60.4 | - |
| LRU | 83.7 | 83.7 | 36.9 | 476 | 0 | 39 | 90.9 | 80.6 | - |
| LFU (persistent counts, gate) | 59.9 | 57.3 | 0.3 | 3 | 0 | 96 | 74.6 | 53.6 | - |
| aging H=64 tokens | 82.5 | 82.4 | 17.1 | 220 | 0 | 42 | 91.4 | 78.6 | - |
| aging H=256 tokens | 79.2 | 78.9 | 5.4 | 70 | 0 | 50 | 88.7 | 75.1 | - |
| aging H=1024 tokens | 72.8 | 72.1 | 1.5 | 20 | 0 | 65 | 85.1 | 67.6 | - |
| LRU, equal slots per layer | 83.7 | 83.7 | 36.9 | 476 | 0 | 39 | 90.9 | 80.6 | - |
| LRU, profile slots per layer | 83.7 | 83.6 | 36.9 | 477 | 0 | 39 | 90.9 | 80.6 | - |
| aging256, profile slots per layer | 79.1 | 78.8 | 5.4 | 69 | 0 | 50 | 88.7 | 74.9 | - |
| prompt-seeded aging256 | 81.1 | 81.0 | 4.9 | 63 | 15 | 45 | 89.5 | 77.5 | - |
| prompt-seeded aging256, profile layers | 81.0 | 80.9 | 4.9 | 63 | 15 | 46 | 89.5 | 77.4 | - |
| aging256 + prefetch top1 (acc .92) | 82.0 | 81.8 | 23.0 | 296 | 0 | 43 | 90.1 | 78.5 | 73 |
| aging256 + prefetch top2 (acc .92) | 83.2 | 82.9 | 35.6 | 459 | 0 | 40 | 91.1 | 79.8 | 51 |
| aging256 + prefetch top3 (acc .92) | 81.5 | 81.1 | 39.9 | 515 | 0 | 44 | 91.6 | 77.1 | 35 |
| aging256 + prefetch top2 (acc .87) | 82.6 | 82.3 | 37.7 | 486 | 0 | 42 | 91.0 | 79.1 | 43 |
| aging256 + prefetch top2 (acc .97) | 83.6 | 83.4 | 32.6 | 421 | 0 | 39 | 91.3 | 80.3 | 62 |
| LRU + prefetch top2 (acc .92) | 85.1 | 85.1 | 39.8 | 514 | 0 | 36 | 92.8 | 81.8 | 48 |
| seeded aging256 + prefetch top2 | 85.0 | 85.0 | 34.5 | 445 | 15 | 36 | 91.7 | 82.2 | 51 |
| Belady, 16-token lookahead | 83.7 | 83.7 | 36.9 | 476 | 0 | 39 | 90.9 | 80.6 | - |
| Belady, 64-token lookahead | 88.5 | 88.5 | 27.1 | 350 | 0 | 28 | 90.9 | 87.5 | - |
| Belady, 256-token lookahead | 91.5 | 91.5 | 17.4 | 225 | 0 | 20 | 94.2 | 90.3 | - |
| Belady, full future (upper bound) | 91.9 | 91.9 | 14.9 | 192 | 0 | 19 | 95.6 | 90.3 | - |

### layer-split 12/28 | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static, per-layer budgets from profile | 50.6 | 48.5 | 0.0 | 0 | 0 | 118 | 62.8 | 45.4 | - |
| static ORACLE (profile = eval data) | 66.4 | 65.4 | 0.0 | 0 | 0 | 81 | 80.5 | 60.4 | - |
| LRU | 71.1 | 71.1 | 20.0 | 258 | 0 | 69 | 90.9 | 62.7 | - |
| LFU (persistent counts, gate) | 59.9 | 57.3 | 0.3 | 3 | 0 | 96 | 74.6 | 53.6 | - |
| aging H=64 tokens | 82.1 | 82.0 | 16.6 | 215 | 0 | 43 | 91.4 | 78.1 | - |
| aging H=256 tokens | 79.2 | 78.9 | 5.4 | 70 | 0 | 50 | 88.7 | 75.1 | - |
| aging H=1024 tokens | 72.8 | 72.1 | 1.5 | 20 | 0 | 65 | 85.1 | 67.6 | - |
| LRU, equal slots per layer | 64.4 | 64.5 | 20.0 | 258 | 0 | 85 | 90.9 | 53.1 | - |
| LRU, profile slots per layer | 63.9 | 64.0 | 20.0 | 258 | 0 | 87 | 90.9 | 52.4 | - |
| aging256, profile slots per layer | 79.1 | 78.8 | 5.4 | 69 | 0 | 50 | 88.7 | 74.9 | - |
| prompt-seeded aging256 | 81.1 | 81.0 | 4.9 | 63 | 15 | 45 | 89.5 | 77.5 | - |
| prompt-seeded aging256, profile layers | 81.0 | 80.9 | 4.9 | 63 | 15 | 46 | 89.5 | 77.4 | - |
| aging256 + prefetch top1 (acc .92) | 81.0 | 80.6 | 19.0 | 245 | 0 | 46 | 90.1 | 77.0 | 72 |
| aging256 + prefetch top2 (acc .92) | 75.1 | 74.8 | 20.0 | 258 | 0 | 60 | 91.1 | 68.3 | 51 |
| aging256 + prefetch top3 (acc .92) | 64.7 | 64.8 | 20.0 | 258 | 0 | 85 | 91.6 | 53.2 | 35 |
| aging256 + prefetch top2 (acc .87) | 71.8 | 71.7 | 20.0 | 258 | 0 | 68 | 91.0 | 63.6 | 41 |
| aging256 + prefetch top2 (acc .97) | 78.7 | 78.1 | 20.0 | 258 | 0 | 51 | 91.3 | 73.4 | 63 |
| LRU + prefetch top2 (acc .92) | 67.2 | 67.1 | 20.0 | 258 | 0 | 79 | 92.8 | 56.2 | 46 |
| seeded aging256 + prefetch top2 | 82.7 | 82.7 | 20.0 | 258 | 14 | 41 | 91.7 | 78.9 | 51 |
| Belady, 16-token lookahead | 71.1 | 71.1 | 20.0 | 258 | 0 | 69 | 90.9 | 62.7 | - |
| Belady, 64-token lookahead | 75.2 | 75.0 | 20.0 | 258 | 0 | 60 | 90.9 | 68.4 | - |
| Belady, 256-token lookahead | 90.9 | 90.9 | 17.0 | 219 | 0 | 22 | 94.2 | 89.5 | - |
| Belady, full future (upper bound) | 91.6 | 91.6 | 14.7 | 190 | 0 | 20 | 95.6 | 89.9 | - |

### twin (both cards, hash) | budget maya-like 25 GB (1939 slots) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static, per-layer budgets from profile | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 60.8 | 59.6 | - |
| LRU | 81.1 | 81.1 | 45.4 | 586 | 0 | 45 | 81.1 | 81.1 | - |
| LFU (persistent counts, gate) | 53.4 | 50.8 | 0.2 | 2 | 0 | 112 | 54.0 | 52.9 | - |
| aging H=64 tokens | 78.5 | 78.4 | 15.4 | 199 | 0 | 52 | 78.5 | 78.4 | - |
| aging H=256 tokens | 74.9 | 74.5 | 3.9 | 51 | 0 | 60 | 74.9 | 74.8 | - |
| aging H=1024 tokens | 67.4 | 66.6 | 1.3 | 17 | 0 | 78 | 67.7 | 67.2 | - |
| LRU, equal slots per layer | 80.9 | 80.9 | 45.8 | 591 | 0 | 46 | 80.9 | 80.9 | - |
| LRU, profile slots per layer | 80.8 | 80.8 | 46.0 | 593 | 0 | 46 | 80.9 | 80.8 | - |
| aging256, profile slots per layer | 74.5 | 74.2 | 3.9 | 50 | 0 | 61 | 74.6 | 74.4 | - |
| prompt-seeded aging256 | 77.3 | 77.2 | 3.6 | 46 | 11 | 54 | 77.3 | 77.3 | - |
| prompt-seeded aging256, profile layers | 76.9 | 76.8 | 3.5 | 46 | 11 | 55 | 77.0 | 76.8 | - |
| aging256 + prefetch top1 (acc .92) | 78.3 | 78.0 | 25.5 | 329 | 0 | 52 | 78.3 | 78.3 | 75 |
| aging256 + prefetch top2 (acc .92) | 80.8 | 80.6 | 42.4 | 547 | 0 | 46 | 80.9 | 80.8 | 60 |
| aging256 + prefetch top3 (acc .92) | 82.3 | 82.1 | 60.1 | 776 | 0 | 42 | 82.4 | 82.3 | 46 |
| aging256 + prefetch top2 (acc .87) | 80.5 | 80.2 | 46.4 | 599 | 0 | 47 | 80.5 | 80.4 | 51 |
| aging256 + prefetch top2 (acc .97) | 81.2 | 81.0 | 38.2 | 493 | 0 | 45 | 81.2 | 81.2 | 71 |
| LRU + prefetch top2 (acc .92) | 85.5 | 85.5 | 54.3 | 700 | 0 | 35 | 85.5 | 85.4 | 54 |
| seeded aging256 + prefetch top2 | 82.6 | 82.6 | 39.3 | 507 | 11 | 42 | 82.6 | 82.7 | 59 |
| Belady, 16-token lookahead | 81.1 | 81.1 | 45.4 | 586 | 0 | 45 | 81.1 | 81.1 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.5 | 380 | 0 | 29 | 87.8 | 87.7 | - |
| Belady, 256-token lookahead | 90.3 | 90.3 | 19.2 | 248 | 0 | 23 | 90.3 | 90.2 | - |
| Belady, full future (upper bound) | 90.3 | 90.3 | 17.7 | 228 | 0 | 23 | 90.3 | 90.2 | - |

### twin (both cards, hash) | budget maya-like 25 GB (1939 slots) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static, per-layer budgets from profile | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 60.8 | 59.6 | - |
| LRU | 81.1 | 81.1 | 45.4 | 585 | 0 | 45 | 81.1 | 81.0 | - |
| LFU (persistent counts, gate) | 53.4 | 50.8 | 0.2 | 2 | 0 | 112 | 54.0 | 52.9 | - |
| aging H=64 tokens | 78.5 | 78.4 | 15.4 | 199 | 0 | 52 | 78.5 | 78.4 | - |
| aging H=256 tokens | 74.9 | 74.5 | 3.9 | 51 | 0 | 60 | 74.9 | 74.8 | - |
| aging H=1024 tokens | 67.4 | 66.6 | 1.3 | 17 | 0 | 78 | 67.7 | 67.2 | - |
| LRU, equal slots per layer | 80.9 | 80.9 | 45.8 | 591 | 0 | 46 | 80.9 | 80.9 | - |
| LRU, profile slots per layer | 80.8 | 80.8 | 45.9 | 593 | 0 | 46 | 80.9 | 80.8 | - |
| aging256, profile slots per layer | 74.5 | 74.2 | 3.9 | 50 | 0 | 61 | 74.6 | 74.4 | - |
| prompt-seeded aging256 | 77.3 | 77.2 | 3.6 | 46 | 11 | 54 | 77.3 | 77.3 | - |
| prompt-seeded aging256, profile layers | 76.9 | 76.8 | 3.5 | 46 | 11 | 55 | 77.0 | 76.8 | - |
| aging256 + prefetch top1 (acc .92) | 78.3 | 78.0 | 25.5 | 329 | 0 | 52 | 78.3 | 78.3 | 75 |
| aging256 + prefetch top2 (acc .92) | 80.8 | 80.6 | 42.4 | 546 | 0 | 46 | 80.8 | 80.8 | 60 |
| aging256 + prefetch top3 (acc .92) | 82.2 | 82.0 | 59.4 | 766 | 0 | 43 | 82.3 | 82.2 | 46 |
| aging256 + prefetch top2 (acc .87) | 80.5 | 80.2 | 46.3 | 598 | 0 | 47 | 80.5 | 80.4 | 51 |
| aging256 + prefetch top2 (acc .97) | 81.2 | 80.9 | 38.2 | 492 | 0 | 45 | 81.2 | 81.2 | 71 |
| LRU + prefetch top2 (acc .92) | 85.4 | 85.4 | 54.2 | 699 | 0 | 35 | 85.4 | 85.4 | 54 |
| seeded aging256 + prefetch top2 | 82.6 | 82.6 | 39.3 | 507 | 11 | 42 | 82.6 | 82.7 | 59 |
| Belady, 16-token lookahead | 81.1 | 81.1 | 45.4 | 585 | 0 | 45 | 81.1 | 81.0 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.4 | 380 | 0 | 29 | 87.8 | 87.6 | - |
| Belady, 256-token lookahead | 90.3 | 90.2 | 19.2 | 248 | 0 | 23 | 90.3 | 90.2 | - |
| Belady, full future (upper bound) | 90.3 | 90.2 | 17.7 | 228 | 0 | 23 | 90.3 | 90.2 | - |

### twin (both cards, hash) | budget maya-like 25 GB (1939 slots) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static, per-layer budgets from profile | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 60.8 | 59.6 | - |
| LRU | 79.2 | 79.2 | 39.8 | 513 | 0 | 50 | 79.2 | 79.2 | - |
| LFU (persistent counts, gate) | 53.4 | 50.8 | 0.2 | 2 | 0 | 112 | 54.0 | 52.9 | - |
| aging H=64 tokens | 78.5 | 78.4 | 15.4 | 199 | 0 | 52 | 78.5 | 78.4 | - |
| aging H=256 tokens | 74.9 | 74.5 | 3.9 | 51 | 0 | 60 | 74.9 | 74.8 | - |
| aging H=1024 tokens | 67.4 | 66.6 | 1.3 | 17 | 0 | 78 | 67.7 | 67.2 | - |
| LRU, equal slots per layer | 79.2 | 79.2 | 39.8 | 513 | 0 | 50 | 79.2 | 79.2 | - |
| LRU, profile slots per layer | 79.1 | 79.0 | 39.8 | 513 | 0 | 50 | 79.1 | 79.0 | - |
| aging256, profile slots per layer | 74.5 | 74.2 | 3.9 | 50 | 0 | 61 | 74.6 | 74.4 | - |
| prompt-seeded aging256 | 77.3 | 77.2 | 3.6 | 46 | 11 | 54 | 77.3 | 77.3 | - |
| prompt-seeded aging256, profile layers | 76.9 | 76.8 | 3.5 | 46 | 11 | 55 | 77.0 | 76.8 | - |
| aging256 + prefetch top1 (acc .92) | 78.2 | 78.0 | 25.3 | 326 | 0 | 52 | 78.3 | 78.2 | 75 |
| aging256 + prefetch top2 (acc .92) | 79.8 | 79.4 | 37.8 | 487 | 0 | 49 | 79.8 | 79.7 | 60 |
| aging256 + prefetch top3 (acc .92) | 76.7 | 76.1 | 40.0 | 516 | 0 | 56 | 76.8 | 76.5 | 46 |
| aging256 + prefetch top2 (acc .87) | 78.9 | 78.5 | 39.1 | 504 | 0 | 51 | 79.0 | 78.9 | 51 |
| aging256 + prefetch top2 (acc .97) | 80.5 | 80.2 | 35.5 | 458 | 0 | 47 | 80.6 | 80.5 | 71 |
| LRU + prefetch top2 (acc .92) | 78.6 | 78.6 | 40.0 | 516 | 0 | 51 | 78.6 | 78.6 | 55 |
| seeded aging256 + prefetch top2 | 82.4 | 82.3 | 37.2 | 480 | 11 | 42 | 82.4 | 82.4 | 59 |
| Belady, 16-token lookahead | 79.2 | 79.2 | 39.8 | 513 | 0 | 50 | 79.2 | 79.2 | - |
| Belady, 64-token lookahead | 87.6 | 87.5 | 29.4 | 379 | 0 | 30 | 87.6 | 87.5 | - |
| Belady, 256-token lookahead | 90.2 | 90.2 | 19.2 | 247 | 0 | 24 | 90.2 | 90.2 | - |
| Belady, full future (upper bound) | 90.2 | 90.2 | 17.7 | 228 | 0 | 24 | 90.2 | 90.2 | - |

### twin (both cards, hash) | budget maya-like 25 GB (1939 slots) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static, per-layer budgets from profile | 45.5 | 43.6 | 0.0 | 0 | 0 | 131 | 46.3 | 44.7 | - |
| static ORACLE (profile = eval data) | 60.2 | 59.1 | 0.0 | 0 | 0 | 95 | 60.8 | 59.6 | - |
| LRU | 61.0 | 60.9 | 20.0 | 258 | 0 | 94 | 61.5 | 60.4 | - |
| LFU (persistent counts, gate) | 53.4 | 50.8 | 0.2 | 2 | 0 | 112 | 54.0 | 52.9 | - |
| aging H=64 tokens | 78.3 | 78.2 | 15.2 | 196 | 0 | 52 | 78.4 | 78.3 | - |
| aging H=256 tokens | 74.9 | 74.5 | 3.9 | 51 | 0 | 60 | 74.9 | 74.8 | - |
| aging H=1024 tokens | 67.4 | 66.6 | 1.3 | 17 | 0 | 78 | 67.7 | 67.2 | - |
| LRU, equal slots per layer | 48.1 | 48.2 | 20.0 | 258 | 0 | 125 | 48.7 | 47.5 | - |
| LRU, profile slots per layer | 47.9 | 48.0 | 20.0 | 258 | 0 | 125 | 48.4 | 47.5 | - |
| aging256, profile slots per layer | 74.5 | 74.2 | 3.9 | 50 | 0 | 61 | 74.6 | 74.4 | - |
| prompt-seeded aging256 | 77.3 | 77.2 | 3.6 | 46 | 11 | 54 | 77.3 | 77.3 | - |
| prompt-seeded aging256, profile layers | 76.9 | 76.8 | 3.5 | 46 | 11 | 55 | 77.0 | 76.8 | - |
| aging256 + prefetch top1 (acc .92) | 76.5 | 76.0 | 19.5 | 252 | 0 | 57 | 76.6 | 76.4 | 74 |
| aging256 + prefetch top2 (acc .92) | 67.0 | 66.6 | 20.0 | 258 | 0 | 79 | 66.8 | 67.2 | 58 |
| aging256 + prefetch top3 (acc .92) | 56.7 | 56.6 | 20.0 | 258 | 0 | 104 | 57.2 | 56.2 | 44 |
| aging256 + prefetch top2 (acc .87) | 63.2 | 62.9 | 20.0 | 258 | 0 | 88 | 63.9 | 62.6 | 48 |
| aging256 + prefetch top2 (acc .97) | 70.8 | 70.4 | 20.0 | 258 | 0 | 70 | 71.2 | 70.4 | 71 |
| LRU + prefetch top2 (acc .92) | 57.4 | 57.4 | 20.0 | 258 | 0 | 102 | 58.2 | 56.7 | 51 |
| seeded aging256 + prefetch top2 | 78.9 | 78.8 | 20.0 | 258 | 11 | 51 | 78.9 | 78.8 | 59 |
| Belady, 16-token lookahead | 61.0 | 60.9 | 20.0 | 258 | 0 | 94 | 61.5 | 60.4 | - |
| Belady, 64-token lookahead | 67.4 | 67.2 | 20.0 | 258 | 0 | 78 | 67.7 | 67.1 | - |
| Belady, 256-token lookahead | 89.3 | 89.2 | 18.3 | 236 | 0 | 26 | 89.3 | 89.2 | - |
| Belady, full future (upper bound) | 89.6 | 89.5 | 17.2 | 221 | 0 | 25 | 89.6 | 89.5 | - |

### twin (both cards, hash) | budget new, drafter in VRAM 27 GB (2094) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static, per-layer budgets from profile | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static ORACLE (profile = eval data) | 62.0 | 60.9 | 0.0 | 0 | 0 | 91 | 62.5 | 61.4 | - |
| LRU | 82.2 | 82.2 | 42.8 | 553 | 0 | 43 | 82.2 | 82.1 | - |
| LFU (persistent counts, gate) | 55.2 | 52.5 | 0.2 | 3 | 0 | 108 | 55.8 | 54.6 | - |
| aging H=64 tokens | 79.9 | 79.8 | 16.5 | 212 | 0 | 48 | 79.9 | 79.8 | - |
| aging H=256 tokens | 76.3 | 76.0 | 4.2 | 54 | 0 | 57 | 76.4 | 76.3 | - |
| aging H=1024 tokens | 69.1 | 68.3 | 1.3 | 17 | 0 | 74 | 69.4 | 68.9 | - |
| LRU, equal slots per layer | 82.0 | 82.0 | 43.2 | 558 | 0 | 43 | 82.0 | 82.0 | - |
| LRU, profile slots per layer | 81.9 | 81.9 | 43.4 | 560 | 0 | 43 | 82.0 | 81.8 | - |
| aging256, profile slots per layer | 76.0 | 75.7 | 4.1 | 53 | 0 | 58 | 76.1 | 75.9 | - |
| prompt-seeded aging256 | 78.7 | 78.6 | 3.8 | 48 | 11 | 51 | 78.7 | 78.7 | - |
| prompt-seeded aging256, profile layers | 78.3 | 78.2 | 3.7 | 48 | 11 | 52 | 78.4 | 78.2 | - |
| aging256 + prefetch top1 (acc .92) | 79.6 | 79.3 | 24.3 | 314 | 0 | 49 | 79.6 | 79.5 | 74 |
| aging256 + prefetch top2 (acc .92) | 82.0 | 81.7 | 40.5 | 522 | 0 | 43 | 82.0 | 81.9 | 59 |
| aging256 + prefetch top3 (acc .92) | 83.4 | 83.2 | 57.5 | 741 | 0 | 40 | 83.5 | 83.4 | 45 |
| aging256 + prefetch top2 (acc .87) | 81.6 | 81.4 | 44.4 | 573 | 0 | 44 | 81.7 | 81.6 | 50 |
| aging256 + prefetch top2 (acc .97) | 82.3 | 82.1 | 36.3 | 468 | 0 | 42 | 82.4 | 82.3 | 71 |
| LRU + prefetch top2 (acc .92) | 86.3 | 86.3 | 51.5 | 665 | 0 | 33 | 86.3 | 86.3 | 53 |
| seeded aging256 + prefetch top2 | 83.7 | 83.7 | 37.5 | 484 | 11 | 39 | 83.7 | 83.7 | 58 |
| Belady, 16-token lookahead | 82.2 | 82.2 | 42.8 | 553 | 0 | 43 | 82.2 | 82.1 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.5 | 380 | 0 | 29 | 87.8 | 87.7 | - |
| Belady, 256-token lookahead | 90.9 | 90.8 | 18.4 | 237 | 0 | 22 | 90.9 | 90.8 | - |
| Belady, full future (upper bound) | 90.9 | 90.8 | 16.7 | 216 | 0 | 22 | 90.9 | 90.8 | - |

### twin (both cards, hash) | budget new, drafter in VRAM 27 GB (2094) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static, per-layer budgets from profile | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static ORACLE (profile = eval data) | 62.0 | 60.9 | 0.0 | 0 | 0 | 91 | 62.5 | 61.4 | - |
| LRU | 82.1 | 82.1 | 42.8 | 552 | 0 | 43 | 82.2 | 82.1 | - |
| LFU (persistent counts, gate) | 55.2 | 52.5 | 0.2 | 3 | 0 | 108 | 55.8 | 54.6 | - |
| aging H=64 tokens | 79.9 | 79.8 | 16.5 | 212 | 0 | 48 | 79.9 | 79.8 | - |
| aging H=256 tokens | 76.3 | 76.0 | 4.2 | 54 | 0 | 57 | 76.4 | 76.3 | - |
| aging H=1024 tokens | 69.1 | 68.3 | 1.3 | 17 | 0 | 74 | 69.4 | 68.9 | - |
| LRU, equal slots per layer | 82.0 | 82.0 | 43.2 | 557 | 0 | 43 | 82.0 | 81.9 | - |
| LRU, profile slots per layer | 81.9 | 81.9 | 43.4 | 559 | 0 | 43 | 82.0 | 81.8 | - |
| aging256, profile slots per layer | 76.0 | 75.7 | 4.1 | 53 | 0 | 58 | 76.1 | 75.9 | - |
| prompt-seeded aging256 | 78.7 | 78.6 | 3.8 | 48 | 11 | 51 | 78.7 | 78.7 | - |
| prompt-seeded aging256, profile layers | 78.3 | 78.2 | 3.7 | 48 | 11 | 52 | 78.4 | 78.2 | - |
| aging256 + prefetch top1 (acc .92) | 79.6 | 79.3 | 24.3 | 314 | 0 | 49 | 79.6 | 79.5 | 74 |
| aging256 + prefetch top2 (acc .92) | 82.0 | 81.7 | 40.4 | 521 | 0 | 43 | 82.0 | 81.9 | 59 |
| aging256 + prefetch top3 (acc .92) | 83.4 | 83.1 | 56.9 | 734 | 0 | 40 | 83.4 | 83.3 | 45 |
| aging256 + prefetch top2 (acc .87) | 81.6 | 81.4 | 44.4 | 573 | 0 | 44 | 81.7 | 81.6 | 50 |
| aging256 + prefetch top2 (acc .97) | 82.3 | 82.1 | 36.3 | 468 | 0 | 42 | 82.4 | 82.3 | 71 |
| LRU + prefetch top2 (acc .92) | 86.3 | 86.3 | 51.4 | 664 | 0 | 33 | 86.3 | 86.2 | 53 |
| seeded aging256 + prefetch top2 | 83.7 | 83.7 | 37.5 | 484 | 11 | 39 | 83.7 | 83.7 | 58 |
| Belady, 16-token lookahead | 82.1 | 82.1 | 42.8 | 552 | 0 | 43 | 82.2 | 82.1 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.4 | 380 | 0 | 29 | 87.8 | 87.6 | - |
| Belady, 256-token lookahead | 90.8 | 90.8 | 18.4 | 237 | 0 | 22 | 90.9 | 90.8 | - |
| Belady, full future (upper bound) | 90.8 | 90.8 | 16.7 | 216 | 0 | 22 | 90.9 | 90.8 | - |

### twin (both cards, hash) | budget new, drafter in VRAM 27 GB (2094) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static, per-layer budgets from profile | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static ORACLE (profile = eval data) | 62.0 | 60.9 | 0.0 | 0 | 0 | 91 | 62.5 | 61.4 | - |
| LRU | 81.0 | 80.9 | 39.3 | 506 | 0 | 46 | 81.0 | 80.9 | - |
| LFU (persistent counts, gate) | 55.2 | 52.5 | 0.2 | 3 | 0 | 108 | 55.8 | 54.6 | - |
| aging H=64 tokens | 79.9 | 79.8 | 16.5 | 212 | 0 | 48 | 79.9 | 79.8 | - |
| aging H=256 tokens | 76.3 | 76.0 | 4.2 | 54 | 0 | 57 | 76.4 | 76.3 | - |
| aging H=1024 tokens | 69.1 | 68.3 | 1.3 | 17 | 0 | 74 | 69.4 | 68.9 | - |
| LRU, equal slots per layer | 80.8 | 80.8 | 39.3 | 507 | 0 | 46 | 80.9 | 80.8 | - |
| LRU, profile slots per layer | 80.7 | 80.6 | 39.4 | 508 | 0 | 46 | 80.8 | 80.6 | - |
| aging256, profile slots per layer | 76.0 | 75.7 | 4.1 | 53 | 0 | 58 | 76.1 | 75.9 | - |
| prompt-seeded aging256 | 78.7 | 78.6 | 3.8 | 48 | 11 | 51 | 78.7 | 78.7 | - |
| prompt-seeded aging256, profile layers | 78.3 | 78.2 | 3.7 | 48 | 11 | 52 | 78.4 | 78.2 | - |
| aging256 + prefetch top1 (acc .92) | 79.5 | 79.3 | 24.1 | 311 | 0 | 49 | 79.6 | 79.5 | 74 |
| aging256 + prefetch top2 (acc .92) | 81.2 | 80.9 | 37.0 | 477 | 0 | 45 | 81.2 | 81.1 | 59 |
| aging256 + prefetch top3 (acc .92) | 78.7 | 78.2 | 40.0 | 516 | 0 | 51 | 78.9 | 78.6 | 46 |
| aging256 + prefetch top2 (acc .87) | 80.4 | 80.1 | 38.6 | 498 | 0 | 47 | 80.5 | 80.3 | 50 |
| aging256 + prefetch top2 (acc .97) | 81.8 | 81.5 | 34.3 | 442 | 0 | 44 | 81.8 | 81.8 | 71 |
| LRU + prefetch top2 (acc .92) | 81.4 | 81.3 | 40.0 | 516 | 0 | 45 | 81.3 | 81.4 | 54 |
| seeded aging256 + prefetch top2 | 83.5 | 83.5 | 36.1 | 466 | 11 | 39 | 83.5 | 83.5 | 58 |
| Belady, 16-token lookahead | 81.0 | 80.9 | 39.3 | 506 | 0 | 46 | 81.0 | 80.9 | - |
| Belady, 64-token lookahead | 87.6 | 87.5 | 29.4 | 379 | 0 | 30 | 87.6 | 87.5 | - |
| Belady, 256-token lookahead | 90.8 | 90.8 | 18.3 | 236 | 0 | 22 | 90.8 | 90.8 | - |
| Belady, full future (upper bound) | 90.8 | 90.8 | 16.7 | 216 | 0 | 22 | 90.8 | 90.8 | - |

### twin (both cards, hash) | budget new, drafter in VRAM 27 GB (2094) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static, per-layer budgets from profile | 46.8 | 44.8 | 0.0 | 0 | 0 | 128 | 47.4 | 46.1 | - |
| static ORACLE (profile = eval data) | 62.0 | 60.9 | 0.0 | 0 | 0 | 91 | 62.5 | 61.4 | - |
| LRU | 63.4 | 63.4 | 20.0 | 258 | 0 | 88 | 64.1 | 62.6 | - |
| LFU (persistent counts, gate) | 55.2 | 52.5 | 0.2 | 3 | 0 | 108 | 55.8 | 54.6 | - |
| aging H=64 tokens | 79.7 | 79.5 | 16.2 | 209 | 0 | 49 | 79.7 | 79.6 | - |
| aging H=256 tokens | 76.3 | 76.0 | 4.2 | 54 | 0 | 57 | 76.4 | 76.3 | - |
| aging H=1024 tokens | 69.1 | 68.3 | 1.3 | 17 | 0 | 74 | 69.4 | 68.9 | - |
| LRU, equal slots per layer | 51.6 | 51.5 | 20.0 | 258 | 0 | 116 | 52.2 | 50.9 | - |
| LRU, profile slots per layer | 51.3 | 51.2 | 20.0 | 258 | 0 | 117 | 51.9 | 50.8 | - |
| aging256, profile slots per layer | 76.0 | 75.7 | 4.1 | 53 | 0 | 58 | 76.1 | 75.9 | - |
| prompt-seeded aging256 | 78.7 | 78.6 | 3.8 | 48 | 11 | 51 | 78.7 | 78.7 | - |
| prompt-seeded aging256, profile layers | 78.3 | 78.2 | 3.7 | 48 | 11 | 52 | 78.4 | 78.2 | - |
| aging256 + prefetch top1 (acc .92) | 78.0 | 77.6 | 19.3 | 249 | 0 | 53 | 78.1 | 77.9 | 74 |
| aging256 + prefetch top2 (acc .92) | 69.1 | 68.9 | 20.0 | 258 | 0 | 74 | 68.9 | 69.3 | 58 |
| aging256 + prefetch top3 (acc .92) | 58.4 | 58.1 | 20.0 | 258 | 0 | 100 | 59.0 | 57.8 | 43 |
| aging256 + prefetch top2 (acc .87) | 65.6 | 65.3 | 20.0 | 258 | 0 | 83 | 65.8 | 65.4 | 48 |
| aging256 + prefetch top2 (acc .97) | 73.8 | 73.3 | 20.0 | 258 | 0 | 63 | 74.0 | 73.5 | 71 |
| LRU + prefetch top2 (acc .92) | 59.7 | 59.6 | 20.0 | 258 | 0 | 97 | 60.4 | 59.0 | 51 |
| seeded aging256 + prefetch top2 | 80.4 | 80.3 | 20.0 | 258 | 11 | 47 | 80.4 | 80.3 | 58 |
| Belady, 16-token lookahead | 63.4 | 63.4 | 20.0 | 258 | 0 | 88 | 64.1 | 62.6 | - |
| Belady, 64-token lookahead | 67.4 | 67.2 | 20.0 | 258 | 0 | 78 | 67.7 | 67.1 | - |
| Belady, 256-token lookahead | 90.1 | 90.0 | 17.7 | 228 | 0 | 24 | 90.1 | 90.0 | - |
| Belady, full future (upper bound) | 90.3 | 90.3 | 16.4 | 211 | 0 | 23 | 90.4 | 90.3 | - |

### twin (both cards, hash) | budget new, drafter in host RAM 35.6 GB (2752) | swap cap unlimited

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static, per-layer budgets from profile | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static ORACLE (profile = eval data) | 68.4 | 67.3 | 0.0 | 0 | 0 | 76 | 68.9 | 67.9 | - |
| LRU | 85.7 | 85.6 | 34.4 | 444 | 0 | 34 | 85.7 | 85.6 | - |
| LFU (persistent counts, gate) | 61.6 | 58.8 | 0.3 | 3 | 0 | 92 | 62.2 | 61.0 | - |
| aging H=64 tokens | 84.4 | 84.4 | 18.4 | 237 | 0 | 37 | 84.5 | 84.4 | - |
| aging H=256 tokens | 81.2 | 80.9 | 5.4 | 69 | 0 | 45 | 81.2 | 81.1 | - |
| aging H=1024 tokens | 75.0 | 74.3 | 1.6 | 20 | 0 | 60 | 75.2 | 74.7 | - |
| LRU, equal slots per layer | 85.5 | 85.5 | 34.7 | 448 | 0 | 35 | 85.6 | 85.5 | - |
| LRU, profile slots per layer | 85.5 | 85.5 | 34.8 | 449 | 0 | 35 | 85.6 | 85.4 | - |
| aging256, profile slots per layer | 81.0 | 80.7 | 5.3 | 68 | 0 | 46 | 81.0 | 80.9 | - |
| prompt-seeded aging256 | 83.0 | 83.0 | 4.8 | 62 | 14 | 41 | 83.1 | 83.0 | - |
| prompt-seeded aging256, profile layers | 82.8 | 82.8 | 4.7 | 61 | 14 | 41 | 82.9 | 82.8 | - |
| aging256 + prefetch top1 (acc .92) | 83.7 | 83.5 | 20.7 | 267 | 0 | 39 | 83.8 | 83.7 | 71 |
| aging256 + prefetch top2 (acc .92) | 85.7 | 85.5 | 34.1 | 439 | 0 | 34 | 85.8 | 85.7 | 57 |
| aging256 + prefetch top3 (acc .92) | 87.0 | 86.8 | 48.7 | 628 | 0 | 31 | 87.0 | 87.0 | 44 |
| aging256 + prefetch top2 (acc .87) | 85.4 | 85.3 | 37.9 | 489 | 0 | 35 | 85.5 | 85.4 | 47 |
| aging256 + prefetch top2 (acc .97) | 86.0 | 85.8 | 30.1 | 388 | 0 | 34 | 86.0 | 85.9 | 69 |
| LRU + prefetch top2 (acc .92) | 89.0 | 89.1 | 42.4 | 547 | 0 | 26 | 89.1 | 89.0 | 51 |
| seeded aging256 + prefetch top2 | 87.1 | 87.0 | 31.6 | 408 | 14 | 31 | 87.1 | 87.0 | 55 |
| Belady, 16-token lookahead | 85.7 | 85.6 | 34.4 | 444 | 0 | 34 | 85.7 | 85.6 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.5 | 380 | 0 | 29 | 87.8 | 87.7 | - |
| Belady, 256-token lookahead | 92.8 | 92.8 | 15.7 | 203 | 0 | 17 | 92.8 | 92.7 | - |
| Belady, full future (upper bound) | 92.8 | 92.8 | 13.6 | 176 | 0 | 17 | 92.8 | 92.7 | - |

### twin (both cards, hash) | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 80 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static, per-layer budgets from profile | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static ORACLE (profile = eval data) | 68.4 | 67.3 | 0.0 | 0 | 0 | 76 | 68.9 | 67.9 | - |
| LRU | 85.6 | 85.6 | 34.4 | 444 | 0 | 34 | 85.7 | 85.6 | - |
| LFU (persistent counts, gate) | 61.6 | 58.8 | 0.3 | 3 | 0 | 92 | 62.2 | 61.0 | - |
| aging H=64 tokens | 84.4 | 84.4 | 18.4 | 237 | 0 | 37 | 84.5 | 84.4 | - |
| aging H=256 tokens | 81.2 | 80.9 | 5.4 | 69 | 0 | 45 | 81.2 | 81.1 | - |
| aging H=1024 tokens | 75.0 | 74.3 | 1.6 | 20 | 0 | 60 | 75.2 | 74.7 | - |
| LRU, equal slots per layer | 85.5 | 85.5 | 34.7 | 448 | 0 | 35 | 85.6 | 85.5 | - |
| LRU, profile slots per layer | 85.5 | 85.5 | 34.8 | 449 | 0 | 35 | 85.5 | 85.4 | - |
| aging256, profile slots per layer | 81.0 | 80.7 | 5.3 | 68 | 0 | 46 | 81.0 | 80.9 | - |
| prompt-seeded aging256 | 83.0 | 83.0 | 4.8 | 62 | 14 | 41 | 83.1 | 83.0 | - |
| prompt-seeded aging256, profile layers | 82.8 | 82.8 | 4.7 | 61 | 14 | 41 | 82.9 | 82.8 | - |
| aging256 + prefetch top1 (acc .92) | 83.7 | 83.5 | 20.7 | 267 | 0 | 39 | 83.8 | 83.7 | 71 |
| aging256 + prefetch top2 (acc .92) | 85.7 | 85.5 | 34.1 | 439 | 0 | 34 | 85.8 | 85.7 | 57 |
| aging256 + prefetch top3 (acc .92) | 87.0 | 86.8 | 48.5 | 626 | 0 | 31 | 87.0 | 86.9 | 44 |
| aging256 + prefetch top2 (acc .87) | 85.4 | 85.2 | 37.9 | 489 | 0 | 35 | 85.5 | 85.4 | 47 |
| aging256 + prefetch top2 (acc .97) | 86.0 | 85.8 | 30.1 | 388 | 0 | 34 | 86.0 | 85.9 | 69 |
| LRU + prefetch top2 (acc .92) | 89.0 | 89.0 | 42.4 | 546 | 0 | 26 | 89.1 | 89.0 | 51 |
| seeded aging256 + prefetch top2 | 87.1 | 87.0 | 31.6 | 408 | 14 | 31 | 87.1 | 87.0 | 55 |
| Belady, 16-token lookahead | 85.6 | 85.6 | 34.4 | 444 | 0 | 34 | 85.7 | 85.6 | - |
| Belady, 64-token lookahead | 87.7 | 87.7 | 29.4 | 380 | 0 | 29 | 87.8 | 87.6 | - |
| Belady, 256-token lookahead | 92.8 | 92.8 | 15.7 | 203 | 0 | 17 | 92.8 | 92.7 | - |
| Belady, full future (upper bound) | 92.8 | 92.8 | 13.6 | 176 | 0 | 17 | 92.8 | 92.7 | - |

### twin (both cards, hash) | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 40 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static, per-layer budgets from profile | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static ORACLE (profile = eval data) | 68.4 | 67.3 | 0.0 | 0 | 0 | 76 | 68.9 | 67.9 | - |
| LRU | 85.4 | 85.3 | 34.0 | 438 | 0 | 35 | 85.4 | 85.3 | - |
| LFU (persistent counts, gate) | 61.6 | 58.8 | 0.3 | 3 | 0 | 92 | 62.2 | 61.0 | - |
| aging H=64 tokens | 84.4 | 84.4 | 18.4 | 237 | 0 | 37 | 84.5 | 84.4 | - |
| aging H=256 tokens | 81.2 | 80.9 | 5.4 | 69 | 0 | 45 | 81.2 | 81.1 | - |
| aging H=1024 tokens | 75.0 | 74.3 | 1.6 | 20 | 0 | 60 | 75.2 | 74.7 | - |
| LRU, equal slots per layer | 85.3 | 85.2 | 34.2 | 441 | 0 | 35 | 85.3 | 85.2 | - |
| LRU, profile slots per layer | 85.2 | 85.2 | 34.3 | 443 | 0 | 36 | 85.3 | 85.1 | - |
| aging256, profile slots per layer | 81.0 | 80.7 | 5.3 | 68 | 0 | 46 | 81.0 | 80.9 | - |
| prompt-seeded aging256 | 83.0 | 83.0 | 4.8 | 62 | 14 | 41 | 83.1 | 83.0 | - |
| prompt-seeded aging256, profile layers | 82.8 | 82.8 | 4.7 | 61 | 14 | 41 | 82.9 | 82.8 | - |
| aging256 + prefetch top1 (acc .92) | 83.7 | 83.5 | 20.6 | 266 | 0 | 39 | 83.8 | 83.6 | 70 |
| aging256 + prefetch top2 (acc .92) | 85.4 | 85.2 | 33.0 | 425 | 0 | 35 | 85.5 | 85.4 | 57 |
| aging256 + prefetch top3 (acc .92) | 85.0 | 84.7 | 39.5 | 510 | 0 | 36 | 85.1 | 84.9 | 44 |
| aging256 + prefetch top2 (acc .87) | 85.0 | 84.8 | 35.8 | 462 | 0 | 36 | 85.0 | 84.9 | 47 |
| aging256 + prefetch top2 (acc .97) | 85.8 | 85.6 | 29.5 | 380 | 0 | 34 | 85.9 | 85.8 | 69 |
| LRU + prefetch top2 (acc .92) | 87.8 | 87.8 | 38.9 | 502 | 0 | 29 | 87.9 | 87.8 | 52 |
| seeded aging256 + prefetch top2 | 87.1 | 87.0 | 31.5 | 406 | 14 | 31 | 87.1 | 87.0 | 55 |
| Belady, 16-token lookahead | 85.4 | 85.3 | 34.0 | 438 | 0 | 35 | 85.4 | 85.3 | - |
| Belady, 64-token lookahead | 87.6 | 87.5 | 29.4 | 379 | 0 | 30 | 87.6 | 87.5 | - |
| Belady, 256-token lookahead | 92.7 | 92.7 | 15.7 | 203 | 0 | 17 | 92.7 | 92.7 | - |
| Belady, full future (upper bound) | 92.7 | 92.7 | 13.6 | 176 | 0 | 17 | 92.8 | 92.7 | - |

### twin (both cards, hash) | budget new, drafter in host RAM 35.6 GB (2752) | swap cap 20 per token

| policy | hit % | hit % 2nd half | swaps/tok | PCIe MB/tok | seed MB/tok | CPU-lane picks/tok | GPU0 hit % | GPU1 hit % | prefetch useful % |
|---|---|---|---|---|---|---|---|---|---|
| static profile (train sessions) | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static, per-layer budgets from profile | 51.8 | 49.5 | 0.0 | 0 | 0 | 116 | 52.4 | 51.1 | - |
| static ORACLE (profile = eval data) | 68.4 | 67.3 | 0.0 | 0 | 0 | 76 | 68.9 | 67.9 | - |
| LRU | 73.4 | 73.3 | 20.0 | 258 | 0 | 64 | 73.2 | 73.6 | - |
| LFU (persistent counts, gate) | 61.6 | 58.8 | 0.3 | 3 | 0 | 92 | 62.2 | 61.0 | - |
| aging H=64 tokens | 83.9 | 83.8 | 17.6 | 227 | 0 | 39 | 84.0 | 83.8 | - |
| aging H=256 tokens | 81.2 | 80.9 | 5.4 | 69 | 0 | 45 | 81.2 | 81.1 | - |
| aging H=1024 tokens | 75.0 | 74.3 | 1.6 | 20 | 0 | 60 | 75.2 | 74.7 | - |
| LRU, equal slots per layer | 66.4 | 66.7 | 20.0 | 258 | 0 | 81 | 66.8 | 66.0 | - |
| LRU, profile slots per layer | 66.1 | 66.4 | 20.0 | 258 | 0 | 81 | 66.5 | 65.7 | - |
| aging256, profile slots per layer | 81.0 | 80.7 | 5.3 | 68 | 0 | 46 | 81.0 | 80.9 | - |
| prompt-seeded aging256 | 83.0 | 83.0 | 4.8 | 62 | 14 | 41 | 83.1 | 83.0 | - |
| prompt-seeded aging256, profile layers | 82.8 | 82.8 | 4.7 | 61 | 14 | 41 | 82.9 | 82.8 | - |
| aging256 + prefetch top1 (acc .92) | 82.9 | 82.7 | 18.2 | 235 | 0 | 41 | 83.0 | 82.9 | 70 |
| aging256 + prefetch top2 (acc .92) | 78.0 | 77.6 | 20.0 | 258 | 0 | 53 | 78.0 | 78.0 | 56 |
| aging256 + prefetch top3 (acc .92) | 66.0 | 66.0 | 20.0 | 258 | 0 | 82 | 66.8 | 65.2 | 42 |
| aging256 + prefetch top2 (acc .87) | 73.8 | 73.4 | 20.0 | 258 | 0 | 63 | 73.9 | 73.6 | 45 |
| aging256 + prefetch top2 (acc .97) | 81.6 | 81.1 | 20.0 | 258 | 0 | 44 | 81.8 | 81.4 | 69 |
| LRU + prefetch top2 (acc .92) | 68.3 | 68.1 | 20.0 | 258 | 0 | 76 | 69.1 | 67.5 | 49 |
| seeded aging256 + prefetch top2 | 85.0 | 85.0 | 20.0 | 258 | 15 | 36 | 85.1 | 85.0 | 55 |
| Belady, 16-token lookahead | 73.4 | 73.3 | 20.0 | 258 | 0 | 64 | 73.2 | 73.6 | - |
| Belady, 64-token lookahead | 73.4 | 73.3 | 20.0 | 258 | 0 | 64 | 73.2 | 73.6 | - |
| Belady, 256-token lookahead | 92.4 | 92.4 | 15.5 | 200 | 0 | 18 | 92.4 | 92.4 | - |
| Belady, full future (upper bound) | 92.5 | 92.5 | 13.5 | 174 | 0 | 18 | 92.5 | 92.5 | - |

