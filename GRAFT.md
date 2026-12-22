# Full fine-tuning and block transplants

Qwen2.5-1.5B-Instruct learned three assignments of ten colors to the same 100 keys. All 1,543,714,304 parameters were trainable. Each AdamW step used all 100 prompts, learning rate 1e-5, zero weight decay, norm clipping at 1, FP32 weights and BF16 autocast on H100. Training stopped at 100 correct and mean cross-entropy below 0.01. Scores count full-vocabulary top-1 next-token matches. No training followed transplantation.

## Whole blocks

Block numbers start at 1. Each transplant copies the trained tensors into the original model, leaving the original tied embedding and output matrix and final norm intact. Rollback restores one original block in the otherwise fully trained donor. All singles, pairs and contiguous ranges were tested. Noncontiguous sets were searched greedily in both directions. These are sufficient sets selected on the training prompts, with no guarantee of global minimality.

| Seed | Steps | Base | Best block (hits) | Best pair (hits) | Shortest perfect range (size) | Selected size | Random same size, mean (range) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 989 | 16 | 3 | 28 (16) | 6,28 (19) | 2–24 (23) | 13 | 80.0 (55–95) |
| 651 | 17 | 2 | 3 (14) | 4,13 (16) | 2–25 (24) | 14 | 86.1 (68–98) |
| 823 | 14 | 1 | 7 (18) | 5,22 (22) | 2–25 (24) | 15 | 87.2 (73–93) |

- 989 · 1, 4, 5, 6, 11, 13, 14, 19, 20, 21, 22, 24, 28
- 651 · 1, 3, 4, 6, 9, 13, 14, 18, 20, 21, 23, 24, 25, 27
- 823 · 1, 4, 5, 7, 8, 12, 16, 17, 18, 20, 21, 22, 23, 24, 27

Removing any one block from each listed set lost at least one answer. Restoring any single block in the full donor preserved all 100 answers in every run. Random controls use 32 subsets per size.

## Individual associations

For each originally wrong key, how often did at least one candidate get it right? This allows a different winning subset per key. Searching 28 singles or 378 pairs across ten possible colors can produce many accidental matches. These counts cannot identify a storage site.

| Seed | Base misses | Covered by any single | Covered by any pair |
| --- | --- | --- | --- |
| 989 | 97 | 22 | 44 |
| 651 | 98 | 13 | 27 |
| 823 | 99 | 23 | 41 |

## Component transplants

Each component spans all 28 blocks. Outside includes the tied embedding and head and final norm. Norm denotes block norms. The second run of training reproduced every logged loss and hit count. Each column uses the same 100 keys.

- 0 · `Codebook entry. Key: {} / Color:`
- 1 · `The codebook color for {} is`
- 2 · `Key: {} / Assigned color:`

| Seed | Trained components | 0 (trained) | 1 | 2 |
| --- | --- | --- | --- | --- |
| 989 | attention | 28 | 4 | 16 |
| 989 | mlp | 100 | 39 | 50 |
| 989 | attention+mlp | 100 | 40 | 68 |
| 989 | attention+norm+outside | 29 | 4 | 18 |
| 989 | attention+mlp+norm+outside | 100 | 40 | 67 |
| 989 | Selected 13 blocks | 100 | 14 | 33 |
| 651 | attention | 22 | 5 | 16 |
| 651 | mlp | 100 | 19 | 45 |
| 651 | attention+mlp | 100 | 24 | 66 |
| 651 | attention+norm+outside | 24 | 4 | 15 |
| 651 | attention+mlp+norm+outside | 100 | 25 | 66 |
| 651 | Selected 14 blocks | 100 | 12 | 26 |
| 823 | attention | 30 | 6 | 15 |
| 823 | mlp | 100 | 33 | 60 |
| 823 | attention+mlp | 100 | 37 | 76 |
| 823 | attention+norm+outside | 31 | 6 | 15 |
| 823 | attention+mlp+norm+outside | 100 | 39 | 74 |
| 823 | Selected 15 blocks | 100 | 15 | 48 |

## Contribution by block

Scores are ordered by seed 989, 651, 823. Mean gain counts the net change in correct answers when inserting a block, averaged over 16 random orders and their reversals for each assignment. Orders are shared across assignments. Gains depend on the other blocks present. Small differences in rank may reflect sampling noise.

| Block | Alone | Donor after rollback | Mean gain per 100 |
| --- | --- | --- | --- |
| 1 | 14 / 12 / 16 | 100 / 100 / 100 | 4.55 |
| 2 | 10 / 12 / 13 | 100 / 100 / 100 | 4.19 |
| 3 | 10 / 14 / 15 | 100 / 100 / 100 | 5.27 |
| 4 | 9 / 12 / 16 | 100 / 100 / 100 | 4.38 |
| 5 | 11 / 12 / 17 | 100 / 100 / 100 | 3.59 |
| 6 | 13 / 13 / 17 | 100 / 100 / 100 | 4.33 |
| 7 | 13 / 12 / 18 | 100 / 100 / 100 | 3.98 |
| 8 | 12 / 12 / 16 | 100 / 100 / 100 | 2.95 |
| 9 | 10 / 13 / 13 | 100 / 100 / 100 | 2.36 |
| 10 | 11 / 13 / 14 | 100 / 100 / 100 | 2.84 |
| 11 | 11 / 12 / 12 | 100 / 100 / 100 | 2.21 |
| 12 | 10 / 13 / 12 | 100 / 100 / 100 | 2.46 |
| 13 | 10 / 13 / 10 | 100 / 100 / 100 | 1.96 |
| 14 | 10 / 12 / 11 | 100 / 100 / 100 | 2.26 |
| 15 | 9 / 11 / 11 | 100 / 100 / 100 | 1.65 |
| 16 | 10 / 11 / 12 | 100 / 100 / 100 | 2.69 |
| 17 | 10 / 11 / 12 | 100 / 100 / 100 | 2.78 |
| 18 | 10 / 11 / 12 | 100 / 100 / 100 | 2.59 |
| 19 | 10 / 10 / 12 | 100 / 100 / 100 | 2.48 |
| 20 | 10 / 10 / 14 | 100 / 100 / 100 | 4.69 |
| 21 | 10 / 11 / 13 | 100 / 100 / 100 | 5.30 |
| 22 | 9 / 9 / 15 | 100 / 100 / 100 | 4.54 |
| 23 | 9 / 8 / 15 | 100 / 100 / 100 | 4.72 |
| 24 | 7 / 6 / 9 | 100 / 100 / 100 | 5.22 |
| 25 | 6 / 4 / 9 | 100 / 100 / 100 | 2.92 |
| 26 | 6 / 4 / 10 | 100 / 100 / 100 | 3.02 |
| 27 | 6 / 3 / 11 | 100 / 100 / 100 | 4.67 |
| 28 | 16 / 9 / 12 | 100 / 100 / 100 | 3.41 |

[Block search](full_graft.py) · [Component tests and insertion orders](marginal.py) · [Report generator](graft_report.py)

- [989 block scores](graft_989.json) · [Components and orders](marginal_989.json)
- [651 block scores](graft_651.json) · [Components and orders](marginal_651.json)
- [823 block scores](graft_823.json) · [Components and orders](marginal_823.json)
