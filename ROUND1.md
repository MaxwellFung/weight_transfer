# First round of cross-model transplants

Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. Direction always denotes donor → recipient. Both models frozen except the donor’s final down projection for the fact experiment. Block numbers below are one-based.

## Capability maps

32 prompts per task, first 16 for selection and last 16 for evaluation. Full-vocabulary first token except forced-choice is/are. Multiplication scores the first digit only. Block skip preserves the residual stream. Attention or MLP ablation zeros the branch output. The table uses all 32 for a descriptive baseline.

| Task | Qwen /32 | SmolLM2 /32 |
| --- | --- | --- |
| add | 25 | 19 |
| subtract | 31 | 27 |
| multiply | 32 | 32 |
| larger | 32 | 32 |
| smaller | 31 | 29 |
| copy | 18 | 7 |
| next | 29 | 28 |
| previous | 26 | 9 |
| agreement | 31 | 31 |
| opposite | 20 | 26 |

Each cell is the accuracy drop when skipping one component on one task. We subtract the row and column means and restore the grand mean to remove general layer importance and average task sensitivity. We interpolate the 24-layer model onto the 28-layer depth grid. Compare pooled map correlations with 5,000 task-label permutations, one-sided. Split-half correlations measure within-model stability. These exploratory tests use dependent tasks.

| Component | Cross-model r | Permutation p | Qwen halves r | SmolLM2 halves r |
| --- | --- | --- | --- | --- |
| block | 0.107 | 0.0566 | 0.83 | 0.865 |
| attn | 0.064 | 0.2202 | 0.845 | 0.795 |
| mlp | 0.061 | 0.2519 | 0.832 | 0.838 |

## Qwen → SmolLM2

### Whole block substitution

Mean score on the 160 held-out prompts. Each of the single replacements uses the nearest relative donor depth, averaged equally over all recipient sites. Larger replacements use contiguous central blocks. Ridge uses separate input and branch-output regressions at each depth on 512 neutral anchor prompts. Embed uses one shared rectangular orthogonal map from 3,072 matched vocabulary rows. Direct crops or pads, shuffle permutes anchor pairings. NLL is in nats per target token, including unrestricted loss for agreement.

| Blocks | Method | Score % | NLL | Sites beating skip |
| --- | --- | --- | --- | --- |
| 0 | original | 75.62 | 1.386 | — |
| 1 | skip | 51.35 | 2.864 | 0 |
| 1 | embed | 41.64 | 4.828 | 5 |
| 1 | direct | 42.73 | 3.443 | 2 |
| 1 | shuffle | 42.81 | 3.438 | 6 |
| 1 | ridge | 29.4 | 4.59 | 3 |
| 2 | skip | 65.0 | 1.579 | 0 |
| 2 | embed | 37.5 | 3.015 | 0 |
| 2 | shuffle | 38.12 | 3.347 | 0 |
| 2 | direct | 37.5 | 2.522 | 0 |
| 2 | ridge | 24.38 | 3.337 | 0 |
| 4 | skip | 30.63 | 3.121 | 0 |
| 4 | embed | 18.12 | 4.144 | 0 |
| 4 | shuffle | 15.0 | 4.374 | 0 |
| 4 | direct | 16.88 | 4.477 | 0 |
| 4 | ridge | 12.5 | 7.308 | 0 |
| 8 | skip | 16.88 | 4.197 | 0 |
| 8 | embed | 10.0 | 8.354 | 0 |
| 8 | shuffle | 13.75 | 5.776 | 0 |
| 8 | direct | 18.12 | 7.25 | 1 |
| 8 | ridge | 6.88 | 9.857 | 0 |

### Post-hoc scale check

We independently match the RMS of projected residual inputs and native donor updates to their respective reference scales using 512 neutral examples per depth. This adds two layer-specific scalars. It does not match observed outputs on evaluation prompts. Re-inserting the recipient’s own block with identity maps at first, middle and last positions changed [5, 5, 3] correctness flags out of 320 each (BF16 summation order differs).

| Blocks | Adjusted map | Score % | NLL | Sites beating skip |
| --- | --- | --- | --- | --- |
| 1 | embed | 18.98 | 9.869 | 1 |
| 1 | shuffle | 20.18 | 5.994 | 1 |
| 1 | direct | 20.05 | 5.991 | 1 |

### Attempted recovery

Each task and component type selects its most selective site per model on the discovery half (target drop minus mean drop on remaining tasks). Each model must score at least 50% before ablation, lose at least 12.5 points and have selectivity at least 10 points. Rows use only the evaluation half. The wrong site is half a model away. Selection does not guarantee specificity on this half. An attention replacement includes donor input norm, an MLP replacement keeps recipient norm. Each score counts hits out of 16. Other-task change compares matched transplant with intact recipient on the remaining 144 prompts.

| Task | Type | From | To | Base | Skip | Matched | Depth | Wrong | Shuffle | Other Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| add | block | 27 | 16 | 9 | 4 | 0 | 3 | 2 | 0 | -47.2 |
| subtract | block | 24 | 9 | 13 | 2 | 0 | 0 | 0 | 0 | -43.8 |
| multiply | block | 23 | 1 | 16 | 0 | 0 | 0 | 0 | 0 | -68.8 |
| larger | block | 11 | 8 | 16 | 2 | 2 | 2 | 0 | 2 | -56.2 |
| smaller | block | 17 | 24 | 15 | 9 | 9 | 0 | 9 | 9 | 0.7 |
| next | block | 28 | 11 | 14 | 2 | 0 | 4 | 1 | 0 | -50.7 |
| opposite | block | 13 | 23 | 13 | 4 | 4 | 4 | 4 | 4 | -16.0 |
| add | mlp | 24 | 9 | 9 | 3 | 3 | 3 | 3 | 3 | -21.5 |
| subtract | mlp | 1 | 12 | 13 | 7 | 7 | 7 | 8 | 7 | -12.5 |
| multiply | mlp | 23 | 19 | 16 | 7 | 7 | 7 | 7 | 7 | -12.5 |
| larger | mlp | 13 | 2 | 16 | 0 | 0 | 0 | 0 | 0 | -59.7 |
| smaller | mlp | 19 | 2 | 15 | 0 | 0 | 0 | 0 | 0 | -60.4 |
| next | mlp | 2 | 14 | 14 | 2 | 2 | 2 | 2 | 2 | -13.2 |
| opposite | mlp | 10 | 23 | 13 | 7 | 7 | 8 | 7 | 7 | -5.6 |
| add | attn | 21 | 16 | 9 | 4 | 3 | 4 | 4 | 3 | -5.6 |
| subtract | attn | 2 | 4 | 13 | 5 | 4 | 6 | 12 | 5 | -9.7 |
| multiply | attn | 23 | 1 | 16 | 3 | 0 | 0 | 0 | 0 | -65.3 |
| larger | attn | 1 | 2 | 16 | 9 | 9 | 12 | 2 | 9 | -51.4 |
| next | attn | 22 | 2 | 14 | 9 | 0 | 1 | 0 | 0 | -56.9 |
| opposite | attn | 21 | 24 | 13 | 5 | 5 | 5 | 5 | 5 | -21.5 |

### Factual recall

Full-vocabulary first-token hits. Two balanced assignments reuse 100 keys. The 1,000-key assignment includes those 100. Donor receives up to 80 steps of AdamW on the final down projection. A follow-up allows 400 steps for 1,000 and adds input-scale and prompt-matched calibration. We score cached final-token states with the complete transformed gate, up and down projections and the frozen recipient final norm and head. Raw uses embedding alignment alone. Embed adds one neutral output RMS scale, inputscale also adjusts input RMS. Rot and ridge use layer-specific activations on 1,024 neutral prompts. Context uses disjoint codebook anchors without answers, context_embed uses these on input only. Pre means before training the donor, delta adds just the projected change to the original MLP output. Flips are prediction changes on 200 article prompts per run.

| Trials | Map | Donor | Base | Pre | Trained | Delta | Reworded | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | embed | 200 | 15 | 0 | 0 | 12 | 0 | 400 |
| 200 | shuffle | 200 | 15 | 0 | 1 | 19 | 6 | 310 |
| 200 | direct | 200 | 15 | 0 | 0 | 10 | 5 | 352 |
| 200 | rot | 200 | 15 | 7 | 9 | 12 | 13 | 303 |
| 200 | ridge | 200 | 15 | 4 | 2 | 11 | 17 | 288 |
| 200 | raw | 200 | 15 | 14 | 14 | 15 | 19 | 163 |
| 200 | inputscale | 200 | 15 | 0 | 0 | 7 | 0 | 400 |
| 200 | context | 200 | 15 | 10 | 9 | 10 | 14 | 267 |
| 200 | context_embed | 200 | 15 | 0 | 1 | 1 | 1 | 337 |
| 1000 | embed | 1000 | 53 | 0 | 0 | 63 | 0 | 200 |
| 1000 | shuffle | 1000 | 53 | 1 | 1 | 46 | 20 | 161 |
| 1000 | direct | 1000 | 53 | 3 | 2 | 56 | 50 | 183 |
| 1000 | rot | 1000 | 53 | 51 | 49 | 62 | 97 | 169 |
| 1000 | ridge | 1000 | 53 | 26 | 20 | 65 | 76 | 143 |
| 1000 | inputscale | 1000 | 53 | 0 | 0 | 65 | 0 | 200 |
| 1000 | context | 1000 | 53 | 48 | 21 | 40 | 83 | 130 |
| 1000 | context_embed | 1000 | 53 | 1 | 101 | 80 | 103 | 172 |
| 1000 | raw | 1000 | 53 | 80 | 82 | 55 | 89 | 82 |

### Does changing the donor change the answer?

On the 91 keys with contradictory assignments, both predictions must match their respective donors. For 1,000 keys, the ten-way test restricts predictions to the balanced color set (chance 100/1,000). The unrestricted null gives the expected count if labels were permuted, holding predictions fixed.

| Map | Both correct | Raw /1,000 | Null hits | Ten-way /1,000 |
| --- | --- | --- | --- | --- |
| raw | 0 | 82 | 70.8 | 109 |
| embed | 0 | 0 | 0.0 | 97 |
| shuffle | 0 | 1 | 0.8 | 107 |
| direct | 0 | 2 | 0.6 | 102 |
| rot | 0 | 49 | 36.0 | 111 |
| ridge | 0 | 20 | 19.6 | 105 |
| inputscale | 0 | 0 | 0.0 | 92 |
| context | 0 | 21 | 20.4 | 100 |
| context_embed | 0 | 101 | 99.7 | 101 |

## SmolLM2 → Qwen

### Whole block substitution

Mean score on the 160 held-out prompts. Each of the single replacements uses the nearest relative donor depth, averaged equally over all recipient sites. Larger replacements use contiguous central blocks. Ridge uses separate input and branch-output regressions at each depth on 512 neutral anchor prompts. Embed uses one shared rectangular orthogonal map from 3,072 matched vocabulary rows. Direct crops or pads, shuffle permutes anchor pairings. NLL is in nats per target token, including unrestricted loss for agreement.

| Blocks | Method | Score % | NLL | Sites beating skip |
| --- | --- | --- | --- | --- |
| 0 | original | 86.25 | 1.04 | — |
| 1 | skip | 70.4 | 1.919 | 0 |
| 1 | embed | 8.82 | 10.488 | 2 |
| 1 | direct | 10.11 | 9.812 | 1 |
| 1 | shuffle | 9.04 | 9.441 | 1 |
| 1 | ridge | 46.74 | 3.165 | 3 |
| 2 | skip | 66.25 | 1.364 | 0 |
| 2 | embed | 3.75 | 16.149 | 0 |
| 2 | shuffle | 5.62 | 11.478 | 0 |
| 2 | direct | 9.38 | 11.83 | 0 |
| 2 | ridge | 31.87 | 3.388 | 0 |
| 4 | skip | 68.75 | 1.461 | 0 |
| 4 | embed | 3.75 | 17.865 | 0 |
| 4 | shuffle | 6.88 | 10.645 | 0 |
| 4 | direct | 7.5 | 12.973 | 0 |
| 4 | ridge | 28.75 | 3.667 | 0 |
| 8 | skip | 50.62 | 2.332 | 0 |
| 8 | embed | 5.62 | 17.756 | 0 |
| 8 | shuffle | 6.25 | 12.774 | 0 |
| 8 | direct | 6.25 | 14.897 | 0 |
| 8 | ridge | 23.12 | 6.194 | 0 |

### Post-hoc scale check

We independently match the RMS of projected residual inputs and native donor updates to their respective reference scales using 512 neutral examples per depth. This adds two layer-specific scalars. It does not match observed outputs on evaluation prompts. Re-inserting the recipient’s own block with identity maps at first, middle and last positions changed [3, 0, 0] correctness flags out of 320 each (BF16 summation order differs).

| Blocks | Adjusted map | Score % | NLL | Sites beating skip |
| --- | --- | --- | --- | --- |
| 1 | embed | 29.51 | 3.969 | 3 |
| 1 | shuffle | 32.21 | 3.736 | 3 |
| 1 | direct | 30.74 | 3.813 | 2 |

### Attempted recovery

Each task and component type selects its most selective site per model on the discovery half (target drop minus mean drop on remaining tasks). Each model must score at least 50% before ablation, lose at least 12.5 points and have selectivity at least 10 points. Rows use only the evaluation half. The wrong site is half a model away. Selection does not guarantee specificity on this half. An attention replacement includes donor input norm, an MLP replacement keeps recipient norm. Each score counts hits out of 16. Other-task change compares matched transplant with intact recipient on the remaining 144 prompts.

| Task | Type | From | To | Base | Skip | Matched | Depth | Wrong | Shuffle | Other Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| add | block | 16 | 27 | 13 | 1 | 0 | 1 | 1 | 7 | -52.8 |
| subtract | block | 9 | 24 | 16 | 5 | 4 | 0 | 0 | 4 | -44.4 |
| multiply | block | 1 | 23 | 16 | 2 | 2 | 0 | 1 | 3 | -44.4 |
| larger | block | 8 | 11 | 16 | 12 | 0 | 0 | 0 | 0 | -75.7 |
| smaller | block | 24 | 17 | 16 | 7 | 0 | 0 | 2 | 0 | -77.1 |
| next | block | 11 | 28 | 15 | 2 | 1 | 0 | 0 | 8 | -40.3 |
| opposite | block | 23 | 13 | 9 | 6 | 0 | 0 | 0 | 0 | -81.9 |
| add | mlp | 9 | 24 | 13 | 6 | 1 | 0 | 0 | 0 | -73.6 |
| subtract | mlp | 12 | 1 | 16 | 0 | 0 | 0 | 0 | 1 | -79.2 |
| multiply | mlp | 19 | 23 | 16 | 4 | 0 | 0 | 0 | 0 | -79.9 |
| larger | mlp | 2 | 13 | 16 | 13 | 0 | 0 | 0 | 0 | -77.8 |
| smaller | mlp | 2 | 19 | 16 | 13 | 0 | 0 | 0 | 0 | -78.5 |
| next | mlp | 14 | 2 | 15 | 0 | 0 | 0 | 0 | 0 | -81.2 |
| opposite | mlp | 23 | 10 | 9 | 5 | 0 | 0 | 0 | 0 | -84.0 |
| add | attn | 16 | 21 | 13 | 2 | 1 | 0 | 1 | 0 | -70.1 |
| subtract | attn | 4 | 2 | 16 | 0 | 0 | 0 | 0 | 0 | -77.1 |
| multiply | attn | 1 | 23 | 16 | 5 | 5 | 2 | 1 | 5 | -36.1 |
| larger | attn | 2 | 1 | 16 | 0 | 0 | 0 | 0 | 0 | -77.8 |
| next | attn | 2 | 22 | 15 | 4 | 7 | 1 | 0 | 7 | -11.8 |
| opposite | attn | 24 | 21 | 9 | 7 | 0 | 0 | 0 | 0 | -80.6 |

### Factual recall

Full-vocabulary first-token hits. Two balanced assignments reuse 100 keys. The 1,000-key assignment includes those 100. Donor receives up to 80 steps of AdamW on the final down projection. A follow-up allows 400 steps for 1,000 and adds input-scale and prompt-matched calibration. We score cached final-token states with the complete transformed gate, up and down projections and the frozen recipient final norm and head. Raw uses embedding alignment alone. Embed adds one neutral output RMS scale, inputscale also adjusts input RMS. Rot and ridge use layer-specific activations on 1,024 neutral prompts. Context uses disjoint codebook anchors without answers, context_embed uses these on input only. Pre means before training the donor, delta adds just the projected change to the original MLP output. Flips are prediction changes on 200 article prompts per run.

| Trials | Map | Donor | Base | Pre | Trained | Delta | Reworded | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | embed | 200 | 13 | 0 | 0 | 22 | 3 | 354 |
| 200 | shuffle | 200 | 13 | 18 | 17 | 6 | 19 | 351 |
| 200 | direct | 200 | 13 | 13 | 13 | 15 | 11 | 363 |
| 200 | rot | 200 | 13 | 21 | 21 | 14 | 22 | 259 |
| 200 | ridge | 200 | 13 | 10 | 13 | 12 | 14 | 250 |
| 200 | raw | 200 | 13 | 0 | 0 | 27 | 0 | 400 |
| 200 | inputscale | 200 | 13 | 0 | 0 | 22 | 2 | 345 |
| 200 | context | 200 | 13 | 14 | 14 | 10 | 13 | 325 |
| 200 | context_embed | 200 | 13 | 21 | 18 | 16 | 16 | 313 |
| 1000 | embed | 1000 | 33 | 0 | 47 | 60 | 69 | 181 |
| 1000 | shuffle | 1000 | 33 | 97 | 98 | 61 | 83 | 181 |
| 1000 | direct | 1000 | 33 | 76 | 81 | 25 | 72 | 188 |
| 1000 | rot | 1000 | 33 | 99 | 98 | 72 | 91 | 139 |
| 1000 | ridge | 1000 | 33 | 64 | 85 | 50 | 41 | 133 |
| 1000 | inputscale | 1000 | 33 | 0 | 43 | 61 | 61 | 176 |
| 1000 | context | 1000 | 33 | 81 | 103 | 53 | 100 | 162 |
| 1000 | context_embed | 1000 | 33 | 93 | 105 | 58 | 106 | 162 |
| 1000 | raw | 1000 | 33 | 0 | 0 | 72 | 0 | 200 |

### Does changing the donor change the answer?

On the 91 keys with contradictory assignments, both predictions must match their respective donors. For 1,000 keys, the ten-way test restricts predictions to the balanced color set (chance 100/1,000). The unrestricted null gives the expected count if labels were permuted, holding predictions fixed.

| Map | Both correct | Raw /1,000 | Null hits | Ten-way /1,000 |
| --- | --- | --- | --- | --- |
| raw | 0 | 0 | 0.0 | 102 |
| embed | 0 | 47 | 39.7 | 100 |
| shuffle | 0 | 98 | 97.1 | 101 |
| direct | 0 | 81 | 73.9 | 115 |
| rot | 0 | 98 | 99.2 | 99 |
| ridge | 0 | 85 | 89.0 | 96 |
| inputscale | 0 | 43 | 36.0 | 107 |
| context | 0 | 103 | 92.6 | 113 |
| context_embed | 1 | 105 | 91.4 | 114 |

## Limits and reproduction

These are exploratory results for two models of different widths and depths. Relative depth need not identify corresponding circuits. Low baseline scores, dependence among prompts and residual bypasses limit interpretation. A successful replacement must improve on skipping and survive mismatched donor controls. The task scores do not measure general language preservation.

Run `uvx --python 3.12 modal run round1.py --mode MODE` for facts, maps, swap, check and scale in this directory. Swap and scale read maps. Model revisions are pinned in the script and require the cached Modal volume. Generate this report with `uv run --with numpy python round_report.py`.

