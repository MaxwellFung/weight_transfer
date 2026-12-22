# Can a single pre-MLP map carry a factual write?

The donor and recipient process 4,000 matched archive prompts with disjoint calibration names. We fit a centered rectangular orthogonal map Q and scalar s using only activations just before the final MLP. A recipient row x enters the donor as s x Q + b, with b fixed by the two calibration means. The strict condition drops b. The MLP returns a residual increment through Qᵀ / s. This is the pseudoinverse of the linear map. No translation is applied to increments. The shuffled map permutes calibration pairs. No readout rows, target assignments, MLP outputs or MLP weight pairs are fitted in these maps. The donor writer itself uses its own output head to specify the target, as before.

We fold the maps into transplanted gate, up and down projections. Gains multiply only the closed-form final down-projection change. Each pair of trials reuses the same 1,000 agents with balanced contradictory assignments over 100 possible passwords. Top-1 scores use the full vocabulary unless specified. The 100-way reference is 1% chance. The prior two-map comparison uses the same input transform and a separate output alignment on disjoint readout rows. This is an exploratory rerun on the same panel.

Three controls replace the donor final MLP matrices with independent zero-mean Gaussian entries matching the RMS of each matrix. All upstream computation, tokenizer, residual stream, and final normalization and readout remain pretrained. Each random MLP learns its own down-projection edit. Before the matched-gain tests we tune a single scalar on donor acquisition alone using bisection, targeting the native donor at gain 1. No transfer result chooses this scalar. Raw controls omit that correction. Scores pooled across seeds do not represent independent test sets.

## Qwen → SmolLM2

Input scale 3.8557. On isolated donor answer vectors the tied output selected 79/100 unrestricted and 100/100 restricted. The shuffled control scored 0/100 and 0/100. No context or fact lookup enters this diagnostic.

| Seed | Donor raw % | Donor matched % | Gain A | Gain B | Tied address % | No offset % | Shuffled % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | 85.65 | 85.65 | 1.0 | 1.0 | 93.9 | 6.9 | 0.1 |
| 111 | 89.95 | 85.7 | 0.9608 | 0.9653 | 97.4 | 1.3 | 0.0 |
| 222 | 91.1 | 85.7 | 0.9303 | 0.917 | 96.4 | 1.9 | 0.0 |
| 333 | 85.2 | 85.75 | 1.002 | 1.0039 | 96.5 | 0.7 | 0.1 |

Address is a diagnostic of the largest of 1,000 ridge coefficients, before decoding the password. No address labels are supplied to the recipient. In the table below, 64× tied recall uses full forward passes with the installed weights, including the gain-matched random controls. Parenthetical diagnostics such as rewording and flips use cached final-layer inputs. Rewording uses a template excluded from calibration. Prose flips compare 2,048 next-token predictions with the original recipient.

| MLP | Map | Edit gain | Recall % | 100-way % | Reword % | Prose flips % | Added NLL | Installed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pretrained | tied | 0 | 0.0 | 1.05 | 0.0 | 43.457 | 1.29 | cached |
| Pretrained | tied | 1 | 0.0 | 1.1 | 0.0 | 43.579 | 1.297 | cached |
| Pretrained | tied | 16 | 0.0 | 4.3 | 0.0 | 54.346 | 2.153 | yes |
| Pretrained | tied | 64 | 0.6 | 27.75 | 0.0 | 95.605 | 8.13 | yes |
| Pretrained | tied | 256 | 9.35 | 44.35 | 0.0 | 100.0 | 16.536 | cached |
| Pretrained | tied | 1024 | 9.1 | 45.7 | 0.0 | 100.0 | 19.032 | cached |
| Pretrained | strict | 16 | 0.0 | 1.9 | 0.0 | 60.229 | 2.246 | yes |
| Pretrained | strict | 64 | 0.35 | 2.45 | 0.0 | 98.975 | 9.265 | yes |
| Pretrained | shuffle | 16 | 0.0 | 0.95 | 0.0 | 55.786 | 2.268 | cached |
| Pretrained | shuffle | 64 | 0.0 | 0.95 | 0.0 | 96.362 | 8.08 | cached |
| Random raw | tied | 0 | 0.0 | 0.85 | 0.0 | 43.652 | 1.289 | cached |
| Random raw | tied | 1 | 0.0 | 0.983 | 0.0 | 43.693 | 1.295 | cached |
| Random raw | tied | 16 | 0.0 | 4.55 | 0.0 | 60.856 | 2.614 | yes |
| Random raw | tied | 64 | 0.817 | 24.917 | 0.05 | 99.382 | 10.454 | yes |
| Random raw | tied | 256 | 5.7 | 34.167 | 0.083 | 100.0 | 16.702 | cached |
| Random raw | tied | 1024 | 4.9 | 35.083 | 0.05 | 100.0 | 18.369 | cached |
| Random raw | strict | 16 | 0.0 | 1.583 | 0.0 | 53.971 | 1.953 | cached |
| Random raw | strict | 64 | 0.033 | 1.633 | 0.05 | 97.07 | 8.058 | cached |
| Random raw | shuffle | 16 | 0.0 | 0.733 | 0.0 | 69.01 | 3.286 | cached |
| Random raw | shuffle | 64 | 0.0 | 0.667 | 0.0 | 99.87 | 12.243 | cached |
| Random matched | tied | 16 | 0.0 | 4.283 | 0.0 | 60.034 | 2.536 | cached |
| Random matched | tied | 64 | 0.717 | 24.317 | 0.033 | 99.186 | 10.177 | yes |
| Random matched | strict | 16 | 0.0 | 1.567 | 0.0 | 53.394 | 1.904 | cached |
| Random matched | strict | 64 | 0.033 | 1.65 | 0.067 | 96.672 | 7.754 | cached |
| Random matched | shuffle | 16 | 0.0 | 0.733 | 0.0 | 67.806 | 3.183 | cached |
| Random matched | shuffle | 64 | 0.0 | 0.683 | 0.0 | 99.845 | 11.998 | cached |

Previous full-MLP experiment with a separately fitted output map, input rotation plus offset, gain 64: 53.8% recall.

### Does the two-map result require a pretrained final MLP?

The second map is estimated from the 4,000 unrelated token readout rows. All comparisons in this table are installed at 64×. Matched means that the donor gains were first adjusted to approximately match learning accuracy before applying the transfer gain. This does not equalize edit norms or collateral damage.

| Seed | Tied raw % | Tied matched % | Two maps raw % | Two maps matched % |
| --- | --- | --- | --- | --- |
| Pretrained | 0.6 | 0.6 | 53.75 | 53.75 |
| 111 | 0.75 | 0.6 | 43.35 | 43.25 |
| 222 | 0.7 | 0.5 | 44.45 | 44.6 |
| 333 | 1.0 | 1.05 | 44.9 | 44.9 |

## SmolLM2 → Qwen

Input scale 0.26049. On isolated donor answer vectors the tied output selected 92/100 unrestricted and 100/100 restricted. The shuffled control scored 0/100 and 0/100. No context or fact lookup enters this diagnostic.

| Seed | Donor raw % | Donor matched % | Gain A | Gain B | Tied address % | No offset % | Shuffled % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | 74.1 | 74.1 | 1.0 | 1.0 | 96.8 | 6.3 | 0.1 |
| 111 | 99.65 | 74.2 | 0.6222 | 0.6289 | 94.7 | 0.2 | 0.0 |
| 222 | 99.65 | 74.1 | 0.6669 | 0.6521 | 95.1 | 1.8 | 0.1 |
| 333 | 99.85 | 74.2 | 0.5908 | 0.5934 | 94.5 | 3.7 | 0.2 |

Address is a diagnostic of the largest of 1,000 ridge coefficients, before decoding the password. No address labels are supplied to the recipient. In the table below, 64× tied recall uses full forward passes with the installed weights, including the gain-matched random controls. Parenthetical diagnostics such as rewording and flips use cached final-layer inputs. Rewording uses a template excluded from calibration. Prose flips compare 2,048 next-token predictions with the original recipient.

| MLP | Map | Edit gain | Recall % | 100-way % | Reword % | Prose flips % | Added NLL | Installed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pretrained | tied | 0 | 0.0 | 0.95 | 0.0 | 100.0 | 13.652 | cached |
| Pretrained | tied | 1 | 0.0 | 2.2 | 0.0 | 100.0 | 13.785 | cached |
| Pretrained | tied | 16 | 7.8 | 33.15 | 0.0 | 100.0 | 15.178 | yes |
| Pretrained | tied | 64 | 10.3 | 37.55 | 0.0 | 100.0 | 15.332 | yes |
| Pretrained | tied | 256 | 10.1 | 37.75 | 0.0 | 100.0 | 15.371 | cached |
| Pretrained | tied | 1024 | 10.1 | 37.85 | 0.0 | 100.0 | 15.378 | cached |
| Pretrained | strict | 16 | 0.15 | 1.65 | 0.05 | 100.0 | 15.922 | yes |
| Pretrained | strict | 64 | 0.15 | 1.65 | 0.05 | 100.0 | 15.654 | yes |
| Pretrained | shuffle | 16 | 0.0 | 1.05 | 0.0 | 100.0 | 13.033 | cached |
| Pretrained | shuffle | 64 | 0.0 | 0.95 | 0.0 | 99.976 | 13.059 | cached |
| Random raw | tied | 0 | 0.0 | 0.9 | 0.0 | 100.0 | 13.075 | cached |
| Random raw | tied | 1 | 0.283 | 9.05 | 0.033 | 99.992 | 13.303 | cached |
| Random raw | tied | 16 | 6.217 | 31.3 | 0.117 | 100.0 | 14.116 | yes |
| Random raw | tied | 64 | 6.267 | 31.667 | 0.133 | 100.0 | 14.16 | yes |
| Random raw | tied | 256 | 6.35 | 31.783 | 0.133 | 100.0 | 14.169 | cached |
| Random raw | tied | 1024 | 6.35 | 31.783 | 0.133 | 100.0 | 14.171 | cached |
| Random raw | strict | 16 | 0.033 | 2.133 | 0.0 | 100.0 | 14.77 | cached |
| Random raw | strict | 64 | 0.033 | 2.167 | 0.0 | 100.0 | 14.855 | cached |
| Random raw | shuffle | 16 | 0.0 | 1.033 | 0.0 | 100.0 | 14.241 | cached |
| Random raw | shuffle | 64 | 0.0 | 1.067 | 0.0 | 100.0 | 14.283 | cached |
| Random matched | tied | 16 | 6.067 | 30.833 | 0.083 | 100.0 | 14.08 | cached |
| Random matched | tied | 64 | 6.317 | 31.55 | 0.133 | 100.0 | 14.153 | yes |
| Random matched | strict | 16 | 0.033 | 2.083 | 0.0 | 100.0 | 14.706 | cached |
| Random matched | strict | 64 | 0.033 | 2.167 | 0.0 | 100.0 | 14.839 | cached |
| Random matched | shuffle | 16 | 0.0 | 1.017 | 0.0 | 100.0 | 14.21 | cached |
| Random matched | shuffle | 64 | 0.0 | 1.033 | 0.0 | 100.0 | 14.278 | cached |

Previous full-MLP experiment with a separately fitted output map, input rotation plus offset, gain 64: 49.0% recall.

### Does the two-map result require a pretrained final MLP?

The second map is estimated from the 4,000 unrelated token readout rows. All comparisons in this table are installed at 64×. Matched means that the donor gains were first adjusted to approximately match learning accuracy before applying the transfer gain. This does not equalize edit norms or collateral damage.

| Seed | Tied raw % | Tied matched % | Two maps raw % | Two maps matched % |
| --- | --- | --- | --- | --- |
| Pretrained | 10.3 | 10.3 | 49.0 | 49.0 |
| 111 | 5.95 | 6.0 | 40.6 | 40.8 |
| 222 | 6.0 | 6.2 | 41.3 | 41.55 |
| 333 | 6.85 | 6.75 | 42.2 | 42.45 |

[Two-map control](untied.py) · [Code](tied.py) · [Qwen donor](tied_01.json) · [SmolLM2 donor](tied_10.json) · [Prior experiment](WHOLE.md)