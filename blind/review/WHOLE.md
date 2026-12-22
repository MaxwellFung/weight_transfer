# Replacing the entire final MLP after a large write

Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. Same two contradictory 1,000-agent codebooks, 100 possible single-token passwords, and 4,000 disjoint calibration names as the reviewer audit. The score is full-vocabulary top-1 recall, pooled over 2,000 trials per direction. The 1,000 names are reused across trials. No test assignment is used in alignment. This is a follow-up on an existing panel.

For a complete replacement, the donor gate and up projections take the recipient’s normalized state through an input map. The donor down matrix plus the scaled write is translated through the same output map as in the earlier update-only experiment. Maps are folded into the three matrices, with offsets in the gate and up biases for the affine conditions. The donor intermediate width is retained. The recipient keeps its pre-MLP normalization, residual stream, attention, final normalization and readout.

Linear uses scaled Procrustes with no intercept. Rotation adds mean matching. Ridge uses affine regression on the same prompts. Shuffled breaks the calibration pairings. Delta controls retain the recipient MLP and apply the earlier transport after its nonlinearity, so their input maps operate in a different space. The protected delta also uses additional prompt forms and neutral prose. A gain of zero installs the pretrained donor alone.

Full replacements at gains 16 and 64 for linear, rotation and ridge were also installed in BF16 and evaluated by rerunning the model. Their main recall numbers are from these runs. Other scores use cached inputs and BF16 modules. Reword, prose, and paired diagnostics use cached scoring. Prose refers to 2,048 next tokens from 32 WikiText-2 test windows. Added loss is in nats per token.

## Qwen → SmolLM2

Baseline prose NLL 3.248. Cached versus reference top-1 mismatches on the original model were 0/1,000 for queries and 0/2,048 for prose.

The agent diagnostic asks which of 1,000 donor ridge coefficients is largest before combining answer vectors. This requires the factorized donor write and is separate from next-token recall.

| Input map | Agent matches /1,000 | After mean subtraction |
| --- | --- | --- |
| rotation | 939 | 940 |
| ridge | 943 | 943 |
| shuffled | 1 | 1 |
| linear | 69 | 247 |

| MLP | Gain | Recall % | Reword % | ΔNLL | Prose flips % | Installed vs cached disagreements /2,000 |
| --- | --- | --- | --- | --- | --- | --- |
| base |  | 0.0 | 0.0 | 0.0 | 0.0 | — |
| skip |  | 0.0 | 0.0 | 1.285 | 43.65 | — |
| rotation_delta | 1 | 0.05 | 0.1 | 1.132 | 53.47 | — |
| rotation_delta | 16 | 37.7 | 1.65 | 19.491 | 100.0 | — |
| rotation_delta | 64 | 37.85 | 1.75 | 21.263 | 100.0 | — |
| protected_delta | 1 | 0.0 | 0.0 | 0.053 | 11.23 | — |
| protected_delta | 16 | 41.45 | 6.8 | 8.23 | 95.65 | — |
| protected_delta | 64 | 48.05 | 6.7 | 18.695 | 100.0 | — |
| linear | 0 | 0.0 | 0.0 | 2.222 | 53.86 | — |
| linear | 1 | 2.1 | 0.7 | 4.592 | 76.2 | — |
| linear | 4 | 2.75 | 0.9 | 14.746 | 100.0 | — |
| linear | 16 | 2.25 | 0.8 | 18.908 | 100.0 | 0 |
| linear | 64 | 2.2 | 0.9 | 19.9 | 100.0 | 0 |
| rotation | 0 | 0.0 | 0.0 | 3.42 | 71.63 | — |
| rotation | 1 | 0.0 | 0.05 | 4.638 | 78.74 | — |
| rotation | 4 | 21.6 | 2.2 | 13.701 | 99.73 | — |
| rotation | 16 | 53.05 | 3.15 | 19.867 | 100.0 | 0 |
| rotation | 64 | 53.8 | 3.4 | 21.302 | 100.0 | 0 |
| ridge | 0 | 0.0 | 0.0 | 3.314 | 71.34 | — |
| ridge | 1 | 0.0 | 0.0 | 3.819 | 74.46 | — |
| ridge | 4 | 8.0 | 2.4 | 9.827 | 96.78 | — |
| ridge | 16 | 56.2 | 4.35 | 19.896 | 100.0 | 0 |
| ridge | 64 | 62.05 | 4.05 | 22.946 | 100.0 | 0 |
| shuffled | 0 | 0.0 | 0.0 | 4.099 | 77.25 | — |
| shuffled | 1 | 0.0 | 0.0 | 5.865 | 86.96 | — |
| shuffled | 4 | 0.15 | 1.1 | 15.72 | 99.98 | — |
| shuffled | 16 | 0.35 | 1.1 | 21.314 | 100.0 | — |
| shuffled | 64 | 0.35 | 1.0 | 22.649 | 100.0 | — |

### What does the pretrained donor down projection contribute?

Both sides retain the same donor gate and up projections and the recipient residual. Removing the pretrained donor down matrix leaves only the scaled change. Agreement measures identical top tokens. Ratio is the median edit norm divided by the norm of the residual with the unedited donor branch, averaged over two assignments. Offset subtracts the edit response to the mean calibration features as a separate diagnostic.

| Map | Gain | Full % | No pretrained down % | Agreement % | Norm ratio | With offset % |
| --- | --- | --- | --- | --- | --- | --- |
| linear | 16 | 2.25 | 2.2 | 95.3 | 12.21 | 10.4 |
| linear | 64 | 2.2 | 2.15 | 98.4 | 48.82 | 10.25 |
| rotation | 16 | 53.05 | 54.55 | 78.85 | 1.69 | 54.5 |
| rotation | 64 | 53.8 | 53.65 | 93.65 | 6.78 | 54.95 |
| ridge | 16 | 56.2 | 61.95 | 70.05 | 0.99 | 58.95 |
| ridge | 64 | 62.05 | 62.15 | 91.85 | 3.95 | 64.4 |
| shuffled | 16 | 0.35 | 0.5 | 66.25 | 2.13 | 0.5 |
| shuffled | 64 | 0.35 | 0.4 | 89.6 | 8.53 | 0.3 |

### Keep the successful update fixed

Here the learned term still uses recipient features in all three cases. We vary only the background MLP contribution. This hybrid requires access to recipient features.

| Gain | Native % | No background % | Donor background % |
| --- | --- | --- | --- |
| 16 | 41.35 | 46.15 | 37.1 |
| 64 | 48.0 | 47.65 | 47.6 |

## SmolLM2 → Qwen

Baseline prose NLL 3.206. Cached versus reference top-1 mismatches on the original model were 0/1,000 for queries and 0/2,048 for prose.

The agent diagnostic asks which of 1,000 donor ridge coefficients is largest before combining answer vectors. This requires the factorized donor write and is separate from next-token recall.

| Input map | Agent matches /1,000 | After mean subtraction |
| --- | --- | --- |
| rotation | 968 | 967 |
| ridge | 978 | 978 |
| shuffled | 1 | 1 |
| linear | 63 | 220 |

| MLP | Gain | Recall % | Reword % | ΔNLL | Prose flips % | Installed vs cached disagreements /2,000 |
| --- | --- | --- | --- | --- | --- | --- |
| base |  | 0.0 | 0.0 | 0.0 | 0.0 | — |
| skip |  | 0.0 | 0.0 | 0.538 | 30.62 | — |
| rotation_delta | 1 | 1.05 | 0.2 | 3.259 | 83.45 | — |
| rotation_delta | 16 | 43.65 | 0.6 | 18.597 | 100.0 | — |
| rotation_delta | 64 | 43.65 | 0.55 | 19.538 | 100.0 | — |
| protected_delta | 1 | 0.0 | 0.0 | 0.095 | 18.9 | — |
| protected_delta | 16 | 46.45 | 1.7 | 10.0 | 99.07 | — |
| protected_delta | 64 | 53.2 | 1.9 | 16.297 | 100.0 | — |
| linear | 0 | 0.0 | 0.0 | 1.078 | 41.41 | — |
| linear | 1 | 0.1 | 0.0 | 1.84 | 59.69 | — |
| linear | 4 | 2.6 | 0.55 | 11.114 | 96.97 | — |
| linear | 16 | 2.55 | 0.75 | 18.179 | 99.98 | 0 |
| linear | 64 | 2.5 | 0.75 | 19.977 | 100.0 | 0 |
| rotation | 0 | 0.0 | 0.0 | 1.938 | 60.45 | — |
| rotation | 1 | 0.0 | 0.0 | 2.599 | 70.75 | — |
| rotation | 4 | 3.05 | 0.6 | 10.64 | 99.46 | — |
| rotation | 16 | 42.65 | 1.15 | 16.823 | 100.0 | 0 |
| rotation | 64 | 49.0 | 1.05 | 18.363 | 100.0 | 0 |
| ridge | 0 | 0.0 | 0.0 | 3.621 | 77.39 | — |
| ridge | 1 | 0.0 | 0.0 | 3.703 | 80.13 | — |
| ridge | 4 | 0.2 | 0.0 | 6.775 | 94.82 | — |
| ridge | 16 | 37.05 | 1.65 | 15.918 | 100.0 | 0 |
| ridge | 64 | 58.55 | 2.2 | 18.79 | 100.0 | 0 |
| shuffled | 0 | 0.0 | 0.0 | 4.929 | 82.71 | — |
| shuffled | 1 | 0.0 | 0.0 | 5.308 | 86.87 | — |
| shuffled | 4 | 0.0 | 0.4 | 9.997 | 98.83 | — |
| shuffled | 16 | 0.9 | 0.9 | 14.734 | 99.98 | — |
| shuffled | 64 | 1.05 | 0.95 | 15.985 | 100.0 | — |

### What does the pretrained donor down projection contribute?

Both sides retain the same donor gate and up projections and the recipient residual. Removing the pretrained donor down matrix leaves only the scaled change. Agreement measures identical top tokens. Ratio is the median edit norm divided by the norm of the residual with the unedited donor branch, averaged over two assignments. Offset subtracts the edit response to the mean calibration features as a separate diagnostic.

| Map | Gain | Full % | No pretrained down % | Agreement % | Norm ratio | With offset % |
| --- | --- | --- | --- | --- | --- | --- |
| linear | 16 | 2.55 | 2.65 | 94.75 | 6.68 | 7.95 |
| linear | 64 | 2.5 | 2.55 | 98.4 | 26.7 | 7.9 |
| rotation | 16 | 42.65 | 48.0 | 70.0 | 1.71 | 40.45 |
| rotation | 64 | 49.0 | 49.1 | 93.3 | 6.82 | 48.7 |
| ridge | 16 | 37.05 | 55.15 | 51.85 | 1.0 | 31.9 |
| ridge | 64 | 58.55 | 58.6 | 90.45 | 4.01 | 58.8 |
| shuffled | 16 | 0.9 | 1.05 | 69.4 | 2.3 | 0.8 |
| shuffled | 64 | 1.05 | 1.0 | 92.7 | 9.21 | 0.95 |

### Keep the successful update fixed

Here the learned term still uses recipient features in all three cases. We vary only the background MLP contribution. This hybrid requires access to recipient features.

| Gain | Native % | No background % | Donor background % |
| --- | --- | --- | --- |
| 16 | 46.45 | 44.0 | 22.95 |
| 64 | 52.95 | 52.75 | 50.55 |

[Experiment](whole.py) · [Analysis](whole_report.py) · [Qwen donor](whole_01.json) · [SmolLM2 donor](whole_10.json)
