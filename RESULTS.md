# Weight transfer between Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct

We assigned ten colors at random to 100 English code words, each a single shared token with leading space. Three balanced codebooks use the same 100 words. Each assignment is scored by the first token across the entire vocabulary. Restricted choice uses only the ten colors. With balanced labels a constant color gives 10%. A repeated assignment of the same words is not an independent sample of new words.

Only the donor learned the assignments. We cached its final MLP inputs and pre-normalization states, and used AdamW and next-token cross-entropy to train a change D to the final down projection alone. With row-vector activations, we installed M D Pᵀ in the recipient, transposed for PyTorch storage. M fits recipient inputs to donor inputs with ridge regression and a mean correction, and P fits a residual change to preserve donor logit effects using the final RMSNorm gains, typical residual scales and vocabulary weights. Once fitted, the same maps are reused for all three assignments. A separate direct-training ceiling is never used to construct a map. Each installed edit was evaluated by rerunning the full recipient in BF16 with no donor inputs, and then reversed.

## Alignment conditions

- context uses the codebook question with 3,072 other code words. The 100 target keys are excluded.
- shuffled uses randomly mismatched calibration words in the same template.
- neutral uses the same other words in an unrelated article prompt.
- exposed adds the 100 unlabeled target prompts to context. knownonly uses only those 100 prompts, giving explicit correspondence between keys. Neither sees color assignments.
- vocab uses 8,192 shared vocabulary rows plus the ten color rows to translate output directions. color uses only ten color rows. Both know the output vocabulary. ridge replaces AdamW with a closed-form donor fit and uses the color map.

The original prompt is `Codebook entry. Key: {word}\nColor:`. Alternative A is `The codebook color for {word} is`, B is `Key: {word}\nAssigned color:`, and C is `Code word: {word}`, which omits the request for a color. Flips are top-1 changes relative to each model before the edit, averaged over 200 other codebook keys or 200 article prompts. They measure disruption, not correctness.

## Qwen → SmolLM2

| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| base | 16 | 6, 2, 8 | 27 | 4 | 24 | 0 | 0.0% | 0.0% |
| donor | 300 | 100, 100, 100 | 300 | 97 | 75 | 50 | 96.0% | 89.5% |
| direct | 300 | 100, 100, 100 | 300 | 63 | 135 | 52 | 94.0% | 34.3% |
| shuffled_vocab | 26 | 7, 11, 8 | 28 | 31 | 30 | 29 | 92.8% | 89.8% |
| neutral_vocab | 35 | 11, 16, 8 | 34 | 44 | 34 | 37 | 86.5% | 86.2% |
| context_vocab | 103 | 34, 32, 37 | 107 | 36 | 94 | 50 | 94.7% | 80.5% |
| exposed_vocab | 217 | 72, 72, 73 | 217 | 41 | 123 | 51 | 94.8% | 80.8% |
| knownonly_vocab | 230 | 75, 78, 77 | 231 | 46 | 130 | 57 | 94.5% | 69.5% |
| shuffled_color | 22 | 5, 9, 8 | 21 | 27 | 29 | 24 | 92.8% | 95.5% |
| neutral_color | 39 | 12, 15, 12 | 36 | 38 | 40 | 40 | 87.7% | 87.8% |
| context_color | 191 | 65, 63, 63 | 190 | 36 | 105 | 49 | 92.2% | 89.0% |
| exposed_color | 300 | 100, 100, 100 | 300 | 43 | 141 | 55 | 93.0% | 89.2% |
| knownonly_color | 300 | 100, 100, 100 | 300 | 47 | 127 | 66 | 93.3% | 79.5% |
| shuffled_ridge | 30 | 9, 8, 13 | 33 | 27 | 25 | 28 | 92.3% | 99.8% |
| neutral_ridge | 37 | 10, 10, 17 | 37 | 32 | 32 | 27 | 97.8% | 100.0% |
| context_ridge | 187 | 65, 60, 62 | 188 | 34 | 98 | 44 | 92.2% | 98.0% |
| exposed_ridge | 300 | 100, 100, 100 | 300 | 42 | 148 | 52 | 92.3% | 98.5% |
| knownonly_ridge | 300 | 100, 100, 100 | 300 | 39 | 146 | 60 | 92.7% | 99.3% |
| ridge_donor | 300 | 100, 100, 100 | 300 | 36 | 66 | 36 | 95.7% | 99.7% |

## SmolLM2 → Qwen

| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| base | 7 | 3, 3, 1 | 33 | 4 | 3 | 0 | 0.0% | 0.0% |
| donor | 300 | 100, 100, 100 | 300 | 63 | 135 | 52 | 94.0% | 34.3% |
| direct | 300 | 100, 100, 100 | 300 | 97 | 75 | 50 | 96.0% | 89.5% |
| shuffled_vocab | 23 | 10, 5, 8 | 22 | 31 | 29 | 20 | 88.8% | 98.8% |
| neutral_vocab | 34 | 9, 11, 14 | 35 | 29 | 30 | 2 | 93.0% | 23.7% |
| context_vocab | 118 | 30, 48, 40 | 121 | 35 | 43 | 2 | 88.3% | 81.8% |
| exposed_vocab | 192 | 60, 66, 66 | 195 | 42 | 45 | 3 | 88.5% | 80.7% |
| knownonly_vocab | 195 | 62, 69, 64 | 196 | 30 | 54 | 36 | 89.7% | 78.8% |
| shuffled_color | 36 | 8, 13, 15 | 35 | 31 | 25 | 29 | 94.8% | 99.8% |
| neutral_color | 38 | 10, 10, 18 | 38 | 29 | 36 | 17 | 94.8% | 30.8% |
| context_color | 185 | 58, 66, 61 | 184 | 38 | 57 | 10 | 94.8% | 94.8% |
| exposed_color | 299 | 99, 100, 100 | 299 | 37 | 59 | 18 | 95.2% | 93.2% |
| knownonly_color | 300 | 100, 100, 100 | 300 | 32 | 64 | 36 | 95.0% | 92.0% |
| shuffled_ridge | 27 | 12, 7, 8 | 32 | 33 | 22 | 32 | 93.8% | 100.0% |
| neutral_ridge | 35 | 15, 10, 10 | 35 | 32 | 33 | 47 | 98.3% | 99.0% |
| context_ridge | 180 | 60, 60, 60 | 187 | 39 | 47 | 22 | 95.3% | 100.0% |
| exposed_ridge | 300 | 100, 100, 100 | 300 | 43 | 47 | 22 | 95.3% | 100.0% |
| knownonly_ridge | 300 | 100, 100, 100 | 300 | 37 | 61 | 33 | 94.8% | 99.5% |
| ridge_donor | 300 | 100, 100, 100 | 300 | 41 | 146 | 62 | 93.0% | 99.0% |

## Follow-up with protection on a new split

We changed the word split and label assignments. The new ridge map fits centered donor input features while mapping 3,072 unrelated article contexts to zero. It centers the ten donor color logit changes and sends them through a fixed ten-direction output map. Hidden fits on unrelated keys, random shuffles those correspondences. Given maps the 100 actual unlabeled key prompts to the donor and maps the unrelated 3,072 codebook prompts to zero. Wrong shuffles the 100 key correspondences. Gains below multiply the same matrix. No per-key answer labels are used to fit these maps. All configurations are exploratory. The initial protection fit in protected.py with very weak regularization and single-precision solves failed, giving roughly chance recall and extreme logit changes (protected_*.json). We repeated on the same data using double-precision Cholesky, centering, removal of both context mean directions, and stronger regularization in stable.py. Results below are from that second run.

### Qwen → SmolLM2

| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| base | 17 | 7, 3, 7 | 27 | 1 | 31 | 0 | 0.0% | 0.0% |
| donor | 300 | 100, 100, 100 | 300 | 56 | 50 | 53 | 94.8% | 90.8% |
| hidden0.25 | 63 | 19, 20, 24 | 85 | 6 | 56 | 0 | 31.0% | 3.3% |
| hidden0.5 | 109 | 39, 31, 39 | 132 | 15 | 91 | 0 | 50.0% | 4.7% |
| hidden1.0 | 148 | 52, 42, 54 | 161 | 36 | 116 | 0 | 71.5% | 5.2% |
| hidden2.0 | 181 | 61, 56, 64 | 187 | 36 | 127 | 4 | 88.5% | 10.2% |
| random0.25 | 19 | 7, 5, 7 | 27 | 6 | 27 | 0 | 21.7% | 3.0% |
| random0.5 | 16 | 5, 6, 5 | 27 | 10 | 30 | 0 | 35.0% | 4.3% |
| random1.0 | 21 | 10, 6, 5 | 28 | 26 | 20 | 0 | 52.3% | 7.3% |
| random2.0 | 21 | 10, 5, 6 | 24 | 29 | 23 | 5 | 71.2% | 18.7% |
| given0.25 | 55 | 20, 16, 19 | 73 | 2 | 46 | 0 | 5.5% | 1.8% |
| given0.5 | 111 | 36, 33, 42 | 134 | 5 | 65 | 0 | 12.3% | 2.0% |
| given1.0 | 188 | 65, 60, 63 | 208 | 11 | 104 | 0 | 22.3% | 3.0% |
| given2.0 | 258 | 87, 84, 87 | 280 | 26 | 152 | 0 | 35.2% | 4.7% |
| wrong0.25 | 20 | 7, 2, 11 | 25 | 1 | 29 | 0 | 4.5% | 2.3% |
| wrong0.5 | 25 | 9, 1, 15 | 31 | 1 | 32 | 0 | 9.5% | 2.7% |
| wrong1.0 | 26 | 8, 4, 14 | 30 | 4 | 33 | 0 | 20.2% | 3.5% |
| wrong2.0 | 32 | 9, 8, 15 | 35 | 9 | 38 | 0 | 36.0% | 4.2% |
| direct | 300 | 100, 100, 100 | 300 | 65 | 155 | 61 | 92.2% | 28.7% |

### SmolLM2 → Qwen

| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| base | 14 | 3, 4, 7 | 34 | 1 | 3 | 0 | 0.0% | 0.0% |
| donor | 300 | 100, 100, 100 | 300 | 65 | 155 | 61 | 92.2% | 28.7% |
| hidden0.25 | 47 | 14, 16, 17 | 88 | 8 | 13 | 0 | 34.0% | 3.7% |
| hidden0.5 | 85 | 31, 28, 26 | 132 | 22 | 31 | 0 | 57.7% | 8.0% |
| hidden1.0 | 139 | 45, 49, 45 | 166 | 51 | 56 | 1 | 81.7% | 17.0% |
| hidden2.0 | 177 | 63, 58, 56 | 192 | 61 | 60 | 10 | 91.8% | 37.7% |
| random0.25 | 12 | 3, 3, 6 | 31 | 13 | 7 | 0 | 20.2% | 6.2% |
| random0.5 | 14 | 7, 3, 4 | 33 | 28 | 15 | 1 | 37.2% | 11.0% |
| random1.0 | 17 | 6, 7, 4 | 25 | 37 | 24 | 4 | 61.8% | 24.0% |
| random2.0 | 23 | 8, 8, 7 | 30 | 39 | 24 | 22 | 84.3% | 54.7% |
| given0.25 | 42 | 9, 16, 17 | 80 | 2 | 3 | 0 | 8.8% | 1.8% |
| given0.5 | 88 | 32, 25, 31 | 151 | 12 | 14 | 0 | 13.3% | 4.0% |
| given1.0 | 185 | 68, 54, 63 | 227 | 28 | 44 | 0 | 23.0% | 5.8% |
| given2.0 | 260 | 88, 86, 86 | 279 | 70 | 83 | 10 | 38.3% | 11.2% |
| wrong0.25 | 13 | 5, 3, 5 | 33 | 2 | 3 | 0 | 7.3% | 2.3% |
| wrong0.5 | 12 | 3, 3, 6 | 32 | 4 | 7 | 0 | 11.8% | 2.8% |
| wrong1.0 | 24 | 8, 6, 10 | 35 | 5 | 12 | 0 | 20.0% | 5.2% |
| wrong2.0 | 32 | 10, 9, 13 | 34 | 22 | 22 | 2 | 36.0% | 9.0% |
| direct | 300 | 100, 100, 100 | 300 | 56 | 50 | 53 | 94.8% | 90.8% |

The four local PT files store the two low-rank factors of each transferred delta for the first protected codebook (seed 194). Filenames identify the donor. Load the other model at the revision in the JSON and call apply.py’s apply once, choosing the donor, mapping and gain. The function returns the old weight for restoration. Reproduce with `uvx --python 3.12 modal run stable.py`.

## Limits and reproducibility

This tests transfer of a newly learned matrix difference, not exchangeability of existing circuitry. A known-key map can act as a lookup table. The colors and calibration format supply substantial structure. No broad utility benchmark was run. The first exploratory experiment in pilot.py scored cached activations with different prompts for alignment, scales and key split. Its JSON files are prefixed first. Use `uvx --python 3.12 modal run installed.py` with the archived model volume for the full-forward experiments and `python3 report.py` for the tables. Raw JSON includes seeds, prompts, labels and top predictions.
