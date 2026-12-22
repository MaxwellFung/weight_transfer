## Exact recall by pairing (%)

Rows supply the first half. Columns supply the answering half. Intact scores use the recipient’s own first half. Sizes are in billions of parameters. Qwen2.5 and SmolLM2 use instruct checkpoints unless marked base.

| First half ↓ / Second half → | Q2.5 0.5 | Q2.5 1.5 | Q2.5 3 | Q2.5 1.5 base | Q3 1.7 base | Smol 1.7 | Pythia .16 | Pythia .41 |
|---|---|---|---|---|---|---|---|---|
| Q2.5 0.5 | — | 61.27 | 54.33 | 59.05 | 62.88 | 24.77 | 16.52 | 10.68 |
| Q2.5 1.5 | 68.47 | — | 62.95 | 99.92 | 71.30 | 36.83 | 16.70 | 9.10 |
| Q2.5 3 | 64.50 | 66.83 | — | 65.00 | 66.40 | 21.88 | 15.40 | 12.90 |
| Q2.5 1.5 base | 68.72 | 100.00 | 63.55 | — | 71.45 | 36.92 | 16.62 | 9.38 |
| Q3 1.7 base | 55.15 | 54.62 | 54.73 | 54.77 | — | 17.07 | 14.62 | 10.60 |
| Smol 1.7 | 58.50 | 56.88 | 54.45 | 55.80 | 52.83 | — | 18.68 | 12.15 |
| Pythia .16 | 25.20 | 11.32 | 35.12 | 15.45 | 6.20 | 5.15 | — | 17.80 |
| Pythia .41 | 4.47 | 5.60 | 8.68 | 6.33 | 2.52 | 4.10 | 10.05 | — |
| **Intact** | 100.00 | 100.00 | 99.92 | 100.00 | 100.00 | 100.00 | 69.15 | 100.00 |

## Controls and generalization

Each entry is a median across directed pairs, in percent. The “Both assignments” score requires the correct answer to the same request under each of two conflicting assignments.

| Group | Pairs | Intact | Before training | Matched | Mismatched | Prose only | Both assignments | Reworded | Intact reworded |
|---|---|---|---|---|---|---|---|---|---|
| Cross-family | 34 | 100.00 | 0.04 | 15.43 | 7.81 | 3.44 | 5.30 | 1.16 | 5.22 |
| Within family | 22 | 100.00 | 0.19 | 63.25 | 32.31 | 29.49 | 46.92 | 10.54 | 16.23 |
| Qwen → Pythia | 10 | 84.58 | 0.00 | 13.76 | 6.80 | 4.12 | 5.15 | 0.54 | 0.59 |
| Qwen → SmolLM2 | 5 | 100.00 | 0.25 | 24.77 | 13.60 | 2.23 | 9.55 | 1.32 | 5.22 |
| Pythia → Qwen | 10 | 100.00 | 0.62 | 7.50 | 5.59 | 2.79 | 1.23 | 0.50 | 16.23 |
| Pythia → SmolLM2 | 2 | 100.00 | 0.03 | 4.62 | 4.39 | 2.02 | 0.15 | 0.00 | 5.22 |
| SmolLM2 → Qwen | 5 | 100.00 | 0.38 | 55.80 | 23.35 | 9.68 | 38.35 | 8.43 | 16.23 |
| SmolLM2 → Pythia | 2 | 84.58 | 0.00 | 15.41 | 7.46 | 5.16 | 6.25 | 0.70 | 0.59 |

## Reworded prompts (%)

| First half ↓ / Second half → | Q2.5 0.5 | Q2.5 1.5 | Q2.5 3 | Q2.5 1.5 base | Q3 1.7 base | Smol 1.7 | Pythia .16 | Pythia .41 |
|---|---|---|---|---|---|---|---|---|
| Q2.5 0.5 | — | 10.60 | 16.38 | 9.82 | 8.88 | 2.50 | 1.07 | 0.00 |
| Q2.5 1.5 | 11.70 | — | 17.20 | 16.85 | 7.58 | 0.00 | 1.35 | 0.00 |
| Q2.5 3 | 12.65 | 9.00 | — | 10.47 | 7.38 | 1.88 | 1.15 | 0.00 |
| Q2.5 1.5 base | 12.03 | 14.70 | 17.45 | — | 7.60 | 1.18 | 1.32 | 0.00 |
| Q3 1.7 base | 12.35 | 9.03 | 15.32 | 8.82 | — | 1.32 | 1.73 | 0.00 |
| Smol 1.7 | 8.43 | 8.82 | 16.52 | 7.92 | 5.20 | — | 1.40 | 0.00 |
| Pythia .16 | 1.38 | 2.40 | 9.25 | 3.08 | 0.00 | 0.00 | — | 0.00 |
| Pythia .41 | 0.07 | 0.03 | 0.93 | 0.03 | 0.00 | 0.00 | 0.33 | — |
| **Intact** | 22.18 | 16.23 | 27.00 | 15.20 | 11.70 | 5.22 | 1.18 | 0.00 |
