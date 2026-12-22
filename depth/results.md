# How much of a question can a different model read?

The source reads the question. The recipient learns the facts and produces the answer. A single affine map connects them at each cut. The bridge is refitted for each depth and frozen before the assignments are generated. [Procedure](protocol.md) · [All scores](scores.csv) · [Design log](PLAN.md)

![Recall and depth](depth.png)

## Train the same final quarter at every cut

### SmolLM2 → Qwen

| Source blocks | Recipient blocks | Trained | Native % | Hybrid % | Range % | Both % | Reword % | Wrong names % | Story % | Prose only % | NLL before → after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 28 | 7 | 100.00 | 93.00 | 92.60–93.50 | 89.70 | 25.68 | 23.18 | 91.25 | 62.83 | 3.35 → 4.00 |
| 6 | 21 | 7 | 100.00 | 0.40 | 0.10–1.20 | 0.00 | 0.23 | 0.12 | 0.10 | 0.25 | 5.70 → 6.11 |
| 12 | 14 | 7 | 100.00 | 60.50 | 58.10–62.90 | 42.95 | 16.77 | 8.15 | 27.80 | 5.25 | 3.58 → 4.26 |
| 18 | 7 | 7 | 100.00 | 60.42 | 59.50–61.50 | 42.30 | 21.35 | 7.92 | 25.02 | 9.75 | 3.50 → 4.21 |

### Qwen → SmolLM2

| Source blocks | Recipient blocks | Trained | Native % | Hybrid % | Range % | Both % | Reword % | Wrong names % | Story % | Prose only % | NLL before → after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 24 | 6 | 100.00 | 84.03 | 83.10–85.00 | 76.90 | 14.97 | 7.12 | 48.52 | 9.47 | 3.59 → 3.64 |
| 7 | 18 | 6 | 100.00 | 63.27 | 61.80–64.00 | 49.40 | 7.17 | 12.75 | 0.10 | 3.62 | 4.68 → 4.75 |
| 14 | 12 | 6 | 100.00 | 62.12 | 61.30–63.00 | 46.15 | 12.35 | 7.88 | 3.95 | 0.88 | 3.87 → 3.88 |
| 21 | 6 | 6 | 100.00 | 45.23 | 44.30–46.00 | 26.80 | 9.75 | 5.83 | 1.12 | 0.12 | 3.96 → 3.95 |
## Train all recipient blocks after the handoff

### SmolLM2 → Qwen

| Source blocks | Recipient blocks | Trained | Native % | Hybrid % | Range % | Both % | Reword % | Wrong names % | Story % | Prose only % | NLL before → after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 28 | 28 | 99.95 | 95.03 | 92.80–96.00 | 91.65 | 55.85 | 27.05 | 94.92 | 74.97 | 3.35 → 5.21 |
| 6 | 21 | 21 | 99.97 | 15.93 | 13.20–18.90 | 2.95 | 4.47 | 3.45 | 15.45 | 7.17 | 5.70 → 6.61 |
| 12 | 14 | 14 | 99.95 | 50.23 | 45.50–54.70 | 29.40 | 14.35 | 4.65 | 39.25 | 7.00 | 3.58 → 4.51 |
| 18 | 7 | 7 | 100.00 | 60.42 | 59.50–61.50 | 42.30 | 21.35 | 7.92 | 25.02 | 9.75 | 3.50 → 4.21 |
| 21 | 3 | 3 | 99.97 | 37.33 | 35.80–38.90 | 18.95 | 15.00 | 4.95 | 4.70 | 1.48 | 3.80 → 4.31 |

### Qwen → SmolLM2

| Source blocks | Recipient blocks | Trained | Native % | Hybrid % | Range % | Both % | Reword % | Wrong names % | Story % | Prose only % | NLL before → after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 24 | 24 | 100.00 | 54.45 | 45.30–60.20 | 36.35 | 5.53 | 3.23 | 42.90 | 25.77 | 3.59 → 3.64 |
| 7 | 18 | 18 | 100.00 | 30.50 | 24.10–42.20 | 13.70 | 2.15 | 4.78 | 1.23 | 3.02 | 4.68 → 5.14 |
| 14 | 12 | 12 | 100.00 | 42.40 | 42.00–42.90 | 23.90 | 7.17 | 4.08 | 2.67 | 1.43 | 3.87 → 3.91 |
| 21 | 6 | 6 | 100.00 | 45.23 | 44.30–46.00 | 26.80 | 9.75 | 5.83 | 1.12 | 0.12 | 3.96 → 3.95 |
| 25 | 3 | 3 | 100.00 | 22.32 | 20.60–24.20 | 8.05 | 7.70 | 3.73 | 0.10 | 0.10 | 4.30 → 4.30 |

Range spans the four assignments. Both requires correct responses to both conflicting assignments for a given key, averaged over two paired trials. Wrong names, story and prose only change the calibration data. NLL measures hybrid prose loss in nats per token before and after fact training. The 75% point is shared across designs. The last cut in the second comparison keeps three blocks in either recipient.

