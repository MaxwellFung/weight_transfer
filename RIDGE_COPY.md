# Direct transfer of closed-form associative updates

The unaligned control adds the same learned change at every overlapping row and column index, leaving other recipient entries unchanged. It copies the leading 1,536 × 8,192 rectangle of the final down projection in both directions. No rescaling is used except where specified. The norm control matches the Frobenius norm of the two-sided aligned change. Each condition uses the same donor update within each trial. The input map uses disjoint keys in the same format. The output map aligns the ten color directions. The full vocabulary is used for top-1 scores. Ten-way restricts answers to ten colors. Article flips count changed top predictions on unrelated prompts, not accuracy losses. Input and output rows apply one alignment only.

## Qwen → SmolLM2

| Method | Original /300 | Per run /100 | Ten-way /300 | Article flips /600 |
|---|---:|---|---:|---:|
| base | 16 | 6, 2, 8 | 27 | 0 |
| donor | 300 | 100, 100, 100 | 300 | 598 |
| copy | 21 | 11, 4, 6 | 31 | 72 |
| copy0.1 | 17 | 7, 2, 8 | 30 | 7 |
| copy10.0 | 16 | 7, 9, 0 | 30 | 428 |
| copy100.0 | 0 | 0, 0, 0 | 32 | 600 |
| norm | 1 | 1, 0, 0 | 29 | 567 |
| input | 14 | 6, 2, 6 | 25 | 105 |
| output | 31 | 13, 9, 9 | 31 | 578 |
| both | 187 | 65, 60, 62 | 188 | 588 |

## SmolLM2 → Qwen

| Method | Original /300 | Per run /100 | Ten-way /300 | Article flips /600 |
|---|---:|---|---:|---:|
| base | 7 | 3, 3, 1 | 33 | 0 |
| donor | 300 | 100, 100, 100 | 300 | 594 |
| copy | 12 | 3, 0, 9 | 35 | 422 |
| copy0.1 | 15 | 4, 4, 7 | 34 | 55 |
| copy10.0 | 0 | 0, 0, 0 | 30 | 599 |
| copy100.0 | 0 | 0, 0, 0 | 30 | 600 |
| norm | 0 | 0, 0, 0 | 30 | 599 |
| input | 7 | 4, 2, 1 | 42 | 600 |
| output | 29 | 10, 9, 10 | 29 | 212 |
| both | 180 | 60, 60, 60 | 187 | 600 |

Each run reassigns the same 100 keys to balanced random colors. This is a paired control on the original split. It does not establish that all model pairs need this alignment. Reproduce with `uvx --python 3.12 modal run ridge_copy.py` and `python3 ridge_copy_report.py`.
