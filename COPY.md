# Is alignment needed for the codebook transfer?

The unaligned control adds the same learned change at every overlapping row and column index, leaving other recipient entries unchanged. It copies the leading 1,536 × 8,192 rectangle of the final down projection in both directions. No rescaling is used except where specified. The norm control matches the Frobenius norm of the two-sided aligned change. Each condition uses the same donor update within each trial. The input map uses disjoint keys in the same format. The output map aligns the ten color directions. The full vocabulary is used for top-1 scores. The last column restricts the answer to the ten colors.

## Qwen → SmolLM2

| Method | Original /300 | Per run /100 | Ten-way /300 |
|---|---:|---|---:|
| base | 16 | 6, 2, 8 | 27 |
| donor | 300 | 100, 100, 100 | 300 |
| copy | 17 | 9, 2, 6 | 30 |
| copy0.1 | 15 | 6, 2, 7 | 28 |
| copy10.0 | 16 | 10, 3, 3 | 24 |
| copy100.0 | 0 | 0, 0, 0 | 34 |
| norm | 15 | 10, 3, 2 | 25 |
| input | 24 | 8, 6, 10 | 31 |
| output | 28 | 12, 11, 5 | 28 |
| both | 191 | 65, 63, 63 | 190 |

## SmolLM2 → Qwen

| Method | Original /300 | Per run /100 | Ten-way /300 |
|---|---:|---|---:|
| base | 7 | 3, 3, 1 | 33 |
| donor | 300 | 100, 100, 100 | 300 |
| copy | 5 | 0, 0, 5 | 30 |
| copy0.1 | 7 | 3, 2, 2 | 32 |
| copy10.0 | 0 | 0, 0, 0 | 30 |
| copy100.0 | 0 | 0, 0, 0 | 31 |
| norm | 1 | 0, 0, 1 | 29 |
| input | 0 | 0, 0, 0 | 50 |
| output | 24 | 7, 8, 9 | 27 |
| both | 185 | 58, 66, 61 | 184 |

Each run reassigns the same 100 keys to balanced random colors. This is a paired control on the original split. It does not establish that all model pairs need this alignment. Reproduce with `uvx --python 3.12 modal run copy_test.py` and `python3 copy_report.py`.
