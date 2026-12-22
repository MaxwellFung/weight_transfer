# Single-block swaps by direction

Each operator score counts correct responses out of 256. Addition counts three correct digits out of 96. The raw interface is direct at equal width and uses padding or truncation otherwise. All other methods use pretraining states from before operator learning. Rows share test cases. Methods and depths are exploratory.

Q15 and Base denote Qwen2.5-1.5B-Instruct and its base counterpart. Q05 is Qwen2.5-0.5B-Instruct. Q3 is Qwen3-1.7B-Base and Smol is SmolLM2-1.7B-Instruct. Numbers after model names are one-based block indices.

## Operator only

### All four digits

| Donor → recipient | Native donor | Native recipient | Reverted | Raw | Rotation | Ridge | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 256 | 256 | 0 | 256 | 256 | 256 | 185 |
| Q15 14 → Base 14 | 256 | 256 | 0 | 256 | 256 | 256 | 0 |
| Base 21 → Q15 21 | 256 | 256 | 0 | 256 | 255 | 39 | 3 |
| Q15 21 → Base 21 | 256 | 256 | 0 | 256 | 256 | 72 | 0 |
| Base 25 → Q15 25 | 256 | 255 | 0 | 256 | 255 | 255 | 254 |
| Q15 25 → Base 25 | 255 | 256 | 0 | 256 | 256 | 252 | 225 |
| Smol 12 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Smol 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q15 21 | 253 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Smol 18 | 256 | 253 | 0 | 0 | 0 | 0 | 0 |
| Smol 22 → Q15 25 | 241 | 255 | 0 | 0 | 0 | 0 | 0 |
| Q15 25 → Smol 22 | 255 | 241 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 21 | 253 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 18 | 256 | 253 | 0 | 0 | 0 | 0 | 0 |
| Smol 22 → Q3 25 | 241 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 25 → Smol 22 | 256 | 241 | 0 | 0 | 0 | 0 | 0 |

### All four digits and tokenizer-specific stop

| Donor → recipient | Native donor | Native recipient | Reverted | Raw | Rotation | Ridge | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Base 14 | 256 | 256 | 0 | 256 | 256 | 256 | 0 |
| Base 21 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Base 21 | 256 | 256 | 0 | 234 | 157 | 67 | 0 |
| Base 25 → Q15 25 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Q15 25 → Base 25 | 255 | 256 | 0 | 97 | 134 | 195 | 0 |
| Smol 12 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Smol 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q15 21 | 253 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Smol 18 | 256 | 253 | 0 | 0 | 0 | 0 | 0 |
| Smol 22 → Q15 25 | 241 | 255 | 0 | 0 | 0 | 0 | 0 |
| Q15 25 → Smol 22 | 255 | 241 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 21 | 253 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 18 | 256 | 253 | 0 | 0 | 0 | 0 | 0 |
| Smol 22 → Q3 25 | 241 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 25 → Smol 22 | 256 | 241 | 0 | 0 | 0 | 0 | 0 |

### Raw swap controls

The untrained and conflicting donor controls are scored against the target rule. The forward column scores the conflicting donor on its own forward rule. Addition columns show original, native trained and swapped performance.

| Donor → recipient | Untrained | Reverse | Conflicting | Forward | Addition original | Addition trained | Addition swap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 0 | 256 | 0 | 256 | 95 | 0 | 0 |
| Q15 14 → Base 14 | 0 | 256 | 0 | 256 | 66 | 0 | 0 |
| Base 21 → Q15 21 | 0 | 256 | 0 | 256 | 95 | 0 | 0 |
| Q15 21 → Base 21 | 0 | 256 | 0 | 256 | 66 | 0 | 0 |
| Base 25 → Q15 25 | 0 | 256 | 0 | 256 | 95 | 5 | 1 |
| Q15 25 → Base 25 | 0 | 256 | 0 | 256 | 66 | 1 | 0 |
| Smol 12 → Q15 14 | 0 | 0 | 0 | 0 | 95 | 0 | 0 |
| Q15 14 → Smol 12 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| Smol 18 → Q15 21 | 0 | 0 | 0 | 0 | 95 | 0 | 0 |
| Q15 21 → Smol 18 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| Smol 22 → Q15 25 | 0 | 0 | 0 | 0 | 95 | 5 | 0 |
| Q15 25 → Smol 22 | 0 | 0 | 0 | 0 | 2 | 2 | 2 |
| Smol 12 → Q3 14 | 0 | 0 | 0 | 0 | 93 | 0 | 0 |
| Q3 14 → Smol 12 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| Smol 18 → Q3 21 | 0 | 0 | 0 | 0 | 93 | 1 | 0 |
| Q3 21 → Smol 18 | 0 | 0 | 0 | 0 | 2 | 0 | 1 |
| Smol 22 → Q3 25 | 0 | 0 | 0 | 0 | 93 | 4 | 69 |
| Q3 25 → Smol 22 | 0 | 0 | 0 | 0 | 2 | 2 | 0 |

## Operator plus addition

### All four digits

| Donor → recipient | Native donor | Native recipient | Reverted | Raw | Rotation | Ridge | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 256 | 256 | 0 | 256 | 256 | 243 | 0 |
| Q15 14 → Base 14 | 256 | 256 | 0 | 256 | 256 | 93 | 0 |
| Base 21 → Q15 14 | 256 | 256 | 0 | 12 | 0 | 0 | 0 |
| Q15 14 → Base 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Base 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 21 → Q15 21 | 256 | 256 | 0 | 256 | 256 | 212 | 9 |
| Q15 21 → Base 21 | 256 | 256 | 0 | 256 | 256 | 103 | 0 |
| Q05 12 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Q05 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q15 14 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 14 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 21 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 14 (seed 13342) | 256 | 256 | 0 | 256 | 256 | 217 | 0 |
| Q15 14 → Base 14 (seed 13342) | 256 | 256 | 0 | 256 | 237 | 0 | 0 |
| Smol 12 → Q3 14 (seed 13342) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 (seed 13342) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 14 (seed 13865) | 256 | 256 | 0 | 256 | 256 | 0 | 0 |
| Q15 14 → Base 14 (seed 13865) | 256 | 256 | 0 | 256 | 256 | 17 | 0 |
| Smol 12 → Q3 14 (seed 13865) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 (seed 13865) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |

### All four digits and tokenizer-specific stop

| Donor → recipient | Native donor | Native recipient | Reverted | Raw | Rotation | Ridge | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Base 14 | 256 | 256 | 0 | 256 | 256 | 93 | 0 |
| Base 21 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Base 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Base 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 21 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Base 21 | 256 | 256 | 0 | 256 | 256 | 101 | 0 |
| Q05 12 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Q05 12 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Q15 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q15 14 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q15 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 21 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 14 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 14 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Smol 12 → Q3 21 | 255 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 12 | 256 | 255 | 0 | 0 | 0 | 0 | 0 |
| Smol 18 → Q3 21 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 21 → Smol 18 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 14 (seed 13342) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Base 14 (seed 13342) | 256 | 256 | 0 | 256 | 237 | 0 | 0 |
| Smol 12 → Q3 14 (seed 13342) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 (seed 13342) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Base 14 → Q15 14 (seed 13865) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q15 14 → Base 14 (seed 13865) | 256 | 256 | 0 | 256 | 256 | 17 | 0 |
| Smol 12 → Q3 14 (seed 13865) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| Q3 14 → Smol 12 (seed 13865) | 256 | 256 | 0 | 0 | 0 | 0 | 0 |

### Raw swap controls

The untrained and conflicting donor controls are scored against the target rule. The forward column scores the conflicting donor on its own forward rule. Addition columns show original, native trained and swapped performance.

| Donor → recipient | Untrained | Reverse | Conflicting | Forward | Addition original | Addition trained | Addition swap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 14 → Q15 14 | 0 | 256 | 0 | 256 | 95 | 96 | 96 |
| Q15 14 → Base 14 | 0 | 256 | 0 | 256 | 66 | 96 | 96 |
| Base 21 → Q15 14 | 0 | 12 | 0 | 92 | 95 | 96 | 93 |
| Q15 14 → Base 21 | 0 | 0 | 0 | 0 | 66 | 95 | 0 |
| Base 14 → Q15 21 | 0 | 0 | 0 | 0 | 95 | 94 | 0 |
| Q15 21 → Base 14 | 0 | 0 | 0 | 2 | 66 | 96 | 3 |
| Base 21 → Q15 21 | 0 | 256 | 0 | 256 | 95 | 94 | 96 |
| Q15 21 → Base 21 | 0 | 256 | 0 | 256 | 66 | 95 | 93 |
| Q05 12 → Q15 14 | 0 | 0 | 0 | 0 | 95 | 96 | 30 |
| Q15 14 → Q05 12 | 0 | 0 | 0 | 0 | 76 | 96 | 0 |
| Q3 14 → Q15 14 | 0 | 0 | 0 | 0 | 95 | 96 | 0 |
| Q15 14 → Q3 14 | 0 | 0 | 0 | 0 | 93 | 96 | 58 |
| Smol 12 → Q15 14 | 0 | 0 | 0 | 0 | 95 | 96 | 0 |
| Q15 14 → Smol 12 | 0 | 0 | 0 | 0 | 2 | 96 | 0 |
| Smol 18 → Q15 21 | 0 | 0 | 0 | 0 | 95 | 94 | 0 |
| Q15 21 → Smol 18 | 0 | 0 | 0 | 0 | 2 | 95 | 0 |
| Smol 12 → Q3 14 | 0 | 0 | 0 | 0 | 93 | 96 | 0 |
| Q3 14 → Smol 12 | 0 | 0 | 0 | 0 | 2 | 96 | 0 |
| Smol 18 → Q3 14 | 0 | 0 | 0 | 0 | 93 | 96 | 0 |
| Q3 14 → Smol 18 | 0 | 0 | 0 | 0 | 2 | 95 | 0 |
| Smol 12 → Q3 21 | 0 | 0 | 0 | 0 | 93 | 94 | 0 |
| Q3 21 → Smol 12 | 0 | 0 | 0 | 0 | 2 | 96 | 1 |
| Smol 18 → Q3 21 | 0 | 0 | 0 | 0 | 93 | 94 | 0 |
| Q3 21 → Smol 18 | 0 | 0 | 0 | 0 | 2 | 95 | 1 |
| Base 14 → Q15 14 (seed 13342) | 0 | 256 | 0 | 256 | 95 | 96 | 96 |
| Q15 14 → Base 14 (seed 13342) | 0 | 256 | 0 | 255 | 73 | 96 | 96 |
| Smol 12 → Q3 14 (seed 13342) | 0 | 0 | 0 | 0 | 91 | 95 | 0 |
| Q3 14 → Smol 12 (seed 13342) | 0 | 0 | 0 | 0 | 1 | 95 | 0 |
| Base 14 → Q15 14 (seed 13865) | 0 | 256 | 0 | 256 | 94 | 96 | 95 |
| Q15 14 → Base 14 (seed 13865) | 0 | 256 | 0 | 256 | 77 | 96 | 96 |
| Smol 12 → Q3 14 (seed 13865) | 0 | 0 | 0 | 0 | 93 | 96 | 0 |
| Q3 14 → Smol 12 (seed 13865) | 0 | 0 | 0 | 0 | 1 | 95 | 1 |
