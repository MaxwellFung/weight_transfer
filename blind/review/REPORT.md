# Cross-model associative writes under reviewer controls

The strongest reproducible observation is lexical. With four thousand disjoint agents in one prompt template, the recipient can identify a donor memory coefficient for a new agent. Repeated words, changed requests, and preservation probes substantially narrow the claim. This study tests final MLP changes, not complete pretrained block replacement.

## Design

Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct and Pythia-410M form six directed pairs. Shared token strings were excluded from 5,000 WikiText calibration prefixes. We split the shared vocabulary into 4,000 calibration names, 1,000 test names, 100 test answers and 256 unassigned names. Some words appeared in previous exploratory panels. This is a new split with new assignments, not a blind publication test. The three models share items and each reverse pair shares both checkpoints.

Each test name receives one of 100 balanced passwords. Assignment two shifts all answer IDs in the randomized list by 41. No target words are used to fit either transport map. The donor alone fits the codebook from canonical prompts. The main update is a single matrix. In row notation it is M D H, where D is the trained donor change, M maps final MLP inputs and H transports output directions. The output map uses effective language-model head rows of unrelated tokens. The rotation method centers the anchor activations, uses partial Procrustes, removes the recipient calibration mean direction and applies the previously explored gain of 16. The multi-template regression uses three calibration wordings; protected adds an equal-energy penalty on prose. Development scores are in pilot_01.json and pilot_10.json.

## What is being matched?

Agent accuracy is top-1 from 1,000 coefficients before they are combined into answer directions. These are auxiliary measurements. Deployed top-1 answers appear separately below. A lexical dictionary with access to the assignment table scores 100% by construction. The embedding baseline maps the bare name embeddings by Procrustes, then uses nearest centered cosine similarity. It has no access to password labels. Body randomization keeps token embeddings and reinitializes all transformer layers. All-random also replaces embeddings. Each null uses a single random seed.

| Pair | No mean removal | Scrambled entries | Random all | Random body | Embedding NN | MLP NN | MLP ridge |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen → Smol | 5.2 | 0.2 | 0.2 | 6.1 | 99.8 | 64.4 | 88.5 |
| Smol → Qwen | 12.6 | 0.1 | 0.0 | 12.3 | 99.9 | 63.2 | 89.3 |
| Qwen → Pythia | 15.8 | 0.0 | 0.1 | 3.0 | 98.5 | 78.0 | 81.2 |
| Pythia → Qwen | 1.0 | 0.1 | 0.0 | 1.4 | 98.8 | 73.0 | 68.0 |
| Smol → Pythia | 24.5 | 0.0 | 0.2 | 12.3 | 96.4 | 88.0 | 87.5 |
| Pythia → Smol | 1.6 | 0.0 | 0.0 | 3.9 | 97.1 | 81.6 | 74.4 |

Unique pairs concatenate two individually unique test names. First only compares the unique-pair query with a donor bank containing the first words alone. The grid uses every combination of 40 first and 25 second words. Chance is 2.5% on the first, 4% on the second, 0.1% on the pair. Grid answers are full-vocabulary scores using the same gain and maps.

| Pair | Unique pairs | First only | Grid first | Grid second | Grid pair | Grid rephrased | Grid answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen → Smol | 75.6 | 69.0 | 42.0 | 29.8 | 6.9 | 1.2 | 1.95 |
| Smol → Qwen | 82.9 | 68.0 | 16.8 | 18.1 | 3.7 | 0.2 | 1.6 |
| Qwen → Pythia | 69.4 | 71.2 | 50.6 | 15.9 | 3.4 | 0.3 | 0.65 |
| Pythia → Qwen | 41.3 | 43.1 | 5.4 | 12.3 | 1.3 | 0.1 | 0.45 |
| Smol → Pythia | 80.5 | 76.9 | 23.9 | 10.1 | 2.0 | 0.2 | 0.7 |
| Pythia → Smol | 48.9 | 48.1 | 6.7 | 16.0 | 1.0 | 0.2 | 0.1 |

## Full-vocabulary accuracy and collateral changes

All scores are percentages except the added loss in nats per token. Each method uses the same 2,000 trials per direction. Both requires the correct answer on both assignments for a key. Seen B and C use the other calibration formats in the multi-template methods. New D and E were excluded from this calibration. E was used in earlier exploratory studies. The first gate opens for cosine above 0.90 with any of three calibration means. This modifies inference. Prose uses 2,048 next-token predictions from 32 WikiText-2 raw test passages. Wrong field requests country for the same agent. Unknown uses the same cue on 256 unassigned names. Flips are changes in argmax, not errors against truth. Sums are retained baseline-correct single-digit additions (55 total, result below 10).

### Qwen → Smol

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 0.05 | 0.0 | 0.15 | 0.1 | 0.0 | 0.0 | 1.131 | 53.42 | 94.45 | 9.57 | 35/68 |
| rotation ×16 | 37.75 | 8.7 | 7.3 | 1.65 | 1.4 | 26.3 | 19.492 | 100.0 | 100.0 | 100.0 | 0/68 |
| shuffle ×16 | 0.7 | 0.65 | 0.45 | 0.3 | 0.25 | 0.3 | 21.653 | 100.0 | 100.0 | 100.0 | 0/68 |
| multi ×16 | 44.1 | 39.6 | 40.9 | 4.85 | 2.6 | 31.7 | 15.888 | 99.98 | 100.0 | 98.24 | 0/68 |
| protected ×16 | 41.4 | 36.0 | 39.25 | 6.85 | 3.2 | 28.4 | 8.228 | 95.65 | 99.95 | 95.9 | 0/68 |
| gated ×16 | 40.95 | 35.5 | 35.0 | 0.0 | 0.0 | 28.2 | 0.0 | 0.0 | 0.0 | 94.34 | 68/68 |
| direct ×1 | 73.9 | 11.7 | 27.35 | 6.4 | 1.7 | 58.1 | 2.862 | 66.63 | 100.0 | 12.7 | 49/68 |
| key_only_oracle ×16 | 54.1 | 15.15 | 14.65 | 2.9 | 1.7 | 53.0 | 34.211 | 100.0 | 100.0 | 100.0 | 0/68 |
| value_only_oracle ×4 | 91.05 | 35.15 | 29.7 | 7.75 | 2.15 | 82.4 | 10.983 | 98.78 | 100.0 | 75.59 | 0/68 |

### Smol → Qwen

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 1.05 | 0.3 | 2.05 | 0.2 | 0.25 | 0.3 | 3.259 | 83.47 | 13.8 | 9.96 | 50/92 |
| rotation ×16 | 43.45 | 10.6 | 10.0 | 0.65 | 2.05 | 33.0 | 18.595 | 100.0 | 100.0 | 100.0 | 0/92 |
| shuffle ×16 | 0.75 | 0.65 | 0.35 | 0.35 | 0.45 | 0.3 | 16.075 | 100.0 | 100.0 | 99.61 | 0/92 |
| multi ×16 | 47.4 | 39.0 | 43.9 | 1.85 | 5.3 | 34.2 | 14.156 | 100.0 | 100.0 | 94.73 | 0/92 |
| protected ×16 | 46.5 | 37.7 | 43.3 | 1.7 | 8.8 | 33.4 | 10.003 | 99.1 | 100.0 | 93.55 | 0/92 |
| gated ×16 | 46.5 | 37.7 | 43.1 | 0.25 | 3.5 | 33.4 | 0.006 | 0.1 | 81.9 | 93.55 | 92/92 |
| direct ×1 | 85.45 | 18.15 | 52.2 | 2.1 | 16.15 | 75.6 | 2.594 | 73.36 | 12.1 | 18.75 | 5/92 |
| key_only_oracle ×16 | 58.9 | 21.55 | 20.7 | 1.0 | 2.5 | 57.7 | 27.7 | 100.0 | 100.0 | 100.0 | 0/92 |
| value_only_oracle ×4 | 92.25 | 49.3 | 56.1 | 1.65 | 10.85 | 84.5 | 10.053 | 99.63 | 99.95 | 79.1 | 0/92 |

### Qwen → Pythia

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 0.05 | 0.05 | 0.15 | 0.0 | 0.0 | 0.0 | 2.168 | 78.22 | 59.15 | 2.34 | 0/0 |
| rotation ×16 | 24.5 | 5.35 | 3.15 | 0.3 | 0.85 | 14.9 | 8.502 | 99.98 | 100.0 | 100.0 | 0/0 |
| shuffle ×16 | 0.65 | 0.6 | 0.2 | 0.45 | 0.65 | 0.4 | 8.391 | 100.0 | 100.0 | 100.0 | 0/0 |
| multi ×16 | 20.9 | 20.1 | 21.7 | 0.65 | 0.85 | 11.0 | 7.442 | 99.9 | 100.0 | 92.19 | 0/0 |
| protected ×16 | 15.85 | 14.75 | 16.95 | 0.6 | 0.95 | 8.3 | 5.298 | 98.44 | 100.0 | 86.52 | 0/0 |
| gated ×16 | 12.4 | 9.6 | 8.1 | 0.0 | 0.0 | 6.3 | 0.0 | 0.0 | 0.0 | 72.85 | 0/0 |
| direct ×1 | 87.85 | 34.9 | 24.5 | 1.7 | 3.15 | 80.8 | 3.831 | 96.04 | 100.0 | 3.32 | 0/0 |
| key_only_oracle ×16 | 45.9 | 17.4 | 7.75 | 1.1 | 3.45 | 44.7 | 10.236 | 100.0 | 100.0 | 100.0 | 0/0 |
| value_only_oracle ×4 | 91.25 | 48.65 | 15.95 | 0.8 | 2.15 | 83.6 | 6.495 | 99.61 | 100.0 | 75.0 | 0/0 |

### Pythia → Qwen

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 0.1 | 0.0 | 0.15 | 0.15 | 0.0 | 0.0 | 2.85 | 80.08 | 59.45 | 8.79 | 33/92 |
| rotation ×16 | 14.85 | 2.95 | 1.85 | 0.5 | 0.4 | 8.3 | 16.104 | 100.0 | 100.0 | 99.41 | 0/92 |
| shuffle ×16 | 0.3 | 0.6 | 0.25 | 0.4 | 0.3 | 0.0 | 15.301 | 99.98 | 100.0 | 99.61 | 0/92 |
| multi ×16 | 25.45 | 20.25 | 21.85 | 0.4 | 2.35 | 17.8 | 14.151 | 100.0 | 100.0 | 96.68 | 0/92 |
| protected ×16 | 24.35 | 18.65 | 21.6 | 0.5 | 3.15 | 16.2 | 10.903 | 99.9 | 100.0 | 95.9 | 0/92 |
| gated ×16 | 24.35 | 18.65 | 21.55 | 0.0 | 1.25 | 16.2 | 0.009 | 0.1 | 81.9 | 95.9 | 92/92 |
| direct ×1 | 85.45 | 18.15 | 52.2 | 2.1 | 16.15 | 75.6 | 2.594 | 73.36 | 12.1 | 18.75 | 5/92 |
| key_only_oracle ×16 | 31.8 | 6.55 | 6.55 | 1.0 | 2.45 | 30.8 | 26.919 | 100.0 | 100.0 | 100.0 | 0/92 |
| value_only_oracle ×4 | 96.3 | 45.85 | 48.55 | 0.3 | 8.6 | 92.7 | 10.272 | 99.98 | 100.0 | 84.96 | 0/92 |

### Smol → Pythia

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.188 | 78.91 | 84.15 | 3.52 | 0/0 |
| rotation ×16 | 17.45 | 5.2 | 2.15 | 0.75 | 0.95 | 7.9 | 7.93 | 99.98 | 100.0 | 98.83 | 0/0 |
| shuffle ×16 | 0.5 | 0.3 | 0.8 | 0.05 | 0.15 | 0.2 | 8.178 | 99.85 | 100.0 | 99.41 | 0/0 |
| multi ×16 | 11.25 | 10.55 | 11.55 | 0.1 | 0.6 | 3.6 | 6.759 | 99.83 | 100.0 | 83.01 | 0/0 |
| protected ×16 | 7.9 | 7.15 | 8.3 | 0.7 | 0.7 | 2.3 | 4.532 | 96.44 | 100.0 | 76.17 | 0/0 |
| gated ×16 | 5.4 | 5.25 | 3.45 | 0.0 | 0.0 | 1.5 | 0.0 | 0.0 | 0.0 | 63.28 | 0/0 |
| direct ×1 | 87.85 | 34.9 | 24.5 | 1.7 | 3.15 | 80.8 | 3.831 | 96.04 | 100.0 | 3.32 | 0/0 |
| key_only_oracle ×16 | 45.35 | 16.15 | 7.7 | 1.25 | 2.1 | 43.7 | 10.359 | 100.0 | 100.0 | 100.0 | 0/0 |
| value_only_oracle ×4 | 75.05 | 31.95 | 10.35 | 0.45 | 1.45 | 59.5 | 5.864 | 98.85 | 99.95 | 59.38 | 0/0 |

### Pythia → Smol

| Method | Original | Seen B | Seen C | New D | New E | Both | ΔNLL | Prose flips | Wrong field | Unknown | Sums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation ×1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.305 | 54.93 | 99.7 | 14.65 | 49/68 |
| rotation ×16 | 8.2 | 1.25 | 0.3 | 0.4 | 0.7 | 3.4 | 15.599 | 100.0 | 100.0 | 99.8 | 0/68 |
| shuffle ×16 | 0.25 | 0.2 | 0.0 | 0.35 | 0.45 | 0.0 | 20.232 | 100.0 | 100.0 | 99.8 | 0/68 |
| multi ×16 | 12.5 | 12.0 | 12.35 | 0.65 | 0.4 | 4.8 | 13.805 | 99.9 | 100.0 | 96.09 | 0/68 |
| protected ×16 | 10.75 | 10.85 | 11.75 | 1.35 | 0.3 | 3.9 | 8.758 | 96.36 | 99.8 | 94.34 | 0/68 |
| gated ×16 | 10.6 | 10.6 | 10.3 | 0.0 | 0.0 | 3.8 | 0.0 | 0.0 | 0.0 | 92.77 | 68/68 |
| direct ×1 | 73.9 | 11.7 | 27.35 | 6.4 | 1.7 | 58.1 | 2.862 | 66.63 | 100.0 | 12.7 | 49/68 |
| key_only_oracle ×16 | 30.05 | 5.9 | 3.55 | 2.45 | 1.65 | 28.7 | 34.885 | 100.0 | 100.0 | 100.0 | 0/68 |
| value_only_oracle ×4 | 81.8 | 16.85 | 11.55 | 2.05 | 0.8 | 66.9 | 11.019 | 98.49 | 100.0 | 68.95 | 0/68 |

Shuffle randomly permutes assignment indices. Direct trains the recipient on the answer table. Key-only oracle uses recipient answer directions. Value-only oracle uses a recipient-trained key matrix. The oracles are privileged diagnostic controls.

## Verification and alternatives

In two directions we reran the complete recipient with the transported final down-projection change installed in BF16. This requires only the finished donor delta once calibration is done. The gated version recomputes the branch at inference. Confidence intervals below derive from resampling 1,000 keys in pairs across assignments (4,000 bootstrap draws, conditional on models, calibration and fitted codebooks). They exclude training and calibration uncertainty.

| Pair | Edit | Cached | Installed | 95% interval | Both |
| --- | --- | --- | --- | --- | --- |
| Qwen → Smol | rotation | 37.75 | 37.7 | 35.1–40.3 | 26.3 |
| Qwen → Smol | protected | 41.4 | 41.45 | 38.85–44.15 | 28.5 |
| Smol → Qwen | rotation | 43.45 | 43.65 | 40.85–46.4 | 32.9 |
| Smol → Qwen | protected | 46.5 | 46.45 | 43.9–49.05 | 33.3 |

The donor embedding comparator writes directly from bare donor input embeddings using a regression fitted on the same calibration templates. It bypasses the donor transformer. The recipient embedding comparator also has the answer table and recipient answer directions. AdamW trains a final-projection delta by cross-entropy for up to 160 steps. All use the protected mapper where applicable. Gains are diagnostic sweeps, not independent validations.

| Pair | Method | ×1 | ×4 | ×16 | ×64 |
| --- | --- | --- | --- | --- | --- |
| Qwen → Smol | donor_embedding | 0.0 | 1.95 | 23.8 | 24.2 |
| Qwen → Smol | recipient_embedding | 0.05 | 23.1 | 57.7 | 58.85 |
| Qwen → Smol | transfer | 0.0 | 1.7 | 41.4 | 48.0 |
| Qwen → Smol | adam_transfer | 0.0 | 0.4 | 8.7 | 8.9 |
| Smol → Qwen | donor_embedding | 0.0 | 5.15 | 35.4 | 39.7 |
| Smol → Qwen | recipient_embedding | 0.65 | 43.15 | 55.7 | 55.9 |
| Smol → Qwen | transfer | 0.0 | 4.9 | 46.5 | 53.0 |
| Smol → Qwen | adam_transfer | 0.0 | 0.2 | 7.4 | 8.9 |

## Rejection follow-up

An exploratory inference gate uses the first percentile of similarity to each own template mean and requires a top-two logit margin above the 95th percentile on 128 unassigned agents. Unknown reports results on the other 128. This can abstain by reverting to the original model. It still evaluates the edited logits. An open gate need not change the prediction.

| Pair | Original hits | Gate open | New D | New E | Unknown open | Unknown flips | Wrong field flips | Prose flips | Sum flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen → Smol | 12.6 | 14.4 | 0.0 | 0.0 | 3.91 | 3.91 | 0.0 | 0.0 | 0.0 |
| Smol → Qwen | 9.85 | 10.65 | 0.0 | 0.0 | 3.91 | 3.91 | 0.0 | 0.0 | 0.0 |
| Qwen → Pythia | 5.1 | 8.25 | 0.0 | 0.05 | 4.3 | 3.52 | 0.0 | 0.0 | 0.0 |
| Pythia → Qwen | 9.95 | 13.8 | 0.0 | 0.0 | 7.03 | 7.03 | 0.0 | 0.0 | 0.0 |
| Smol → Pythia | 2.8 | 9.4 | 0.0 | 0.0 | 6.25 | 2.73 | 0.0 | 0.0 | 0.0 |
| Pythia → Smol | 3.8 | 8.1 | 0.0 | 0.0 | 4.69 | 4.69 | 0.0 | 0.0 | 0.0 |

## Does two-word calibration rescue repeated names?

Exploratory after observing the single-word failure. Calibration uses a new 80 × 50 grid of disjoint names in the same canonical prompt. Grid 1 repeats the original diagnostic. Grid 2 uses 40 and 25 different components with new assignments. The sparse subset has 500 pairs without reused words. Self reports the recipient reading its own memory coefficients. Direct is unrestricted recipient recall after learning the true assignments. Reversed asks how often a query with the words exchanged still selects the original entry. It is an order diagnostic, not a positive retrieval test.

| Direction | Test | Calibration | Read | Nearest | Answer | Self | Direct | Donor | Reversed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen → Smol | Grid 1 | single | 6.9 | 39.0 | 1.7 | 100.0 | 22.3 | 20.3 | — |
| Qwen → Smol | Grid 1 | pairs | 2.6 | 22.4 | 0.5 | 100.0 | 22.3 | 20.3 | — |
| Qwen → Smol | Grid 1 | ridge | 3.2 | 16.5 | 0.5 | 100.0 | 22.3 | 20.3 | — |
| Qwen → Smol | Grid 2 | single | 6.3 | 36.7 | 1.9 | 100.0 | 21.6 | 19.0 | 4.4 |
| Qwen → Smol | Grid 2 | pairs | 2.3 | 20.3 | 1.1 | 100.0 | 21.6 | 19.0 | 1.5 |
| Qwen → Smol | Grid 2 | ridge | 3.0 | 14.0 | 1.3 | 100.0 | 21.6 | 19.0 | 1.6 |
| Qwen → Smol | Unique | single | 91.4 | 65.0 | 40.8 | 100.0 | 93.0 | 94.2 | — |
| Qwen → Smol | Unique | pairs | 22.8 | 39.2 | 7.4 | 100.0 | 93.0 | 94.2 | — |
| Qwen → Smol | Unique | ridge | 31.2 | 25.8 | 10.0 | 100.0 | 93.0 | 94.2 | — |
| Smol → Qwen | Grid 1 | single | 3.7 | 38.0 | 1.3 | 100.0 | 20.3 | 22.3 | — |
| Smol → Qwen | Grid 1 | pairs | 1.1 | 22.5 | 0.8 | 100.0 | 20.3 | 22.3 | — |
| Smol → Qwen | Grid 1 | ridge | 2.1 | 31.1 | 0.9 | 100.0 | 20.3 | 22.3 | — |
| Smol → Qwen | Grid 2 | single | 3.5 | 45.7 | 1.7 | 100.0 | 19.0 | 21.6 | 2.7 |
| Smol → Qwen | Grid 2 | pairs | 0.6 | 23.2 | 1.1 | 100.0 | 19.0 | 21.6 | 0.9 |
| Smol → Qwen | Grid 2 | ridge | 1.8 | 26.6 | 1.5 | 100.0 | 19.0 | 21.6 | 1.2 |
| Smol → Qwen | Unique | single | 93.8 | 71.8 | 46.2 | 100.0 | 94.2 | 93.0 | — |
| Smol → Qwen | Unique | pairs | 19.6 | 40.0 | 6.4 | 100.0 | 94.2 | 93.0 | — |
| Smol → Qwen | Unique | ridge | 42.2 | 51.2 | 9.4 | 100.0 | 94.2 | 93.0 | — |

## Sensitivity to regularization

The donor solve penalizes squared weight change with a coefficient relative to the mean diagonal of its Gram matrix. This post-hoc sweep uses the single-word map and gain 16. We select the penalty on grid 1 separately by direction to maximize raw agent identification and apply it unchanged on grid 2. The centered diagnostic subtracts the mean across test queries and cannot be used as a single-query inference method.

| Pair | Penalty | Grid 1 read | Grid 2 read | Centered 2 | Grid 2 answer |
| --- | --- | --- | --- | --- | --- |
| Qwen → Smol | 1e-05 | 1.2 | 2.1 | 2.1 | 1.3 |
| Qwen → Smol | 0.0001 | 2.3 | 3.2 | 3.5 | 1.2 |
| Qwen → Smol | 0.001 | 6.9 | 6.3 | 7.1 | 1.9 |
| Qwen → Smol | 0.01 | 9.7 | 8.5 | 8.6 | 3.1 |
| Qwen → Smol | 0.1 | 25.4 | 22.6 | 22.2 | 1.7 |
| Qwen → Smol | 1 selected | 42.4 | 40.2 | 42.0 | 0.1 |
| Qwen → Smol | 10 | 31.2 | 31.5 | 32.5 | 0.0 |
| Smol → Qwen | 1e-05 | 0.7 | 0.9 | 1.1 | 0.8 |
| Smol → Qwen | 0.0001 | 1.4 | 1.1 | 1.7 | 0.7 |
| Smol → Qwen | 0.001 | 3.7 | 3.5 | 4.2 | 1.7 |
| Smol → Qwen | 0.01 | 6.0 | 7.5 | 8.1 | 2.6 |
| Smol → Qwen | 0.1 | 17.1 | 20.6 | 24.2 | 2.3 |
| Smol → Qwen | 1 selected | 35.7 | 36.1 | 43.1 | 0.0 |
| Smol → Qwen | 10 | 30.8 | 30.4 | 38.6 | 0.0 |

## Does rescaling recover answers?

Each row selects the gain for a fixed regularization strength on grid 1. Gains are 1, 4, 16, 64, 256, 1,024 and 4,096. The starred penalty also maximizes grid 1 answer accuracy over penalties. Grid 2 reuses the same choices. This analysis was designed after seeing the initial grid 2 failures, so it is exploratory. The score is full-vocabulary next-token accuracy. Larger gains have no preservation guarantee.

| Pair | Penalty | Gain | Grid 1 | Grid 2 |
| --- | --- | --- | --- | --- |
| Qwen → Smol | 1e-05 | 16 | 1.0 | 1.3 |
| Qwen → Smol | 0.0001 | 64 | 1.1 | 1.2 |
| Qwen → Smol | 0.001 | 64 | 1.8 | 1.6 |
| Qwen → Smol | 0.01 | 16 | 2.6 | 3.1 |
| Qwen → Smol | 0.1 ★ | 256 | 5.8 | 5.3 |
| Qwen → Smol | 1 | 256 | 5.1 | 6.1 |
| Qwen → Smol | 10 | 1024 | 3.7 | 4.8 |
| Smol → Qwen | 1e-05 | 16 | 1.0 | 0.8 |
| Smol → Qwen | 0.0001 | 4 | 1.1 | 0.7 |
| Smol → Qwen | 0.001 | 16 | 1.3 | 1.7 |
| Smol → Qwen | 0.01 | 16 | 2.3 | 2.6 |
| Smol → Qwen | 0.1 ★ | 1024 | 4.9 | 4.3 |
| Smol → Qwen | 1 | 256 | 4.8 | 4.5 |
| Smol → Qwen | 10 | 1024 | 4.3 | 3.8 |

## Full-model gate and new requests

The intervention conditionally adds the update to the BF16 branch. The location and username probes reuse 256 known agents with the field changed. The third request asks for the password using new wording. Counts below pool two assignments.

| Direction | Closed-form donor | AdamW donor | Gated recall | Location flips | Username flips | New recall |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen → Smol | 85.45 | 100.0 | 41.05 | 0.0 | 0.0 | 0.0 |
| Smol → Qwen | 73.9 | 66.05 | 46.4 | 98.83 | 98.05 | 0.39 |

## Boundaries

Shared lexical cues are enough to explain much of the address match. The grid changes both input distribution and confusability. It cannot by itself separate those effects. We have not shown transfer of conceptual knowledge, preservation on open-ended instructions, a universal map, or pretrained block interchangeability. Synthetic single-token recall is particularly vulnerable to lexical shortcuts. Final-layer cached scoring is exact for an additive update in real arithmetic, with small discrepancies from rounding. Pythia and grid results use cached scoring.

## Reproduction

Run the Modal entrypoints from this directory with the cached Hugging Face models and parent data. Run capture.py, control.py, audit.py --pilot, audit.py, verify.py, filter_check.py and grid.py in that order. The gate is a conditional inference intervention and should never be attributed to the ungated edit. The development panel has 5,000 calibration names. The three-model comparison uses 4,000. Use python3 report.py to regenerate the tables. The file eval_text.json contains the first 32 lines longer than 500 characters of Salesforce/wikitext wikitext-2-raw-v1 test, with 65 tokens per passage used.
