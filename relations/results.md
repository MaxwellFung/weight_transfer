# Can the second half retrieve different facts about the same agent?

SmolLM2 and Qwen exchanged the entire lower half of the computation. Only the final quarter of the answering model learned the fictional profiles. For each direction and panel one affine map was fixed before any facts were assigned. Each condition includes 250 identifiers × 4 questions × 4 assignments. These are repeated observations on 250 identifiers. [Protocol](method.md) · [Full scores](scores.csv) · [Code](study.py)

## Does the question select the right country?

For the same agent, asking about birth, home, work or study requires four distinct answers from a common 50-country pool. The shuffled score keeps predictions and each agent's four countries unchanged while randomizing which country answers which question. The interval resamples identifiers and describes the advantage in percentage points.

| Reads → answers | Wording | Correct % | Shuffled % | Advantage, pp | 95% interval | Permutation p |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2 → Qwen | original | 44.45 | 14.34 | 30.11 | 28.04 to 32.19 | 0.0001 |
| SmolLM2 → Qwen | alternate | 6.33 | 5.21 | 1.11 | 0.55 to 1.70 | 0.0001 |
| Qwen → SmolLM2 | original | 26.77 | 8.93 | 17.84 | 16.11 to 19.67 | 0.0001 |
| Qwen → SmolLM2 | alternate | 1.27 | 1.30 | -0.03 | -0.26 to 0.22 | 0.6310 |

The strongest evidence is that the receiving model can select among different learned answers under familiar prompts. Each relation has a unique wording in training, so the result can also arise from matching familiar text patterns. Novel wording sharply reduces performance even in the native models.

### Example with two conflicting versions

SmolLM2 read the question and Qwen completed it. This is a selected success for fictional Agent Disk. The identical bridge handled both versions, each with a separately trained Qwen suffix.

| Prompt | Assignment A | Assignment B |
|---|---|---|
| Agent Disk was born in | Cuba | Israel |
| Agent Disk now lives in | Israel | Brazil |
| Agent Disk first worked in | Brazil | Colombia |
| Agent Disk last studied in | Colombia | Cuba |

## Four country relations

All figures are percentages. All four requires correct answers to all four questions about one agent in one run. Both requires the right answer to the same question under two conflicting assignments.

| Answering model | Condition | Exact | All four | Both | Reworded | Birth | Home | Work | Study |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | native | 100.00 | 100.00 | 100.00 | 12.88 | 100.00 | 100.00 | 100.00 | 100.00 |
| Qwen | matched | 44.45 | 6.50 | 25.40 | 6.33 | 50.50 | 44.30 | 51.50 | 31.50 |
| Qwen | wrong | 12.72 | 0.00 | 2.75 | 4.35 | 15.60 | 12.90 | 14.40 | 8.00 |
| Qwen | story | 17.88 | 0.20 | 4.50 | 7.17 | 20.40 | 18.70 | 19.30 | 13.10 |
| Qwen | prose | 6.33 | 0.00 | 0.50 | 2.95 | 7.10 | 7.40 | 5.50 | 5.30 |
| SmolLM2 | native | 100.00 | 100.00 | 100.00 | 2.55 | 100.00 | 100.00 | 100.00 | 100.00 |
| SmolLM2 | matched | 26.77 | 1.60 | 11.00 | 1.27 | 34.00 | 30.00 | 20.80 | 22.30 |
| SmolLM2 | wrong | 9.10 | 0.00 | 1.50 | 0.00 | 12.00 | 10.00 | 8.20 | 6.20 |
| SmolLM2 | story | 2.23 | 0.00 | 0.00 | 2.60 | 1.90 | 2.80 | 2.20 | 2.00 |
| SmolLM2 | prose | 2.35 | 0.00 | 0.00 | 2.38 | 2.70 | 2.40 | 2.40 | 1.90 |

## Four different answer types

All figures are percentages. All four requires correct answers to all four questions about one agent in one run. Both requires the right answer to the same question under two conflicting assignments.

| Answering model | Condition | Exact | All four | Both | Reworded | Color | Animal | Job | City |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | native | 100.00 | 100.00 | 100.00 | 22.18 | 100.00 | 100.00 | 100.00 | 100.00 |
| Qwen | matched | 63.10 | 23.60 | 46.50 | 10.20 | 62.70 | 65.20 | 67.00 | 57.50 |
| Qwen | wrong | 24.12 | 1.40 | 9.15 | 7.33 | 24.00 | 27.00 | 24.40 | 21.10 |
| Qwen | story | 31.38 | 2.10 | 13.95 | 11.53 | 30.10 | 31.60 | 36.10 | 27.70 |
| Qwen | prose | 13.12 | 0.30 | 2.40 | 5.20 | 15.20 | 13.00 | 14.70 | 9.60 |
| SmolLM2 | native | 100.00 | 100.00 | 100.00 | 4.85 | 100.00 | 100.00 | 100.00 | 100.00 |
| SmolLM2 | matched | 35.75 | 3.60 | 18.75 | 0.05 | 44.10 | 36.60 | 33.90 | 28.40 |
| SmolLM2 | wrong | 16.62 | 0.20 | 4.70 | 1.07 | 19.40 | 18.70 | 14.30 | 14.10 |
| SmolLM2 | story | 2.50 | 0.00 | 0.10 | 4.20 | 2.00 | 2.60 | 1.90 | 3.50 |
| SmolLM2 | prose | 2.02 | 0.00 | 0.20 | 3.20 | 0.00 | 1.20 | 3.80 | 3.10 |

Native uses the answering model end to end. Matched uses the main hybrid. Wrong mispairs names in calibration. Story uses an unrelated template plus prose, and prose uses prose alone. The mixed panel is easier to disambiguate because each question has a separate answer vocabulary. Neither panel tests previously unseen factual content in the answering model.

