# Can a scaled rotation carry the whole prompt?

With SmolLM2 reading and Qwen2.5 answering, replacing ridge with a scaled rotation raised held-out fact recall from 691 to 758 of 1,024. The same rotated question elicited two different correct answers under conflicting assignments on 549 questions, up from 469 with ridge. The reverse graft also retrieved recipient-specific facts, with a smaller change from ridge.

## Primary factual comparison

Each row uses the same 1,024 questions for each interface. Exact requires the city and the correct stop. Each newly trained upper half learned 16 assignments across two countries. For the conflicting-answer rows a hit requires both trained upper halves to return their own assigned city on the identical question.

| Measure | Answerer | Intact | Ridge | Scaled rotation | Mismatched rotation |
|---|---|---:|---:|---:|---:|
| Original facts | Qwen2.5 | 990/1024 (96.7%) | 691/1024 (67.5%) | 758/1024 (74.0%) | 0/1024 (0.0%) |
| Original facts | SmolLM2 | 632/1024 (61.7%) | 360/1024 (35.2%) | 385/1024 (37.6%) | 17/1024 (1.7%) |
| Both conflicting answers | Qwen2.5 | 966/1024 (94.3%) | 469/1024 (45.8%) | 549/1024 (53.6%) | 0/1024 (0.0%) |
| Both conflicting answers | SmolLM2 | 434/1024 (42.4%) | 129/1024 (12.6%) | 143/1024 (14.0%) | 0/1024 (0.0%) |

For Qwen the paired rotation-minus-ridge difference was +6.54 percentage points on original facts (95% interval +4.00 to +9.18), and +7.81 on successful switches (+4.69 to +11.04). In reverse the differences were +2.44 (+0.10 to +4.79) and +1.37 (−0.88 to +3.61). Percentile intervals resample all 64 fitted banks 10,000 times, conditional on these checkpoints, calibration and wording. The earlier paper reported 462 Qwen ridge switches. This rerun measures both maps on the very same answerer weights and uses its 469 as the paired baseline.

For “Which city serves as the largest city in Norolia?”, the rotation graft answered **Luanda** with one Qwen and **Sofia** with the other. We checked both generated strings and their stop flags. The same reader states elicited a different learned value when only the answering weights changed.

## How much of the question is needed?

An independent rerun used the same answerers across cue conditions. The final row scores a set of four requests that mention two attributes in different orders. A keyword after a fixed instruction can still be informative in this design.

| Measure | Answerer | Intact | Ridge | Scaled rotation | Mismatched rotation |
|---|---|---:|---:|---:|---:|
| Cue audit: subject | Qwen2.5 | 102/1024 (10.0%) | 87/1024 (8.5%) | 77/1024 (7.5%) | 0/1024 (0.0%) |
| Cue audit: subject | SmolLM2 | 15/1024 (1.5%) | 5/1024 (0.5%) | 14/1024 (1.4%) | 1/1024 (0.1%) |
| Cue audit: attribute | Qwen2.5 | 424/1024 (41.4%) | 341/1024 (33.3%) | 317/1024 (31.0%) | 0/1024 (0.0%) |
| Cue audit: attribute | SmolLM2 | 221/1024 (21.6%) | 1/1024 (0.1%) | 225/1024 (22.0%) | 44/1024 (4.3%) |
| Cue audit: keywords | Qwen2.5 | 892/1024 (87.1%) | 611/1024 (59.7%) | 670/1024 (65.4%) | 0/1024 (0.0%) |
| Cue audit: keywords | SmolLM2 | 583/1024 (56.9%) | 184/1024 (18.0%) | 294/1024 (28.7%) | 43/1024 (4.2%) |
| Cue audit: heldout | Qwen2.5 | 998/1024 (97.5%) | 698/1024 (68.2%) | 756/1024 (73.8%) | 0/1024 (0.0%) |
| Cue audit: heldout | SmolLM2 | 658/1024 (64.3%) | 361/1024 (35.3%) | 377/1024 (36.8%) | 17/1024 (1.7%) |
| Cue audit: all four requests | Qwen2.5 | 330/512 (64.5%) | 93/512 (18.2%) | 159/512 (31.1%) | 0/512 (0.0%) |
| Cue audit: all four requests | SmolLM2 | 269/512 (52.5%) | 24/512 (4.7%) | 22/512 (4.3%) | 0/512 (0.0%) |

## Other experiments

The capital/language experiment uses the same 1,000 assigned facts for both training schedules. The alias task scores the most likely token on 2,400 questions across three assignments. The operator task requires the correct integer and stop on 2,632 questions from the 658 lists both readers could decode exactly. Output-trained readers learned to print the digits. State-matched readers additionally learned to reproduce their states on the decoded list. For both tasks SmolLM2 reads for both Qwen answerers.

| Measure | Answerer | Intact | Ridge | Scaled rotation | Mismatched rotation |
|---|---|---:|---:|---:|---:|
| Capital/language, 16 per fit | Qwen2.5 | 1000/1000 (100.0%) | 608/1000 (60.8%) | 659/1000 (65.9%) | 0/1000 (0.0%) |
| Capital/language, 16 per fit | SmolLM2 | 995/1000 (99.5%) | 318/1000 (31.8%) | 457/1000 (45.7%) | 302/1000 (30.2%) |
| Capital/language, 1,000 per fit | Qwen2.5 | 1000/1000 (100.0%) | 103/1000 (10.3%) | 118/1000 (11.8%) | 0/1000 (0.0%) |
| Capital/language, 1,000 per fit | SmolLM2 | 995/1000 (99.5%) | 34/1000 (3.4%) | 40/1000 (4.0%) | 32/1000 (3.2%) |

| Measure | Answerer | Ridge | Scaled rotation |
|---|---|---:|---:|
| Aliases | Qwen2.5 | 1457/2400 (60.7%) | 1384/2400 (57.7%) |
| Aliases | Qwen3 | 1690/2400 (70.4%) | 1665/2400 (69.4%) |
| Aliases reworded | Qwen2.5 | 186/2400 (7.8%) | 171/2400 (7.1%) |
| Aliases reworded | Qwen3 | 181/2400 (7.5%) | 162/2400 (6.8%) |
| Output-trained operators | Qwen2.5 | 3/2632 (0.1%) | 0/2632 (0.0%) |
| Output-trained operators | Qwen3 | 13/2632 (0.5%) | 7/2632 (0.3%) |
| State-matched operators | Qwen2.5 | 1705/2632 (64.8%) | 1902/2632 (72.3%) |
| State-matched operators | Qwen3 | 1804/2632 (68.5%) | 1572/2632 (59.7%) |
| State-matched operators reworded | Qwen2.5 | 821/2632 (31.2%) | 916/2632 (34.8%) |
| State-matched operators reworded | Qwen3 | 1358/2632 (51.6%) | 1240/2632 (47.1%) |

| Measure | Answerer | Intact | Ridge | Scaled rotation | Mismatched rotation |
|---|---|---:|---:|---:|---:|
| Passages exact | Qwen2.5 | 48/48 (100.0%) | 8/48 (16.7%) | 7/48 (14.6%) | 3/48 (6.2%) |
| Passages exact | SmolLM2 | 48/48 (100.0%) | 2/48 (4.2%) | 3/48 (6.2%) | 1/48 (2.1%) |
| Sentences | Qwen2.5 | 16/16 (100.0%) | 6/16 (37.5%) | 6/16 (37.5%) | 3/16 (18.8%) |
| Sentences | SmolLM2 | 16/16 (100.0%) | 2/16 (12.5%) | 3/16 (18.8%) | 1/16 (6.2%) |
| Paragraphs | Qwen2.5 | 16/16 (100.0%) | 2/16 (12.5%) | 1/16 (6.2%) | 0/16 (0.0%) |
| Paragraphs | SmolLM2 | 16/16 (100.0%) | 0/16 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) |
| Long passages | Qwen2.5 | 16/16 (100.0%) | 0/16 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) |
| Long passages | SmolLM2 | 16/16 (100.0%) | 0/16 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) |
| Passage tokens, true prefix | Qwen2.5 | 2118/2118 (100.0%) | 1859/2118 (87.8%) | 1727/2118 (81.5%) | 1615/2118 (76.3%) |
| Passage tokens, true prefix | SmolLM2 | 2114/2114 (100.0%) | 1683/2114 (79.6%) | 1584/2114 (74.9%) | 1520/2114 (71.9%) |

The passage experiment reused 24 texts under two title assignments. Free generation conditions on the title and generated tokens. The true-prefix test supplies the correct passage before every prediction and excludes the stop token from the denominator.

## Fitting and interpretation

We kept each native training protocol and fed each fitted upper half both mappings. Both used the original pairs of calibration states aligned by character endpoint, with test subjects excluded for the primary geography study. The original bridge uses weighted ridge. The comparison uses ordinary centering, the thin orthogonal Procrustes solution, and one scale equal to the ratio of centered target and source Frobenius norms. In row-vector notation, for the SVD of the centered cross-product XᵀY = UΣVᵀ, the bridge is T(h) = mean(Y) + s(h − mean(X))UVᵀ. The calibration means supply the translation. Reflections are allowed. One matrix acts on every token position. Calibration is separate by task and model direction. Dedicated workers recomputed the same recipe on the same calibration pairs; each conflicting pair shared the same in-memory map. [Original mapping protocol](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

SmolLM2 has width 2,048 and Qwen2.5 width 1,536. The rectangular map preserves angles and relative lengths in the retained subspace; all nonzero singular values have the same magnitude. It can discard directions when reducing width. The mismatched condition mispairs calibration subjects while keeping prose aligned and recalculates the global scale. These experiments compare the two complete fitting recipes. The change in weighting and the orthogonality constraint would need separate ablations to attribute a performance gain to either.

The narrow claim is that the scaled rotation is sufficient for recipient-specific recall on this task. Differences by direction, training-set size and operator answerer limit broader claims. Whole-prompt delivery permits a compact entity–relation lookup. The tested interfaces were task-calibrated; the tests do not establish one universal rotation across all tasks.

## Reproduction

Run the scoring script with Python 3 from any directory. It reads the saved predictions without GPU access. The CSV includes all cue conditions and task-specific counts. The paired-interval CSV gives each contrast by answerer. [Scoring script](report.py) · [Counts](scores.csv) · [Paired intervals](paired_intervals.csv)
