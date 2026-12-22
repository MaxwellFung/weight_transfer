# Two language models can give the same answer and differ in whether another model can use it

**A reader can solve its own task and still be unusable by a second model.** We taught SmolLM2 to decode lists of numbers. We separately taught Qwen to apply four invented operators to ordinary numbers. Before either training run, we fitted one affine map from SmolLM2's midpoint to Qwen's midpoint. Training the reader to reproduce its own internal states for decoded inputs made its work usable across that fixed connection.

## The strongest test

We compared two readers on three fresh codes. One learned to print the decoded digits. The other learned to print them and match the internal states of a frozen copy reading the decoded list. Neither saw Qwen's states during training. The hybrid got the same list prefix as the standalone reader, followed by the operator. Its causal structure prevents the operator from affecting the earlier list states.

| Test | Output training alone | Add internal state matching |
|---|---:|---:|
| Reader prints the exact decoded list and stops | 86.07% | 99.48% |
| Hybrid with Qwen2.5, all questions | 0.13% | 65.10% |
| Hybrid with Qwen3, all questions | 0.46% | 69.04% |
| Qwen2.5, only lists both readers solved | 3/2,632 (0.11%) | **1,705/2,632 (64.78%)** |
| Qwen3, only lists both readers solved | 13/2,632 (0.49%) | **1,804/2,632 (68.54%)** |

The two readers gave the same correct standalone response on 658 of 768 lists. We tested four symbols for each of those lists and required every digit and the stop token. This subset analysis was exploratory. The gain over all questions was also large in each of six runs. See [paired differences](objective.csv). This establishes a difference between learning to give an answer and learning to represent it in a way another model can use. It leaves open whether simpler supervision would suffice.

## Independent combinations

In a separate experiment using the original prompt format, we fitted one affine map between two pretrained language models. We then trained three readers and three answerers separately. Every combination solved over 90% of the coded arithmetic and string tasks in the original format. The same map worked for all nine combinations. A simple probe could also read the intermediate digits almost perfectly.

![Independent combinations, token interventions, and map calibration](composition.png)

## 1. Can the two halves perform a task neither was taught?

SmolLM2 learned to read two number codes from neutral lists. Qwen3 learned what four invented symbols meant from worked examples with ordinary numbers. The map was fixed before we assigned either code or the symbol meanings. We trained the reader to reproduce its own hidden states for the decoded list. This is explicit supervision of the intermediate computation.

In one [held-out example](cross/0_0.json), changing Red to Blue changed the correct answer to the same printed expression. The reader saw the color and coded operands. The answerer had learned to interleave digits for this symbol.

| Input | Numbers implied by the code | Expected | Hybrid output |
|---|---|---:|---:|
| Red, 37 &&& 75 | 85 and 56 | 8556 | 8556 |
| Blue, 37 &&& 75 | 59 and 92 | 5992 | 5992 |

The intermediate numbers are shown for the reader of this report. The hybrid never prints them. At every generation step, the first half of SmolLM2 passes all token states through the map to the upper half of Qwen3.

### Swapping partners

| SmolLM2 reader | Qwen3 rule set 1 | Rule set 2 | Rule set 3 |
|---|---:|---:|---:|
| Codebook 1 | 98.7% | 90.5% | 96.3% |
| Codebook 2 | 97.4% | 91.1% | 93.2% |
| Codebook 3 | 95.6% | 91.9% | 95.2% |

Each cell uses 128 held-out pairs, two colors and four symbols. We checked that the weights of each module were identical across its three partners. These nine combinations share inputs and trained modules. They are dependent observations.

| Test across all nine combinations | Original question | One rewording |
|---|---:|---:|
| Intact Qwen3 supplied the decoded inputs | 99.6% | 74.7% |
| Decode the reader states to text, run intact Qwen3 | **99.4%** | 74.6% |
| Direct midpoint handoff | **94.4%** | **81.8%** |
| Change the color, score against the old answer | 1.8% | 1.7% |
| Change the symbol, score against the old answer | 0.02% | 2.5% |

The direct handoff produced 8,703/9,216 exact strings including the stop token. Requiring all eight answers for a pair reduced success to 719/1,152 (62.4%). A simple cosine probe at the four known digit positions recovered the entire intermediate string on 99.9% of trials. Passing those digits through the intact answerer was more accurate on the original wording. Three of nine combinations explain the mean advantage on the rewording. There is no general advantage over communicating via text here.

## 2. Does each model contribute something necessary?

We trained three additional assignments in each direction. Restoring either partner's original weights destroyed most performance. The answerer alone could solve nearly every problem if we supplied the decoded inputs.

| Reader → answerer | Exact | Range over runs | Restore reader | Restore answerer | Intact, decoded inputs | Reworded hybrid |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 → Qwen2.5 | 90.1% | 85.3–94.5% | 1.0% | 0.0% | 98.0% | 71.7% |
| SmolLM2 → Qwen3 | 87.8% | 76.6–99.1% | 0.9% | 0.07% | 98.5% | 78.0% |
| Qwen2.5 → SmolLM2 | 85.6% | 72.1–93.2% | 0.9% | 0.0% | 98.2% | 72.6% |
| Qwen3 → SmolLM2 | 38.3% | 23.9–50.4% | 0.9% | 0.0% | 98.2% | 33.6% |

Every original-format run beat the restored-reader control. The lowest pointwise 95% lower bound across the twelve paired comparisons was +21.6 percentage points, conditional on the trained weights. Each direction has only three training assignments. For Qwen3 → SmolLM2, addition scored 92.7% and reversed concatenation 7.2%. Aggregate success can conceal the loss of a whole rule.

### Which positions carry the code?

We inserted selected states from the trained reader into the original reader's sequence before applying the same map.

| Reader → answerer | All positions | Four operand digits only | Everything except operand digits | Last prompt token only |
|---|---:|---:|---:|---:|
| SmolLM2 → Qwen2.5 | 90.1% | 63.3% | 1.1% | 1.1% |
| SmolLM2 → Qwen3 | 87.8% | 58.5% | 0.9% | 0.9% |
| Qwen2.5 → SmolLM2 | 85.6% | 66.3% | 0.8% | 0.9% |
| Qwen3 → SmolLM2 | 38.3% | **61.9%** | 0.8% | 0.9% |

The operand states carried most of the useful change. Other positions helped in three directions and interfered in the fourth. Replacing only the operands in the weakest direction restored part of the missing performance. This is a causal result about the handoff locations in these tasks. It does not localize the weights storing a skill.

## 3. What did calibration contribute?

The map learned from aligned text before the skills were assigned. Giving it the right **format** mattered greatly even though the calibration continuations were random.

| Calibration data or control | SmolLM2 → Qwen2.5 | SmolLM2 → Qwen3 |
|---|---:|---:|
| 1,024 matched prompts with random continuations | 90.1% | 87.8% |
| 128 matched prompts with random continuations | 77.1% | 79.8% |
| Matched prompts ending before the digits | 47.2% | 46.9% |
| Same symbols in another question format | 23.2% | 48.8% |
| Replace all symbols with ordinary arithmetic signs | 17.0% | 19.2% |
| Symbols in unrelated sentences | 0.0% | 6.2% |
| Prose alone | 0.0% | 0.13% |
| Static input embeddings in place of reader states | 0.39% | 0.62% |
| Mismatched calibration rows | 0.0% | 0.07% |

Freezing before training excludes the assignment itself from the map. It leaves ample room for the map to learn token and position correspondences. The text baseline shows how much of the result such correspondences can explain.

## 4. Can the reader resolve an alias and the answerer supply a fact?

Each team uses the same 100 aliases for different people. SmolLM2 learned the aliases in neutral sentences without country facts. Qwen learned birth, residence, first work and most recent study countries under the real identifiers. All four answers for a person were distinct. The map saw unrelated identifiers. Each column aggregates 2,400 questions across three assignments.

| Test | SmolLM2 → Qwen2.5 | SmolLM2 → Qwen3 |
|---|---:|---:|
| Intact Qwen with real identifiers | 100% | 100% |
| Untrained reader supplied real identifiers through the map | 66.7% | 74.5% |
| Trained reader supplied aliases | **60.7%** | **70.4%** |
| Untrained reader supplied aliases | 2.9% | 3.0% |
| Score against another relation for that person | 3.7% | 3.3% |
| Score against the other team's person | 3.0% | 3.5% |
| Calibrate only on prose | 24.4% | 3.6% |
| Reworded hybrid | 7.8% | 7.5% |
| Reworded intact Qwen with real identifiers | 25.3% | 17.5% |

The result requires both resolving the alias and selecting a relation. The answering model itself struggles with rewording. The handoff incurs a further loss.

## 5. Can one map support several tasks?

This separate experiment reused a map fitted to a mixture of formats for three independent copies of each recipient. Neither partner had a code to decode. Each direction used one assignment. Passage recall requires every token and correct stopping.

| Reader → answerer | Assorted facts / 1,000 | Four operators / 1,024 | Exact passages / 24 |
|---|---:|---:|---:|
| SmolLM2 → Qwen2.5 | 589 | 624 | 1 |
| SmolLM2 → Qwen3 | 519 | 986 | 7 |
| Qwen2.5 → SmolLM2 | 325 | 914 | 1 |
| Qwen3 → SmolLM2 | 122 | 323 | 0 |

The best direction for operators and passages used SmolLM2 → Qwen3. For that direction, a randomized reader got 52 facts, 110 operators and zero passages. A static embedding map got 161 facts, one operator and zero passages. In the reverse direction static embeddings beat the contextual reader on facts (138 versus 122). All intact models recited 24/24. A single map can be reused, with substantial losses depending on the task.

## 6. What makes a reader usable by another model?

Training the reader to print the decoded numbers was insufficient. The useful change came from also asking it to match its own hidden states on the decoded input. The answering model, map, examples, initial weights and minibatches stayed fixed within each comparison. Only the reader objective varied. We ran this comparison for SmolLM2 → Qwen3 on three assignments.

| Reader objective | Print all four digits on its own | Hybrid, exact | Hybrid, reworded |
|---|---:|---:|---:|
| Output cross entropy | 83.6% | 0.9% | 1.1% |
| Match internal states alone | 0.0% | 88.9% | 75.7% |
| Output loss + 10 × state loss | **99.0%** | **90.1%** | **76.9%** |
| Output loss + 100 × state loss | 96.0% | 89.3% | 74.8% |

On one assignment, the output-only reader printed all 256 lists correctly, yet only 15/1,024 hybrid answers were correct. The combined objective gave 254/256 and 952/1,024. The state-only reader was never instructed to print decoded lists. Its zero measures a failure to produce the requested four-digit sequence, not the absence of a usable internal representation. State matching gives explicit intermediate supervision and requires clean inputs.

## 7. How well does the handoff survive different wording?

Each row averages three assignments. Native models receive decoded numbers. The original format and the first rewording repeat the primary tests. The remaining eight prompts stress the same fits without retraining. All prompts start with the color. The exact strings are in [confirm.py](confirm.py).

| Question format | SmolLM2 → Qwen2.5 | Native Qwen2.5 | SmolLM2 → Qwen3 | Native Qwen3 |
|---|---:|---:|---:|---:|
| Original | 90.1 | 98.0 | 87.8 | 98.5 |
| What is …? Give the integer. | 71.7 | 76.4 | 78.0 | 68.6 |
| Calculate | 60.5 | 60.0 | 89.6 | 84.3 |
| Solve | 52.0 | 52.2 | 86.0 | 88.1 |
| Find the result of | 60.3 | 69.7 | 62.4 | 85.4 |
| Compute | 61.2 | 75.3 | 86.2 | 83.7 |
| Expression followed by equals sign | 19.8 | 8.3 | 50.7 | 10.5 |
| Please tell me the value … | 49.2 | 87.9 | 46.8 | 78.5 |
| Change Answer to Result | 82.4 | 97.2 | 85.8 | 98.6 |
| Find the answer, expression on next line | 0.3 | 30.0 | 0.8 | 65.4 |
| **Mean over nine changes, %** | **50.8** | **61.9** | **65.1** | **73.7** |

The two hybrids occasionally improved on the intact answerer. The last prompt shows a failure specific to the handoff. The change combined wording, order and line breaks, so this test cannot attribute the loss to any one feature.

## 8. Does model size or family matter?

We extended the original coded-operator study to three further pairings. Each used three assignments with the same code and rule seeds as the original four directions. We scored exact strings via prefix-by-prefix generation.

| Reader → answerer | Hybrid | Range | Intact with decoded inputs | Handoff with decoded inputs |
|---|---:|---:|---:|---:|
| SmolLM2 → Qwen2.5-0.5B | 83.1% | 69.5–90.2% | 94.2% | 91.8% |
| SmolLM2 → Qwen2.5-3B | **96.8%** | 92.7–99.4% | 99.0% | 98.8% |
| Pythia-410M → Qwen3 | 27.0% | 15.4–42.6% | 98.5% | 63.4% |

A larger Qwen2.5 answerer improved performance in this small series. The Pythia reader required splitting digits before tokenization, and already had trouble handing off ordinary numbers. These experiments cannot separate architecture, pretraining, tokenizer and size effects.


## What this adds and what it leaves open

[Prior model stitching work](https://arxiv.org/abs/2506.06609) already showed that affine maps can carry features between language models. [When Skills Fail to Compose](https://arxiv.org/abs/2611.34398) studied the gap between standalone performance and composition for soft prompts. [AI Mindmeld](https://arxiv.org/abs/2610.30215) studied communication through trained connectors. The distinctive experiment here freezes a cross-family connector before assigning either task, varies the reader's own training loss, and tests identical successful intermediate answers under identical prefixes. The comparison concerns learned representations. It does not establish equivalent weights, universal semantics, or a performance advantage over text.

The strongest result is controlled, synthetic and based on one reader family in the matched-prefix test. The bridge has access to the prompt format, both training procedures receive explicit supervision, and individual digits and identifiers recur. A reviewer could reasonably ask for replication with a more natural intermediate computation or an alternative loss with equally informative intermediate labels. No claim of priority or guaranteed acceptance follows from these experiments.

[Protocol and reproduction](METHOD.md) · [Means and ranges](means.csv) · [Run-level results](scores.csv) · [Paired intervals](paired.csv) · [Training objective comparisons](objective.csv)
