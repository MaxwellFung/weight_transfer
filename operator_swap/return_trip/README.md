# Can the recipient read a transplanted block’s output?

**The return translation failed even when the operator block received perfect native inputs.** With question-specific calibration on the frozen checkpoints, the incoming translation supported correct four-digit answers on 2,843/3,072 trials. The outgoing translation supported 0/3,072. A map fitted after both models learned the operator repaired many examples, but also produced correct answers with the original untrained donor block.

## Isolating the two boundaries

Let A be the recipient and B supply the single trained block. The arrows each use a separately fitted affine map. Every token position crosses the boundary.

- **Input only.** A’s prefix → B’s trained block and B’s suffix.
- **Output only.** B’s native prefix and trained block → A’s suffix.
- **Both.** A’s prefix → B’s trained block → A’s suffix.

The translator at the exit is fitted on states **after** the block. Inverting the entry map would translate states at a different depth. The two maps need not be inverses.

| Calibration | Input only | Output only | Both |
|---|---:|---:|---:|
| Original unweighted ridge, prose and arithmetic | 13 | 23 | 0 |
| Weighted ridge, same prose and arithmetic | 161 | 12 | 2 |
| Weighted ridge, operator prompts with random continuations | 2,843 | 0 | 0 |
| Same input map, output refitted after both models learned the rule | 2,843 | 2,985 | 1,488 |
| Same post-training maps, untrained donor block | — | 1,163 | 399 |

Counts require all four digits correct out of 3,072. The native donor scored 3,070. The corresponding input-only, output-only and two-way counts under the strict tokenizer-specific stop requirement were 1,756, 0 and 0 for frozen operator-template calibration, and 1,756, 2,036 and 1,016 after refitting. The latter two-way pipeline also got only 2/1,152 three-digit sums right. It does not preserve general arithmetic.

## Scope and procedure

The [single-block training protocol](../protocol.md) is unchanged, including addition practice. We used Qwen2.5-1.5B-Instruct and Qwen3-1.7B-Base each paired with SmolLM2-1.7B-Instruct, both directions. Blocks 14 and 12 were tested on two splits, blocks 21 and 18 on one. Each of the 12 directional runs evaluated 256 pairs. Model pairs and depths share test sets. These are repeated evaluations, not 3,072 distinct problems.

For template calibration we used 576 additional operand pairs, each followed by three random four-digit continuations that excluded both concatenation orders. They were disjoint from the operator train and test pairs. These strings expose the operator symbol and output format. No correct answer was supplied. The post-training diagnostic uses the same strings but **both** sides have learned the target rule. The fitted map therefore has indirect access to the desired computation. Identical starting prompts do not guarantee that translated activations occupy the distribution seen when calibrating the return map.

[Scores](scores.csv) · [Probe code](probe.py) · [Analysis](analyze.py)

## Do the two one-way successes compose?

With the template input map and the post-training return map, 2,757 requests passed the two individual handoffs when scored separately. Only 1,363 of those passed when the maps were connected (49.4%). For example, at midpoint with the Qwen3 block and SmolLM2 surrounding layers, the separate tests passed 256/256 and 243/256 on seed 13117, but their combination passed 0/256. The donor suffix being able to read its block’s answer does not guarantee the translated input produced the same hidden state the return map expects. [Per-run results](composition.csv)

## Does the computation follow the donor or the return map?

Fit an alternative return map on copies of the two models taught forward concatenation (23 &&& 45 gives 2345) before training the reverse-order versions (4523). Use the same calibration strings. Cross each map with each block. Give the donor its own native input to isolate the output boundary. The suffix beyond the replaced block is unchanged. The two answers always differ. Entries count four-digit matches out of 3,072, with other predictions omitted.

| Donor learned | Map calibrated on | Reverse outputs | Forward outputs |
|---|---|---:|---:|
| Reverse | Reverse | 2,985 | 1 |
| Reverse | Forward | 22 | 2,343 |
| Forward | Reverse | 2,083 | 50 |
| Forward | Forward | 0 | 3,001 |

When the two disagreed, outputs much more often followed the return calibration. This shows that fitting to trained states can impose the rule. It does not establish that the map computes the whole operation in isolation. In the full two-way test with a reverse donor, the forward map yielded zero reverse answers and 1,147 forward answers.

[Crossed controls](cross/scores.csv) · [Control implementation](cross.py)

From this directory run `uvx --python 3.12 modal run probe.py` and then `uvx --python 3.12 modal run cross.py` to generate any missing runs. Analyze using `python3 analyze.py`, `python3 analyze.py cross`, `python3 composition.py` and `python3 factorial.py`. The second analysis checks agreement of native and same-rule two-way predictions between runs.
