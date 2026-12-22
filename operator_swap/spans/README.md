# A learned operator crossed model families when we moved the return point later

**With one trained Qwen3 block followed by eleven frozen Qwen3 blocks, a SmolLM2 hybrid produced the right four digits for two conflicting rules on 509 of 512 trials. Returning immediately after the trained block scored 0/512.** The two-way handoff failed at stopping and addition, so this is a narrow result about the first four digits.

## The experiment

SmolLM2 reads the question through block 12. A frozen affine map translates every position. Qwen3 blocks 15–26 run, then a second frozen affine map returns the sequence to SmolLM2 for blocks 23–24, final normalization and vocabulary prediction. Only Qwen3 block 15 was trained in the main test. The donor’s last two blocks and vocabulary head were absent.

For the same input, one version of block 15 should turn `23 &&& 45` into `4523` and the other should produce `2345`. The example illustrates the rule. No other component changes. Both maps were calibrated on pretrained models before learning, using separate pairs with the same question format and random continuations excluding either answer. The untrained donor produced neither correct sequence on any of the 512 trials at this cut.

## What mattered?

Each cell counts trials out of 512 in which **both** answers were correct when the trained weights changed. These are two follow-up splits (256 each, 503 distinct ordered pairs) after selecting this direction on a separate pilot. Dashes indicate that the exit would discard part of the learned span.

| Donor blocks executed | SmolLM2 blocks after return | Train 1 | Train 4 | Train 8 |
|---|---:|---:|---:|---:|
| 1 | 11 | 0 | — | — |
| 4 | 8 | 0 | 0 | — |
| 8 | 4 | 18 | 93 | 60 |
| 12 | 2 | **509** | 499 | 499 |
| 13 | 1 | 510 | 479 | 461 |
| 14 | 0, head only | 512 | 512 | 509 |

A later handoff mattered more than distributing learning. The experiment changes donor depth, recipient depth and the exit transformation together. It cannot tell which of those three changes explains the gain. In particular the donor could have effectively resolved the answer before handing it back.

## Limits

- **Completion.** At the 12-block exit with one trained block, 509/512 reverse answers and 512/512 forward answers had all digits correct. Only 6 and 14 respectively also emitted the preferred immediate stop, with just 3 successes on both rules. Native Qwen3 scored 512/512 on both with that stop.
- **Preservation.** Native Qwen3 produced 192/192 correct sums under each rule. With only the input translation, it scored 0/192 and 1/192. Those scores persisted after the return. The entry map already disrupts addition.
- **Calibration.** At that same exit, adding random-continuation addition prompts to calibration gave 0/512 switches. Replacing the invented symbol with other symbols while retaining addition calibration gave 79/512. These comparisons change calibration distributions. They do not isolate symbol visibility as the sole cause. Returning one block later gave 505 and 294 respectively.
- **Direction.** Reversing donor and recipient, with one trained block and two recipient blocks remaining, yielded 0/512 switches under template calibration.
- **Interpretation.** The frozen maps alone cannot prescribe one fixed answer to the same expression. The result demonstrates that a learned change in donor weights controls the output. It does not imply that an isolated block is interchangeable, that the maps do no computation, or that the two models implement the same algorithm.

[Exchange conditions](exchange.md) · [Protocol](protocol.md) · [Pilot scores](scores.csv) · [Confirmation splits](confirm/scores.csv) · [Pooled results](confirm/pooled.csv) · [Training and swaps](confirm.py)
