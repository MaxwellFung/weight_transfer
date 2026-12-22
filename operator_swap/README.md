# Can two models exchange a block that learned the same operator?

**A direct swap worked between Qwen2.5-1.5B Base and Instruct at matching depths. It failed between Qwen and SmolLM2 even when both models had mastered the rule.** The positive result concerns closely related checkpoints. It gives no evidence for shared computational structure across independently pretrained families.

For each model we trained exactly one block on 512 solved examples, using disjoint training pairs. The invented rule joins the right operand before the left, so 23 &&& 45 gives 4523. We replaced the recipient's entire trained block and tested 256 unseen pairs per split. Restoring its original block removed the acquired rule. Because only that block changed, a donor swap also teaches the untouched recipient.

## Two confirmation splits at midpoint

Scores count correct answer digits across two splits with addition practice. Test examples can recur across splits. The donor and recipient each achieved 512/512 with their own trained block in every row.

| Donor → recipient | Donor block → recipient site | Direct swap | Original donor block | Opposite rule block scored on target | Addition after swap |
|---|---|---:|---:|---:|---:|
| Qwen2.5 Base → Instruct | 14 → 14 | 512/512 | 0/512 | 0/512 | 191/192 |
| Qwen2.5 Instruct → Base | 14 → 14 | 512/512 | 0/512 | 0/512 | 192/192 |
| Qwen3 → SmolLM2 | 14 → 12 | 0/512 | 0/512 | 0/512 | 1/192 |
| SmolLM2 → Qwen3 | 12 → 14 | 0/512 | 0/512 | 0/512 | 0/192 |

With the opposite donor rule (23 &&& 45 would give 2345), the related recipients scored 512/512 and 511/512 on that rule. No transformation was used. The cross-family failure also damaged addition in the raw swaps, so it cannot identify whether the underlying computation differed or the block interfaces were incompatible.

**Stopping check.** The original strict metric requires exactly the tokenizer’s preferred stop. On Base → Instruct it gave 0/512 despite all correct digits. Both confirmation splits recorded the next token. All 512 outputs ended in 151643, which [Qwen Instruct accepts alongside 151645](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/generation_config.json). Both directions therefore reached 512/512 under the accepted-stop check. This is a secondary greedy scoring check without sampling or logits processors. [Stop counts](stops.csv)

## Boundaries

- Without addition practice, the related midpoint swaps scored 256/256 on the rule but 0/96 on sums. With practice they scored 256/256 and 96/96 in both directions on the original split. Preservation evidence is limited to this practiced task.
- Swapping between blocks 14 and 21 of those same related checkpoints yielded 0–12/256 correct digit sequences across four directions. Matching the slot mattered.
- Neither Qwen2.5 size transfer nor Qwen2.5–Qwen3 transfer produced a correct four-digit target. The Qwen–SmolLM2 result held for all tested depths and interfaces, including a scaled rotation, residual ridge and full output ridge. These tests cannot exclude other ways of aligning the blocks.

[Full tables](tables.md) · [Protocol](protocol.md) · [Scores](scores.csv) · [Experiment](swap.py) · [Analysis](analyze.py)
