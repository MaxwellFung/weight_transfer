# Swapping one operator block

## Design

For each depth, start each checkpoint from its original pretrained weights. Freeze the embedding lookup, all other blocks, final normalization and vocabulary head. Train that block including attention, MLP and its internal normalizations. Replace it entirely at test time. Since no other weights were updated, reverting to the original block exactly recovers the native untrained model. Installing a donor is also equivalent to starting from this original recipient and replacing its corresponding block.

- Qwen2.5-1.5B-Instruct and Qwen3-1.7B-Base have 28 blocks. SmolLM2-1.7B-Instruct has 24. Test one-based blocks 14/12, 21/18 and 25/22. The related-checkpoint control pairs Qwen2.5-1.5B-Instruct with Qwen2.5-1.5B base. [Revisions](../relations/sweep/models.json)
- The invented operator reverses the order of the two numbers and joins them. For example, 23 &&& 45 gives 4523. A conflicting version joins in original order to give 2345. Both use exactly the same text prompt. Each model sees 512 solved examples per rule, with different pairs for the two models. Test 256 unseen pairs shared by all runs. No pair appears in the reverse order in another split. Both operands have two digits, are unequal and can recur individually.
- Train on the answer and stop token for 128 steps of fused AdamW with 32 examples per step, learning rate 0.00015, no weight decay, gradient clipping at 1 and seed 13117. Use FP32 trainable weights with BF16 autocast and BF16 evaluation. No task-specific tuning after insertion.
- For the replay variant, add an equal-weight loss on 32 addition examples each step. Reuse 512 sums with three-digit answers. Evaluate addition separately on 96 held-out sums, also with three-digit answers. This is a narrow control for response interference.
- Score every answer position with unrestricted vocabulary argmax along the correct prefix. All positions matching is equivalent to greedy generation matching that prefix. Report four digits and four digits plus immediate stop separately. A first-token match alone never counts as a correct answer. Addition uses three digits.

## Four interfaces

The donor runs its own attention and MLP with its own rotary embeddings. All transformations are fitted on frozen models **before** operator training. Match token endpoints on 512 prose excerpts plus 1,024 unanswered arithmetic questions with ordinary symbols. The scaffold is familiar. The invented symbol and solved examples are excluded. The native forward pass never sees recipient representations from the trained block after removal.

1. **Raw.** Direct block replacement when hidden dimensions agree (2,048 for Qwen3 and SmolLM2, 1,536 for Qwen2.5 base and instruct). For unequal widths, zero-pad or truncate at the boundaries, preserving the recipient residual path.
2. **Rotation.** Center the states, fit a scaled orthogonal or semi-orthogonal input transformation, apply its scaled transpose to the donor block’s residual change, and add that change to the recipient input.
3. **Ridge.** Fit separate affine maps for incoming states and for the residual change. Add the mapped change to the recipient input.
4. **Full.** Fit affine maps on block inputs and full block outputs, replacing the whole stream. Both ridge variants regularize with 0.0001 times the mean diagonal of the centered source Gram matrix.

Test each interface with the donor’s original block, its reverse-order block and its forward-order block. The controls test whether the installed block actually determines which rule the recipient executes. No edits to other layers are retained. Most comparisons use one split. The midpoint replay comparison for Qwen2.5 base/instruct and Qwen3/SmolLM2 also uses two new random splits (13342 and 13865), each with its own shuffled training and evaluation data. They can overlap across seeds. Shared test cases, a fixed scaffold and one narrow preservation probe limit generalization.

The extended replay runs compare block 14 of one Qwen2.5-1.5B checkpoint with block 21 of the other, and similarly 14/18 and 21/12 for Qwen3/SmolLM2. They also test Qwen2.5-1.5B-Instruct against Qwen2.5-0.5B-Instruct and Qwen3 at midpoint. Raw width mismatch uses truncation/padding here too. The raw replacement at matching widths runs the donor block with its own rotary convention, and changes no recipient parameters outside the block.

## Reproduction

Run `uvx --python 3.12 modal run swap.py`, then repeat with `--control`, `--replay`, `--extended` and `--confirm` using the cached Modal volume. Run `python3 analyze.py` to check splits and build [scores.csv](scores.csv). Counts use denominators of 256 for operators and 96 for addition. Each raw JSON stores the splits and exact hit indices.
