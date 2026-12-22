# How the handoff experiment works

The **source** is the model that reads the question. The **recipient** is the model that learns the facts, supplies the upper blocks and decodes the answer. The direction in the tables follows the flow of the prompt. Qwen2.5-1.5B-Instruct has 28 blocks and SmolLM2-1.7B-Instruct has 24. We never train the source, embeddings, final normalization or language head.

## Two separate comparisons

- **Fixed training.** Train only the final quarter of the recipient, seven Qwen blocks or six SmolLM2 blocks. Vary the handoff from the embedding lookup to 75% depth. This measures handoff sensitivity with all learned weights present, including when the model has extra frozen recipient layers before them. Use the same native training inputs, initialization, minibatches and optimizer. Compare hashes of the trained tensors and native predictions across jobs.
- **Variable training.** For each cut, start again from the original recipient. Train every block after the cut in the native recipient, then replace its lower portion with the source and bridge at evaluation. The task can influence a different number of parameters. At 75% the two designs coincide. The final cut keeps just three recipient blocks, 25/28 vs 21/24 blocks already processed. It cannot be a fixed-quarter test without discarding trained weights.

At 0% the source supplies only token embeddings, so this is a lexical baseline. At every other cut it also supplies the running hidden states after the specified number of source blocks. The recipient always receives every token position. Positions are numbered from the beginning of the input. No recipient activation is supplied at test time in the hybrid. No inverse transform is needed.

## Data and fitting

Use 1,000 shared, single-token space-prefixed strings sampled from the two vocabularies, excluding the old test words. Reuse the original pool of 100 single-token passwords. The labels are balanced, assigning each answer to ten keys. For each of seeds 694113 and 824091, the second codebook shifts all assignments by 41 modulo 100. Thus there are two independent randomizations, each with a contradictory counterpart. The 4,000 evaluations reuse 1,000 keys. All settings use identical questions and assignments. The main prompt is “The password for {} is”. The alternate prompt is “The password assigned to agent {} is”. No examples use the alternate wording in training.

For each handoff separately, obtain source and recipient hidden vectors at matching token endpoints before generating assignments. Fit one affine map on 4,000 other keys in the main scaffold with no answers plus filtered WikiText prefixes. The same map serves all positions and all assignments. Row weights in the regression objective are inverse squared recipient norms. Regularize the centered source Gram matrix with 0.0001 times its mean diagonal. No gradient updates to the bridge. Controls use the same estimator on mismatched calibration names with prose intact, prose alone, or the alternate scaffold “The story about {} was” with prose. This compares separately calibrated bridges, so it does not test a universal transform across depths.

Train on the original recipient's native inputs, 20 epochs of 8 batches of 125, AdamW learning rate 0.00003, weight decay .01 and gradient norm cap 1.0. Score the final step only. Top-1 covers the entire vocabulary. Correct under both assignments requires the same key to produce its two different correct answers with two different trained suffixes. The opposite-assignment score checks responses against the other assignment's gold labels. Language probes use 32 WikiText-2 test windows at aligned next-token boundaries within the first 64 positions and report natural-log loss per token. Different recipient tokenizers make comparisons within direction preferable. These limited probes cannot establish general preservation.

## Reproduction

From this directory use `uvx --python 3.12 modal run study.py` with the project’s existing volume and `python3 analyze.py`. Each result JSON stores the checkpoint identifiers, calibration digests, gold token IDs and individual predictions. Direction 1 puts Qwen on top and −1 puts SmolLM2 on top. Depth indices 0 to 3 mark quarters, index 4 leaves three blocks. The plan was written locally before the study. It is not a formal preregistration.

## Exploratory check of the quarter-depth failure

After seeing low recall from SmolLM2 into Qwen at 25%, repeat the fixed-training study at that depth on the first assignment pair. Refit the same weighted map using double precision, and try two other relative regularizers, 1e−6 and 1e−2. Also leave out prose and fit on the 4,000 calibration prompts alone. All variants still use a single affine handoff. This check diagnoses calibration dependence and is excluded from the primary table. Run `uvx --python 3.12 modal run sensitivity.py` and `python3 verify.py` to check it. To regenerate the tables and plot use `uv run --with numpy --with matplotlib python summarize.py`.
