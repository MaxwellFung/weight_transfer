# Protocol and reproduction

## What the two models see

Let A be the reader and B the answerer. At inference the first half of A consumes the entire prefix. We map each token state with the same affine transformation and pass this sequence directly into the upper half of B, including B's normalization and prediction head. The hybrid has no access to B's lower half, A's upper half, an explicit intermediate answer or a lookup table. At the next step the generated text is part of A's prefix. B uses the positions of A's tokens.

The main readers and answerers are SmolLM2-1.7B-Instruct, Qwen2.5-1.5B-Instruct and Qwen3-1.7B-Base. The cut after floor(number of blocks / 2) is fixed throughout. See [checkpoint revisions](../relations/sweep/models.json). Calibration uses pairs of native midpoint states whose token ends have matching character offsets. For each pair, the weight in least squares is proportional to the inverse squared norm of B's state. We subtract weighted means, solve ridge regression in float32 with penalty 0.0001 times the mean diagonal of the weighted input Gram matrix and restore the intercept. The maps can have millions of coefficients. This tests compatibility after supervised alignment of parallel text.

## Main experiment

1. Calibrate on 512 unordered two-digit pairs, each under Red and Blue. The input looks like `Red: Evaluate 23 &&& 45. Return only the integer result.` followed by a newline, `Answer:`, another newline and four random digits. Neither a valid rule nor correct solutions are required. The symbols, colors, digits and prompt format are visible. The random continuations give the map examples of positions used for generation. All functional assignments are made after calibration. We check the map hashes after training and across runs.
2. Draw a permutation of digits 1–9 for Red. Rotate that permutation by four places for Blue. Each two-digit operand is translated one digit at a time. Independently assign the four symbols to right-before-left concatenation, alternating digits starting on the left, sum and absolute difference. The rule assignment is fixed within a run. The same symbol can mean different things in different runs.
3. A sees 1,024 list sentences with two numbers and random trailing digits. An example starts with `Red: List 23 and 45.` A frozen copy of A reads the clean version. Train only the first three blocks of A to match its own clean midpoint states. The loss is squared distance divided by squared target norm per position, weighted fivefold where tokens differ, averaged over the padded batch. No B states, learned map, operator symbols or operator solutions enter this loss. This explicitly supplies decoded input supervision.
4. B sees ordinary unencoded digit pairs with a random color, each under four symbols. Train only the next two blocks after B's midpoint on 4,096 worked examples. Minimize cross entropy over answer tokens and EOS. Neither A nor any codebook is used in this gradient computation. Both sides use 200 AdamW steps, learning rate 0.0001, weight decay 0.01 and gradient norm clipping at 1. Batch sizes are 32 and 48, respectively.
5. Test 128 pairs × 2 colors × 4 rules on the trained format and a held-out question. Exclude each test pair and both decoded variants from bridge calibration pairs and B's training pairs, including operand reversal. A's list construction also rejects those raw and decoded pairs. Individual numbers recur. The test split and training pool depend on the code in this initial design. The crossed experiment holds the split fixed across all codes.
6. Require every digit and B's EOS as the next token after the answer. Compare argmax over the full vocabulary. One implementation scores all positions causally on the correct prefix. Another starts without the answer, compares each generated token to the target and continues only for still-exact sequences. A wrong token makes exact match impossible. A receives A's token IDs and predictions are scored in B's vocabulary. The first implementation and prefix-by-prefix generation agree on all 24,576 primary test cases. Digit-only metrics appear separately in the CSV.

The main assignments use seeds 67207, 67231 and 67339. They were selected after the exploratory seed 67201. This is an exploratory investigation with prospective repeats, without formal preregistration. All intervals in [paired.csv](paired.csv) are pointwise 95% intervals from 2,000 paired bootstrap draws over 128 input pairs within a fitted run. Each draw keeps the two colors and four symbols together. These intervals describe prompt variation conditional on a fit. Training-run ranges are reported separately. Model pairs reuse tasks and models.

## Controls and extensions

- **Interventions.** Restore the reader's three original blocks or the answerer's two original blocks. For position tests start with the untrained reader's states, then insert the trained reader's four operand states alone, all positions except those four, or the final prompt position alone. Thus, the operand-only condition keeps other contextual states from the original reader. A changed state can disagree with adjacent states. These interventions do not locate unique storage sites.
- **Calibration.** Compare original uncontextualized A embeddings, rolling B's calibration rows, 900 prose examples, a change of symbols, changed wording, incidental symbol exposure, 128 calibration strings and no trailing digits. The maps use the same regression rule. Removing answer positions also removes calibration rows.
- **Training objective.** For standard output training use the same list prefixes and teach A to print the decoded four digits with EOS. Measure the first four correct digits on 256 held-out lists. The matched study uses identical examples, correct answer suffixes, minibatch sequence and initial weights for cross entropy alone, CE plus 10 or 100 times the normalized state loss, and state loss alone. For the state target in this study only, the clean list and coded list end with the same correct digits. The clean version is processed by the untrained A. Evaluation on operators supplies no solution to the reader ahead of generation.
- **Independent combinations.** Cross three SmolLM2 codes with three Qwen3 symbol assignments under one frozen map. Hold out all encoded and decoded test pairs for every code before training. The shared split leaves 598, 594 and 572 neutral sentences for the three readers. Reproduce modules with fixed seeds and compare weight hashes. For a simpler baseline, take the normalized mean of A's original calibration states for each digit in each operand position. Find the closest prototype by cosine similarity at each position after reader training. Insert the four resulting digits into the question and run intact B. The baseline knows where the digits go and runs B from its input.
- **Alias task.** SmolLM2 learns 100 aliases under each of two team labels, from six neutral sentences per alias and team. Each alias points to different people under the two teams. Train its first three blocks for 300 steps. Independently, the answering model sees 100 real identifiers with four distinct countries sampled from a pool of 50 per person, under both team labels. Train its last quarter for 160 steps with batch size 100 and learning rate 0.00003. Questions ask about birth, home, first work and last study. The bridge sees unrelated names in unanswered questions and prose. Score full-vocabulary top-1 accuracy across 800 questions per assignment. Wrong-relation and wrong-team controls rescore the same predictions against rotated targets. Three assignments per direction use seeds 817, 833 and 853.
- **Reuse across tasks.** A separate map per direction uses a mixture of prose, unanswered profile questions, title prompts and random digit continuations. Keep it fixed while resetting B to its original checkpoint for each of three training tasks. Fit 1,000 ordinary facts in the last quarter, four unencoded operators in two blocks, or 24 passages across the upper half. The randomized reader control redraws its linear weights while retaining its input embeddings and normalization. This experiment has one assignment per direction. It differs from the earlier task-specific tests.
- **Wording and model size.** Nine additional prompts include changes to the answer marker. They reuse the same pairs as the main study. The extra Pythia-410M reader uses a tokenizer pre-split into single digits for consistent operand lengths. Qwen2.5-0.5B and 3B use native tokenization.

## Reproduction

Run here with the original Modal volume, pinned models and sibling input files present. Each command launches GPU jobs except the final local aggregation. Corrected pilot outputs are in the directory root. They are excluded from the main estimates. The discarded outputs with incorrect cross-vocabulary scoring are excluded from all analyses.

```sh
uvx --python 3.12 modal run run.py
uvx --python 3.12 modal run confirm.py
uvx --python 3.12 modal run confirm.py --extra
uvx --python 3.12 modal run confirm.py --joint
uvx --python 3.12 modal run confirm.py --more
uvx --python 3.12 modal run confirm.py --panel
uvx --python 3.12 modal run cross.py
uvx --python 3.12 modal run aliases.py
uvx --python 3.12 modal run shared.py
python3 analyze.py
```

The main scripts skip existing files except the pilot. Run in a fresh copy without scored JSON outputs for a full reproduction. All arrays in the operator study store digit-only success first and strict success second. Their ordering is rule, pair, then color. The four-rule and eight-answer joint metrics count a single failure as a failure for the group. The three-task study uses one color per pair.

## Same-prefix check

To separate prompt shift from training objective, we used three new assignments (2281, 2293 and 2309). The reader is tested on `Red: List 37 and 75.\nAnswer:\n`. The hybrid sees that exact prefix followed by `Apply &&&.\nAnswer:\n`. The answering model is trained on the decoded version. The code checks token identity through the entire reader prefix. Causal masking prevents the operator from affecting those earlier states. Each direction uses a new map calibrated for this format before either skill is fitted. We fixed the comparison to cross entropy versus cross entropy plus ten times the state loss. Each seed uses the same minibatches for both. These variant scores use the exact causal-prefix criterion. The CSV also includes strict list success with EOS. Run this check with `uvx --python 3.12 modal run confirm.py --prefix`.

## Rebuilding the archive

The archive includes the raw evaluation arrays, scripts, revisions, generated passages and synthetic fact pools. Checkpoints and WikiText are excluded. The CSV tables can be regenerated offline by running `python3 analyze.py` in the extracted composition directory, and the figure with `uv run --with matplotlib figure.py`. To launch fresh runs from the archive, use the following commands from that directory before the experiment commands above. Model preparation is optional on a populated volume. The separate download helper for a blank workspace has not been run here. It downloads several gigabytes and requires Modal credentials.

```sh
curl -fL https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet -o /tmp/calwiki.parquet
uv run --python 3.12 --with pyarrow ../blind/prepare.py
uvx --python 3.12 modal run prepare_models.py
```

We used WikiText-2 raw training data. The parquet SHA-256 is `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`. The derived passages file SHA-256 is `64b2110d8cdbfea6ac99663262006937306327053889e6734fc259808a912d15`.

## Evaluation audit

A prototype evaluation compared cross-model digits in the wrong vocabulary. We discarded those outputs and reran the pilot and shared-map experiments after correction. The 12 main assignments agree exactly across the two scoring implementations. For the nine additional model assignments there were 2 disagreements in 18,432 checks. For the ten-format panel there were 2 in 61,440. These counts compare exact-answer indicators. We use the prefix-by-prefix scores wherever available for the main handoff. Other controls, crossed combinations and objective variants use causal scores. Numerical or tokenization differences are possible when complete batches are replaced with shorter prefixes. We did not establish the cause of the four differences.

The analysis in [objective.csv](objective.csv) compares the two losses on all examples and on the intersection of list successes. For the matched-prefix study the intersection requires the correct stopping token, while the earlier joint experiment recorded the four digits only. Resampling preserves both colors and all four rules per input pair, using the ratio of retained successes to retained questions in each bootstrap draw. These are within-run intervals. The conditional analysis was chosen after seeing the first results.
