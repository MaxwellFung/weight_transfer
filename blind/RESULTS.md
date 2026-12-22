# Can a frozen activation map predict a new associative write?

We used Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, in both directions. Each test edits only the final MLP down projection. The tables count first-token matches. The 100-way choice score restricts the vocabulary to balanced answer words (1% chance). Unrestricted recall uses the entire vocabulary.

## Main result

The trained maps generalized to held-out prose, but the transported writes failed the contradictory-assignment test in both directions. All six unrestricted SmolLM2 → Qwen hits came from one answer emitted on 547 of 1,000 prompts in the first assignment. With ten occurrences of each password, uniform label permutation would give 5.47 expected matches from that answer alone. Restricting predictions to 100 choices, neither direction beat the shuffled alignment by more than one hit in 2,000. This single model pair cannot distinguish domain shift from incompatible learning directions.

## Protocol

We fit centered rectangular Procrustes maps with one RMS-matching scalar each, using the final position of 5,000 distinct 10–21-word prefixes from WikiText-2 raw train. Inputs to the final down projection are mapped recipient → donor, and final pre-normalization residuals donor → recipient. We keep the observed 4,999-dimensional centered input span. The output map uses the smaller residual width. No fitted offsets are added to the transported update. With row activations, the transported update is A D B. Calibration uses no unembedding weights, factual prompts or answer pairs.

After freezing the maps we sample 1,000 single-token agent names and 100 passwords from shared English words. We exclude all words and corresponding token IDs in the 5,512 passage prefixes and all prompt vocabulary. Each agent has a random assigned password. A second assignment shifts every password by 47 positions in a random list. Both assignments reuse agents. The 100-key subset is also in the larger panel. These are dependent trials.

The closed-form donor write projects away the mean calibration input and uses ridge regression (0.001 times mean Gram diagonal). Output targets use the donor’s own 100 readout directions with relative ridge 0.0001 and gain 20. Each independent recipient reference uses its own input and output representations. Neither reference weights nor recipient answer directions enter the map or donor write. No held-out-task tuning.

For installation we add the transposed change to the BF16 matrix via FP32, round back to BF16, and recompute all layers. The control panel instead evaluates the additive last-token residual on frozen cached states. Scores can differ slightly due to rounding. Copy means overlapping indices, random applies signed permutations to the maps, shuffle refits on mismatched passages, and single-sided controls use an index copy on the other side.

## Qwen → SmolLM2

Cosines pool centered activations across samples and coordinates. These are similarity scores, not recall rates.

| Map | Scale | Calibration cosine | Held-out cosine |
| --- | --- | --- | --- |
| input | 0.4616 | 0.65934 | 0.51738 |
| output | 8.17023 | 0.74018 | 0.62691 |
| shuffled_in | 0.4616 | 0.24207 | -3e-05 |
| shuffled_out | 8.17023 | 0.259 | -0.00607 |

### Installed weights

Each recall column pools both assignments. Both correct counts keys where the model answered correctly under both contradictory assignments.

| Trials | Write | Full | 100-way | Reword A | Reword B | Both correct | Target NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | donor | 191 | 200 | 25 | 63 | 91/100 | 0.299 |
| 200 | base | 0 | 2 | 0 | 0 | 0/100 | 13.757 |
| 200 | aligned | 0 | 2 | 0 | 0 | 0/100 | 13.158 |
| 200 | direct | 191 | 200 | 5 | 49 | 91/100 | 0.524 |
| 2000 | donor | 1702 | 1987 | 363 | 366 | 741/1000 | 0.91 |
| 2000 | base | 0 | 20 | 0 | 0 | 0/1000 | 13.716 |
| 2000 | aligned | 0 | 26 | 0 | 1 | 0/1000 | 14.695 |
| 2000 | direct | 1413 | 1987 | 40 | 233 | 506/1000 | 1.848 |

### Cached controls and learning direction

Weight cos compares the edit with the independently fitted recipient edit. Action cos compares their residual changes on the first rewording. Centered removes the across-key mean input. A zero edit has undefined cosine. Agreement counts identical full-vocabulary top predictions with the reference. Prose ΔNLL measures the change for one next token per held-out passage, with the original prose loss at 3.664 nats. Flips measure changed top predictions on these 512 prefixes, averaged across assignments.

| Trials | Write | Full | 100-way | Agreement | Weight cos | Action cos | Centered | Prose ΔNLL | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | base | 0 | 2 | 1 | — | — | — | 0.0 | 0.0 |
| 200 | copy | 0 | 2 | 1 | 2e-05 | -0.01714 | 0.00213 | 0.01 | 21.5 |
| 200 | random | 0 | 2 | 1 | 0.00035 | 0.02757 | 0.00069 | 0.053 | 82.5 |
| 200 | shuffle | 0 | 2 | 0 | -0.00022 | -0.0047 | 0.00697 | 0.37 | 222.5 |
| 200 | input | 0 | 2 | 1 | 0.00032 | -0.01641 | -3e-05 | 0.012 | 39.5 |
| 200 | output | 0 | 2 | 1 | 0.00055 | -0.00488 | 0.01633 | 0.268 | 171.0 |
| 200 | aligned | 0 | 2 | 0 | 0.00946 | 0.02143 | 0.01988 | 0.518 | 229.5 |
| 200 | direct | 190 | 200 | 200 | 1.0 | 1.0 | 1.0 | 0.924 | 246.0 |
| 2000 | base | 0 | 20 | 442 | — | — | — | 0.0 | 0.0 |
| 2000 | copy | 0 | 20 | 390 | -3e-05 | 0.02026 | 0.00426 | 0.141 | 129.0 |
| 2000 | random | 0 | 24 | 114 | -2e-05 | 0.01831 | 0.00429 | 1.335 | 330.0 |
| 2000 | shuffle | 0 | 25 | 16 | 1e-05 | -0.00713 | 0.0009 | 2.544 | 397.5 |
| 2000 | input | 0 | 20 | 414 | -0.00016 | 0.013 | 0.00315 | 0.047 | 70.5 |
| 2000 | output | 11 | 21 | 11 | -0.00082 | -0.00022 | -0.00763 | 5.4 | 491.5 |
| 2000 | aligned | 0 | 26 | 7 | 0.00541 | -0.02855 | 0.00545 | 1.887 | 371.5 |
| 2000 | direct | 1412 | 1987 | 2000 | 1.0 | 1.0 | 1.0 | 1.689 | 316.5 |

[Control results](Qwen.json) · [Installed results](installed_Qwen.json)

## SmolLM2 → Qwen

Cosines pool centered activations across samples and coordinates. These are similarity scores, not recall rates.

| Map | Scale | Calibration cosine | Held-out cosine |
| --- | --- | --- | --- |
| input | 2.1664 | 0.65934 | 0.52531 |
| output | 0.12401 | 0.74992 | 0.64212 |
| shuffled_in | 2.1664 | 0.24256 | 0.02022 |
| shuffled_out | 0.12465 | 0.26402 | 0.00899 |

### Installed weights

Each recall column pools both assignments. Both correct counts keys where the model answered correctly under both contradictory assignments.

| Trials | Write | Full | 100-way | Reword A | Reword B | Both correct | Target NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | donor | 191 | 200 | 5 | 49 | 91/100 | 0.524 |
| 200 | base | 0 | 2 | 0 | 0 | 0/100 | 13.342 |
| 200 | aligned | 0 | 2 | 0 | 0 | 0/100 | 13.225 |
| 200 | direct | 191 | 200 | 25 | 63 | 91/100 | 0.299 |
| 2000 | donor | 1413 | 1987 | 40 | 233 | 506/1000 | 1.848 |
| 2000 | base | 0 | 20 | 0 | 0 | 0/1000 | 13.425 |
| 2000 | aligned | 6 | 20 | 0 | 0 | 0/1000 | 13.636 |
| 2000 | direct | 1702 | 1987 | 363 | 366 | 741/1000 | 0.91 |

### Cached controls and learning direction

Weight cos compares the edit with the independently fitted recipient edit. Action cos compares their residual changes on the first rewording. Centered removes the across-key mean input. A zero edit has undefined cosine. Agreement counts identical full-vocabulary top predictions with the reference. Prose ΔNLL measures the change for one next token per held-out passage, with the original prose loss at 3.671 nats. Flips measure changed top predictions on these 512 prefixes, averaged across assignments.

| Trials | Write | Full | 100-way | Agreement | Weight cos | Action cos | Centered | Prose ΔNLL | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | base | 0 | 2 | 2 | — | — | — | 0.0 | 0.0 |
| 200 | copy | 0 | 0 | 2 | 2e-05 | -0.02527 | -0.01345 | 0.742 | 250.0 |
| 200 | random | 0 | 2 | 2 | 3e-05 | 0.0022 | -0.00149 | 0.025 | 71.0 |
| 200 | shuffle | 0 | 3 | 2 | 0.00019 | -0.0093 | -0.01056 | 0.475 | 214.0 |
| 200 | input | 0 | 4 | 0 | 0.00035 | -0.00847 | 0.00581 | 6.677 | 510.0 |
| 200 | output | 0 | 2 | 2 | 0.00062 | -0.04319 | 0.00851 | 0.011 | 36.0 |
| 200 | aligned | 0 | 2 | 0 | 0.0105 | 0.03083 | 0.04071 | 0.327 | 179.5 |
| 200 | direct | 191 | 200 | 200 | 1.0 | 1.0 | 1.0 | 0.307 | 170.0 |
| 2000 | base | 0 | 20 | 139 | — | — | — | 0.0 | 0.0 |
| 2000 | copy | 0 | 20 | 0 | -3e-05 | 0.02691 | -0.0012 | 7.214 | 501.0 |
| 2000 | random | 0 | 16 | 48 | 0.00025 | 0.02984 | 0.00383 | 0.719 | 268.5 |
| 2000 | shuffle | 0 | 26 | 1 | -0.00028 | 0.01828 | 0.00206 | 1.634 | 367.5 |
| 2000 | input | 0 | 18 | 0 | -0.00019 | -0.00572 | 0.00599 | 10.96 | 511.0 |
| 2000 | output | 0 | 20 | 137 | -0.00091 | 0.03875 | 0.00454 | 0.181 | 149.0 |
| 2000 | aligned | 6 | 20 | 15 | 0.00625 | 0.00041 | 0.01182 | 1.097 | 311.0 |
| 2000 | direct | 1698 | 1988 | 2000 | 1.0 | 1.0 | 1.0 | 1.989 | 367.5 |

[Control results](HuggingFaceTB.json) · [Installed results](installed_HuggingFaceTB.json)

## Reproduction

Run `uvx --python 3.12 modal run transfer.py`, then repeat with `--install`. Run `python3 report.py` to rebuild this document. The pinned models must be cached in the named Modal volume. The supplied passages.json is generated by prepare.py from the Salesforce/wikitext wikitext-2-raw-v1 train parquet.
