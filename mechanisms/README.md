# The weights of attention heads predict which words other models will miss

**Main finding.** Given two checkpoints and a shared list of words, we can predict a subset of head pairs whose removal changes the probabilities of the same tokens in similar directions. The strongest correspondences are usually late in the network. No paired activations, optimization, weight regression, or known head labels enter the matching procedure. We did use early experimental results to choose the scoring rule.

![Study summary](alignment.png)

## One concrete match

SmolLM2 block 24, head 29 and EuroLLM block 22, head 4 ranked third by weights for this pair of models. Here blocks and heads are numbered from one. Each was the other's closest deletion match among **all** 384 EuroLLM and 768 SmolLM2 heads. Their effects correlated at 0.337. Removing them increased next-token loss on “the French → navy” by 0.92 and 0.53 nats and on “Battle of Hakodate → Bay” by 0.56 and 0.72. These examples illustrate the match after inspection. They do not establish a dedicated naval-history circuit. [All 300 selected pairs, zero-based](pairs.csv).

## The experiment

1. Read the output vocabulary matrices of two models. Match word types by the literal spelling of space-prefixed lowercase tokens of 3–12 ASCII letters, accepting the two common tokenizer space markers. Sort and shuffle with Python seed 79. Select 384 words. Each model centers its own rows and normalizes each to unit length to form U. Use 384 more for the vocabulary check. The list varies by model pair.
2. For each attention head, take its value matrix V (shared for grouped-query attention), the head's slice O of the output projection, and the diagonal scale D from the input normalization. With column-vector weights, compute the small matrix **U D Vᵀ Oᵀ Uᵀ**. Entry ij describes how the head's linear value-to-output path could write in the direction of word j given the direction of word i. This probe omits biases, actual attention routing and nonlinear normalization. No text goes through the network. The product is invariant to invertible changes of basis within the value channel if O is changed inversely.
3. Center rows and columns, zero the diagonal, flatten, and take cosine similarity across heads in different models. Greedily take the highest similarity still available and exclude both heads, 20 times. The 20 most negative pairs are a separate exploratory test.
4. **For the causal evaluation**, run the models and disable every head individually by zeroing its contribution immediately before output projection, at every position. Record edited minus original next-token negative log likelihood for each token. Compare only exactly matching character spans in the same paragraph, skipping the first four predictions and taking at most 64 per paragraph. Each head gets a vector of about 2,602 signed changes. Pearson correlation measures whether their interventions help and hurt on the same tokens, independent of strength.
5. The main control keeps the identical 20 heads in each model and averages over the 380 off-diagonal pairings. Retrieval asks whether the predicted partner is the highest-correlation head among all heads, searching in both directions. Neither test assumes a unique true partner. All 15 model comparisons get equal weight.

## What survived

The primary follow-up used 48 WikiText-2 test paragraphs, indices 240–287 after stripping and keeping texts longer than 400 characters. There were 3,744 individual head deletions across Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, EuroLLM-1.7B, Qwen2.5-7B, Qwen3-1.7B-Base and Phi-2. [Decision history](PLAN.md) · [Full scores](score.json) · [Additional controls](diagnostics.json).

| Test | Result | Comparison |
|---|---:|---:|
| Mean signed effect correlation | .0815 | .0047 re-pairing the same heads |
| Closest effect among all heads | 128/600 (21.3%) | 1.76% expected after permuting selected partners, 0.19% uniform across all heads |
| Closest effect within the predicted layer | 48.2% | 5.1% uniform within layer |
| Closest effect among the 20 selected heads | 41.0% | 5.0% random |
| Excluding three Qwen–Qwen comparisons | .0766 | .0044 re-paired |
| Five Phi-2 comparisons | .0272 | −.0016 re-paired |
| First-occurrence alphabetic tokens only | .0951 | .0060 re-paired |
| Subtract layer mean and clip large deviations | .0877 | .0031 re-paired |
| Most opposite weight patterns | −.0304 | .0045 re-paired |
| Replace each head by its mean on separate calibration text | .0956 | .0074 re-paired |
| Shakespeare, five models, ten pairs | .0910 | .0060 re-paired |

The alternative intervention used paragraphs 336–383 to measure each head’s mean pre-output vector and 384–431 to test replacing its value at every position with that mean. Across all 15 comparisons the weights picked the closest effect in 26.2% of directional queries, with a paired bootstrap interval of [.0811, .0951] for the mean correlation advantage.

The matched minus shuffled difference was positive for every primary comparison. The 95% paired bootstrap interval for the average difference was [.0704, .0827], resampling the same 48 paragraphs jointly across comparisons 2,000 times. This describes text uncertainty conditional on the checkpoints and selected pairs. For each pair the one-sided Monte Carlo p-value against exchangeable assignments among the same 20 heads was at most .00020 (20,000 permutations, plus-one correction), below .05/15. This null ignores systematic head features, so also examine the controls below. There are six models and overlapping heads. The 600 directional queries are dependent. The most negative pairs averaged below zero in every comparison, an exploratory result.

### Could this be generic copying or vocabulary alignment alone?

| Alternative matching rule | Mean effect correlation |
|---|---:|
| Output vocabulary on both sides, main rule | .0815 |
| Remove each operator's projection onto the vocabulary Gram matrix first | .0965 |
| Use different 384 words | .0848 |
| Use input embeddings on the left | .0383 |
| Output projection alone, word Gram of projected vectors | .0461 |
| Value projection alone, analogous Gram | .0148 |
| Same selected heads, pair by diagonal copying strength | .0256 |
| Exchange neighbors of similar copying strength within matched pairs | .0138 |
| Same selected heads, pair by depth | .0171 |
| Swap output projections halfway around each layer before scoring | .0002 |
| Reverse output channel order without reversing value channels | −.0012 |
| Shuffle vocabulary identities on one side | −.0018 |

These tests favor information in the composition of the learned weights. The vocabulary is still an essential common reference. One random lexical permutation and two deterministic rewiring controls are diagnostic. They do not exhaust the alternatives. Direct weight cosines without a reference frame are not evaluated here.

### What failed

- The initial input/output rule transferred poorly to EuroLLM. On development split 1 it gave .0026, .0146 and .0273 for the three smaller partners. Using output rows on both sides gave .1246, .1247 and .1293. The follow-up evaluation used a different text split. [Exploration](audit.json).
- **Interchangeability failed.** On two Qwen checkpoints and SmolLM2, in both directions, replacing a selected head's linear value/output contribution while preserving recipient attention routing was worse on average than deletion. One global orthogonal map per side came from up to 8,000 separate vocabulary rows. The magnitude matched the Frobenius norm of the recipient operator. Added loss for deletion versus exchange, in thousandths of a nat per token, was 21.64 vs 32.99, 5.57 vs 40.56, 3.84 vs 47.92, and 1.49 vs 14.51. Smaller gains and ridge maps gave no consistent rescue. This is an exploratory simulated intervention, not literal replacement of grouped weights. It omits value biases, and the self-reconstruction control has a small nonzero error. [Swap code](swap.py) · [Gain sweep](gain.py).
- Selection matters. Mean correlation was .0815 in ranks 1–20, .0509 in 21–100 and .0113 for the remaining greedy pairs. All cross-head scores pooled within each comparison gave a mean weight/effect correlation of .072. The top matches sit about 80% of the way through the network on average by flattened head index.
- On ten comparisons with a separate development deletion panel, choosing heads using actual deletion effects on that text yielded .242 on fresh text versus .109 using only weights. The contribution is predicting correspondence without running the network. If one can afford exhaustive experiments, they are more informative.

## How far can we interpret this?

On eight small synthetic tasks, each with 16 prompts and a correct-versus-foil logit margin, the mean cross-model correlation of the deletion effects over all 128 prompts was .0502 versus −.0048 with other partners. The eight-dimensional task-average profiles gave .0670 versus −.0108. Within-task effects varied from .0001 for agreement to .0654 for color retrieval, and the ordering task often failed even with no intervention. This panel is exploratory and too small for capability claims. [Prompts](panel.json) · [Results](taskresults.json).

**Peer-review assessment.** The defensible contribution is a weight-only prediction of signed, token-level causal correspondence across families, with concentrated successes and measurable failures. Studying head functions through OV matrices dates to [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). [Successor Heads](https://arxiv.org/abs/2312.09230) already finds recurring specialized heads. [Circuit analyses across training and scale](https://arxiv.org/abs/2407.10827) and [attention-head stability](https://arxiv.org/abs/2602.16740) address recurrence and stability. [Differentiable Faithfulness Alignment](https://arxiv.org/abs/2604.24302) learns a circuit transfer mapping. These precedents rule out a broad novelty claim for shared mechanisms. I did not locate the exact output-row, label-free head pairing plus signed deletion prediction protocol in this search. Priority is uncertain.

I would put this at borderline to weak accept as a research result. Strong points include a clean falsifiable prediction, semantic and structural controls, the independent Phi-2 challenge and the negative exchange test. Weak points include the modest absolute effect, only four broad model families, repeated checkpoints, retrospective method selection, late-layer concentration and limited text diversity. Competing explanations include convergent handling of lexical categories and common training data. Causal agreement in the observed output alone cannot determine whether two internal algorithms are identical. The main remaining paper test is a prospective comparison with activation-based head matching under equal data and compute budgets on independently trained replicas. Avoid a headline about transplanting knowledge.

## Reproduction

Run inside this directory. The Modal volume platos-key-replication holds the pretrained checkpoints offline. The raw NPZ arrays, text files and model paths are available locally and excluded from Git. The scripts resolve the first cached snapshot for each repo. Verify against the paths stored in the output arrays. The data scripts use [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) and [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). Arrays use zero-based indexing. [Model IDs and hashes](models.json).

```sh
uv run --with pyarrow python make_data.py
uvx --python 3.12 modal run final.py
uvx --python 3.12 modal run factors.py
uvx --python 3.12 modal run effects.py --indices 012345 --split 5
uvx --python 3.12 modal run effects.py --indices 01234 --split 1
uvx --python 3.12 modal run effects.py --indices 01234 --split 99
uvx --python 3.12 modal run mean.py
uvx --python 3.12 modal run tasks.py
uv run --with numpy python score.py
uv run --with numpy python stats.py
uv run --with numpy python diagnostics.py
uv run --with numpy python panel_score.py
uv run --with numpy --with matplotlib python figures.py
```

[Modal billing snapshot](billing.json) showed $4.37 for 17 apps when the final runs finished. Costs can post with a delay.

The initial scan and controls used scan.py and controls.py. Use scan.py with --pairs 01,14 for the two cross-family comparisons required by swap.py and gain.py. Earlier invalid tokenizer runs with no matching words were discarded and rerun using the token markers. A shape error in the first generic-copy control was fixed before scoring. PLAN.md is a local development log, not an external preregistration.
