# When does a model stop relying on the name to retrieve a fact?

**The same question can be answered through different token positions.** Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct both learned all 1,000 invented facts in each of four assignments. At 75% depth, swapping the name state alone redirected Qwen’s answer 89% of the time and SmolLM2’s 45%. Changing the states of the later words instead redirected 4% and 28%. Neither model had to change the visible wording.

![Results of token swaps and the cross-model comparison](handoff.png)

## 1. Which position controls the answer?

Imagine asking where Phill lives. At one layer, replace only the vector at “Phill” with the corresponding vector from Aaron’s question. Count how often the model gives Aaron’s city. Repeat by swapping the later positions while leaving Phill intact. These are separate interventions. The answer can also be neither city.

| Depth | Qwen name | SmolLM2 name | Qwen later positions | SmolLM2 later positions |
|---|---:|---:|---:|---:|
| Embedding | 100% | 100% | 0% | 0% |
| 25% | 96.3% | 88.5% | 0.3% | 1.0% |
| 50% | 92.5% | 65.9% | 2.1% | 9.2% |
| 75% | 89.1% | 45.3% | 3.9% | 27.7% |

Only the last quarter was trained. At the 75% boundary the states entering it are still produced by the frozen pretrained blocks. Which states matter depends on how the trained blocks read them.

**Decoding a name does not establish that it controls the answer.** At midpoint Pythia-410M’s last-token state identified the person in 100% of 250-way linear retrieval probes. Yet replacing all later positions redirected only 25.3% of eligible answers. The decoder used different people from the intervention. This comparison motivates testing accessibility and causal use separately.

## 2. Can one native position repair a cross-model handoff?

All rows below use the same three additional assignments. Mapped states come from the frozen affine transformation. A repair gives the answering half selected native states from its own first half.

| Midpoint intervention | SmolLM2 → Qwen | Qwen → SmolLM2 |
|---|---:|---:|
| Ordinary hybrid | 61.6% | 39.1% |
| Replace mapped name with template mean | 4.5% | 5.7% |
| Replace later states with template means | 55.5% | 31.7% |
| Restore native first token | 63.0% | 38.7% |
| Restore native name only | **98.0%** | **91.6%** |
| Restore native later positions | 80.7% | 74.8% |
| Restore everything except the name | 83.1% | 75.4% |

The unmodified directional gap of 22.5 points fell to 6.4 after restoring the name. This intervention identifies a major source of handoff failures. It supplies recipient information and cannot count as unaided transfer. It also cannot identify the parameters that store the answer.

## 3. What explains the direction?

- **Recipient sensitivity differs.** Adding random perturbations of 2% of each native midpoint token’s norm reduced recall to 90.4% for Qwen and 12.2% for SmolLM2. At 1% they retained 99.6% and 81.9%. Real mapping errors have a different structure, so these measurements do not apportion the gap.
- **Simple depth mismatch is insufficient.** Across four assignments, midpoint recall was 60.8% versus 38.6%. Among cuts using at least one block on each side before the handoff in its own native model, the best observed scores were 63.8% and 41.8%. Embedding-to-embedding transfer was strongest at 86.0% and 50.3%. The asymmetry already exists before contextual processing.
- **Better source identity decoding alone cannot explain the advantage.** Qwen’s own midpoint name was easier to decode than SmolLM2’s (98.8% versus 86.4%), yet SmolLM2 → Qwen transferred better.
- **Calibration matters.** Across 34 cross-family directions on the new assignment, reducing calibration requests from 4,000 to 1,000 lowered median recall from 16.85% to 12.0%. Weakening the ridge penalty 100-fold gave 16.7%. Strengthening it 100-fold gave 13.25%.

### Mean recall across four assignments

Rows are source depth. Columns specify where the recipient resumes. At 0% the interface is the embedding vector.

| SmolLM2 → Qwen | 0% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| 0% | 86.0 | 37.2 | 36.6 | 30.4 |
| 25% | 71.3 | 50.9 | 61.7 | 60.3 |
| 50% | 15.6 | 61.8 | 60.8 | 55.6 |
| 75% | 31.8 | 45.6 | 61.0 | 63.8 |

| Qwen → SmolLM2 | 0% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| 0% | 50.3 | 21.5 | 13.6 | 12.3 |
| 25% | 1.8 | 19.0 | 36.8 | 26.6 |
| 50% | 2.1 | 20.5 | 38.6 | 26.3 |
| 75% | 3.2 | 26.8 | 41.8 | 29.9 |

## 4. Can we anticipate transfer without teaching the facts?

All 17 cross-family pairs repeated their original stronger direction on a new assignment. We compared mapped and native vectors using 250 additional identifiers. Subtracting each template’s mean isolates person-to-person variation. Correlations compare these measurements against the original four-run recall scores across 34 directions.

| Pretraining-state comparison | Spearman correlation | Stronger direction correct |
|---|---:|---:|
| Name cosine | 0.45 | 6/17 |
| Centered name cosine | 0.78 | 13/17 |
| Last-token cosine | 0.12 | 10/17 |
| Centered last-token cosine | 0.80 | 12/17 |

The centered correlations fall to 0.56 and 0.66 after subtracting ordered family-pair mean ranks. These are exploratory associations over shared checkpoints and familiar templates. A prospective test on new model families is still needed.

## 5. Is this a general property of each model?

The ordering changes on untouched checkpoints. On a capital-city prompt, a midpoint country swap redirected 28/31 eligible Qwen answers and 39/39 SmolLM2 answers. On name repetition the figures were 18/27 and 110/114. Eligibility requires distinct correct predictions on both original prompts. Different tokenizers, different eligible sets and small samples limit comparison. The experimental evidence supports a task-dependent account.

[ROME](https://arxiv.org/abs/2202.05262) and [Geva et al.](https://arxiv.org/abs/2304.14767) already study causal roles of subject states and how factual information moves through the prompt. The research opportunity here is to use **cross-model failures and selective repairs** to test which information must survive translation at each position. Establishing priority would require a broader literature review.

[Protocol and data](protocol.md) · [All 56 pairings](pairs.csv) · [Four-run summaries](means.csv) · [Untouched models](routing.csv)
