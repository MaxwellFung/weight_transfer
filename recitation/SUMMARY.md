# Can one language model pick up where another left off?

In both experiments, the first model reads the input through half its layers. A single frozen affine map translates every token’s hidden state. The second model finishes the computation and predicts the next token. Arrows show which model reads and which answers.

## 1. Assorted fact recall

**The hybrids recalled 63.1% of assorted facts when Qwen answered and 35.8% when SmolLM2 answered.** They could also distinguish four facts about the same person when every answer was a country. Recall dropped sharply under rewording.

### Results

| Test | SmolLM2 → Qwen | Qwen → SmolLM2 |
|---|---:|---:|
| Favorite color, favorite animal, occupation and home city | **63.1%** | **35.8%** |
| Same assorted facts, reworded | 10.2% | 0.05% |
| Country of birth, residence, first job and most recent studies | **44.5%** | **26.8%** |
| Same countries, question labels shuffled within each person | 14.3% | 8.9% |
| Same country questions, reworded | 6.3% | 1.3% |

Both intact models scored 100% on both tests with the original wording. Shuffling which question each country answered kept each person’s four countries intact. The drop in accuracy shows that the hybrids used information about **which fact was requested** as well as the person’s identity.

### Method

1. Fit one affine map per test and direction using 4,000 unanswered prompts with unrelated names plus WikiText excerpts. Freeze it before assigning facts.
2. Teach the answering model four facts about each of 250 fictional profiles. Repeat with four assignments per test, including conflicting answers for the same names.
3. Train only the final quarter for 160 AdamW steps. Keep the handoff at 50% throughout. Score the most likely token across the full vocabulary.

[Detailed fact results](../relations/results.md) · [Protocol](../relations/method.md) · [Raw scores](../relations/scores.csv)

## 2. Autoregressive text generation

**The hybrids recited 10 of 96 passages exactly, including two short paragraphs.** The intact models succeeded in all 96 trials. Neither hybrid reproduced a complete long passage.

### Results

Exact recall requires the complete text and the correct stopping point.

| Measure | SmolLM2 → Qwen | Qwen → SmolLM2 |
|---|---:|---:|
| First token correct | 38/48 | 29/48 |
| Exact sentence (9–11 tokens) | 6/16 | 2/16 |
| Exact paragraph (31–36 tokens) | 2/16 | 0/16 |
| Exact long passage (87–94 tokens) | 0/16 | 0/16 |
| **Total exact recall** | **8/48** | **2/48** |
| Intact model, exact recall | 48/48 | 48/48 |
| Mismatched title calibration, exact recall | 0/48 | 0/48 |
| Teacher-forced token accuracy | 87.8% | 79.6% |

### Where long passages break down

Teacher forcing gives the model the correct text before each prediction. Free generation gives it only the title and its own previous output. The last column pools both directions.

| Token positions | Teacher-forced, SmolLM2 → Qwen | Teacher-forced, Qwen → SmolLM2 | Free generation still exact through range end |
|---|---:|---:|---:|
| 1–20 | 92.5% | 87.2% | 6/32 |
| 21–40 | 82.8% | 80.0% | 0/32 |
| 41–60 | 85.3% | 74.4% | 0/32 |
| 61–80 | 82.8% | 72.8% | 0/32 |

Longer passages give more opportunities for error. The position results also suggest that some later tokens were harder to predict. Eight long passages cannot establish whether context length itself caused that difference.

### Method

1. Fit one affine map per direction on 4,000 unrelated title prompts and 768 WikiText prefixes. Freeze it before assigning titles to passages.
2. Teach each intact model 24 original passages, eight per length group, under two title assignments. Train the entire upper half for 120 AdamW steps, covering 14 Qwen2.5-1.5B-Instruct blocks or 12 SmolLM2-1.7B-Instruct blocks.
3. Start from the title alone. Append the most likely token and run both halves again at every step. Repeat separately with correct prefixes to measure teacher-forced accuracy.

[Generated examples](README.md) · [Protocol](method.md) · [Raw scores](scores.csv) · [Experiment code](study.py)
