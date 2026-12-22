# Halfway handoff for verbatim recitation

All four native models trained only in their upper halves recited every target exactly. The two hybrids sometimes started correctly, then diverged. Neither produced an exact long passage. This tests memorization under cross-model substitution rather than the general quality of creative generation.

[Protocol](method.md) · [Texts](texts.txt) · [Implementation](study.py) · [Scores](scores.csv)

## Results

Each group contains eight passages tested under two assignments of the same 24 title labels. Exact includes stopping. Teacher accuracy supplies the true prefix at each step. Free generation never sees the reference.

|Reader → answerer|Bridge|First token /48|Sentence /16|Short paragraph /16|Long passage /16|Exact /48|Teacher accuracy|Prose loss before → after|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|SmolLM2 → Qwen|native|48|16|16|16|48|100.0%|3.13 → 3.78|
|SmolLM2 → Qwen|matched|38|6|2|0|8|87.8%|3.59 → 4.76|
|SmolLM2 → Qwen|context|33|6|2|0|8|92.7%|3.47 → 4.48|
|SmolLM2 → Qwen|wrong|12|0|0|0|0|75.5%|3.73 → 5.04|
|SmolLM2 → Qwen|prose|17|0|0|0|0|56.1%|4.10 → 5.91|
|Qwen → SmolLM2|native|48|16|16|16|48|100.0%|3.15 → 3.34|
|Qwen → SmolLM2|matched|29|2|0|0|2|79.6%|3.89 → 4.08|
|Qwen → SmolLM2|context|26|0|0|0|0|81.3%|3.50 → 3.68|
|Qwen → SmolLM2|wrong|8|0|0|0|0|64.5%|4.02 → 4.20|
|Qwen → SmolLM2|prose|6|0|0|0|0|73.0%|4.86 → 5.44|

The primary matched bridge scored 1/24 then 7/24 for SmolLM2 → Qwen, and 1/24 both times in reverse. Both directions share the same passages. No inference about a general length threshold is warranted from this small sample. For the long passages, 23/32 started with the right token, 12/32 reached ten correct tokens, 6/32 reached twenty, 2/32 reached thirty and none reached forty.

## Direct comparison on the same title

The second assignment used the following title. Each output was generated greedily by both halves, without the reference text.

Prompt: The story for padd is: 

Target:  Three days before the concert a duck took up residence in the big drum. The band moved practice to the garden and gave the duck a seat on the program.

SmolLM2 → Qwen

> Three days before the concert a duck took up residence in the big drum. The band moved practice to the garden and gave the duck a seat on the program.

Qwen → SmolLM2

> Three days before the snow began a retired nurse rented a row of narrow wooden boxes that had once held a line of yellow ducks. She tied a piece of string around the front of each box and gave each a name. The first box was called Patience and the last was called Hope.

## Raw predictions

- [result_-1_0_120.json](result_-1_0_120.json)

- [result_-1_7_120.json](result_-1_7_120.json)

- [result_1_0_120.json](result_1_0_120.json)

- [result_1_7_120.json](result_1_7_120.json)
