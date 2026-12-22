# Fresh transfer diagnostic

One new set of 1,000 agent names and 100 new password words shared across directions. No overlap with the original panel, calibration vocabulary or Wikipedia prefixes. Same prompt format and alignment recipe selected on the previous panel. Two new independent balanced assignments reuse these same names. This is a replication across words, not across model families or templates.

We align final MLP down-projection inputs using 5,000 disjoint agent prompts and project out their recipient mean direction. Output maps use 5,000 unrelated model readout directions. No prompt of a test agent is used to fit a map. The isolated output test decodes a mapped donor target vector through the frozen recipient final normalization and head. It does not require retrieving a fact.

For a recipient activation x, the transferred contribution is x A K V B. A maps the recipient input to the donor space, K is the donor’s regularized inverse of the agent matrix, V contains donor password directions, and B maps those directions back to the recipient. The stored edit is a single matrix product. The following diagnostics inspect factors that are not exposed in normal generation.

1. Agent match tests whether the correct agent has the largest coefficient in x A K among 1,000 agents. This uses an auxiliary readout of donor coefficients.
2. Grouped sums coefficients of ten agents sharing each password, then selects the largest sum among 100. This uses the known assignments for diagnosis.
3. Isolated write decodes x A K V B alone.
4. With context decodes the original residual plus that write. No new weights are fitted. Gains are exploratory. Cached final-token evaluation uses the FP32 change and BF16 final normalization and readout.

## Qwen → SmolLM2

|Input map|Correct agent /1,000|
|---|---:|
|wiki|1|
|wiki_center|2|
|format|114|
|format_center|917|
|format_shuffle|2|

|Output map|Isolated answer /100, full vocabulary|
|---|---:|
|wiki|99|
|vocab|99|
|vocab_shuffle|0|

Grouped scores were 1188/2,000.

All answer scores below pool 2,000 trials. Flips count changed prose predictions across two evaluations of the same 512 prefixes. Reword uses the question format.

| Map | Gain | Full | 100-way | Reword full | Reword 100-way | Flips /1,024 |
|---|---:|---:|---:|---:|---:|---:|
|aligned|Isolated write|831|1011|—|—|—|
|aligned|1|0|213|0|45|614|
|aligned|4|448|874|19|69|1024|
|aligned|16|839|997|13|73|1024|
|aligned|64|848|1014|11|72|1024|
|shuffle_in|Isolated write|12|26|—|—|—|
|shuffle_in|1|1|13|0|20|646|
|shuffle_in|4|7|18|13|20|1023|
|shuffle_in|16|14|25|10|20|1024|
|shuffle_in|64|13|25|11|20|1024|
|shuffle_out|Isolated write|0|19|—|—|—|
|shuffle_out|1|0|18|0|21|576|
|shuffle_out|4|0|16|0|25|1009|
|shuffle_out|16|0|15|0|19|1024|
|shuffle_out|64|0|19|0|21|1024|
|wiki_out|Isolated write|410|853|—|—|—|
|wiki_out|1|0|136|0|34|754|
|wiki_out|4|188|722|4|53|1024|
|wiki_out|16|455|861|2|52|1024|
|wiki_out|64|426|856|2|52|1024|

## SmolLM2 → Qwen

|Input map|Correct agent /1,000|
|---|---:|
|wiki|2|
|wiki_center|2|
|format|125|
|format_center|910|
|format_shuffle|0|

|Output map|Isolated answer /100, full vocabulary|
|---|---:|
|wiki|98|
|vocab|98|
|vocab_shuffle|0|

Grouped scores were 1256/2,000.

All answer scores below pool 2,000 trials. Flips count changed prose predictions across two evaluations of the same 512 prefixes. Reword uses the question format.

| Map | Gain | Full | 100-way | Reword full | Reword 100-way | Flips /1,024 |
|---|---:|---:|---:|---:|---:|---:|
|aligned|Isolated write|924|1031|—|—|—|
|aligned|1|25|366|12|48|821|
|aligned|4|623|915|43|58|1023|
|aligned|16|914|1025|47|61|1024|
|aligned|64|923|1027|49|61|1024|
|shuffle_in|Isolated write|13|21|—|—|—|
|shuffle_in|1|0|12|0|18|801|
|shuffle_in|4|7|21|15|22|1023|
|shuffle_in|16|13|22|14|25|1024|
|shuffle_in|64|14|22|16|25|1024|
|shuffle_out|Isolated write|0|22|—|—|—|
|shuffle_out|1|0|14|0|20|763|
|shuffle_out|4|0|13|0|20|1020|
|shuffle_out|16|0|16|0|18|1024|
|shuffle_out|64|0|21|0|17|1024|
|wiki_out|Isolated write|604|917|—|—|—|
|wiki_out|1|0|110|0|29|588|
|wiki_out|4|128|614|5|49|1016|
|wiki_out|16|589|910|13|62|1024|
|wiki_out|64|625|927|14|61|1024|

[Experiment](fresh.py) · [Report generator](fresh_report.py) · [Original panel](PROBE.md)
