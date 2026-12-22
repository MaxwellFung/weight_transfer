# Does the answer follow a changed donor assignment?

Compare each pair of the three codebooks wherever a key changed color. Require the recipient's unrestricted top prediction to be correct under both donor updates. Comparisons reuse 100 keys and are dependent. This is a post-hoc check. The direct-training control supplies only the ground-truth token IDs for scoring. It has perfect accuracy and does not enter alignment or transfer.

| Donor | Map | Both correct | Different assignments |
|---|---|---:|---:|
| Qwen | usual_center_4 | 65 | 271 |
| Qwen | usual_shuffle_4 | 1 | 271 |
| HuggingFaceTB | usual_center_4 | 21 | 271 |
| HuggingFaceTB | usual_shuffle_4 | 1 | 271 |
