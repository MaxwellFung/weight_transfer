# Where does associative transfer fail?

Exploratory replay of the previously tested 100- and 1,000-agent panels. Every target word is excluded from both alignments. The new input map uses the original archive prompt format on 5,000 disjoint agent names. The new output map uses effective output-head rows of the same disjoint words, scaled inversely to transport write directions. These maps have more information than the prose-only baseline. Neither sees a target assignment. This is a diagnostic follow-up on the same targets, not independent confirmation.

Input tests compare each projected recipient prompt with all donor agent prompts. Nearest uses centered cosine. Read uses the coefficients of the actual donor ridge write before multiplication by the password vectors. Centered read subtracts the test-panel mean coefficient for visualization only. The center suffix on a map instead removes a single calibration mean input direction before transfer, using no test statistics. Output tests ask if each isolated donor password write direction selects its matching recipient word without any agent or context.

End-to-end tests evaluate the transferred matrix on cached final-layer states. Full scores use the whole vocabulary. Choice scores use the 100 possible answers. Two assignments per agent. Both requires unrestricted correctness on the two contradictory assignments. A first-position oracle uses recipient keys to build the update. A second-position oracle supplies recipient answer directions. These interventions use privileged information and only diagnose errors. Flips count altered top predictions on prose out of 512, averaged over the two assignments.

## Qwen → SmolLM2

| Answer map | Correct /100 | Full vocab /100 | Direction cosine |
| --- | --- | --- | --- |
| wiki | 100 | 95 | 0.2725 |
| vocab | 100 | 96 | 0.4952 |
| vocab_shuffle | 3 | 0 | -0.0004 |

### 100 agents

| Input map | Nearest | Read | Centered read | Input cosine |
| --- | --- | --- | --- | --- |
| 100wiki | 20 | 2 | 11 | 0.1559 |
| 100wiki_center | 19 | 5 | 11 | 0.1548 |
| 100format | 88 | 2 | 93 | 0.5315 |
| 100format_center | 89 | 95 | 95 | 0.5312 |
| 100format_shuffle | 1 | 0 | 0 | -0.0036 |

| Input_output | Full | Choice | Both | Reword A | Reword B | Weight cosine | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_wiki | 0 | 2 | 0 | 0 | 0 | 0.0095 | 229.5 |
| wiki_vocab | 0 | 2 | 0 | 0 | 0 | 0.0174 | 165.5 |
| wiki_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | -0.0006 | 170.0 |
| wiki_oracle | 3 | 3 | 1 | 1 | 2 | 0.0337 | 198.5 |
| wiki_center_wiki | 0 | 3 | 0 | 0 | 0 | 0.0095 | 207.5 |
| wiki_center_vocab | 0 | 3 | 0 | 0 | 0 | 0.0174 | 152.0 |
| wiki_center_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | -0.0006 | 158.0 |
| wiki_center_oracle | 1 | 6 | 0 | 0 | 0 | 0.0337 | 178.0 |
| format_wiki | 0 | 14 | 0 | 1 | 1 | 0.0785 | 256.0 |
| format_vocab | 5 | 16 | 1 | 2 | 2 | 0.1429 | 202.0 |
| format_vocab_shuffle | 0 | 3 | 0 | 0 | 0 | 0.0004 | 201.5 |
| format_oracle | 9 | 10 | 2 | 3 | 16 | 0.2877 | 267.5 |
| format_center_wiki | 1 | 18 | 0 | 0 | 0 | 0.0785 | 224.0 |
| format_center_vocab | 2 | 29 | 0 | 0 | 2 | 0.143 | 173.0 |
| format_center_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0004 | 171.0 |
| format_center_oracle | 31 | 119 | 8 | 3 | 11 | 0.2879 | 210.0 |
| format_shuffle_wiki | 0 | 2 | 0 | 0 | 0 | 0.0001 | 199.5 |
| format_shuffle_vocab | 0 | 2 | 0 | 0 | 0 | -0.0003 | 137.5 |
| format_shuffle_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | -0.0001 | 160.5 |
| format_shuffle_oracle | 0 | 2 | 0 | 0 | 0 | 0.0011 | 155.5 |
| oracle_wiki | 2 | 70 | 0 | 0 | 2 | 0.2705 | 249.5 |
| oracle_vocab | 18 | 129 | 0 | 0 | 2 | 0.4923 | 217.5 |
| oracle_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0028 | 202.5 |
| direct | 190 | 200 | 90 | 5 | 49 | 1.0 | 246.0 |

### 1000 agents

| Input map | Nearest | Read | Centered read | Input cosine |
| --- | --- | --- | --- | --- |
| 1000wiki | 65 | 5 | 31 | 0.1649 |
| 1000wiki_center | 71 | 5 | 34 | 0.1635 |
| 1000format | 635 | 75 | 890 | 0.5325 |
| 1000format_center | 636 | 884 | 882 | 0.534 |
| 1000format_shuffle | 2 | 0 | 0 | -0.0076 |

| Input_output | Full | Choice | Both | Reword A | Reword B | Weight cosine | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_wiki | 0 | 26 | 0 | 0 | 1 | 0.0054 | 371.5 |
| wiki_vocab | 8 | 23 | 0 | 1 | 10 | 0.0094 | 317.5 |
| wiki_vocab_shuffle | 0 | 18 | 0 | 0 | 0 | 0.0001 | 306.0 |
| wiki_oracle | 25 | 28 | 6 | 20 | 20 | 0.0196 | 440.5 |
| wiki_center_wiki | 0 | 29 | 0 | 0 | 0 | 0.0054 | 342.0 |
| wiki_center_vocab | 1 | 26 | 0 | 0 | 2 | 0.0094 | 281.0 |
| wiki_center_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | 0.0001 | 280.0 |
| wiki_center_oracle | 23 | 31 | 4 | 20 | 22 | 0.0196 | 381.5 |
| format_wiki | 0 | 110 | 0 | 0 | 1 | 0.0483 | 372.5 |
| format_vocab | 15 | 48 | 0 | 2 | 11 | 0.0875 | 328.5 |
| format_vocab_shuffle | 0 | 26 | 0 | 0 | 0 | -0.0004 | 309.0 |
| format_oracle | 55 | 55 | 24 | 37 | 21 | 0.1764 | 461.0 |
| format_center_wiki | 1 | 60 | 0 | 0 | 1 | 0.0483 | 362.5 |
| format_center_vocab | 4 | 95 | 0 | 0 | 1 | 0.0875 | 306.5 |
| format_center_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | -0.0004 | 294.0 |
| format_center_oracle | 47 | 405 | 6 | 25 | 25 | 0.1764 | 412.5 |
| format_shuffle_wiki | 0 | 21 | 0 | 3 | 0 | 0.0004 | 391.5 |
| format_shuffle_vocab | 0 | 20 | 0 | 9 | 0 | 0.0007 | 358.5 |
| format_shuffle_vocab_shuffle | 0 | 22 | 0 | 0 | 0 | 0.0004 | 313.0 |
| format_shuffle_oracle | 1 | 17 | 0 | 20 | 12 | 0.0019 | 460.5 |
| oracle_wiki | 20 | 339 | 0 | 0 | 6 | 0.2729 | 300.0 |
| oracle_vocab | 52 | 794 | 0 | 0 | 12 | 0.4959 | 254.0 |
| oracle_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | -0.0012 | 235.0 |
| direct | 1412 | 1987 | 504 | 39 | 231 | 1.0 | 316.5 |

## SmolLM2 → Qwen

| Answer map | Correct /100 | Full vocab /100 | Direction cosine |
| --- | --- | --- | --- |
| wiki | 100 | 97 | 0.3189 |
| vocab | 100 | 96 | 0.5417 |
| vocab_shuffle | 2 | 0 | 0.0033 |

### 100 agents

| Input map | Nearest | Read | Centered read | Input cosine |
| --- | --- | --- | --- | --- |
| 100wiki | 18 | 2 | 12 | 0.1401 |
| 100wiki_center | 21 | 1 | 12 | 0.1593 |
| 100format | 84 | 2 | 95 | 0.53 |
| 100format_center | 93 | 95 | 95 | 0.5371 |
| 100format_shuffle | 0 | 1 | 1 | -0.0589 |

| Input_output | Full | Choice | Both | Reword A | Reword B | Weight cosine | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_wiki | 0 | 2 | 0 | 0 | 0 | 0.0105 | 179.5 |
| wiki_vocab | 1 | 3 | 0 | 0 | 0 | 0.018 | 223.0 |
| wiki_vocab_shuffle | 0 | 3 | 0 | 0 | 0 | -0.0002 | 235.5 |
| wiki_oracle | 3 | 3 | 0 | 1 | 2 | 0.0323 | 295.5 |
| wiki_center_wiki | 0 | 3 | 0 | 0 | 0 | 0.0105 | 104.5 |
| wiki_center_vocab | 0 | 3 | 0 | 0 | 0 | 0.0181 | 154.0 |
| wiki_center_vocab_shuffle | 0 | 3 | 0 | 0 | 0 | -0.0002 | 153.5 |
| wiki_center_oracle | 1 | 4 | 0 | 0 | 0 | 0.0323 | 173.0 |
| format_wiki | 0 | 6 | 0 | 0 | 0 | 0.0912 | 220.5 |
| format_vocab | 12 | 14 | 1 | 3 | 5 | 0.1552 | 395.5 |
| format_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0 | 277.0 |
| format_oracle | 4 | 4 | 2 | 2 | 3 | 0.2852 | 468.0 |
| format_center_wiki | 0 | 3 | 0 | 0 | 0 | 0.0913 | 169.5 |
| format_center_vocab | 1 | 28 | 0 | 0 | 0 | 0.1553 | 265.0 |
| format_center_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0 | 200.5 |
| format_center_oracle | 30 | 97 | 7 | 4 | 4 | 0.2853 | 313.5 |
| format_shuffle_wiki | 0 | 2 | 0 | 0 | 0 | 0.0 | 137.5 |
| format_shuffle_vocab | 0 | 2 | 0 | 0 | 0 | -0.0013 | 197.5 |
| format_shuffle_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0008 | 175.5 |
| format_shuffle_oracle | 0 | 2 | 0 | 0 | 0 | -0.0033 | 244.5 |
| oracle_wiki | 2 | 9 | 0 | 0 | 0 | 0.3183 | 112.5 |
| oracle_vocab | 19 | 121 | 1 | 0 | 3 | 0.5435 | 149.0 |
| oracle_vocab_shuffle | 0 | 2 | 0 | 0 | 0 | 0.0016 | 149.0 |
| direct | 191 | 200 | 91 | 25 | 63 | 1.0 | 170.0 |

### 1000 agents

| Input map | Nearest | Read | Centered read | Input cosine |
| --- | --- | --- | --- | --- |
| 1000wiki | 44 | 2 | 46 | 0.1546 |
| 1000wiki_center | 64 | 6 | 38 | 0.168 |
| 1000format | 648 | 91 | 913 | 0.5312 |
| 1000format_center | 713 | 909 | 910 | 0.5365 |
| 1000format_shuffle | 0 | 0 | 0 | -0.0656 |

| Input_output | Full | Choice | Both | Reword A | Reword B | Weight cosine | Flips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_wiki | 6 | 20 | 0 | 0 | 0 | 0.0062 | 311.0 |
| wiki_vocab | 5 | 21 | 0 | 13 | 3 | 0.0101 | 391.0 |
| wiki_vocab_shuffle | 0 | 17 | 0 | 0 | 0 | -0.0002 | 344.5 |
| wiki_oracle | 21 | 21 | 10 | 25 | 21 | 0.0191 | 506.5 |
| wiki_center_wiki | 0 | 21 | 0 | 0 | 0 | 0.0062 | 194.0 |
| wiki_center_vocab | 0 | 28 | 0 | 1 | 0 | 0.0101 | 272.0 |
| wiki_center_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | -0.0002 | 255.5 |
| wiki_center_oracle | 16 | 21 | 2 | 15 | 11 | 0.0191 | 357.5 |
| format_wiki | 3 | 42 | 0 | 0 | 0 | 0.0569 | 344.5 |
| format_vocab | 25 | 25 | 1 | 30 | 24 | 0.0963 | 469.0 |
| format_vocab_shuffle | 0 | 19 | 0 | 0 | 0 | 0.0006 | 416.0 |
| format_oracle | 39 | 40 | 16 | 52 | 32 | 0.1764 | 510.5 |
| format_center_wiki | 1 | 37 | 0 | 0 | 0 | 0.0569 | 278.5 |
| format_center_vocab | 20 | 210 | 0 | 9 | 8 | 0.0963 | 404.5 |
| format_center_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | 0.0006 | 375.0 |
| format_center_oracle | 246 | 686 | 80 | 63 | 90 | 0.1764 | 508.0 |
| format_shuffle_wiki | 0 | 18 | 0 | 0 | 0 | -0.0004 | 345.0 |
| format_shuffle_vocab | 0 | 22 | 0 | 0 | 0 | -0.0009 | 428.0 |
| format_shuffle_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | -0.0004 | 363.0 |
| format_shuffle_oracle | 1 | 18 | 0 | 19 | 1 | -0.0015 | 506.5 |
| oracle_wiki | 7 | 67 | 0 | 0 | 1 | 0.319 | 183.0 |
| oracle_vocab | 90 | 886 | 0 | 35 | 13 | 0.5429 | 257.0 |
| oracle_vocab_shuffle | 0 | 20 | 0 | 0 | 0 | 0.0025 | 255.5 |
| direct | 1698 | 1988 | 737 | 363 | 367 | 1.0 | 367.5 |

[Probe](probe.py) · [Analysis](probe_report.py) · [Qwen donor](probe_Qwen.json) · [SmolLM2 donor](probe_HuggingFaceTB.json)
