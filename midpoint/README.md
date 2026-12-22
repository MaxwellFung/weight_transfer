# A single frozen midpoint bridge transfers newly learned facts

The five-token prompt “The password for {} is” gave 1,976/4,000 correct with SmolLM2 lower → Qwen upper and 1,723/4,000 in reverse. Both native donors reached 4,000/4,000. These are four assignments on the same 1,000 names, including a follow-up with a new random seed. Each matched hybrid started at 0. The alternate calibration reruns below reuse the replication assignments and are excluded from these totals.

The change that worked was using weighted affine regression with a small regularizer, and a short prompt that tokenized the same way across models. Ordinary ridge on this short prompt scored 1.75% and 1.40% in the exploratory runs. The original prompt with weighted regression produced asymmetric results (63.6% and 0.25%). Even the high-recall hybrid lost most of its accuracy under rewording. The result supports access to the donor’s trained facts through the other model’s lower half. It does not establish that a standalone recipient acquired the facts or that the two models share the same algorithm.

[Methods](method.md) · [Initial run](run.py) · [Exploratory changes](simple.py) · [New assignment replication](rep.py) · [Unrelated calibration](generic.py)

Run each script via `uvx --python 3.12 modal run SCRIPT.py` from this directory with the existing cached models and fact panel. Run `python3 tables.py` and `python3 aggregate.py` to verify the summaries from local JSON. Each numbered direction uses 1 for Qwen upper and −1 for SmolLM2 upper. “Both” counts agents where both conflicting assignments were recalled correctly within a seed. All accuracy columns are percentages except “Both”. NLL is measured in nats per token.

## Original archive prompt

### SmolLM2 lower → Qwen upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 32.25 | 3.13 | 3.55 | 34.59 |
| ridge | 0.00 | 3.80 | 3 | 0.00 | 8.85 | 9.34 | 5.42 |
| orth | 0.00 | 0.00 | 0 | 0.00 | 13.60 | 13.53 | 0.00 |
| shuffle | 0.00 | 1.00 | 0 | 0.05 | 13.04 | 13.05 | 0.05 |
| neutral | 0.00 | 0.30 | 0 | 0.75 | 5.77 | 6.93 | 8.78 |


### Qwen lower → SmolLM2 upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 0.25 | 3.15 | 3.21 | 40.17 |
| ridge | 0.00 | 0.90 | 0 | 0.05 | 7.77 | 8.84 | 2.48 |
| orth | 0.00 | 0.00 | 0 | 0.00 | 8.70 | 8.91 | 3.70 |
| shuffle | 0.00 | 0.05 | 0 | 0.00 | 14.01 | 15.85 | 0.00 |
| neutral | 0.00 | 0.00 | 0 | 0.00 | 6.01 | 6.38 | 11.47 |

## Short prompt follow-up

### SmolLM2 lower → Qwen upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 43.50 | 3.13 | 3.82 | 31.88 |
| ridge | 0.00 | 1.75 | 0 | 1.40 | 6.86 | 9.30 | 3.12 |
| weighted | 0.00 | 47.85 | 264 | 16.60 | 3.58 | 4.41 | 26.38 |
| weak | 0.00 | 13.75 | 36 | 1.65 | 6.55 | 7.67 | 9.58 |
| template | 0.00 | 37.45 | 167 | 10.95 | 9.73 | 12.68 | 0.03 |
| shuffle | 0.00 | 1.15 | 1 | 0.60 | 13.60 | 13.57 | 0.00 |
| neutral | 0.00 | 5.20 | 2 | 1.60 | 4.10 | 4.75 | 22.69 |


### Qwen lower → SmolLM2 upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 23.05 | 3.15 | 3.20 | 40.14 |
| ridge | 0.00 | 1.40 | 0 | 1.00 | 7.73 | 9.45 | 3.10 |
| weighted | 0.00 | 44.75 | 265 | 8.70 | 3.92 | 3.96 | 31.07 |
| weak | 0.00 | 1.15 | 1 | 0.40 | 22.46 | 22.60 | 0.63 |
| template | 0.00 | 15.35 | 43 | 4.15 | 8.88 | 10.93 | 0.44 |
| shuffle | 0.00 | 0.90 | 0 | 0.90 | 15.31 | 15.15 | 0.95 |
| neutral | 0.00 | 1.90 | 2 | 1.05 | 4.86 | 4.88 | 23.15 |

## Replication, original prompt

### SmolLM2 lower → Qwen upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 99.95 | 999 | 13.75 | 3.13 | 3.56 | 35.06 |
| weighted | 0.00 | 63.60 | 428 | 2.55 | 4.12 | 4.56 | 24.52 |
| template | 0.00 | 72.60 | 575 | 4.15 | 9.14 | 10.48 | 1.67 |
| shuffle | 0.00 | 1.00 | 0 | 0.00 | 14.92 | 14.99 | 0.03 |
| wrong_names | 0.00 | 10.80 | 27 | 1.80 | 4.31 | 4.77 | 22.66 |
| neutral | 0.00 | 5.75 | 5 | 2.15 | 4.10 | 4.53 | 24.33 |


### Qwen lower → SmolLM2 upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 0.10 | 3.15 | 3.21 | 40.06 |
| weighted | 0.00 | 0.25 | 0 | 0.00 | 6.67 | 6.99 | 11.68 |
| template | 0.00 | 0.40 | 0 | 0.00 | 10.75 | 11.46 | 0.57 |
| shuffle | 0.00 | 0.20 | 0 | 0.00 | 9.58 | 10.04 | 3.00 |
| wrong_names | 0.00 | 0.30 | 0 | 0.00 | 12.52 | 12.74 | 2.18 |
| neutral | 0.00 | 0.00 | 0 | 0.00 | 4.86 | 4.93 | 23.26 |

## Replication, short prompt

### SmolLM2 lower → Qwen upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 43.60 | 3.13 | 3.84 | 31.58 |
| weighted | 0.00 | 50.95 | 296 | 15.85 | 3.58 | 4.44 | 26.52 |
| template | 0.00 | 59.00 | 399 | 12.05 | 8.15 | 12.45 | 0.52 |
| shuffle | 0.00 | 0.20 | 0 | 0.15 | 14.74 | 14.56 | 0.05 |
| wrong_names | 0.00 | 5.45 | 5 | 3.80 | 3.72 | 4.60 | 25.37 |
| neutral | 0.00 | 8.85 | 7 | 1.70 | 4.10 | 4.72 | 23.21 |


### Qwen lower → SmolLM2 upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 18.70 | 3.15 | 3.20 | 40.28 |
| weighted | 0.00 | 41.40 | 232 | 12.05 | 3.92 | 3.96 | 31.26 |
| template | 0.00 | 49.00 | 325 | 7.65 | 8.29 | 11.15 | 1.50 |
| shuffle | 0.00 | 0.00 | 0 | 0.00 | 9.38 | 9.49 | 2.42 |
| wrong_names | 0.00 | 4.65 | 7 | 2.00 | 4.01 | 4.05 | 30.07 |
| neutral | 0.00 | 1.40 | 2 | 0.70 | 4.86 | 4.89 | 23.39 |

## Short prompt, alternate calibration with replication labels

### SmolLM2 lower → Qwen upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 43.60 | 3.13 | 3.84 | 31.58 |
| weighted | 0.00 | 50.95 | 296 | 15.85 | 3.58 | 4.44 | 26.52 |
| story | 0.00 | 38.40 | 167 | 14.05 | 3.57 | 4.42 | 26.57 |
| price | 0.00 | 40.45 | 192 | 13.35 | 3.59 | 4.47 | 26.30 |
| word | 0.00 | 34.70 | 146 | 11.30 | 3.62 | 4.47 | 26.30 |
| neutral | 0.00 | 8.85 | 7 | 1.70 | 4.10 | 4.72 | 23.21 |


### Qwen lower → SmolLM2 upper

| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| donor | 0.00 | 100.00 | 1000 | 18.70 | 3.15 | 3.20 | 40.28 |
| weighted | 0.00 | 41.40 | 232 | 12.05 | 3.92 | 3.96 | 31.26 |
| story | 0.00 | 3.85 | 8 | 2.10 | 3.93 | 3.97 | 31.10 |
| price | 0.00 | 4.60 | 3 | 2.50 | 3.92 | 3.96 | 31.40 |
| word | 0.00 | 3.30 | 4 | 1.45 | 4.11 | 4.14 | 29.55 |
| neutral | 0.00 | 1.40 | 2 | 0.70 | 4.86 | 4.89 | 23.39 |

