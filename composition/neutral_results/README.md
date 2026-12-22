# Can Qwen apply the operator without learning on color-labeled prompts?

Yes. With Data: on every Qwen operator-training prompt and every plain donor state target, the graft answered 1,505/2,632 (57.2%) of the original comparison questions exactly. The colored reference answered 1,902/2,632 (72.3%). Both used the archived paper rotation.

| Qwen training prefix | Donor’s plain state target | State-matched graft | Output-only graft | Intact Qwen on plain decoded numbers |
|---|---|---:|---:|---:|
| Red:/Blue: | Red:/Blue: | 1,902/2,632 (72.3%) | 0/2,632 (0.0%) | 2,572/2,632 (97.7%) |
| Data: | Red:/Blue: | 1,603/2,632 (60.9%) | 0/2,632 (0.0%) | 2,558/2,632 (97.2%) |
| Red:/Blue: | Data: | 1,744/2,632 (66.3%) | 0/2,632 (0.0%) | 2,572/2,632 (97.7%) |
| Data: | Data: | 1,505/2,632 (57.2%) | 0/2,632 (0.0%) | 2,558/2,632 (97.2%) |

## What was held fixed

SmolLM2 still learned the two color-dependent digit codes. Its input at test included the color and the operator instruction. Qwen2.5 learned the four operators using ordinary numbers. We replaced only the prefix in its 4,096 solved training examples. The neutral donor target used the original SmolLM2 on the decoded list with the prefix Data:. Its operator-free decoding examples and output targets stayed fixed. The tokenizers kept field positions identical. The existing state loss gives additional weight to changed tokens, including the prefix when the target is neutral.

We used all three original assignments (2281, 2293, 2309), split, training budgets, and prompt format. The primary mask was fixed by the original paper before this experiment. It selects 658 lists times four operations. Scores require the entire greedy answer and a correct stop. Alternative denominators, per-seed results, and paired color switches are printed by neutral_report.py. The prose/transformation calibration and base-model pretraining were not color-free. The interface was calibrated on colored questions with random continuations before assigning any meanings.

Across all 3,072 held-out questions the fully neutral graft scored 1,766/3,072 (57.5%). Qwen given the raw operands in its native neutral format scored 46/2,632 (1.7%) against the decoded targets on the primary cohort. Performance on the correct intermediates is in the table.

## Reproduction

Run python3 neutral_report.py from composition/. The script checks equality of rotation digests, operand banks, codes, and operator assignments before scoring. The four main sets of JSON files are in neutral_results/. Early runs occasionally regenerated a numerically different rotation. These are archived in alternate_maps/ and excluded from the primary report. The final runs used the paper’s rotation, verified by the digest of its tensors (0c8998646cd953834e7f190af2edeb6e10b8887fa62f69425e612eb006af7ffc). A copy of the serialized rotation is in frozen_rotation.pt. For recomputation on Modal use neutral_run.py::locked with that file on the project's volume under neutral-prefix-maps/<tensor digest>.pt.
