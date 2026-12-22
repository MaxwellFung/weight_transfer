# Can one model read a question for another?

**SmolLM2’s first half supported 52.8–58.5% recall across five Qwen recipients.** Each recipient learned the facts in its own final quarter, after calibration. Reversing the direction lowered median recall from 55.8% to 24.8%. The 1.5B instruct pairing scored 56.9% this time, versus 63.1% on the original profiles.

Across 34 cross-family pairings, median recall was 15.4%. Every pairing beat its mismatched-name control on average, but three gains were under one percentage point with pointwise bootstrap intervals spanning zero. The 22 within-family pairings reached a median of 63.3%, including closely related Qwen checkpoints. These 56 comparisons share eight checkpoints.

**The strongest evidence is for a template-specific handoff.** Cross-family median recall fell to 3.4% with prose-only calibration. Rewording the questions reduced matched recall to 1.2%, with intact recipients also struggling at 5.2%. The experiment demonstrates communication across the model boundary. The answering half retains the learned facts throughout.

[Pairing matrices and controls](tables.md) · [Protocol](protocol.md) · [Scores and intervals](scores.csv) · [Training](sweep.py) · [Analysis](analyze.py)
