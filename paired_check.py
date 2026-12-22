"""Exploratory paired reassignment test. Score full-vocabulary predictions."""

import itertools
import json
from pathlib import Path

root = Path(__file__).parent
lines = [
    "# Does the answer follow a changed donor assignment?",
    "",
    "Compare each pair of the three codebooks wherever a key changed color. Require the recipient's unrestricted top prediction to be correct under both donor updates. Comparisons reuse 100 keys and are dependent. This is a post-hoc check. The direct-training control supplies only the ground-truth token IDs for scoring. It has perfect accuracy and does not enter alignment or transfer.",
    "",
    "| Donor | Map | Both correct | Different assignments |",
    "|---|---|---:|---:|",
]
for tag in ["Qwen", "HuggingFaceTB"]:
    v, d = [
        json.loads((root / f"{name}_{tag}.json").read_text())
        for name in ("variation", "installed")
    ]
    assert v["keys"] == d["keys"] and v["colors"] == d["colors"]
    a, b = v["results"], d["results"]
    pairs = [
        (i, j, l)
        for i, j in itertools.combinations(range(3), 2)
        for l in range(100)
        if a[i]["y"][l] != a[j]["y"][l]
    ]
    for k in ["usual_center_4", "usual_shuffle_4"]:
        correct = []
        for r, s in zip(a, b, strict=True):
            gold = s["direct"]["scores"][0]
            assert r["y"] == s["y"] and gold["exact"] == 100
            scores = r[k]["scores"][0]
            hits = [
                x == y
                for x, y in zip(scores["prediction"], gold["prediction"], strict=True)
            ]
            assert sum(hits) == scores["exact"]
            correct.append(hits)
        n = sum(correct[i][l] and correct[j][l] for i, j, l in pairs)
        lines.append(f"| {tag} | {k} | {n} | {len(pairs)} |")
(root / "PAIRED.md").write_text("\n".join(lines) + "\n")
