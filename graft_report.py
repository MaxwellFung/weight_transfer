from pathlib import Path
from statistics import mean
import json
from itertools import combinations

root = Path(__file__).parent
seeds = [989, 651, 823]


def read(k, s):
    return json.loads((root / f"{k}_{s}.json").read_text())


def key(ids):
    return ",".join(map(str, sorted(ids))) or "-"


B = range(1, 29)
A = range(30)
out = [
    "# Full fine-tuning and block transplants",
    "",
    "Qwen2.5-1.5B-Instruct learned three assignments of ten colors to the same 100 keys. All 1,543,714,304 parameters were trainable. Each AdamW step used all 100 prompts, learning rate 1e-5, zero weight decay, norm clipping at 1, FP32 weights and BF16 autocast on H100. Training stopped at 100 correct and mean cross-entropy below 0.01. Scores count full-vocabulary top-1 next-token matches. No training followed transplantation.",
    "",
    "## Whole blocks",
    "",
    "Block numbers start at 1. Each transplant copies the trained tensors into the original model, leaving the original tied embedding and output matrix and final norm intact. Rollback restores one original block in the otherwise fully trained donor. All singles, pairs and contiguous ranges were tested. Noncontiguous sets were searched greedily in both directions. These are sufficient sets selected on the training prompts, with no guarantee of global minimality.",
    "",
]


def table(head, rows):
    out.extend(
        [
            "| " + " | ".join(map(str, row)) + " |"
            for row in [head, ["---"] * len(head), *rows]
        ]
        + [""]
    )


rows = []
sets = []
word = []
cov = []
gains = {i: [] for i in B}
solo = {i: [] for i in B}
roll = {i: [] for i in B}
for seed in seeds:
    r, m = read("graft", seed), read("marginal", seed)
    assert all(r[k] == m[k] for k in ("log", "keys", "y", "forms", "repo"))
    q = r["scores"]

    def h(k):
        return q[k]["hits"]

    def best(n):
        return max(
            (key(t) for t in combinations(B, n)), key=lambda k: (h(k), -q[k]["loss"])
        )

    a, b = best(1), best(2)
    w = next(
        v
        for n, v in sorted(r["intervals"].items(), key=lambda z: int(z[0]))
        if h(v) == 100
    )
    t = r["paths"]["blocks_100"][0]
    ids = t.split(",")
    n = len(ids)
    assert h(t) == 100 and all(h(key(set(map(int, ids)) - {int(j)})) < 100 for j in ids)
    rand = [h(k) for k in r["random"][str(n)]]
    rows.append(
        [
            seed,
            r["log"][-1][0],
            h("-"),
            f"{a} ({h(a)})",
            f"{b} ({h(b)})",
            f"{w.split(',')[0]}–{w.split(',')[-1]} ({len(w.split(','))})",
            n,
            f"{mean(rand):.1f} ({min(rand)}–{max(rand)})",
        ]
    )
    sets.append(f"- {seed} · " + ", ".join(ids))
    for i in B:
        solo[i].append(h(str(i)))
        roll[i].append(h(key(set(A) - {i})))
    assert min(x[-1] for x in roll.values()) == 100
    base = set(q["-"]["correct"])

    def covered(n):
        return len(
            set().union(*(q[key(t)]["correct"] for t in combinations(B, n))) - base
        )

    cov.append([seed, 100 - len(base), covered(1), covered(2)])
    for c in m["curves"]:
        assert sorted(x[0] for x in c[1:]) == list(B) and c[-1][1] == 100
        for prev, cur in zip(c, c[1:]):
            gains[cur[0]].append(cur[1] - prev[1])
    for tag in [
        "attention",
        "mlp",
        "attention+mlp",
        "attention+norm+outside",
        "attention+mlp+norm+outside",
    ]:
        word.append([seed, tag, *[x["hits"] for x in m["components"][tag]]])
    word.append(
        [
            seed,
            f"Selected {n} blocks",
            100,
            *[x["hits"] for x in r["detail"][t]["wording"]],
        ]
    )
table(
    [
        "Seed",
        "Steps",
        "Base",
        "Best block (hits)",
        "Best pair (hits)",
        "Shortest perfect range (size)",
        "Selected size",
        "Random same size, mean (range)",
    ],
    rows,
)
out.extend(
    sets
    + [
        "",
        "Removing any one block from each listed set lost at least one answer. Restoring any single block in the full donor preserved all 100 answers in every run. Random controls use 32 subsets per size.",
        "",
        "## Individual associations",
        "",
        "For each originally wrong key, how often did at least one candidate get it right? This allows a different winning subset per key. Searching 28 singles or 378 pairs across ten possible colors can produce many accidental matches. These counts cannot identify a storage site.",
        "",
    ]
)
table(["Seed", "Base misses", "Covered by any single", "Covered by any pair"], cov)
out.extend(
    [
        "## Component transplants",
        "",
        "Each component spans all 28 blocks. Outside includes the tied embedding and head and final norm. Norm denotes block norms. The second run of training reproduced every logged loss and hit count. Each column uses the same 100 keys.",
        "",
    ]
    + [f"- {i} · `{f.replace(chr(10), r' / ')}`" for i, f in enumerate(r["forms"][:3])]
    + [""]
)
table(["Seed", "Trained components", "0 (trained)", "1", "2"], word)
out.extend(
    [
        "## Contribution by block",
        "",
        "Scores are ordered by seed 989, 651, 823. Mean gain counts the net change in correct answers when inserting a block, averaged over 16 random orders and their reversals for each assignment. Orders are shared across assignments. Gains depend on the other blocks present. Small differences in rank may reflect sampling noise.",
        "",
    ]
)
table(
    ["Block", "Alone", "Donor after rollback", "Mean gain per 100"],
    [
        [
            i,
            " / ".join(map(str, solo[i])),
            " / ".join(map(str, roll[i])),
            f"{mean(gains[i]):.2f}",
        ]
        for i in B
    ],
)
out.extend(
    [
        "[Block search](full_graft.py) · [Component tests and insertion orders](marginal.py) · [Report generator](graft_report.py)",
        "",
    ]
    + [
        f"- [{s} block scores](graft_{s}.json) · [Components and orders](marginal_{s}.json)"
        for s in seeds
    ]
)
(root / "GRAFT.md").write_text("\n".join(out) + "\n")
