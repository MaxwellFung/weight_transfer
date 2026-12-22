from pathlib import Path
import json, numpy as np

root = Path(__file__).parent


def read(mode, d):
    return json.loads((root / f"r1_{mode}_{d}.json").read_text())


dirs = ["Qwen", "HuggingFaceTB"]
names = ["Qwen → SmolLM2", "SmolLM2 → Qwen"]
ms = [read("maps", d) for d in dirs]
tasks = ms[0]["tasks"]
out = [
    "# First round of cross-model transplants",
    "",
    "Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. Direction always denotes donor → recipient. Both models frozen except the donor’s final down projection for the fact experiment. Block numbers below are one-based.",
    "",
]


def table(h, rs):
    for r in [h, ["---"] * len(h), *rs]:
        out.append("| " + " | ".join(map(str, r)) + " |")
    out.append("")


def arr(q):
    return np.asarray(q["h"]).reshape(10, 32)


def h(q):
    return arr(q)[:, 16:].mean() * 100


def loss(q):
    return np.array(q["loss"]).reshape(10, 32)[:, 16:].mean()


def stats(m, p, sl):
    base = arr(m["base"])[:, sl].mean(1)
    a = np.array([base - arr(q)[:, sl].mean(1) for q in m[p]])
    return a


def center(a):
    return a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()


def corr(a, b):
    return np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b))


out += [
    "## Capability maps",
    "",
    "32 prompts per task, first 16 for selection and last 16 for evaluation. Full-vocabulary first token except forced-choice is/are. Multiplication scores the first digit only. Block skip preserves the residual stream. Attention or MLP ablation zeros the branch output. The table uses all 32 for a descriptive baseline.",
    "",
]
table(
    ["Task", "Qwen /32", "SmolLM2 /32"],
    [[t, *[arr(m["base"])[i].sum() for m in ms[::-1]]] for i, t in enumerate(tasks)],
)
out += [
    "Each cell is the accuracy drop when skipping one component on one task. We subtract the row and column means and restore the grand mean to remove general layer importance and average task sensitivity. We interpolate the 24-layer model onto the 28-layer depth grid. Compare pooled map correlations with 5,000 task-label permutations, one-sided. Split-half correlations measure within-model stability. These exploratory tests use dependent tasks.",
    "",
]
assert ms[1]["L"] == 28
rs = []
for p in ["block", "attn", "mlp"]:

    def profile(m, sl):
        a = center(stats(m, p, sl))
        return np.array(
            [
                np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(a)), z)
                for z in a.T
            ]
        ).T

    a, b = [profile(m, slice(None)) for m in ms]
    v = corr(a, b)
    rng = np.random.default_rng(411)
    null = np.array([corr(a, b[:, rng.permutation(10)]) for _ in range(5000)])
    rs.append(
        [
            p,
            round(v, 3),
            round((1 + sum(null >= v)) / 5001, 4),
            *[
                round(corr(profile(m, slice(16)), profile(m, slice(16, None))), 3)
                for m in ms[::-1]
            ],
        ]
    )
table(
    [
        "Component",
        "Cross-model r",
        "Permutation p",
        "Qwen halves r",
        "SmolLM2 halves r",
    ],
    rs,
)
print(rs)
for di, d in enumerate(dirs):
    m = ms[di]
    s = read("swap", d)
    q = s["scores"]
    base = s["base"]
    out.extend(
        [
            "## " + names[di],
            "",
            "### Whole block substitution",
            "",
            "Mean score on the 160 held-out prompts. Each of the single replacements uses the nearest relative donor depth, averaged equally over all recipient sites. Larger replacements use contiguous central blocks. Ridge uses separate input and branch-output regressions at each depth on 512 neutral anchor prompts. Embed uses one shared rectangular orthogonal map from 3,072 matched vocabulary rows. Direct crops or pads, shuffle permutes anchor pairings. NLL is in nats per target token, including unrestricted loss for agreement.",
            "",
        ]
    )
    rs = []

    def row(n, tag, qq, skip):
        return [
            n,
            tag,
            round(np.mean([h(z) for z in qq]), 2),
            round(np.mean([loss(z) for z in qq]), 3),
            sum(h(z) > h(sk) for z, sk in zip(qq, skip)),
        ]

    rs.append(["0", "original", round(h(base), 2), round(loss(base), 3), "—"])
    for tag in ["skip", "embed", "direct", "shuffle", "ridge"]:
        skip = m["block"]
        qq = skip if tag == "skip" else [q[z[tag]] for _, _, z in s["blocks"]]
        rs.append(row(1, tag, qq, skip))
    for n, t in s["multi"].items():
        for tag, v in {"skip": "skip" + n, **t}.items():
            rs.append(row(n, tag, [q[v]], [q["skip" + n]]))
    table(["Blocks", "Method", "Score %", "NLL", "Sites beating skip"], rs)
    print(names[di], str(rs[:6]).replace("np.float64", ""))
    sc = read("scale", d)
    assert sc["base"]["h"] == m["base"]["h"]
    changes = [int((arr(sc["scores"][z]) != arr(base)).sum()) for z in sc["checks"]]
    out += [
        "### Post-hoc scale check",
        "",
        "We independently match the RMS of projected residual inputs and native donor updates to their respective reference scales using 512 neutral examples per depth. This adds two layer-specific scalars. It does not match observed outputs on evaluation prompts. Re-inserting the recipient’s own block with identity maps at first, middle and last positions changed "
        + str(changes)
        + " correctness flags out of 320 each (BF16 summation order differs).",
        "",
    ]
    table(
        ["Blocks", "Adjusted map", "Score %", "NLL", "Sites beating skip"],
        [
            row(1, tag, [sc["scores"][z[tag]] for _, _, z in sc["blocks"]], m["block"])
            for tag in ("embed", "shuffle", "direct")
        ],
    )
    out += [
        "### Attempted recovery",
        "",
        "Each task and component type selects its most selective site per model on the discovery half (target drop minus mean drop on remaining tasks). Each model must score at least 50% before ablation, lose at least 12.5 points and have selectivity at least 10 points. Rows use only the evaluation half. The wrong site is half a model away. Selection does not guarantee specificity on this half. An attention replacement includes donor input norm, an MLP replacement keeps recipient norm. Each score counts hits out of 16. Other-task change compares matched transplant with intact recipient on the remaining 144 prompts.",
        "",
    ]
    rs = []
    for p, i, k, j, trial in s["repair"]:

        def hits(z):
            return int(arr(z)[i, 16:].sum())

        values = [hits(q[trial[u]]) for u in ["target", "depth", "wrong", "shuffle"]]
        impact = (
            np.delete(arr(q[trial["target"]]) - arr(base), i, axis=0)[:, 16:].mean()
            * 100
        )
        rs.append(
            [
                tasks[i],
                p,
                k + 1,
                j + 1,
                hits(base),
                hits(m[p][j]),
                *values,
                round(impact, 1),
            ]
        )
    table(
        [
            "Task",
            "Type",
            "From",
            "To",
            "Base",
            "Skip",
            "Matched",
            "Depth",
            "Wrong",
            "Shuffle",
            "Other Δ pp",
        ],
        rs,
    )
    g = np.array([z[4:10] for z in rs])
    print(
        "repair",
        len(g),
        g.sum(0),
        sum((g[:, 2] > g[:, 1]) & (g[:, 2] > g[:, 3:].max(1))),
        "losses",
        sum(g[:, 0] > g[:, 1]),
    )
    out += [
        "### Factual recall",
        "",
        "Full-vocabulary first-token hits. Two balanced assignments reuse 100 keys. The 1,000-key assignment includes those 100. Donor receives up to 80 steps of AdamW on the final down projection. A follow-up allows 400 steps for 1,000 and adds input-scale and prompt-matched calibration. We score cached final-token states with the complete transformed gate, up and down projections and the frozen recipient final norm and head. Raw uses embedding alignment alone. Embed adds one neutral output RMS scale, inputscale also adjusts input RMS. Rot and ridge use layer-specific activations on 1,024 neutral prompts. Context uses disjoint codebook anchors without answers, context_embed uses these on input only. Pre means before training the donor, delta adds just the projected change to the original MLP output. Flips are prediction changes on 200 article prompts per run.",
        "",
    ]
    rs = []
    for mode in ["facts", "check"]:
        if not (root / f"r1_{mode}_{d}.json").exists():
            continue
        f = read(mode, d)
        assert f["keys"] == s["keys"]
        for n, results in [(200, f["results"][:2]), (1000, f["results"][2:])]:
            if mode == "facts" and n == 1000 and (root / f"r1_check_{d}.json").exists():
                continue

            def tot(tag, j=0):
                return sum(
                    r["tests"][tag][j]["hits"] if j != 2 else r["tests"][tag][2]
                    for r in results
                )

            for key in list(f["scales"]) + ["raw"]:
                if (
                    mode == "check"
                    and n == 200
                    and key not in ["context", "context_embed", "inputscale"]
                ):
                    continue
                vals = [
                    n,
                    key,
                    sum(r["donor"][0] for r in results),
                    tot("base"),
                    tot(key + "_pre"),
                    tot(key + "_trained"),
                    tot(key + "_delta"),
                    tot(key + "_trained", 1),
                    tot(key + "_trained", 2),
                ]
                rs.append(vals)
    table(
        [
            "Trials",
            "Map",
            "Donor",
            "Base",
            "Pre",
            "Trained",
            "Delta",
            "Reworded",
            "Flips",
        ],
        rs,
    )
    f = read("check", d)
    r1, r2, r3 = f["results"]
    diff = np.array(r1["y"]) != np.array(r2["y"])
    out += [
        "### Does changing the donor change the answer?",
        "",
        f"On the {diff.sum()} keys with contradictory assignments, both predictions must match their respective donors. For 1,000 keys, the ten-way test restricts predictions to the balanced color set (chance 100/1,000). The unrestricted null gives the expected count if labels were permuted, holding predictions fixed.",
        "",
    ]
    rows = []
    for k in [
        "raw",
        "embed",
        "shuffle",
        "direct",
        "rot",
        "ridge",
        "inputscale",
        "context",
        "context_embed",
    ]:

        def acc(r):
            return (
                np.array(r["tests"][k + "_trained"][0]["pred"])
                == np.array(f["labels"])[r["y"]]
            )

        raw = r3["tests"][k + "_trained"][0]
        rows.append(
            [
                k,
                int((diff & acc(r1) & acc(r2)).sum()),
                raw["hits"],
                round(np.isin(raw["pred"], f["labels"]).sum() / 10, 1),
                raw["choice"],
            ]
        )
    table(["Map", "Both correct", "Raw /1,000", "Null hits", "Ten-way /1,000"], rows)
out += [
    "## Limits and reproduction",
    "",
    "These are exploratory results for two models of different widths and depths. Relative depth need not identify corresponding circuits. Low baseline scores, dependence among prompts and residual bypasses limit interpretation. A successful replacement must improve on skipping and survive mismatched donor controls. The task scores do not measure general language preservation.",
    "",
    "Run `uvx --python 3.12 modal run round1.py --mode MODE` for facts, maps, swap, check and scale in this directory. Swap and scale read maps. Model revisions are pinned in the script and require the cached Modal volume. Generate this report with `uv run --with numpy python round_report.py`.",
    "",
]
(root / "ROUND1.md").write_text("\n".join(out) + "\n")
