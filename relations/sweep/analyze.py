from pathlib import Path
import json, csv
import numpy as np

repos = json.loads(Path("models.json").read_text())
order = "q05 q15 q30 base q3b sm p16 p41".split()


def family(tag):
    return "Pythia" if tag.startswith("p") else "SmolLM2" if tag == "sm" else "Qwen"


rows = []
shared = None
rng = np.random.default_rng(3120)
bs = rng.multinomial(250, [1 / 250] * 250, 10000) / 250
for dst in order:
    if not Path(dst + ".json").exists():
        continue
    d = json.loads(Path(dst + ".json").read_text())
    assert d["repos"] == repos and len(d["runs"]) == 4
    decode = dict(zip(d["answer_ids"], d["answers"]))
    gold = np.array([r["gold"] for r in d["runs"]])
    data = (d["keys"], [[decode[w] for w in rr] for rr in gold])
    if shared is None:
        shared = data
    assert data == shared and (gold[::2] != gold[1::2]).all()

    def hit(k, j="0", pre=False):
        pred = np.array([(d["pre"] if pre else r["post"])[k][j] for r in d["runs"]])
        return (pred == gold).reshape(4, 4, 250) * 100.0

    for src in order:
        if src == dst:
            continue
        k = src + "_matched"
        x = hit(k)
        wrong = hit(src + "_wrong")
        prose = hit(src + "_prose")
        lo, hi = np.percentile(bs @ (x - wrong).mean((0, 1)), [2.5, 97.5])
        row = dict(
            source=src,
            recipient=dst,
            cross=family(dst) != family(src),
            native=hit("native").mean(),
            pre=hit(k, pre=True).mean(),
            matched=x.mean(),
            wrong=wrong.mean(),
            prose=prose.mean(),
            gain=x.mean() - wrong.mean(),
            gain_lo=lo,
            gain_hi=hi,
            reword=hit(k, "1").mean(),
            native_reword=hit("native", "1").mean(),
            both=np.minimum(x[::2], x[1::2]).mean(),
            all4=x.min(1).mean(),
            **dict(zip(["color", "animal", "job", "city"], x.mean((0, 2)))),
            **{f"run{i}": v.mean() for i, v in enumerate(x)},
        )
        learned = hit("native") > 0
        row["matched_given_native"] = x[learned].mean()
        row["wrong_given_native"] = wrong[learned].mean()
        row["wins_over_wrong"] = int((x.mean((1, 2)) > wrong.mean((1, 2))).sum())
        rows.append(row)
if not rows:
    quit()
with open("scores.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(
        [
            {
                k: round(float(v), 4) if isinstance(v, np.floating) else v
                for k, v in r.items()
            }
            for r in rows
        ]
    )
for cross in [True, False]:
    s = [r for r in rows if r["cross"] == cross]
    if s:
        print(
            cross,
            len(s),
            {
                k: round(float(np.median([r[k] for r in s])), 3)
                for k in list(s[0])[3:17]
            },
            sum(r["gain_lo"] > 0 for r in s),
        )
for dst in order:
    s = [r for r in rows if r["recipient"] == dst]
    if s:
        print(
            dst,
            "native",
            s[0]["native"],
            " ".join(f"{r['source']}={r['matched']:.1f}" for r in s),
        )
if len(rows) != 56:
    quit()
lines = []


def table(headers, body):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "---|" * len(headers))
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    lines.append("")


names = dict(
    q05="Q2.5 0.5",
    q15="Q2.5 1.5",
    q30="Q2.5 3",
    base="Q2.5 1.5 base",
    q3b="Q3 1.7 base",
    sm="Smol 1.7",
    p16="Pythia .16",
    p41="Pythia .41",
)
lines.append(
    "## Exact recall by pairing (%)\n\nRows supply the first half. Columns supply the answering half. Intact scores use the recipient’s own first half. Sizes are in billions of parameters. Qwen2.5 and SmolLM2 use instruct checkpoints unless marked base.\n"
)


def mat(metric, control):
    data = {(r["source"], r["recipient"]): r[metric] for r in rows}
    native = {r["recipient"]: r[control] for r in rows}
    table(
        ["First half ↓ / Second half →"] + [names[k] for k in order],
        [
            [names[src]]
            + ["—" if src == dst else f"{data[src, dst]:.2f}" for dst in order]
            for src in order
        ]
        + [["**Intact**"] + [f"{native[d]:.2f}" for d in order]],
    )


mat("matched", "native")
lines.append(
    "## Controls and generalization\n\nEach entry is a median across directed pairs, in percent. The “Both assignments” score requires the correct answer to the same request under each of two conflicting assignments.\n"
)


def stats(s):
    return [str(len(s))] + [
        f"{np.median([r[k] for r in s]):.2f}"
        for k in [
            "native",
            "pre",
            "matched",
            "wrong",
            "prose",
            "both",
            "reword",
            "native_reword",
        ]
    ]


groups = [
    ("Cross-family", [r for r in rows if r["cross"]]),
    ("Within family", [r for r in rows if not r["cross"]]),
]
for a in ["Qwen", "Pythia", "SmolLM2"]:
    for b in ["Qwen", "Pythia", "SmolLM2"]:
        if a != b:
            groups.append(
                (
                    a + " → " + b,
                    [
                        r
                        for r in rows
                        if family(r["source"]) == a and family(r["recipient"]) == b
                    ],
                )
            )
table(
    [
        "Group",
        "Pairs",
        "Intact",
        "Before training",
        "Matched",
        "Mismatched",
        "Prose only",
        "Both assignments",
        "Reworded",
        "Intact reworded",
    ],
    [[label] + stats(s) for label, s in groups],
)
lines.append("## Reworded prompts (%)\n")
mat("reword", "native_reword")
Path("tables.md").write_text("\n".join(lines))
