"""uv run --with matplotlib figure.py"""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from pathlib import Path

m = {
    (r["study"], r["reader"], r["answerer"], r["test"], r["metric"]): float(
        r["percent"]
    )
    for r in csv.DictReader(open("means.csv"))
}
data = list(csv.DictReader(open("scores.csv")))
fig, axes = plt.subplots(
    1, 3, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.14, 1, 1.05]}
)
navy = "#162c43"
teal = "#097762"
ink = "#364b60"
plt.rcParams.update({"font.size": 10, "text.color": navy})
fig.subplots_adjust(top=0.73, bottom=0.23, left=0.038, right=0.985, wspace=0.45)
fig.text(
    0.036,
    0.911,
    "Can two language models learn different parts of the same task?",
    fontsize=18,
    weight="bold",
)
fig.text(
    0.036,
    0.83,
    "Exact answer including the stop token   /   Original wording   /   One frozen affine map per direction",
    color=ink,
    fontsize=11,
)


def heading(ax, label):
    ax.set_title(label, loc="left", fontsize=12, weight="bold", pad=12)


a, b, c = axes
heading(a, "A    Independently trained halves")
a.set_xlim(0, 3)
a.set_ylim(3, 0)
a.set_xticks([0.5, 1.5, 2.5], ["Rule set 1", "Rule set 2", "Rule set 3"])
a.set_yticks([0.5, 1.5, 2.5], ["Code 1", "Code 2", "Code 3"])
for row in data:
    if (row["study"], row["test"], row["metric"]) != ("cross", "0", "hybrid"):
        continue
    x = int(row["rule_set_or_wide"])
    y = int(row["seed_or_code"])
    v = float(row["percent"])
    a.add_patch(
        patches.Rectangle(
            (x, y), 1, 1, facecolor=teal, alpha=v / 100, edgecolor="white", lw=3
        )
    )
    a.text(
        x + 0.5,
        y + 0.5,
        f"{v:.1f}%",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=12,
    )
for ax in axes:
    ax.tick_params(length=0, labelsize=9, labelcolor=ink)
    for edge in ax.spines.values():
        edge.set_visible(False)


def bar(ax, labels, values):
    ax.set_xlim(0, 121)
    ax.set_ylim(len(values) - 0.5, -0.5)
    for i, (v, l) in enumerate(zip(values, labels)):
        color = teal if i == 0 else "#647f99"
        ax.barh(i, 100, height=0.49, color="#e6ecef")
        ax.barh(i, v, height=0.49, color=color)
        ax.text(
            v + 2, i, f"{v:.1f}", va="center", fontsize=10, color=color, weight="bold"
        )
    ax.set_yticks(range(len(values)), labels)
    ax.set_xticks([])


heading(b, "B    Which states matter?")
bar(
    b,
    [
        "Full input",
        "Digits only",
        "All except digits",
        "Last cue only",
        "Untrained reader",
    ],
    [
        m["confirm", "sm", "q3b", "0", x]
        for x in ("greedy", "operand_only", "except_operand", "last", "untrained")
    ],
)
heading(c, "C    What did the map see?")
bar(
    c,
    [
        "Matched",
        "128 prompts",
        "New wording",
        "No continuation",
        "New symbols",
        "Prose only",
    ],
    [
        m["controls", "sm", "q3b", "0", x]
        for x in ("greedy", "small", "other_format", "bare", "unseen_symbols", "prose")
    ],
)
fig.text(
    0.037,
    0.065,
    "SmolLM2 → Qwen3.  A uses a shared test split for all nine combinations.  B and C average three other code and rule assignments.",
    color=ink,
    fontsize=10,
)
fig.savefig("composition.png", dpi=170)
