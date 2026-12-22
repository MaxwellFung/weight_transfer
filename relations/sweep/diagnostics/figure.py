import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import csv
import numpy as np
from scipy.stats import spearmanr

stats = list(csv.DictReader(open("means.csv")))
pairs = [r for r in csv.DictReader(open("pairs.csv")) if r["cross"] == "True"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
colors = ["#136a70", "#bd4a22"]
for ax in axes:
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbc6cc")
    ax.grid(axis="y", color="#dde5ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=9)
for i, (dst, name) in enumerate([("q15", "Qwen2.5 1.5B"), ("sm", "SmolLM2 1.7B")]):
    for ax, pos in zip(axes[:2], ["name", "suffix"]):
        r = [
            next(
                row
                for row in stats
                if row["dst"] == dst and row["test"] == f"follow_{j}_{pos}"
            )
            for j in range(4)
        ]
        x = [0, 25, 50, 75]
        ax.plot(
            x,
            [float(a["mean"]) for a in r],
            color=colors[i],
            lw=2.4,
            marker="o",
            label=name,
        )
        ax.fill_between(
            x,
            [float(a["low"]) for a in r],
            [float(a["high"]) for a in r],
            color=colors[i],
            alpha=0.15,
        )
        ax.set_xticks(x, [str(j) + "%" for j in x])
        ax.set_ylim(-3, 105)
        ax.set_xlabel("Depth of swap", labelpad=8)
        ax.set_yticks(range(0, 101, 20), [str(j) + "%" for j in range(0, 101, 20)])
axes[0].set_ylabel("Answers following the swapped person", fontsize=10)
axes[0].legend(frameon=False, fontsize=9, loc="lower left")
for ax, title in zip(
    axes,
    ["Swap only the name", "Swap only later positions", "Predict cross-family recall"],
):
    ax.set_title(title, loc="left", fontweight="bold", pad=12, fontsize=12)
ax = axes[2]
for label, cond, c in [
    (
        "Qwen & SmolLM2",
        lambda r: (
            "sm" in (r["src"], r["dst"])
            and not any(t.startswith("p") for t in (r["src"], r["dst"]))
        ),
        colors[0],
    ),
    (
        "Pairs with Pythia",
        lambda r: any(t.startswith("p") for t in (r["src"], r["dst"])),
        "#63768e",
    ),
]:
    subset = [r for r in pairs if cond(r)]
    ax.scatter(
        [float(r["name_cos"]) for r in subset],
        [float(r["old"]) for r in subset],
        label=label,
        c=c,
        alpha=0.8,
        s=35,
    )
ax.set_xlabel("Centered name cosine", labelpad=8)
ax.set_ylabel("Transferred recall", fontsize=10)
ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.subplots_adjust(top=0.84, bottom=0.24, wspace=0.39, left=0.065, right=0.98)
fig.text(
    0.065,
    0.046,
    "Left and center show intact recipients trained on fictional facts. Shading spans four assignments. Right shows 34 directed hybrids sharing eight checkpoints.",
    fontsize=9,
    color="#495d68",
)
fig.savefig("handoff.png", dpi=180)
