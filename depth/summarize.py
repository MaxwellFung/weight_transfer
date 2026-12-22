from analyze import *
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

analyze()
rows = list(csv.DictReader(open("scores.csv")))


def subset(d, fixed, k="matched"):
    return sorted(
        [
            r
            for r in rows
            if int(r["direction"]) == d
            and r["bridge"] == k
            and (
                int(r["trained"]) == (7 if d == 1 else 6)
                if fixed
                else r["top"] == r["trained"]
            )
        ],
        key=lambda r: int(r["depth"]),
    )


def vec(rr, key):
    return np.array([float(r[key]) for r in rr])


def val(a):
    return f"{float(a):.2f}"


with open("results.md", "w") as f:

    def line(*args):
        print(*args, file=f)

    line("# How much of a question can a different model read?\n")
    line(
        "The source reads the question. The recipient learns the facts and produces the answer. A single affine map connects them at each cut. The bridge is refitted for each depth and frozen before the assignments are generated. [Procedure](protocol.md) · [All scores](scores.csv) · [Design log](PLAN.md)\n"
    )
    line("![Recall and depth](depth.png)\n")
    for fixed in [True, False]:
        line(
            "##",
            "Train the same final quarter at every cut"
            if fixed
            else "Train all recipient blocks after the handoff",
        )
        for d in (1, -1):
            line("\n###", "SmolLM2 → Qwen" if d == 1 else "Qwen → SmolLM2")
            line(
                "\n| Source blocks | Recipient blocks | Trained | Native % | Hybrid % | Range % | Both % | Reword % | Wrong names % | Story % | Prose only % | NLL before → after |"
            )
            line("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for m, n, w, s, p in zip(
                *(
                    subset(d, fixed, k)
                    for k in ["matched", "native", "wrong", "story", "prose"]
                )
            ):
                line(
                    "|",
                    " | ".join(
                        [
                            m["bottom"],
                            m["top"],
                            m["trained"],
                            val(n["exact"]),
                            val(m["exact"]),
                            val(m["min_acc"]) + "–" + val(m["max_acc"]),
                            val(m["both"]),
                            val(m["reword"]),
                            val(w["exact"]),
                            val(s["exact"]),
                            val(p["exact"]),
                            val(m["nll_before"]) + " → " + val(m["nll_after"]),
                        ]
                    ),
                    "|",
                )
    line(
        "\nRange spans the four assignments. Both requires correct responses to both conflicting assignments for a given key, averaged over two paired trials. Wrong names, story and prose only change the calibration data. NLL measures hybrid prose loss in nats per token before and after fact training. The 75% point is shared across designs. The last cut in the second comparison keeps three blocks in either recipient.\n"
    )
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, wspace=0.09, bottom=0.22, top=0.75)
fig.text(
    0.04,
    0.918,
    "Fact recall across model handoffs",
    fontsize=17,
    weight="bold",
    color="#102d42",
)
fig.text(
    0.04,
    0.85,
    "1,000 names, four assignments per setting. Whiskers span the observed assignments.",
    fontsize=10,
)
for d, ax in zip([1, -1], axes):
    for label, fixed, color, mark in [
        ("Train remaining blocks", False, "#ae481a", "o"),
        ("Train final quarter", True, "#007574", "s"),
    ]:
        rr = subset(d, fixed)
        x = vec(rr, "bottom") / (24 if d == 1 else 28)
        y = vec(rr, "exact")
        ax.errorbar(
            x,
            y,
            [y - vec(rr, "min_acc"), vec(rr, "max_acc") - y],
            fmt=mark + "-",
            lw=2,
            ms=5,
            color=color,
            capsize=3,
            label=label,
        )
    ax.set_title(
        "SmolLM2 reads → Qwen answers" if d == 1 else "Qwen reads → SmolLM2 answers",
        fontsize=11,
    )
    ax.set_ylim(-3, 104)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.89], ["0%", "25%", "50%", "75%", "~89%"])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlabel("Fraction of source blocks used", labelpad=8)
axes[0].set_ylabel("Full-vocabulary recall")
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
)
fig.savefig("depth.png", dpi=180)
