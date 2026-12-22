import json, csv, numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

r = json.load(open("score.json"))
names = ["Qwen2.5 1.5B", "SmolLM2", "EuroLLM", "Qwen2.5 7B", "Qwen3", "Phi-2"]
items = sorted(
    [(k[2:], v) for k, v in r.items() if k.startswith("5-")],
    key=lambda q: q[1]["matched"][0],
    reverse=True,
)
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(11.8, 6.7), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]}
)
fig.subplots_adjust(left=0.247, right=0.96, top=0.80, bottom=0.15, wspace=0.13)
fig.text(
    0.034,
    0.929,
    "Can weights predict what happens when a head is disabled?",
    weight="bold",
    fontsize=18,
    color="#112938",
)
fig.text(
    0.035,
    0.878,
    "Six language models   /   20 pairs selected by weights per comparison   /   48 fresh WikiText-2 passages",
    fontsize=11,
    color="#456176",
)
with open("pairs.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "model_a",
            "model_b",
            "layer_a",
            "head_a",
            "layer_b",
            "head_b",
            "weight_cosine",
            "effect_correlation",
            "rank_in_b",
            "rank_in_a",
        ]
    )
    labels = []
    for y, (p, d) in enumerate(items):
        a, b = [int(i) for i in p]
        labels.append(names[a] + " × " + names[b])
        h, k = [int(np.load(f"effects{i}_5.npz")["H"]) for i in p]
        for i, j, *v in d["heads"]:
            w.writerow([names[a], names[b], *divmod(i, h), *divmod(j, k), *v])
        for x, col, m, label in [
            (d["matched"][0], "#0c776e", "o", "Matched"),
            (d["matched"][1], "#929fa8", "|", "Other selected partners"),
            (d["opposite"][0], "#bc4c26", "o", "Opposite"),
        ]:
            ax.scatter(
                x,
                y,
                color=col,
                marker=m,
                s=44,
                label=label if y == 0 else None,
                zorder=2,
            )
        bx.barh(y, d["global_hit"], height=0.56, color="#30648f")
        bx.text(
            d["global_hit"] + 0.012,
            y,
            f"{d['global_hit']:.1%}",
            va="center",
            fontsize=9,
        )
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
for x in [ax, bx]:
    x.spines[:].set_visible(False)
    x.tick_params(length=0, pad=6, labelcolor="#354d5d")
    x.grid(axis="x", alpha=0.2)
    x.set_axisbelow(True)
ax.set_title("Mean correlation of deletion effects", loc="left", fontsize=12, pad=12)
ax.legend(
    ncols=3,
    fontsize=8,
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.06),
    columnspacing=0.9,
    handletextpad=0.4,
)
bx.set_title("Closest match in the entire model", loc="left", fontsize=12, pad=12)
bx.set_xlim(0, 0.56)
bx.xaxis.set_major_formatter(PercentFormatter(1))
fig.text(
    0.035,
    0.022,
    "Each direction counts once per pair. Heads recur across comparisons. The blue bars show retrieval of the closest observed effect, not a successful transplant.",
    fontsize=9,
    color="#456176",
)
fig.savefig("alignment.png", dpi=165)
