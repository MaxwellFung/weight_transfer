from pathlib import Path
import json
from statistics import mean

root = Path(__file__).parent
out = [
    "# Can a single pre-MLP map carry a factual write?",
    "",
    "The donor and recipient process 4,000 matched archive prompts with disjoint calibration names. We fit a centered rectangular orthogonal map Q and scalar s using only activations just before the final MLP. A recipient row x enters the donor as s x Q + b, with b fixed by the two calibration means. The strict condition drops b. The MLP returns a residual increment through Qᵀ / s. This is the pseudoinverse of the linear map. No translation is applied to increments. The shuffled map permutes calibration pairs. No readout rows, target assignments, MLP outputs or MLP weight pairs are fitted in these maps. The donor writer itself uses its own output head to specify the target, as before.",
    "",
    "We fold the maps into transplanted gate, up and down projections. Gains multiply only the closed-form final down-projection change. Each pair of trials reuses the same 1,000 agents with balanced contradictory assignments over 100 possible passwords. Top-1 scores use the full vocabulary unless specified. The 100-way reference is 1% chance. The prior two-map comparison uses the same input transform and a separate output alignment on disjoint readout rows. This is an exploratory rerun on the same panel.",
    "",
    "Three controls replace the donor final MLP matrices with independent zero-mean Gaussian entries matching the RMS of each matrix. All upstream computation, tokenizer, residual stream, and final normalization and readout remain pretrained. Each random MLP learns its own down-projection edit. Before the matched-gain tests we tune a single scalar on donor acquisition alone using bisection, targeting the native donor at gain 1. No transfer result chooses this scalar. Raw controls omit that correction. Scores pooled across seeds do not represent independent test sets.",
    "",
]


def table(h, rows):
    for r in [h, ["---"] * len(h), *rows]:
        out.append("| " + " | ".join(map(str, r)) + " |")
    out.append("")


for code, name in [("01", "Qwen → SmolLM2"), ("10", "SmolLM2 → Qwen")]:
    d, w = [
        json.loads((root / f"{fn}_{code}.json").read_text()) for fn in ["tied", "whole"]
    ]
    assert d["keys"] == w["keys"] and d["answers"] == w["answers"]
    out += [
        "## " + name,
        "",
        f"Input scale {d['scale']:.5g}. On isolated donor answer vectors the tied output selected {d['answer_only']['tied'][0]}/100 unrestricted and {d['answer_only']['tied'][1]}/100 restricted. The shuffled control scored {d['answer_only']['shuffle'][0]}/100 and {d['answer_only']['shuffle'][1]}/100. No context or fact lookup enters this diagnostic.",
        "",
    ]
    v = d["variants"]
    rows = []
    for k, s in v.items():
        a = s["runs"]
        rows.append(
            [
                k if k != "0" else "pretrained",
                *[round(mean(q[h] for q in a) / 10, 2) for h in ["donor", "matched"]],
                *[round(q["factor"], 4) for q in a],
                *[s["address"][u] / 10 for u in ["tied", "strict", "shuffle"]],
            ]
        )
    table(
        [
            "Seed",
            "Donor raw %",
            "Donor matched %",
            "Gain A",
            "Gain B",
            "Tied address %",
            "No offset %",
            "Shuffled %",
        ],
        rows,
    )
    out += [
        "Address is a diagnostic of the largest of 1,000 ridge coefficients, before decoding the password. No address labels are supplied to the recipient. In the table below, 64× tied recall uses full forward passes with the installed weights, including the gain-matched random controls. Parenthetical diagnostics such as rewording and flips use cached final-layer inputs. Rewording uses a template excluded from calibration. Prose flips compare 2,048 next-token predictions with the original recipient.",
        "",
    ]
    rows = []
    for group, variants, adjust in [
        ("Pretrained", [v["0"]], False),
        ("Random raw", list(v.values())[1:], False),
        ("Random matched", list(v.values())[1:], True),
    ]:
        for m in ("tied", "strict", "shuffle"):
            for g in (
                [0, 1, 16, 64, 256, 1024] if m == "tied" and not adjust else [16, 64]
            ):
                a = [r["tests"][m + str(g)] for s in variants for r in s["runs"]]
                if adjust:
                    a = [q["adjusted"] for q in a]

                def pct(field, n=1000):
                    return round(100 * mean(q[field] for q in a) / n, 3)

                rows.append(
                    [
                        group,
                        m,
                        g,
                        pct("live" if "live" in a[0] else "hits"),
                        pct("choice"),
                        pct("reword"),
                        pct("flips", 2048),
                        round(mean(q["loss"] for q in a), 3),
                        "yes" if "live" in a[0] else "cached",
                    ]
                )
    table(
        [
            "MLP",
            "Map",
            "Edit gain",
            "Recall %",
            "100-way %",
            "Reword %",
            "Prose flips %",
            "Added NLL",
            "Installed",
        ],
        rows,
    )
    out += [
        "Previous full-MLP experiment with a separately fitted output map, input rotation plus offset, gain 64: "
        + str(sum(a["rotation_64"]["installed"] for a in w["results"]) / 20)
        + "% recall.",
        "",
    ]
    u = json.loads((root / f"untied_{code}.json").read_text())
    assert u["keys"] == d["keys"] and u["answers"] == d["answers"]
    controls = []
    for seed, sample in u["variants"].items():
        same = v[seed]
        assert sample["address"]["two"] == same["address"]["tied"]
        for a, b in zip(sample["runs"], same["runs"]):
            assert (a["donor"], a["matched"]) == (b["donor"], b["matched"])

        def score(sample, tag, adj=False):
            rows = [a["tests"][tag + "64"] for a in sample["runs"]]
            if adj and seed != "0":
                rows = [z["adjusted"] for z in rows]
            return sum(z["live"] for z in rows) / 20

        controls.append(
            [
                seed if seed != "0" else "Pretrained",
                score(same, "tied"),
                score(same, "tied", True),
                score(sample, "two"),
                score(sample, "two", True),
            ]
        )
    out += [
        "### Does the two-map result require a pretrained final MLP?",
        "",
        "The second map is estimated from the 4,000 unrelated token readout rows. All comparisons in this table are installed at 64×. Matched means that the donor gains were first adjusted to approximately match learning accuracy before applying the transfer gain. This does not equalize edit norms or collateral damage.",
        "",
    ]
    table(
        [
            "Seed",
            "Tied raw %",
            "Tied matched %",
            "Two maps raw %",
            "Two maps matched %",
        ],
        controls,
    )
out += [
    "[Two-map control](untied.py) · [Code](tied.py) · [Qwen donor](tied_01.json) · [SmolLM2 donor](tied_10.json) · [Prior experiment](WHOLE.md)"
]
(root / "TIED.md").write_text("\n".join(out))
