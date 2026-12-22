from pathlib import Path
import json

p = Path(__file__).parent
out = [
    "# Replacing the entire final MLP after a large write",
    "",
    "Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. Same two contradictory 1,000-agent codebooks, 100 possible single-token passwords, and 4,000 disjoint calibration names as the reviewer audit. The score is full-vocabulary top-1 recall, pooled over 2,000 trials per direction. The 1,000 names are reused across trials. No test assignment is used in alignment. This is a follow-up on an existing panel.",
    "",
    "For a complete replacement, the donor gate and up projections take the recipient’s normalized state through an input map. The donor down matrix plus the scaled write is translated through the same output map as in the earlier update-only experiment. Maps are folded into the three matrices, with offsets in the gate and up biases for the affine conditions. The donor intermediate width is retained. The recipient keeps its pre-MLP normalization, residual stream, attention, final normalization and readout.",
    "",
    "Linear uses scaled Procrustes with no intercept. Rotation adds mean matching. Ridge uses affine regression on the same prompts. Shuffled breaks the calibration pairings. Delta controls retain the recipient MLP and apply the earlier transport after its nonlinearity, so their input maps operate in a different space. The protected delta also uses additional prompt forms and neutral prose. A gain of zero installs the pretrained donor alone.",
    "",
    "Full replacements at gains 16 and 64 for linear, rotation and ridge were also installed in BF16 and evaluated by rerunning the model. Their main recall numbers are from these runs. Other scores use cached inputs and BF16 modules. Reword, prose, and paired diagnostics use cached scoring. Prose refers to 2,048 next tokens from 32 WikiText-2 test windows. Added loss is in nats per token.",
    "",
]


def table(h, rs):
    for row in [h, ["---"] * len(h), *rs]:
        out.append("| " + " | ".join(map(str, row)) + " |")
    out.append("")


for code, name in [("01", "Qwen → SmolLM2"), ("10", "SmolLM2 → Qwen")]:
    d = json.loads((p / f"whole_{code}.json").read_text())
    out += [
        "## " + name,
        "",
        f"Baseline prose NLL {d['nll']:.3f}. Cached versus reference top-1 mismatches on the original model were {d['check']['base_diff']}/1,000 for queries and {d['check']['prose_diff']}/2,048 for prose.",
        "",
    ]

    out.extend(
        [
            "The agent diagnostic asks which of 1,000 donor ridge coefficients is largest before combining answer vectors. This requires the factorized donor write and is separate from next-token recall.",
            "",
        ]
    )
    table(
        ["Input map", "Agent matches /1,000", "After mean subtraction"],
        [[k, *v] for k, v in d["maps"].items()],
    )

    def avg(tag, k):
        return sum(r[tag][k] for r in d["results"]) / 2

    rs = []
    ds = []
    for key in [
        "base",
        "skip",
        "rotation_delta",
        "protected_delta",
        "linear",
        "rotation",
        "ridge",
        "shuffled",
    ]:
        for gain in (
            [""]
            if key in ["base", "skip"]
            else [1, 16, 64]
            if "delta" in key
            else [0, 1, 4, 16, 64]
        ):
            tag = f"{key}_{gain}" if gain != "" else key
            q = d["results"][0][tag]
            installed = "installed" in q
            rs.append(
                [
                    key,
                    gain,
                    avg(tag, "installed" if installed else "hits") / 10,
                    avg(tag, "reword") / 10,
                    round(avg(tag, "prose_nll") - d["nll"], 3),
                    round(avg(tag, "flips") / 20.48, 2),
                    int(2 * avg(tag, "diff")) if installed else "—",
                ]
            )
            if "same" in q and gain in [16, 64]:
                ds.append(
                    [
                        key,
                        gain,
                        avg(tag, "hits") / 10,
                        avg(tag, "no_base") / 10,
                        avg(tag, "same") / 10,
                        round(avg(tag, "dominance"), 2),
                        avg(f"{key}_offset_{gain}", "hits") / 10,
                    ]
                )
    table(
        [
            "MLP",
            "Gain",
            "Recall %",
            "Reword %",
            "ΔNLL",
            "Prose flips %",
            "Installed vs cached disagreements /2,000",
        ],
        rs,
    )
    out += [
        "### What does the pretrained donor down projection contribute?",
        "",
        "Both sides retain the same donor gate and up projections and the recipient residual. Removing the pretrained donor down matrix leaves only the scaled change. Agreement measures identical top tokens. Ratio is the median edit norm divided by the norm of the residual with the unedited donor branch, averaged over two assignments. Offset subtracts the edit response to the mean calibration features as a separate diagnostic.",
        "",
    ]
    table(
        [
            "Map",
            "Gain",
            "Full %",
            "No pretrained down %",
            "Agreement %",
            "Norm ratio",
            "With offset %",
        ],
        ds,
    )
    out += [
        "### Keep the successful update fixed",
        "",
        "Here the learned term still uses recipient features in all three cases. We vary only the background MLP contribution. This hybrid requires access to recipient features.",
        "",
    ]
    table(
        ["Gain", "Native %", "No background %", "Donor background %"],
        [
            [
                g,
                *[
                    sum(r[f"hybrid_{k}_{g}"] for r in d["results"]) / 20
                    for k in ["native", "zero", "donor"]
                ],
            ]
            for g in [16, 64]
        ],
    )
out += [
    "[Experiment](whole.py) · [Analysis](whole_report.py) · [Qwen donor](whole_01.json) · [SmolLM2 donor](whole_10.json)"
]
(p / "WHOLE.md").write_text("\n".join(out) + "\n")
