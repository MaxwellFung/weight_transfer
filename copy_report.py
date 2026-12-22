"""Compare direct and aligned updates against the original installed run."""

import json
from pathlib import Path

root = Path(__file__).parent
rows = [
    "# Is alignment needed for the codebook transfer?",
    "",
    "The unaligned control adds the same learned change at every overlapping row and column index, leaving other recipient entries unchanged. It copies the leading 1,536 × 8,192 rectangle of the final down projection in both directions. No rescaling is used except where specified. The norm control matches the Frobenius norm of the two-sided aligned change. Each condition uses the same donor update within each trial. The input map uses disjoint keys in the same format. The output map aligns the ten color directions. The full vocabulary is used for top-1 scores. The last column restricts the answer to the ten colors.",
    "",
]
for tag, label in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:

    def read(v):
        return json.loads((root / f"{v}_{tag}.json").read_text())

    a, b = read("copy"), read("installed")
    assert all(a[k] == b[k] for k in ("keys", "repos", "forms", "colors", "anchors"))
    for x, y in zip(a["results"], b["results"], strict=True):
        assert x["y"] == y["y"] and x["seed"] == y["seed"]
        print(
            label,
            x["seed"],
            [
                (x[j]["scores"][0]["exact"], y[k]["scores"][0]["exact"])
                for j, k in [
                    ("base", "base"),
                    ("donor", "donor"),
                    ("both", "context_color"),
                ]
            ],
        )
    rows.extend(
        [
            "## " + label,
            "",
            "| Method | Original /300 | Per run /100 | Ten-way /300 |",
            "|---|---:|---|---:|",
        ]
    )
    for k in [
        "base",
        "donor",
        "copy",
        "copy0.1",
        "copy10.0",
        "copy100.0",
        "norm",
        "input",
        "output",
        "both",
    ]:
        v = [r[k]["scores"][0] for r in a["results"]]
        rows.append(
            f"| {k} | {sum(o['exact'] for o in v)} | {', '.join(str(o['exact']) for o in v)} | {sum(o['choice'] for o in v)} |"
        )
    rows.append("")
rows += [
    "Each run reassigns the same 100 keys to balanced random colors. This is a paired control on the original split. It does not establish that all model pairs need this alignment. Reproduce with `uvx --python 3.12 modal run copy_test.py` and `python3 copy_report.py`."
]
(root / "COPY.md").write_text("\n".join(rows) + "\n")
