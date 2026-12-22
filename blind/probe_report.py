from pathlib import Path
import json

p = Path(__file__).parent
lines = [
    "# Where does associative transfer fail?",
    "",
    "Exploratory replay of the previously tested 100- and 1,000-agent panels. Every target word is excluded from both alignments. The new input map uses the original archive prompt format on 5,000 disjoint agent names. The new output map uses effective output-head rows of the same disjoint words, scaled inversely to transport write directions. These maps have more information than the prose-only baseline. Neither sees a target assignment. This is a diagnostic follow-up on the same targets, not independent confirmation.",
    "",
    "Input tests compare each projected recipient prompt with all donor agent prompts. Nearest uses centered cosine. Read uses the coefficients of the actual donor ridge write before multiplication by the password vectors. Centered read subtracts the test-panel mean coefficient for visualization only. The center suffix on a map instead removes a single calibration mean input direction before transfer, using no test statistics. Output tests ask if each isolated donor password write direction selects its matching recipient word without any agent or context.",
    "",
    "End-to-end tests evaluate the transferred matrix on cached final-layer states. Full scores use the whole vocabulary. Choice scores use the 100 possible answers. Two assignments per agent. Both requires unrestricted correctness on the two contradictory assignments. A first-position oracle uses recipient keys to build the update. A second-position oracle supplies recipient answer directions. These interventions use privileged information and only diagnose errors. Flips count altered top predictions on prose out of 512, averaged over the two assignments.",
    "",
]


def table(h, r):
    for a in [h, ["---"] * len(h), *r]:
        lines.append("| " + " | ".join(map(str, a)) + " |")
    lines.append("")


for t, name in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    a = json.loads((p / f"probe_{t}.json").read_text())
    b = json.loads((p / f"{t}.json").read_text())
    assert all(a[k] == b[k] for k in ["keys", "answers"])
    assert not set(a["anchors"]) & set(a["keys"] + a["answers"])
    lines += ["## " + name, ""]
    table(
        ["Answer map", "Correct /100", "Full vocab /100", "Direction cosine"],
        [
            [k, v["match"][0], v["full"], round(v["cos"], 4)]
            for k, v in a["outs"].items()
        ],
    )
    for n in [100, 1000]:
        lines += ["### " + str(n) + " agents", ""]
        table(
            ["Input map", "Nearest", "Read", "Centered read", "Input cosine"],
            [
                [
                    k,
                    v["key"][0],
                    v["retrieval"][0],
                    v["centered"][0],
                    round(v["cos"], 4),
                ]
                for k, v in a["inputs"].items()
                if k.startswith(str(n) + "w") or k.startswith(str(n) + "f")
            ],
        )
        rr = [r for r in a["trials"] if r["n"] == n]
        assert [r["y"] for r in rr] == [r["y"] for r in b["results"] if r["n"] == n]
        rows = []
        for key in rr[0]["tests"]:
            z = [r["tests"][key] for r in rr]

            def total(f):
                return sum(f(r) for r in z)

            both = sum(
                all(
                    q["scores"][0][3][i] == b["answer_ids"][1][r["y"][i]]
                    for q, r in zip(z, rr)
                )
                for i in range(n)
            )
            rows.append(
                [
                    key,
                    total(lambda q: q["scores"][0][0]),
                    total(lambda q: q["scores"][0][1]),
                    both,
                    *[total(lambda q: q["scores"][j][0]) for j in (1, 2)],
                    round(total(lambda q: q["cos"]) / 2, 4),
                    total(lambda q: q["flips"]) / 2,
                ]
            )
        table(
            [
                "Input_output",
                "Full",
                "Choice",
                "Both",
                "Reword A",
                "Reword B",
                "Weight cosine",
                "Flips",
            ],
            rows,
        )
lines += [
    "[Probe](probe.py) · [Analysis](probe_report.py) · [Qwen donor](probe_Qwen.json) · [SmolLM2 donor](probe_HuggingFaceTB.json)"
]
(p / "PROBE.md").write_text("\n".join(lines) + "\n")
