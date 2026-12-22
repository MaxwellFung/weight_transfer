import json
from pathlib import Path

root = Path(__file__).parent
out = [
    "# Fresh transfer diagnostic",
    "",
    "One new set of 1,000 agent names and 100 new password words shared across directions. No overlap with the original panel, calibration vocabulary or Wikipedia prefixes. Same prompt format and alignment recipe selected on the previous panel. Two new independent balanced assignments reuse these same names. This is a replication across words, not across model families or templates.",
    "",
    "We align final MLP down-projection inputs using 5,000 disjoint agent prompts and project out their recipient mean direction. Output maps use 5,000 unrelated model readout directions. No prompt of a test agent is used to fit a map. The isolated output test decodes a mapped donor target vector through the frozen recipient final normalization and head. It does not require retrieving a fact.",
    "",
    "For a recipient activation x, the transferred contribution is x A K V B. A maps the recipient input to the donor space, K is the donor’s regularized inverse of the agent matrix, V contains donor password directions, and B maps those directions back to the recipient. The stored edit is a single matrix product. The following diagnostics inspect factors that are not exposed in normal generation.",
    "",
    "1. Agent match tests whether the correct agent has the largest coefficient in x A K among 1,000 agents. This uses an auxiliary readout of donor coefficients.",
    "2. Grouped sums coefficients of ten agents sharing each password, then selects the largest sum among 100. This uses the known assignments for diagnosis.",
    "3. Isolated write decodes x A K V B alone.",
    "4. With context decodes the original residual plus that write. No new weights are fitted. Gains are exploratory. Cached final-token evaluation uses the FP32 change and BF16 final normalization and readout.",
    "",
]
for t, name in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    a = json.loads((root / f"fresh_{t}.json").read_text())
    b = json.loads((root / f"probe_{t}.json").read_text())
    assert set(a["keys"] + a["answers"]).isdisjoint(
        b["anchors"] + b["keys"] + b["answers"]
    )
    assert a["anchors"] == b["anchors"]
    out += ["## " + name, "", "|Input map|Correct agent /1,000|", "|---|---:|"]
    for k, z in a["inputs"].items():
        out.append(f"|{k}|{z['strict']}|")
    out += ["", "|Output map|Isolated answer /100, full vocabulary|", "|---|---:|"]
    for k, z in a["outs"].items():
        out.append(f"|{k}|{z['full']}|")
    out += [
        "",
        f"Grouped scores were {sum(r['grouped'] for r in a['trials'])}/2,000.",
        "",
        "All answer scores below pool 2,000 trials. Flips count changed prose predictions across two evaluations of the same 512 prefixes. Reword uses the question format.",
        "",
        "| Map | Gain | Full | 100-way | Reword full | Reword 100-way | Flips /1,024 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in a["trials"][0]["tests"]:
        tests = [r["tests"][k] for r in a["trials"]]
        out.append(
            f"|{k}|Isolated write|{sum(r['bare'][0] for r in tests)}|{sum(r['bare'][1] for r in tests)}|—|—|—|"
        )
        for g in ["1", "4", "16", "64"]:
            out.append(
                "|"
                + k
                + "|"
                + g
                + "|"
                + "|".join(
                    str(sum(r[g][i][j] for r in tests))
                    for i in range(2)
                    for j in range(2)
                )
                + "|"
                + str(sum(r[g][2] for r in tests))
                + "|"
            )
    out.append("")
out += [
    "[Experiment](fresh.py) · [Report generator](fresh_report.py) · [Original panel](PROBE.md)"
]
(root / "FRESH.md").write_text("\n".join(out) + "\n")
