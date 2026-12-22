import csv, json
from pathlib import Path

rows = []
for path in sorted(Path(".").glob("*.json")):
    d = json.loads(path.read_text())
    if "scores" not in d:
        continue
    test, ta, tb = map(
        lambda ps: {tuple(sorted(p)) for p in ps}, (d["test"], *d["train"])
    )
    assert len(test) == 256 and len(ta) == len(tb) == 512
    assert not (test & ta or test & tb or ta & tb)
    for j, dst in enumerate(d["tags"]):
        src = d["tags"][1 - j]

        def score(name, task="reverse", metric="exact", recipient=dst):
            return d["scores"][recipient + "_" + name][task][metric]

        for method in ["raw", "rotation", "ridge", "full"]:
            row = dict(
                file=path.name,
                seed=d["seed"],
                replay=path.name.startswith("replay"),
                src=src,
                dst=dst,
                donor_block=d["blocks"][1 - j],
                recipient_block=d["blocks"][j],
                method=method,
            )
            for m in ["digits", "exact", "first", "loss"]:
                for k, n, r in [
                    ("donor", "own0", src),
                    ("recipient", "own0", dst),
                    ("removed", "base", dst),
                    ("plain", method + "_base", dst),
                    ("swapped", method + "_reverse", dst),
                    ("opposite", method + "_forward", dst),
                ]:
                    row[k + "_" + m] = score(n, "reverse", m, r)
            for task in ["forward", "addition"]:
                for n in [
                    "base",
                    "own0",
                    "own1",
                    method + "_base",
                    method + "_reverse",
                    method + "_forward",
                ]:
                    key = n.replace(method + "_", "swap_")
                    row[task + "_" + key] = score(n, task, "digits")
            row["both_rules"] = len(
                set(score(method + "_reverse", "reverse", "idx"))
                & set(score(method + "_forward", "forward", "idx"))
            )
            rows.append(row)
if not rows:
    quit()
with open("scores.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for r in rows[::4]:
    s = [t for t in rows if t["file"] == r["file"] and t["dst"] == r["dst"]]
    print(
        r["file"],
        r["dst"],
        r["recipient_exact"],
        [t["swapped_digits"] for t in s],
        [t["swapped_exact"] for t in s],
        "add",
        r["addition_base"],
        r["addition_own0"],
        r["addition_swap_reverse"],
    )
lines = [
    "# Single-block swaps by direction",
    "",
    "Each operator score counts correct responses out of 256. Addition counts three correct digits out of 96. The raw interface is direct at equal width and uses padding or truncation otherwise. All other methods use pretraining states from before operator learning. Rows share test cases. Methods and depths are exploratory.",
    "",
    "Q15 and Base denote Qwen2.5-1.5B-Instruct and its base counterpart. Q05 is Qwen2.5-0.5B-Instruct. Q3 is Qwen3-1.7B-Base and Smol is SmolLM2-1.7B-Instruct. Numbers after model names are one-based block indices.",
    "",
]
short = dict(q15="Q15", q05="Q05", base="Base", q3b="Q3", sm="Smol")
for replay in (False, True):
    lines.extend(
        ["## " + ("Operator plus addition" if replay else "Operator only"), ""]
    )
    for metric in ("digits", "exact"):
        lines.extend(
            [
                "### "
                + (
                    "All four digits"
                    if metric == "digits"
                    else "All four digits and tokenizer-specific stop"
                ),
                "",
                "| Donor → recipient | Native donor | Native recipient | Reverted | Raw | Rotation | Ridge | Full |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows[::4]:
            if r["replay"] != replay:
                continue
            others = [
                s for s in rows if s["file"] == r["file"] and s["dst"] == r["dst"]
            ]
            label = (
                f"{short[r['src']]} {r['donor_block']} → {short[r['dst']]} {r['recipient_block']}"
                + (f" (seed {r['seed']})" if r["seed"] != 13117 else "")
            )
            fields = [
                r[k + "_" + metric] for k in ["donor", "recipient", "removed"]
            ] + [s["swapped_" + metric] for s in others]
            lines.append("| " + label + " | " + " | ".join(map(str, fields)) + " |")
        lines.append("")
    lines.extend(
        [
            "### Raw swap controls",
            "",
            "The untrained and conflicting donor controls are scored against the target rule. The forward column scores the conflicting donor on its own forward rule. Addition columns show original, native trained and swapped performance.",
            "",
            "| Donor → recipient | Untrained | Reverse | Conflicting | Forward | Addition original | Addition trained | Addition swap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows[::4]:
        if r["replay"] != replay:
            continue
        label = (
            f"{short[r['src']]} {r['donor_block']} → {short[r['dst']]} {r['recipient_block']}"
            + (f" (seed {r['seed']})" if r["seed"] != 13117 else "")
        )
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(
                str(r[k])
                for k in [
                    "plain_digits",
                    "swapped_digits",
                    "opposite_digits",
                    "forward_swap_forward",
                    "addition_base",
                    "addition_own0",
                    "addition_swap_reverse",
                ]
            )
            + " |"
        )
    lines.append("")
Path("tables.md").write_text("\n".join(lines))
from collections import Counter

for path in sorted(Path(".").glob("replay_rep*.json")):
    d = json.loads(path.read_text())
    for i, tag in enumerate(d["tags"]):
        nex = d["scores"][tag + "_raw_reverse"]["reverse"]["next_tokens"]
        print(
            path.name, tag, d["eos"][i], d["eos_text"][i], Counter(nex).most_common(4)
        )
# Secondary check using the checkpoint's accepted termination IDs.
eos = json.loads(Path("instruct_generation_config.json").read_text())["eos_token_id"]
checks = []
for path in sorted(Path(".").glob("replay_rep*_q15_base*.json")):
    d = json.loads(path.read_text())
    for i, tag in enumerate(d["tags"]):
        ids = eos if tag == "q15" else [d["eos"][i]]
        for mode in ["base", "own0", "raw_base", "raw_reverse", "raw_forward"]:
            for name, metrics in d["scores"][tag + "_" + mode].items():
                checks.append(
                    dict(
                        seed=d["seed"],
                        recipient=tag,
                        mode=mode,
                        task=name,
                        digits=metrics["digits"],
                        strict=metrics["exact"],
                        accepted=sum(x in ids for x in metrics["next_tokens"]),
                    )
                )
if checks:
    with open("stops.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=checks[0].keys())
        w.writeheader()
        w.writerows(checks)
