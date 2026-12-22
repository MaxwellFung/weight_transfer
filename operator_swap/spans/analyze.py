import csv, json, sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows = []
for f in sorted(p.glob("*.json")):
    d = json.load(open(f))
    assert (
        len(set(tuple(sorted(a)) for group in [d["test"], *d["train"]] for a in group))
        == 1280
    )
    for j, src in enumerate(d["tags"]):
        dst = d["tags"][1 - j]
        for key in d["scores"][src + "_reverse"]["reverse"]:
            parts = key.split("_")
            leg = parts[-1]
            cut = parts[1] if len(parts) == 3 else "head"
            row = dict(
                seed=d["seed"],
                donor=src,
                recipient=dst,
                train=d["k"],
                mode=parts[0],
                leg=leg,
                exit=cut,
                donated=d["cuts"][j][cut] - d["entry"][j],
                suffix=d["cuts"][1 - j]["head"] - d["cuts"][1 - j][cut],
            )

            def hits(state, task, stop=False):
                a = d["scores"][src + "_" + state][task][key]
                return set(i for i, x in enumerate(a) if all(x if stop else x[:-1]))

            for state in ["base", "reverse", "forward"]:
                for task in ["reverse", "forward", "addition"]:
                    row[state + "_" + task] = len(hits(state, task))
            row["switch"] = len(hits("reverse", "reverse") & hits("forward", "forward"))
            row["strict_switch"] = len(
                hits("reverse", "reverse", True) & hits("forward", "forward", True)
            )
            rows.append(row)
if not rows:
    quit()
with open(p / "scores.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r["leg"] == "native" or (
        r["leg"] == "both" and max(r["reverse_reverse"], r["forward_forward"]) > 10
    ):
        print(
            *[
                r[k]
                for k in [
                    "seed",
                    "donor",
                    "recipient",
                    "train",
                    "mode",
                    "exit",
                    "reverse_reverse",
                    "forward_forward",
                    "switch",
                    "strict_switch",
                    "reverse_addition",
                ]
            ]
        )
