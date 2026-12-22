from pathlib import Path
from collections import defaultdict
import csv, sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "confirm")
rows = list(csv.DictReader(open(root / "scores.csv")))
counts = defaultdict(lambda: defaultdict(int))
keys = ["donor", "recipient", "train", "mode", "leg", "exit", "donated", "suffix"]
for r in rows:
    c = counts[tuple(r[k] for k in keys)]
    c["runs"] += 1
    for k, v in r.items():
        if k not in keys + ["seed"]:
            c[k] += int(v)
with open(root / "pooled.csv", "w") as f:
    writer = csv.DictWriter(
        f, fieldnames=keys + list(next(iter(counts.values())).keys())
    )
    writer.writeheader()
    for k, v in counts.items():
        writer.writerow(dict(zip(keys, k)) | v)
        if (
            k[0] == "q3b"
            and k[4] == "both"
            and (k[3] == "template" or k[5] in ["left1", "left2"])
        ):
            print(
                k[2],
                k[3],
                k[5],
                *[
                    v[key]
                    for key in [
                        "runs",
                        "reverse_reverse",
                        "forward_forward",
                        "switch",
                        "strict_switch",
                        "reverse_addition",
                        "forward_addition",
                    ]
                ],
            )
