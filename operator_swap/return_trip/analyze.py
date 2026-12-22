from pathlib import Path
from collections import defaultdict
import csv, json

import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
data = []
for path in sorted(root.glob("*.json")):
    d = json.loads(path.read_text())
    assert (
        len(set(tuple(sorted(p)) for g in [d["test"], *d["train"]] for p in g)) == 1280
    )
    for direction, tasks in d["scores"].items():
        donor, recipient = direction.split("_to_")
        for task, results in tasks.items():
            if "template_input" in results:
                assert results["template_input"] == results["informed_input"]
            else:
                assert results["other_input"] == results["informed_input"]
                if task == "reverse":
                    orig = json.loads(Path(path.name).read_text())["scores"][direction][
                        task
                    ]
                    assert orig["native"] == results["native"]
                    assert orig["informed_both"] == results["informed_both"]
            for variant, rows in results.items():
                method, _, leg = variant.partition("_")
                n = len(rows)
                assert n == (256 if task != "addition" else 96)
                data.append(
                    dict(
                        file=path.name,
                        donor=donor,
                        recipient=recipient,
                        depth=int(d["depths"][0] * 100),
                        seed=d["seed"],
                        task=task,
                        method=method,
                        leg=leg,
                        n=n,
                        first=sum(r[0] for r in rows),
                        digits=sum(all(r[:-1]) for r in rows),
                        exact=sum(all(r) for r in rows),
                        tokens=sum(sum(r[:-1]) for r in rows),
                        total_tokens=n * (len(rows[0]) - 1),
                    )
                )
if not data:
    quit()
with open(root / "scores.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=data[0].keys())
    w.writeheader()
    w.writerows(data)
for task in ["reverse", "forward", "addition"]:
    print(task)
    totals = defaultdict(lambda: [0] * 5)
    for r in data:
        if r["task"] != task:
            continue
        a = totals[(r["method"], r["leg"])]
        for i, k in enumerate(["n", "first", "digits", "exact", "tokens"]):
            a[i] += r[k]
    for k, v in totals.items():
        print(*k, *v)
