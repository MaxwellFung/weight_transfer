from pathlib import Path
import json, csv
from statistics import mean
from collections import defaultdict


def score(runlist, pre, k):
    counts = []
    other = []
    both = []
    for a, b in zip(runlist[::2], runlist[1::2]):
        assert a["seed"] == b["seed"] and a["shift"] == 0 and b["shift"] == 41
        assert all(i != j for i, j in zip(a["gold"], b["gold"]))
        ac, bc = [r["post"][k]["0"] for r in [a, b]]
        both.append(
            sum(x == i and y == j for x, y, i, j in zip(ac, bc, a["gold"], b["gold"]))
        )
        for r, q in [(a, b), (b, a)]:
            post = r["post"][k]

            def count(x, y):
                return sum(i == j for i, j in zip(x, y))

            counts.append(
                [
                    count(pre[k]["0"], r["gold"]),
                    count(post["0"], r["gold"]),
                    count(post["3"], r["gold"]),
                    count(post["0"], q["gold"]),
                ]
            )
    bef, now, reword, wrong = [mean(c) / 10 for c in zip(*counts)]
    return dict(
        pre=bef,
        exact=now,
        reword=reword,
        opposite=wrong,
        both=mean(both) / 10,
        min_acc=min(v[1] for v in counts) / 10,
        max_acc=max(v[1] for v in counts) / 10,
        nll_before=pre[k]["nll"],
        nll_after=mean(r["post"][k]["nll"] for r in runlist),
        acc_before=100 * pre[k]["acc"],
        acc_after=100 * mean(r["post"][k]["acc"] for r in runlist),
    )


def analyze():
    files = sorted(Path(".").glob("result_*.json"))
    results = []
    hashes = defaultdict(set)
    native = defaultdict(set)
    inputs = defaultdict(set)
    names = set()
    labels = defaultdict(set)
    for file in files:
        z = json.loads(file.read_text())
        d = z["direction"]
        depth = z["depth"]
        cut = z["cuts"][0]
        total = 28 if d == 1 else 24
        names.add(tuple(z["keys"]))
        inputs[d].add(z["fixed_input"])
        group = defaultdict(list)
        for r in z["runs"]:
            group[r["first"]].append(r)
            labels[r["seed"], r["shift"]].add(
                tuple(z["answer_ids"].index(i) for i in r["gold"])
            )
            if r["first"] == 3 * total // 4:
                hashes[d, r["seed"], r["shift"]].add(r["weights"])
                native[d, r["seed"], r["shift"]].add(tuple(r["post"]["native"]["0"]))
        for first, rows in group.items():
            assert len(rows) == 4
            for k in z["pre"]:
                results.append(
                    dict(
                        direction=d,
                        depth=depth,
                        bottom=z["cuts"][1],
                        top=total - cut,
                        trained=total - first,
                        params=rows[0]["params"],
                        bridge=k,
                        **score(rows, z["pre"], k),
                    )
                )
    if not results:
        return
    assert len(names) == 1 and all(len(x) == 1 for x in labels.values())
    print(
        "files",
        len(files),
        "unique fixed input hashes",
        {d: len(x) for d, x in inputs.items()},
        "unique weight hashes per fixed run",
        [len(x) for x in hashes.values()],
        "native pred hashes",
        [len(x) for x in native.values()],
    )
    with open("scores.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    for r in results:
        if r["bridge"] == "matched":
            others = {
                q["bridge"]: q["exact"]
                for q in results
                if all(r[k] == q[k] for k in ["depth", "direction", "trained"])
            }
            print(
                r["direction"],
                r["depth"],
                r["trained"],
                others,
                round(r["reword"], 2),
                round(r["nll_after"], 2),
            )


if __name__ == "__main__":
    analyze()
