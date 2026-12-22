from pathlib import Path
import json, csv
from statistics import mean, median


def score(z, k, start, end):
    p = z["post"][k]
    y = z["yy"][start:end]
    a = p["greedy"][start:end]
    tf = p["teacher"][start:end]
    texts = z["targets"][start:end]
    n = len(y)

    def prefix(s, t):
        return next(
            (i for i, (x, y) in enumerate(zip(s, t)) if x != y), min(len(s), len(t))
        )

    prefixlen = [prefix(q["ids"], v) for q, v in zip(a, y)]
    gold = [v + [z["eos"]] for v in y]
    assert all(len(b) == len(c) for b, c in zip(gold, tf))
    hits = sum(sum(x == y for x, y in zip(f, b[:-1])) for b, f in zip(gold, tf))
    return dict(
        direction=z["direction"],
        shift=z["shift"],
        method=k,
        start=start,
        n=n,
        tokens=sum(map(len, y)),
        first_before=sum(v[0] == u for v, u in zip(y, z["pre"][k]["first"][start:end])),
        first=sum(i > 0 for i in prefixlen),
        exact=sum(q["text"] == v and q["stop"] for q, v in zip(a, texts)),
        text=sum(q["text"] == v for q, v in zip(a, texts)),
        other=sum(
            q["text"] in z["targets"] and q["text"] != v and q["stop"]
            for q, v in zip(a, texts)
        ),
        prefix=sum(prefixlen),
        mean_prefix_fraction=mean(i / len(v) for i, v in zip(prefixlen, y)),
        max_prefix=max(prefixlen),
        teacher_hits=hits,
        tf_after1=sum(b[1:] == f[1:] for b, f in zip(gold, tf)),
        tf_after3=sum(b[3:] == f[3:] for b, f in zip(gold, tf)),
        tf_after5=sum(b[5:] == f[5:] for b, f in zip(gold, tf)),
        nll_before=z["pre"][k]["nll"],
        nll_after=p["nll"],
    )


def run():
    rows = []
    zs = {}
    for f in sorted(Path().glob("result_*_120.json")):
        z = json.loads(f.read_text())
        zs[z["direction"], z["shift"]] = z
        for k in z["post"]:
            for a, b in [(0, 24), (0, 8), (8, 16), (16, 24)]:
                rows.append(score(z, k, a, b))
    if not rows:
        return
    with open("scores.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for d in (1, -1):
        if (d, 0) in zs and (d, 7) in zs:
            a, b = zs[d, 0], zs[d, 7]
            print("maps identical", d, a["maps"] == b["maps"])
            assert set(a["prompts"]) == set(b["prompts"]) and all(
                x != y for x, y in zip(a["prompts"], b["prompts"])
            )
        for k in ("native", "matched", "context", "wrong", "prose"):
            v = [
                q
                for q in rows
                if q["direction"] == d and q["method"] == k and q["n"] == 24
            ]
            if not v:
                continue

            def tot(s):
                return sum(q[s] for q in v)

            print(
                d,
                k,
                *[
                    tot(s)
                    for s in [
                        "n",
                        "first",
                        "exact",
                        "other",
                        "tf_after1",
                        "tf_after3",
                        "tf_after5",
                    ]
                ],
                round(tot("teacher_hits") / tot("tokens"), 4),
                round(tot("prefix") / tot("tokens"), 4),
                round(mean(q["nll_after"] for q in v), 2),
            )


if __name__ == "__main__":
    run()
