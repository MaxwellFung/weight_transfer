import numpy as np
from pathlib import Path
import json, csv
from scipy.stats import spearmanr


def write(path, rows):
    with open(path + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


data = []
for p in sorted(Path(".").glob("*.routing.json")):
    d = json.load(open(p))
    for task in ["untrained", "copy", "capital"]:
        group = [r for r in d if r["task"] == task]
        for i in range(group[0]["layers"] + 1):
            g = [r for r in group if r["layer"] == i]

            def total(k):
                return sum(r[k] or 0 for r in g)

            data.append(
                dict(
                    model=g[0]["model"],
                    task=task,
                    layer=i,
                    depth=100 * i / g[0]["layers"],
                    n=total("n"),
                    correct=total("correct") if task != "untrained" else "",
                    eligible=total("eligible"),
                    follow=total("follow"),
                    stay=total("stay"),
                    relative_shift=total("d_original")
                    / (total("d_swap") + total("d_original")),
                    mean_tv=total("d_native") / total("n") / 2,
                )
            )
write("routing", data)
for r in data:
    if r["depth"] == 50:
        print(
            r["model"],
            r["task"],
            r["correct"],
            r["eligible"],
            r["follow"],
            round(r["relative_shift"], 3),
            round(r["mean_tv"], 4),
        )
rows = list(csv.DictReader(open("pairs.csv")))
if len(rows) == 56:
    z = {(r["src"], r["dst"]): r for r in rows}
    asym = []
    for (a, b), r in z.items():
        if a >= b or r["cross"] != "True":
            continue
        asym.append(
            dict(
                src=a,
                dst=b,
                **{k: float(r[k]) - float(z[b, a][k]) for k in list(r)[3:]},
            )
        )
    write("asymmetry", asym)
    for k in ["fresh", "name_raw", "name_cos", "last_raw", "last_cos"]:
        print(
            k,
            sum(r[k] * r["old"] > 0 for r in asym),
            len(asym),
            spearmanr([r[k] for r in asym], [r["old"] for r in asym]).statistic,
        )
rep = []
averages = []
for dst, src in [("q15", "sm"), ("sm", "q15")]:
    f = Path(dst + ".repeat.json")
    if not f.exists():
        continue
    one = json.load(open(dst + ".json"))
    more = json.load(open(f))
    assert one["keys"] == more["keys"]
    group = {}
    for i, d in enumerate([one] + more["replicas"]):
        g = np.array(d["gold"]).reshape(4, 250)
        p = {k: np.array(v).reshape(4, 250) for k, v in d["scores"].items()}
        acc = {k: 100 * (v == g).mean() for k, v in p.items()}
        h = np.roll(g, 1, axis=1)
        for depth in range(4):
            m = (
                (g != h)
                & (p[f"native_{depth}"] == g)
                & (np.roll(p[f"native_{depth}"], 1, axis=1) == h)
            )
            for pos in ["name", "suffix"]:
                z = p[f"swap_{depth}_{pos}"]
                acc[f"follow_{depth}_{pos}"] = 100 * (z[m] == h[m]).mean()
                acc[f"stay_{depth}_{pos}"] = 100 * (z[m] == g[m]).mean()
        for k, v in acc.items():
            if k.startswith(("swap_",)):
                continue
            if k.startswith(src + "_"):
                k = k[len(src) + 1 :]
            if (
                k.startswith(("noise_", "native_", "follow_", "stay_"))
                or k[0].isnumeric()
            ):
                group.setdefault(k, []).append(v)
                rep.append(dict(src=src, dst=dst, seed=917247 + i, test=k, score=v))
    for k, vals in group.items():
        averages.append(
            dict(
                src=src,
                dst=dst,
                test=k,
                runs=len(vals),
                mean=np.mean(vals),
                low=min(vals),
                high=max(vals),
            )
        )
if rep:
    write("replicas", rep)
    write("means", averages)
from scipy.stats import rankdata


def family(tag):
    return "p" if tag.startswith("p") else "s" if tag == "sm" else "q"


r = [x for x in rows if x["cross"] == "True"]
g = np.array([family(t["src"]) + family(t["dst"]) for t in r])


def rank(key):
    v = rankdata([float(t[key]) for t in r])
    return v - np.array([v[g == a].mean() for a in g])


if len(rows) == 56:
    write(
        "predictors",
        [
            dict(
                metric=k,
                rank_correlation=spearmanr(
                    [float(t[k]) for t in r], [float(t["old"]) for t in r]
                ).statistic,
                within_direction_rank_correlation=np.corrcoef(rank(k), rank("old"))[
                    0, 1
                ],
                direction_hits=sum(t[k] * t["old"] > 0 for t in asym),
            )
            for k in ["fresh", "name_cos", "last_cos", "name_raw", "last_raw"]
        ],
    )
