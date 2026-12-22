from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import spearmanr


def save(path, data):
    with open(path + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for r in data:
            w.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )


prior = {
    (r["source"], r["recipient"]): r for r in csv.DictReader(open("../scores.csv"))
}
rows = []
profiles = []
grids = []
noise = []
for dst in json.load(open("../models.json")):
    if not Path(dst + ".json").exists():
        continue
    d = json.load(open(dst + ".json"))
    assert d["keys"] == json.load(open("../" + dst + ".json"))["keys"]
    g = np.array(d["gold"]).reshape(4, 250)
    p = {k: np.array(v).reshape(4, 250) for k, v in d["scores"].items()}
    acc = {k: 100 * (v == g).mean() for k, v in p.items()}
    for b in range(4):
        if f"native_{b}" not in p:
            continue
        h = np.roll(g, 1, axis=1)
        mask = (
            (g != h)
            & (p[f"native_{b}"] == g)
            & (np.roll(p[f"native_{b}"], 1, axis=1) == h)
        )
        row = dict(
            model=dst,
            depth=b * 25,
            native=acc[f"native_{b}"],
            n=int(mask.sum()),
            decode_name=100 * d["decode"][str(b) + "name"],
            decode_last=100 * d["decode"][str(b) + "last"],
        )
        for pos in ("name", "suffix"):
            u = p[f"swap_{b}_{pos}"]
            row[pos + "_follow"] = 100 * (u[mask] == h[mask]).mean()
            row[pos + "_stay"] = 100 * (u[mask] == g[mask]).mean()
        profiles.append(row)
    noise.append(
        dict(
            model=dst,
            native=acc["native_2"],
            **{k: v for k, v in acc.items() if k.startswith("noise_")},
        )
    )
    for k, m in d["pairs"].items():
        src, a, b, mode = k.split("_")
        if mode != "standard":
            continue
        if src in ["sm", "q15"] and dst in ["sm", "q15"]:
            grids.append(
                dict(
                    source=src,
                    recipient=dst,
                    start=int(a) * 25,
                    end=int(b) * 25,
                    recall=acc[k],
                    **m,
                )
            )
        if (a, b) != ("2", "2"):
            continue
        prev = prior[src, dst]
        rows.append(
            dict(
                src=src,
                dst=dst,
                cross=prev["cross"],
                old=float(prev["matched"]),
                fresh=acc[k],
                erase_name=acc[k + "_erase_name"],
                erase_suffix=acc[k + "_erase_suffix"],
                **{
                    mode: acc[k.replace("standard", mode)]
                    for mode in ("strong", "weak", "small")
                },
                **m,
            )
        )
if not rows:
    quit()
save("profiles", profiles)
save("noise", noise)
save("pairs", rows)
if grids:
    save("grid", grids)
for s in [
    rows,
    [r for r in rows if r["cross"] == "True"],
    [r for r in rows if r["cross"] == "False"],
]:
    if len(s) < 4:
        continue
    print(
        len(s),
        "median",
        [
            (k, round(float(np.median([r[k] for r in s])), 2))
            for k in list(rows[0])[3:10]
        ],
    )
    print(
        "rho",
        [
            (
                k,
                round(
                    float(
                        spearmanr([r[k] for r in s], [r["old"] for r in s]).statistic
                    ),
                    3,
                ),
            )
            for k in ["fresh"] + list(rows[0])[10:]
        ],
    )
