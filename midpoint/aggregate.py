from pathlib import Path
import json
from statistics import mean

for d in [1, -1]:

    def load(mode, shift):
        return json.loads(Path(f"{mode}_{d}_{shift}_1000_3e-05_160.json").read_text())

    rows = [load(m, s) for m in ["simple", "rep1"] for s in [0, 41]]
    for z in rows:
        assert z["keys"] == rows[0]["keys"]
        assert z["records"]["160"]["donor"]["0"] == 1000
    for s in [0, 41]:
        g, r = load("generic1", s), load("rep1", s)
        assert g["labels"] == r["labels"]
        print(
            "replication training predictions identical",
            g["records"]["160"]["weighted"]["pred0"]
            == r["records"]["160"]["weighted"]["pred0"],
        )

    def data(k, step):
        return [x["records"][str(step)][k] for x in rows]

    for k in ["donor", "weighted", "neutral"]:
        u = data(k, 160)
        print(
            d,
            k,
            [v["0"] for v in u],
            sum(v["0"] for v in u),
            sum(v["3"] for v in u),
            mean(v["nll"] for v in data(k, 0)),
            mean(v["nll"] for v in u),
            mean(v["prose_acc"] for v in u),
        )
        for ix in (0, 2):
            a, b = u[ix : ix + 2]
            c, e = data("donor", 160)[ix : ix + 2]
            print(
                "both correct",
                sum(
                    x == w and y == z
                    for x, y, w, z in zip(
                        a["pred0"], b["pred0"], c["pred0"], e["pred0"]
                    )
                ),
            )
