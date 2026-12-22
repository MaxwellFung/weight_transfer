from pathlib import Path
import json, sys
from statistics import mean


def report(pattern):
    files = [json.loads(p.read_text()) for p in Path(".").glob(pattern)]
    for direction in [1, -1]:
        rows = sorted(
            [x for x in files if x["direction"] == direction], key=lambda d: d["shift"]
        )
        if not rows:
            continue
        ref = rows[0]
        n = ref["n"]
        print(
            "Lower",
            ref["repos"][1][0],
            "→ upper",
            ref["repos"][0][0],
            "runs",
            len(rows),
            "parameters",
            ref["trainable"],
            "prose",
            ref["nprose"],
            "bridge data",
            ref["calib"],
        )
        for k in ref["records"]["0"]:
            z = [x["records"][str(x["steps"])][k] for x in rows]
            base = ref["records"]["0"][k]
            print(
                k,
                "pre",
                base["0"],
                "train",
                [v["0"] for v in z],
                "reword",
                [v["3"] for v in z],
                "nll",
                round(base["nll"], 3),
                round(mean(v["nll"] for v in z), 3),
                "prose accuracy",
                round(mean(v["prose_acc"] for v in z), 3),
            )
            if len(z) == 2:
                refs = [x["records"][str(x["steps"])]["donor"] for x in rows]
                if all(v["0"] == n for v in refs):
                    print(
                        "both correct",
                        sum(
                            a == c and b == d
                            for a, b, c, d in zip(*[v["pred0"] for v in z + refs])
                        ),
                        "wrong assignment hits",
                        sum(
                            a == d
                            for v, r in zip(z, refs[::-1])
                            for a, d in zip(v["pred0"], r["pred0"])
                        ),
                    )


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else "mid_*_1000_3e-05_160.json")
