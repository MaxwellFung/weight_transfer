import numpy as np, json, glob

for f in sorted(glob.glob("gain*.json")):
    rows = json.load(open(f))["rows"]
    z = np.mean([r["zero0"] for r in rows])
    print(f, "ablation", round(float(1000 * z), 2))
    for m in ["orth", "ridge", "other", "flipped", "shuffled", "self"]:
        print(
            m,
            [
                round(float(1000 * (z - np.mean([r[m + str(g)] for r in rows]))), 3)
                for g in [0.05, 0.15, 0.35, -0.15]
            ],
        )
