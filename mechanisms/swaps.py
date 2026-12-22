import json, glob, numpy as np

for fn in sorted(glob.glob("swap*.json")):
    r = json.load(open(fn))["rows"]
    print(
        fn,
        {
            k: round(np.mean([q[k] for q in r]) * 1000, 3)
            for k in r[0]
            if k not in ("r", "d")
        },
    )
