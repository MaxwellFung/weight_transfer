import json, sys
from pathlib import Path
from statistics import mean

for f in sorted(Path(__file__).parent.glob(sys.argv[1] + "_*.json")):
    r = json.loads(f.read_text())
    rows = r["results"]
    print(f.name, "n", len(rows) * 100)
    for k, v in rows[0].items():
        if not isinstance(v, dict) or "scores" not in v:
            continue
        a = [q[k] for q in rows]
        print(
            k,
            [
                (
                    sum(q["scores"][j]["exact"] for q in a),
                    sum(q["scores"][j]["choice"] for q in a),
                )
                for j in range(len(v["scores"]))
            ],
            round(mean(q["scores"][0]["nll"] for q in a), 3),
            round(mean(q["collateral"]["kl"] for q in a), 3),
        )
