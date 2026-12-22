from pathlib import Path
import json
from statistics import mean

for mode in ["mid", "simple", "rep0", "rep1", "generic1"]:
    print(
        "##",
        {
            "rep0": "Replication, original prompt",
            "rep1": "Replication, short prompt",
            "generic1": "Short prompt, alternate calibration with replication labels",
            "mid": "Original archive prompt",
            "simple": "Short prompt follow-up",
        }[mode],
    )
    for d in [1, -1]:
        runs = [
            json.loads(Path(f"{mode}_{d}_{i}_1000_3e-05_160.json").read_text())
            for i in [0, 41]
        ]
        assert runs[0]["keys"] == runs[1]["keys"] and all(
            a != b for a, b in zip(*[v["labels"] for v in runs])
        )
        print(
            "\n###",
            "SmolLM2 lower → Qwen upper" if d == 1 else "Qwen lower → SmolLM2 upper",
        )
        print(
            "\n| Map | Before % | Recall % | Both /1,000 | Reworded % | Prose NLL before | Prose NLL after | Prose accuracy % |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        base = json.loads(Path(f"mid_{d}_0_1000_3e-05_160.json").read_text())
        gold = dict(zip(base["labels"], base["records"]["160"]["donor"]["pred0"]))
        assert (
            base["records"]["160"]["donor"]["0"] == 1000
            and len(set(gold.values())) == 100
        )
        refs = [{"pred0": [gold[y] for y in v["labels"]]} for v in runs]
        for k in runs[0]["records"]["0"]:
            pre = [r["records"]["0"][k] for r in runs]
            z = [r["records"]["160"][k] for r in runs]
            both = sum(
                a == c and b == e for a, b, c, e in zip(*[v["pred0"] for v in z + refs])
            )
            for v, g in zip(z, refs):
                assert all(
                    sum(i == j for i, j in zip(v["pred" + f], g["pred0"])) == v[f]
                    for f in ["0", "3"]
                )
            print(
                f"| {k} | {mean(v['0'] for v in pre) / 10:.2f} | {mean(v['0'] for v in z) / 10:.2f} | {both} | {mean(v['3'] for v in z) / 10:.2f} | {mean(v['nll'] for v in pre):.2f} | {mean(v['nll'] for v in z):.2f} | {mean(v['prose_acc'] for v in z) * 100:.2f} |"
            )
        print()
