from analyze import *

facts = {}
for d in [1, -1]:
    files = [json.loads(Path(f"result_{d}_{i}.json").read_text()) for i in range(5)]
    assert len(set(z["fixed_input"] for z in files)) == 1
    for j in range(4):
        t = [x["runs"][j] for x in files[:4]]
        assert len({r["weights"] for r in t}) == 1
        assert len({tuple(r["post"]["native"]["0"]) for r in t}) == 1

    def acc(r):
        return sum(a == b for a, b in zip(r["post"]["matched"]["0"], r["gold"])) / 10

    mid = files[2]["runs"]
    delta = [round(acc(mid[i]) - acc(mid[i + 4]), 1) for i in range(4)]
    q = json.loads(Path(f"check_{d}_1.json").read_text())
    for r, p in zip(q["runs"], files[1]["runs"]):
        assert r["weights"] == p["weights"]
        assert r["post"]["base"]["0"] == p["post"]["matched"]["0"]
    facts[d] = dict(
        midpoint_gains=delta,
        verified_equal_weights=True,
        sensitivity={k: score(q["runs"], q["pre"], k) for k in q["pre"]},
    )
    print(
        d,
        delta,
        [
            (k, v["exact"], round(v["nll_after"], 2))
            for k, v in facts[d]["sensitivity"].items()
        ],
    )
json.dump(facts, open("checks.json", "w"), indent=2)
