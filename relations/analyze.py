import json, csv
from pathlib import Path
from collections import Counter
from statistics import mean

out = []
examples = {}
all_labels = {}
for f in sorted(Path().glob("result_*.json")):
    z = json.loads(f.read_text())
    d = z["direction"]
    kind = z["kind"]
    table = dict(zip(z["answer_ids"], z["answers"]))
    assert z["cuts"] == ([14, 12] if d == 1 else [12, 14])
    runs = z["runs"]
    assert len(runs) == 4
    for i, r in enumerate(runs):
        keyed = [table[v] for v in r["gold"]]
        assert all_labels.setdefault((kind, i), keyed) == keyed
        for j in range(4):
            counts = Counter(keyed[j * 250 : (j + 1) * 250])
            assert set(counts) == set(z["pools"][j]) and max(counts.values()) == min(
                counts.values()
            )
        for j in range(250):
            assert len(set(keyed[j::250])) == 4
        if i % 2:
            assert all(x != y for x, y in zip(r["gold"], runs[i - 1]["gold"]))
            if kind == "geo":
                assert (
                    r["gold"] == runs[i - 1]["gold"][250:] + runs[i - 1]["gold"][:250]
                )
    for k in z["pre"]:

        def get(r, j="0"):
            return r["post"][k][j]

        def count(v, g):
            return sum(a == b for a, b in zip(v, g))

        def four(v, g):
            return sum(v[i::250] == g[i::250] for i in range(250))

        def others(v, g):
            return sum(a != g[i] and a in g[i % 250 :: 250] for i, a in enumerate(v))

        def hits(j):
            return [count(get(r, j), r["gold"]) for r in runs]

        def paired(j):
            return sum(
                i == x and l == y
                for a, b in zip(runs[::2], runs[1::2])
                for i, x, l, y in zip(get(a, j), a["gold"], get(b, j), b["gold"])
            )

        scores = hits("0")
        row = dict(
            panel=kind,
            recipient="Qwen" if d == 1 else "SmolLM2",
            bridge=k,
            pre=sum(count(z["pre"][k]["0"], r["gold"]) for r in runs) / 40,
            exact=sum(scores) / 40,
            low=min(scores) / 10,
            high=max(scores) / 10,
            all4=sum(four(get(r), r["gold"]) for r in runs) / 10,
            reword=sum(hits("1")) / 40,
            reword_all4=sum(four(get(r, "1"), r["gold"]) for r in runs) / 10,
            other_fact=sum(others(get(r), r["gold"]) for r in runs) / 40,
            both=paired("0") / 20,
            prose_before=z["pre"][k]["nll"],
            prose_after=mean(r["post"][k]["nll"] for r in runs),
        )
        for j in range(4):
            row["r" + str(j)] = (
                sum(
                    count(
                        get(r)[j * 250 : j * 250 + 250],
                        r["gold"][j * 250 : j * 250 + 250],
                    )
                    for r in runs
                )
                / 10
            )
        out.append(row)
        if k == "matched":
            for i in range(250):
                if all(get(r)[i::250] == r["gold"][i::250] for r in runs[:2]):
                    examples[f.stem] = [
                        z["keys"][i],
                        [[table[v] for v in r["gold"][i::250]] for r in runs[:2]],
                    ]
                    break
        print(
            kind,
            d,
            k,
            *[
                round(row[n], 2)
                for n in [
                    "pre",
                    "exact",
                    "all4",
                    "reword",
                    "other_fact",
                    "both",
                    "prose_after",
                ]
            ],
        )
if out:
    with open("scores.csv", "w") as f:
        c = csv.DictWriter(f, fieldnames=list(out[0]))
        c.writeheader()
        c.writerows(out)
    print(examples)
