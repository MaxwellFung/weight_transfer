"""Run from weight_transfer/composition. Only corrected outputs are scored."""

from pathlib import Path
import csv, json, random, statistics as st
from collections import defaultdict


def load(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]


def pct(v):
    return round(100 * st.mean(v), 2)


def main():
    rows = []

    def add(study, r, fmt, k, v):
        rows.append(
            [
                study,
                r["src"],
                r["dst"],
                r["seed"],
                r.get("idx", int(r.get("wide", False))),
                fmt,
                k,
                sum(v),
                len(v),
                pct(v),
            ]
        )

    for folder in [
        ".",
        "confirm",
        "controls",
        "joint",
        "cross",
        "aliases",
        "shared",
        "more",
        "panel",
        "prefix",
    ]:
        runs = load(folder)
        print(folder, len(runs))
        for r in runs:
            for k, v in r.items():
                if k.startswith("list_"):
                    add(folder, r, "list", k, v)
            for fmt, d in r["scores"].items():
                if folder in ("prefix", "joint"):
                    field = "list_strict_" if folder == "prefix" else "list_"
                    common = [a and b for a, b in zip(r[field + "0"], r[field + "10"])]
                    assert len(common) == 256
                    for method in ["0_reader", "10_reader", "native"]:
                        sel = [a for a, m in zip(d[method][1], common * 4) if m]
                        add(folder, r, fmt, method + "_both_solved", sel)
                if folder == "shared":
                    for k, v in d.items():
                        if k != "prefix":
                            add(folder, r, k, fmt, v)
                    continue
                for k, v in d.items():
                    if isinstance(v[0], list):
                        add(folder, r, fmt, k, v[1])
                        if k in ["greedy", "hybrid", "native", "template", "text"]:
                            add(folder, r, fmt, k + "_digits", v[0])
                            for i, rule in enumerate(
                                ["concat", "interleave", "sum", "difference"]
                            ):
                                add(
                                    folder,
                                    r,
                                    fmt,
                                    k + "_" + rule,
                                    v[1][i * 256 : (i + 1) * 256],
                                )
                            add(
                                folder,
                                r,
                                fmt,
                                k + "_all4",
                                [all(v[1][j::256]) for j in range(256)],
                            )
                            add(
                                folder,
                                r,
                                fmt,
                                k + "_all8",
                                [
                                    all(v[1][j::256] + v[1][j + 1 :: 256])
                                    for j in range(0, 256, 2)
                                ],
                            )
                    else:
                        add(folder, r, fmt, k, v)
            if "test" in r:
                canon = lambda x: {tuple(sorted(p)) for p in x}
                assert not canon(r["test"]) & canon(r["anchors"] + r["train"])
                aa = r["alphabet"]
                if len(aa) == 9:
                    aa = ["".join(aa[i:] + aa[:i]) for i in (0, 4)]
                for code in aa:
                    table = str.maketrans("123456789", code)
                    clean = [
                        [int(str(a).translate(table)) for a in p] for p in r["test"]
                    ]
                    assert not canon(clean) & canon(r["anchors"] + r["train"])
    with open("scores.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "study",
                "reader",
                "answerer",
                "seed_or_code",
                "rule_set_or_wide",
                "test",
                "metric",
                "correct",
                "n",
                "percent",
            ]
        )
        w.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        if row[0] != ".":
            groups[tuple(row[:3] + row[5:7])].append(row[7:])
    with open("means.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "study",
                "reader",
                "answerer",
                "test",
                "metric",
                "runs",
                "correct",
                "n",
                "percent",
                "min_pct",
                "max_pct",
            ]
        )
        for k, v in sorted(groups.items()):
            a, b, c = zip(*v)
            w.writerow(
                [
                    *k,
                    len(v),
                    sum(a),
                    sum(b),
                    round(sum(a) * 100 / sum(b), 2),
                    min(c),
                    max(c),
                ]
            )
    diffs = []
    for pair in [("sm", "q3b"), ("sm", "q15"), ("q15", "sm"), ("q3b", "sm")]:
        runs = [r for r in load("confirm") if (r["src"], r["dst"]) == pair]
        if not runs:
            continue
        assert len({r["digests"]["template"] for r in runs}) == 1
        for fmt in ["0", "1"]:
            ss = [r["scores"][fmt] for r in runs]
            print(
                pair,
                fmt,
                {
                    k: pct(sum([d[k][1] for d in ss], []))
                    for k in (
                        "native",
                        "greedy",
                        "untrained",
                        "wrong_code",
                        "operand_only",
                        "except_operand",
                        "base_answerer",
                    )
                },
            )
            diffs.extend(
                [a != b for d in ss for a, b in zip(d["greedy"][1], d["template"][1])]
            )
    print("Greedy disagreements", sum(diffs), len(diffs))
    for sub in ["controls", "panel", "more", "joint", "prefix"]:
        ds = [
            a != b
            for r in load(sub)
            for d in r["scores"].values()
            for a, b in zip(d["greedy"][1], d["template"][1])
        ]
        print(sub, "greedy differences", sum(ds), len(ds))
    cs = load("cross")
    if cs:
        assert len({r["digests"]["template"] for r in cs}) == 1
        print(
            "crossed checksums",
            len(set(r["reader_digest"] for r in cs)),
            len(set(r["answerer_digest"] for r in cs)),
        )
        assert len({str(r["test"]) for r in cs}) == 1
        for key in ["seed", "idx"]:
            dg = "reader_digest" if key == "seed" else "answerer_digest"
            for i in range(3):
                assert len({r[dg] for r in cs if r[key] == i}) <= 1
    # Paired cluster resampling conditional on these fits, keeping all colors/rules together.
    records = []
    for r in load("confirm"):
        for fmt, d in r["scores"].items():
            for k in (
                "untrained",
                "native",
                "base_answerer",
                "operand_only",
                "wrong_code",
            ):
                diff = [int(a) - int(b) for a, b in zip(d["greedy"][1], d[k][1])]
                values = [
                    sum(diff[j::256] + diff[j + 1 :: 256]) / 8 for j in range(0, 256, 2)
                ]
                rng = random.Random(85327)
                boots = sorted(
                    sum(rng.choices(values, k=128)) / 128 for _ in range(2000)
                )
                records.append(
                    [
                        r["src"],
                        r["dst"],
                        r["seed"],
                        fmt,
                        k,
                        round(100 * st.mean(values), 2),
                        round(100 * boots[49], 2),
                        round(100 * boots[1949], 2),
                    ]
                )
    with open("objective.csv", "w") as fo:
        w = csv.writer(fo)
        w.writerow(
            [
                "study",
                "answerer",
                "seed",
                "format",
                "subset",
                "questions",
                "ce_correct",
                "combined_correct",
                "pp_gain",
                "p2.5",
                "p97.5",
            ]
        )
        for folder in ("joint", "prefix"):
            for r in load(folder):
                field = "list_strict_" if folder == "prefix" else "list_"
                common = [a and b for a, b in zip(r[field + "0"], r[field + "10"])]
                for fmt, d in r["scores"].items():
                    for name, select in [("all", [True] * 256), ("both", common)]:
                        a = d["0_reader"][1]
                        b = d["10_reader"][1]
                        ids = [
                            [
                                j + 256 * k
                                for k in range(4)
                                for j in (i, i + 1)
                                if select[j]
                            ]
                            for i in range(0, 256, 2)
                        ]
                        groups = [
                            (sum(int(b[j]) - int(a[j]) for j in idx), len(idx))
                            for idx in ids
                        ]
                        rng = random.Random(7143)
                        draws = []
                        for _ in range(2000):
                            totals, ns = zip(*rng.choices(groups, k=128))
                            draws.append(100 * sum(totals) / sum(ns))
                        draws.sort()
                        left = sum(a[j] for g in ids for j in g)
                        right = sum(b[j] for g in ids for j in g)
                        n = sum(map(len, ids))
                        w.writerow(
                            [
                                folder,
                                r["dst"],
                                r["seed"],
                                fmt,
                                name,
                                n,
                                left,
                                right,
                                round(100 * (right - left) / n, 2),
                                round(draws[49], 2),
                                round(draws[1949], 2),
                            ]
                        )
    with open("paired.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "reader",
                "answerer",
                "seed",
                "format",
                "baseline",
                "hybrid_minus_baseline_pp",
                "p2.5",
                "p97.5",
            ]
        )
        w.writerows(records)


if __name__ == "__main__":
    main()
