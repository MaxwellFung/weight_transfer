"""Reproduce the reviewer controls offline; one row per fit, arm, and endpoint."""

import argparse
import hashlib
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
folder = here / "review_runs"
rows = []


def add(suite, condition, seed, src, dst, fmt, endpoint, values):
    rows.append(
        (suite, condition, seed, src, dst, fmt, endpoint, sum(values), len(values))
    )


def load(p):
    return json.loads(p.read_text())


def clipped(values, mask):
    return [v for v, ok in zip(values, mask, strict=True) if ok]


def main(complete):
    hashes = defaultdict(set)
    checks = defaultdict(list)
    panels = sorted(folder.glob("*.json"))
    if complete:
        manifest = folder / "interfaces/SHA256SUMS.txt"
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            assert (
                hashlib.sha256((manifest.parent / name).read_bytes()).hexdigest()
                == digest
            )
        assert len(list((folder / "locked").glob("*.json"))) == 8
        assert len(list(folder.glob("sm_*_main*"))) == 6
        assert (
            len(list(folder.glob("*_aux_*"))) == 6
            and len(list(folder.glob("*_mask_*"))) == 6
        )
        assert len(list(folder.glob("*_cross_*"))) == 10
        assert len(list(folder.glob("stress_*.json"))) == 3
        assert (
            len(list(folder.glob("routing_*.json"))) == 3
            and len(list(folder.glob("replay_*.json"))) == 6
        )
        assert (
            len(list((folder / "audit").glob("*.json"))) == 6
            and len(list((folder / "natural").glob("*.json"))) == 6
        )
        assert len(list((folder / "reverse").glob("*.json"))) == 3
        assert (
            len(list((folder / "expanded").glob("*.json"))) == 2
            and len(list((folder / "transfer").glob("*.json"))) == 6
        )
        assert len(list((folder / "grid").glob("grid_*.json"))) == 3
        assert (
            len(list((folder / "universal").glob("*.json"))) == 6
            and len(list((folder / "shared").glob("*.json"))) == 4
        )
    for p in panels:
        d = load(p)
        if p.name.startswith("routing_"):
            for arm, r in d["results"].items():
                for key, vals in r.items():
                    fmt, name = key.split("_", 1)
                    add("two-hop", arm, d["seed"], "sm", "q15", fmt, name, vals)
            continue
        src, dst, seed = d["src"], d["dst"], d["seed"]
        if p.name.startswith("replay_"):
            old = load(
                here.parent / "rotation" / "operators" / f"{src}_{dst}_{seed}.json"
            )
            common = [
                a and b for a, b in zip(old["list_strict_0"], old["list_strict_10"])
            ]
            for arm, r in d["replay"].items():
                add("replay", arm, seed, src, dst, 0, "probe", r["probe"])
                add("replay", arm, seed, src, dst, 0, "print", r["list"])
                for fmt, entry in enumerate(r["formats"]):
                    hist = old["scores"][str(fmt)][arm + "_reader_rotation"][1]
                    recreated = d["scores"][str(fmt)][arm + "_reader_rotation"][1]
                    for name, vs in entry.items():
                        if isinstance(vs, list) and name != "distinct":
                            add("replay", arm, seed, src, dst, fmt, name, vs)
                            add(
                                "replay-shared",
                                arm,
                                seed,
                                src,
                                dst,
                                fmt,
                                name,
                                clipped(vs, common * 4),
                            )
                            if name in ("sham", "one_digit", "shuffled"):
                                add(
                                    "replay-counterfactual",
                                    arm,
                                    seed,
                                    src,
                                    dst,
                                    fmt,
                                    name,
                                    clipped(vs, entry["distinct"]),
                                )
                    for name, vs in [
                        ("retrain-changes", [a != b for a, b in zip(hist, recreated)]),
                        (
                            "scoring-changes",
                            [a != b for a, b in zip(recreated, entry["rotation"])],
                        ),
                    ]:
                        add("replay", arm, seed, src, dst, fmt, name, vs)
                for j, (a, b) in enumerate(r["nll"]):
                    assert a[1] == b[1] and a[1] > 0
                    rows.append(
                        (
                            "prose-loss",
                            arm,
                            seed,
                            src,
                            dst,
                            0,
                            ["reader", "answerer"][j],
                            b[0] - a[0],
                            a[1],
                        )
                    )
            continue
        plan = d["review"]
        mode = plan["mode"]
        pct = plan["pct"]
        shift = plan["shift"]
        group = mode if pct == 50 else f"cut{pct}"
        for arm, r in d["arms"].items():
            sid = plan.get("fit_seed", seed)
            for k in ("list", "probe"):
                add(group, arm, sid, src, dst, 0, k, r[k])
            for fmt, scores in enumerate(r["formats"]):
                for k, vs in scores.items():
                    add(group, arm, sid, src, dst, fmt, k, vs)
                    if (
                        src == "sm"
                        and dst == "q15"
                        and pct == 50
                        and mode in ("main", "cross")
                    ):
                        partner = ([2401, 2417, 2441].index(seed) + shift) % 3
                        add(
                            "partners",
                            arm,
                            seed,
                            src,
                            dst,
                            fmt,
                            str(partner + 1) + "-" + k,
                            vs,
                        )
                        hashes["reader", seed, arm].add(d["reader_hash"][arm])
                        hashes["answerer", partner].add(d["answerer_hash"])
                        hashes["map", k].add(d["digests"].get(k))
                        hashes["split"].add(tuple(map(tuple, d["test"])))
            if "lengths" in r:
                for n, score in r["lengths"].items():
                    for k, vs in score.items():
                        add("lengths", arm, sid, src, dst, n, k, vs)
        if mode in ("main", "cross") and shift == 0:
            for fmt, scores in enumerate(d["ceilings"]):
                for k, vs in scores.items():
                    add("ceiling" + str(pct), "clean", seed, src, dst, fmt, k, vs)
    fixed_hashes = defaultdict(set)
    for p in sorted((folder / "grid").glob("grid_*.json")):
        d = load(p)
        for key, v in d["fixed_map_hashes"].items():
            fixed_hashes["map", key].add(v)
        for arm, r in d["arms"].items():
            for partner, c in r["grid"].items():
                fixed_hashes["answerer", partner].add(c["hash"])
                for fmt in ("0", "1"):
                    for name, vs in c[fmt].items():
                        add(
                            "locked-grid",
                            arm,
                            d["seed"],
                            d["src"],
                            d["dst"],
                            fmt,
                            partner + "-" + name,
                            vs,
                        )
    assert all(len(v) == 1 for v in fixed_hashes.values()), fixed_hashes
    for path in sorted(
        p
        for sub in (
            "universal",
            "expanded",
            "transfer",
            "reverse",
            "audit",
            "natural",
            "locked",
        )
        for p in (folder / sub).glob("*.json")
    ):
        d = load(path)
        for k, v in d["hashes"].items():
            hashes[path.parent.name, d["dst"], k].add(v)
        if "results" not in d:
            assert path.parent.name == "locked"
            continue
        for family, rec in d["results"].items():
            for k, vs in rec["scores"].items():
                add(
                    path.parent.name,
                    family,
                    d["seed"],
                    d.get("src", "sm"),
                    d["dst"],
                    0,
                    k,
                    vs,
                )
                if family == "record" and path.parent.name in (
                    "universal",
                    "locked",
                    "natural",
                    "reverse",
                ):
                    must_swap = [
                        bool(rec["layouts"][c]) for _, c, i, j, o in rec["test"]
                    ]
                    add(
                        path.parent.name + "-swap",
                        family,
                        d["seed"],
                        d.get("src", "sm"),
                        d["dst"],
                        0,
                        k,
                        clipped(vs, must_swap),
                    )
    for path in sorted((folder / "shared").glob("*.json")):
        d = load(path)
        for m, scores in d["scores"].items():
            for k, vs in scores.items():
                if k != "prefix":
                    add("shared-bridge", m, d["seed"], d["src"], d["dst"], 0, k, vs)
    # Pair the two objectives, all four operations and both colors by the original unordered inputs.
    for path in sorted((here.parent / "rotation" / "operators").glob("*.json")):
        d = load(path)
        common = [a and b for a, b in zip(d["list_strict_0"], d["list_strict_10"])]
        for arm in ("0", "10", "native"):
            key = "native" if arm == "native" else arm + "_reader_rotation"
            v = d["scores"]["0"][key][1]
            for r in range(4):
                add(
                    "old-rule",
                    arm,
                    d["seed"],
                    d["src"],
                    d["dst"],
                    0,
                    r,
                    clipped(v[r * 256 : r * 256 + 256], common),
                )
        for j, pair in enumerate(d["test"]):
            values = d["scores"]["0"]
            diffs = [
                int(values["10_reader_rotation"][1][r * 256 + j * 2 + c])
                - int(values["0_reader_rotation"][1][r * 256 + j * 2 + c])
                for r in range(4)
                for c in range(2)
            ]
            checks[d["dst"], tuple(sorted(pair))].extend(diffs)
    intervals = []
    for dst in sorted({k[0] for k in checks}):
        groups = [(sum(v), len(v)) for (d, p), v in checks.items() if d == dst]
        rng = random.Random(60321)

        def ratio(groups):
            return sum(a for a, b in groups) / sum(b for a, b in groups)

        boots = sorted(ratio(rng.choices(groups, k=len(groups))) for _ in range(4000))
        intervals.append([dst, len(groups), ratio(groups), boots[99], boots[3899]])
    for key, values in hashes.items():
        if key[0] == "locked":
            assert len(values) == 1, (key, values)
    mismatches = {str(k): len(v) for k, v in hashes.items() if len(v) > 1}
    print(
        "Numerical hash variation across separate refits (the archived grid is checked independently):",
        mismatches,
    )
    with (folder / "outcomes.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "suite condition seed reader answerer wording endpoint numerator denominator".split()
        )
        w.writerows(rows)
    with (folder / "intervals.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["answerer", "distinct_printed_pairs", "difference", "lower", "upper"]
        )
        w.writerows(intervals)
    print(len(rows), "rows. Conditional paired intervals:", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    main(parser.parse_args().complete)
