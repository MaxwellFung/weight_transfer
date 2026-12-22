"""Recompute follow-up endpoints from per-item predictions using the standard library."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = {
    "order": [8093, 8101, 8123, 8147, 8161],
    "dual": [8219, 8231, 8263, 8291],
    "forecast": [7831, 7853, 7877, 7901, 7927, 7951],
}


def runs(kind):
    for recipient in ("q15", "q3b"):
        for seed in SEEDS[kind]:
            yield json.loads(
                (
                    ROOT / "followup_results" / kind / f"{recipient}_{seed}.json"
                ).read_text()
            )


def order():
    counts = defaultdict(lambda: [0, 0])
    gains = []
    flips = defaultdict(lambda: [0, 0])
    for d in runs("order"):
        r = d["results"]
        rates = {}
        for early in (0, 1):
            for sw in (0, 1):
                for name in (
                    "native",
                    "base",
                    "clean_order",
                    "output_order",
                    "matched_order",
                    "matched_reader",
                    "matched_false",
                    "patch_counter",
                    "patch_true",
                ):
                    answers = r[f"{early}_{name}"]
                    hits = []
                    for i, (a, b, s, o, n, w) in enumerate(d["cases"]):
                        if s != sw:
                            continue
                        if name.startswith("patch"):
                            hits.append(answers[i])
                            continue
                        u, v = (b, a) if s else (a, b)
                        if name == "matched_false" and s:
                            u = w
                        if o and name != "matched_reader":
                            u, v = v, u
                        is_correct = answers[i] == f" {u}{v}"
                        hits.append(is_correct)
                        if name == "matched_order" and sw and is_correct:
                            flip = flips[(d["dst"], early)]
                            flip[0] += r[f"{early}_patch_counter"][i]
                            flip[1] += 1
                    cell = counts[(d["dst"], sw, name, early)]
                    cell[0] += sum(hits)
                    cell[1] += len(hits)
                    rates[early, sw, name] = mean(hits)
        gains.append(
            (
                d["dst"],
                d["seed"],
                round(
                    100
                    * (
                        (rates[1, 1, "matched_order"] - rates[0, 1, "matched_order"])
                        - (rates[1, 0, "matched_order"] - rates[0, 0, "matched_order"])
                    ),
                    2,
                ),
            )
        )
    return {
        "counts": {" ".join(map(str, k)): v for k, v in counts.items()},
        "paired_flips": {" ".join(map(str, k)): v for k, v in flips.items()},
        "interaction_pp": gains,
    }


def dual():
    counts = defaultdict(lambda: [0, 0])
    for d in runs("dual"):
        g = d["gold"]
        out = d["outputs"]
        strict = [i for i in range(64) if len({v[i] for v in g.values()}) == 4]
        for key in out:
            if not key.startswith("AB_"):
                continue
            name = key[3:]
            for metric in ("both_conflicting", "individual"):
                if metric == "both_conflicting":
                    hits = [
                        all(
                            out[t + "_" + name][i] == " " + g[t][i]
                            for t in ("AB", "BA")
                        )
                        for i in strict
                    ]
                else:
                    hits = [
                        out[t + "_" + name][i] == " " + g[t][i]
                        for t in ("AB", "BA")
                        for i in range(64)
                    ]
                cell = counts[(d["dst"], metric, name)]
                cell[0] += sum(hits)
                cell[1] += len(hits)
    return {" ".join(k): v for k, v in counts.items()}


def forecast():
    cells = []
    errors = defaultdict(list)
    choice = defaultdict(list)
    hit = defaultdict(list)
    for d in runs("forecast"):
        history = [
            json.loads(p.read_text())
            for p in [
                (ROOT / "review_runs" / "locked" / f"{d['dst']}_{s}.json")
                for s in (5309, 5417, 5563)
            ]
        ]
        assert len(history) == 3 and all(h["hashes"] == d["hashes"] for h in history)
        for f, r in d["results"].items():
            cal = r["calibration"]
            scores = r["scores"]
            items = lambda keep: {
                tuple(t[2:4]) for t, c in zip(r["test"], cal) if c == keep
            }
            assert items(True).isdisjoint(items(False))
            targets = {}
            pred = {}
            for m in ("format", "prose"):
                target = mean(v for v, c in zip(scores["matched_" + m], cal) if not c)
                forecasts = r["forecasts"]
                assert forecasts["clean_" + m] == mean(
                    v for v, c in zip(scores["clean_" + m], cal) if c
                )
                pred[m] = forecasts["clean_" + m]
                targets[m] = target
                by_method = {
                    "clean": pred[m],
                    "coded": forecasts["base_" + m],
                    "native": forecasts["native"],
                    "history": mean(
                        mean(h["results"][f]["scores"]["matched_" + m]) for h in history
                    ),
                }
                for k, v in by_method.items():
                    errors[k].append(abs(v - target))
                    hit[k].append((v >= 0.5) == (target >= 0.5))
                cells.append([d["dst"], d["seed"], f, m, target, by_method])
            selected = max(pred, key=pred.get)
            choice["selected"].append(targets[selected])
            choice["always_format"].append(targets["format"])
    by_seed = defaultdict(list)
    for dst, seed, family, bridge, target, predictions in cells:
        by_seed[seed].append(
            abs(predictions["clean"] - target) - abs(predictions["history"] - target)
        )
    return {
        "clean_minus_history_error_pp_by_seed": {
            key: 100 * mean(v) for key, v in by_seed.items()
        },
        "mean_absolute_error_pp": {k: 100 * mean(v) for k, v in errors.items()},
        "threshold_accuracy": {k: mean(v) for k, v in hit.items()},
        "selection_accuracy": {k: mean(v) for k, v in choice.items()},
        "cells": cells,
    }


if __name__ == "__main__":
    import sys

    dispatch = {"order": order, "forecast": forecast, "dual": dual}
    print(json.dumps({k: dispatch[k]() for k in sys.argv[1:] or dispatch}, indent=2))
