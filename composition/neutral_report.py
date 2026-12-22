"""Score both prefix changes on the exact lists used for the paper's comparison."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SEEDS = (2281, 2293, 2309)
ARMS = ("reference", "answerer", "reader", "both")


def load(arm, seed):
    path = (
        ROOT / f"../rotation/operators/sm_q15_{seed}.json"
        if arm == "original"
        else ROOT / f"neutral_results/{arm}_{seed}.json"
    )
    return json.loads(path.read_text())


def report():
    rows = []
    for seed in SEEDS:
        original = load("original", seed)
        arms = {arm: load(arm, seed) for arm in ARMS}
        assert (
            arms["reference"]["digests"]["rotation"] == original["digests"]["rotation"]
        )
        fixed = [
            a and b
            for a, b in zip(original["list_strict_0"], original["list_strict_10"])
        ] * 4
        shared = [
            all(d["list_strict_0"][i] and d["list_strict_10"][i] for d in arms.values())
            for i in range(256)
        ] * 4
        for arm, d in arms.items():
            assert d["digests"]["rotation"] == arms["reference"]["digests"]["rotation"]
            assert d["digests"]["template"] == original["digests"]["template"]
            assert all(
                d[key] == original[key]
                for key in (
                    "train",
                    "test",
                    "anchors",
                    "ops",
                    "alphabet",
                    "reader_examples",
                )
            )
            for cohort, mask in [
                ("original paired", fixed),
                ("shared across all arms", shared),
                ("all", [True] * 1024),
            ]:
                for endpoint in (
                    "native",
                    "no_decode",
                    "0_reader_rotation",
                    "10_reader_rotation",
                ):
                    hits = d["scores"]["0"][endpoint][1]
                    assert len(hits) == len(mask) == 1024
                    rows.append(
                        (
                            arm,
                            seed,
                            cohort,
                            endpoint,
                            sum(h and m for h, m in zip(hits, mask)),
                            sum(mask),
                        )
                    )
    for cohort in ("original paired", "shared across all arms", "all"):
        print(cohort)
        for arm in ARMS:
            counts = []
            for name in (
                "native",
                "no_decode",
                "0_reader_rotation",
                "10_reader_rotation",
            ):
                subset = [x for x in rows if (x[0], x[2], x[3]) == (arm, cohort, name)]
                correct = sum(x[-2] for x in subset)
                total = sum(x[-1] for x in subset)
                counts.append(
                    f"{name} {correct}/{total} ({100 * correct / total:.1f}%)"
                )
            print(arm, *counts, sep=" | ")
    print("Per-assignment matched graft, paper cohort")
    for r in rows:
        if r[2:4] == ("original paired", "10_reader_rotation"):
            print(r[0], r[1], r[-2:])
    print("Change only the color: both distinct answers correct")
    for arm in ARMS:
        wins = total = 0
        for seed in SEEDS:
            d = load(arm, seed)
            alpha = d["alphabet"]
            codes = [
                str.maketrans("123456789", "".join(alpha[n:] + alpha[:n]))
                for n in (0, 4)
            ]
            hits = d["scores"]["0"]["10_reader_rotation"][1]
            for op in range(4):
                for i, (a, b) in enumerate(d["test"]):
                    values = []
                    for code in codes:
                        x, y = (str(v).translate(code) for v in (a, b))
                        values.append(
                            (
                                y + x,
                                x[0] + y[0] + x[1] + y[1],
                                str(int(x) + int(y)),
                                str(abs(int(x) - int(y))),
                            )[op]
                        )
                    if values[0] != values[1]:
                        total += 1
                        j = op * 256 + 2 * i
                        wins += hits[j] and hits[j + 1]
        print(arm, wins, total)
    return rows


if __name__ == "__main__":
    report()
