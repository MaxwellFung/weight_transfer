import json, numpy as np
from pathlib import Path


# Randomize relation labels within a profile, applying the same permutation
# across that profile's four assignments. Hold every generated answer fixed.
def test(z, j):
    rng = np.random.default_rng(8395)
    gold = np.array([r["gold"] for r in z["runs"]]).reshape(4, 4, 250)
    pred = np.array([r["post"]["matched"][j] for r in z["runs"]]).reshape(4, 4, 250)
    C = (pred[:, :, None, :] == gold[:, None, :, :]).sum(0).transpose(2, 0, 1)
    observed = C.trace(axis1=1, axis2=2)
    baseline = C.sum((1, 2)) / 4
    advantage = (observed - baseline) * 100 / 16
    import itertools

    perm = np.array(list(itertools.permutations(range(4))))
    wrong = np.array([C[:, np.arange(4), p].sum(1) for p in perm])
    sim = wrong[rng.integers(24, size=(10000, 250)), np.arange(250)].sum(1)
    ci = np.quantile(
        advantage[rng.integers(250, size=(10000, 250))].mean(1), [0.025, 0.975]
    )
    return dict(
        observed=observed.mean() * 100 / 16,
        shuffled=baseline.mean() * 100 / 16,
        ci_points=ci.tolist(),
        p=float((1 + np.sum(sim >= observed.sum())) / 10001),
    )


out = {}
for f in Path(".").glob("result_*geo.json"):
    z = json.loads(f.read_text())
    out[f.stem] = {k: test(z, j) for k, j in [("original", "0"), ("alternate", "1")]}
print(out)
Path("relation_test.json").write_text(json.dumps(out, indent=2))
