"""Reproduce the post-review controls from the composition directory."""

import json
from pathlib import Path
import modal
from confirm import app, run


@app.local_entrypoint()
def review():
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    out = Path("review_runs")
    out.mkdir(exist_ok=True)
    plans = []
    for seed in (2401, 2417, 2441):
        for dst in ("q15", "q3b"):
            for mode in ("main", "aux", "mask"):
                plans.append(("sm", dst, seed, mode, 50, 0))
        for shift in (1, 2):
            plans.append(("sm", "q15", seed, "cross", 50, shift))
    for pct in (25, 75):
        plans.append(("sm", "q15", 2401, "cross", pct, 0))
    for src, dst in (("p41", "q15"), ("q15", "sm")):
        plans.append((src, dst, 2401, "cross", 50, 0))
    jobs = []
    for src, dst, seed, mode, pct, shift in plans:
        key = f"{src}_{dst}_{seed}_{mode}_{pct}_{shift}"
        if not (out / (key + ".json")).exists():
            jobs.append(
                (
                    src,
                    dst,
                    seed,
                    prose,
                    repos,
                    200,
                    False,
                    False,
                    False,
                    False,
                    True,
                    True,
                    dict(key=key, mode=mode, pct=pct, shift=shift),
                )
            )
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", repr(r), flush=True)
            continue
        dest = out / (r["review"]["key"] + ".json")
        dest.with_suffix(".tmp").write_text(json.dumps(r))
        dest.with_suffix(".tmp").replace(dest)
        print("saved", dest, flush=True)
