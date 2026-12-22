"""Prospective tests using preassigned seeds and existing pinned checkpoints."""

import json
from pathlib import Path
from universal import app, trial


@app.local_entrypoint()
def followup(kind: str):
    seeds = {
        "dual": [8219, 8231, 8263, 8291],
        "forecast": [7831, 7853, 7877, 7901, 7927, 7951],
        "order": [8093, 8101, 8123, 8147, 8161],
    }[kind]
    folder = Path("followup_results") / kind
    folder.mkdir(exist_ok=True, parents=True)
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    jobs = [
        (dst, seed, repos, prose, False, False, False, False, False, "load", kind)
        for dst in ("q15", "q3b")
        for seed in seeds
        if not (folder / f"{dst}_{seed}.json").exists()
    ]
    for r in trial.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", repr(r), flush=True)
            continue
        path = folder / f"{r['dst']}_{r['seed']}.json"
        path.with_suffix(".tmp").write_text(json.dumps(r))
        path.with_suffix(".tmp").replace(path)
        print("saved", path, flush=True)
