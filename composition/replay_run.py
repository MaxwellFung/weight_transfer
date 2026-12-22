import json
from pathlib import Path
from confirm import app, run


@app.local_entrypoint()
def replay():
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    path = Path("review_runs")
    path.mkdir(exist_ok=True)
    jobs = [
        (
            "sm",
            dst,
            seed,
            prose,
            repos,
            200,
            False,
            True,
            True,
            False,
            True,
            True,
            None,
            True,
        )
        for dst in ("q15", "q3b")
        for seed in (2281, 2293, 2309)
        if not (path / f"replay_{dst}_{seed}.json").exists()
    ]
    for r in run.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", repr(r), flush=True)
            continue
        (path / f"replay_{r['dst']}_{r['seed']}.json").write_text(json.dumps(r))
