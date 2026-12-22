from pathlib import Path
import json
from confirm import app, run


@app.local_entrypoint()
def stress():
    Path("review_runs").mkdir(exist_ok=True)
    repos = json.loads(Path("../inputs/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../inputs/passages.json").read_text())]
    jobs = []
    for fit in (2401, 5707, 5903):
        key = f"stress_{fit}"
        if not Path(f"review_runs/{key}.json").exists():
            jobs.append(
                (
                    "sm",
                    "q15",
                    2401,
                    prose,
                    repos,
                    200,
                    False,
                    False,
                    False,
                    False,
                    True,
                    True,
                    dict(key=key, mode="stress", pct=50, shift=0, fit_seed=fit),
                )
            )
    for r in run.starmap(jobs, order_outputs=False):
        Path("review_runs/" + r["review"]["key"] + ".json").write_text(json.dumps(r))
