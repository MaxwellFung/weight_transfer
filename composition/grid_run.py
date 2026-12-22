from pathlib import Path
import json
from confirm import app, run


@app.local_entrypoint()
def grid():
    repos = json.loads(Path("../relations/sweep/models.json").read_text())
    prose = [s for s, _ in json.loads(Path("../blind/passages.json").read_text())]
    d = Path("review_runs/grid")
    d.mkdir(exist_ok=True, parents=True)
    for mode in ("save", "grid"):
        jobs = [
            (
                "sm",
                "q15",
                s,
                prose,
                repos,
                200,
                False,
                False,
                False,
                False,
                True,
                True,
                dict(key=f"grid_{s}", mode=mode, pct=50, shift=0),
            )
            for s in (2401, 2417, 2441)
            if not (d / f"{mode}_{s}.json").exists()
        ]
        for r in run.starmap(jobs, order_outputs=False):
            (d / f"{mode}_{r['seed']}.json").write_text(json.dumps(r))
