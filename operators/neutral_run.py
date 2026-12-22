"""Factorial color-removal control for the published Qwen2.5 reader comparison."""

import json
from pathlib import Path
from confirm import app, run


@app.local_entrypoint()
def neutral():
    root = Path(__file__).resolve().parent
    folder = root / "neutral_results"
    folder.mkdir(exist_ok=True)
    repos = json.loads((root / "../inputs/models.json").read_text())
    prose = [s for s, _ in json.loads((root / "../inputs/passages.json").read_text())]
    labels = [
        (mode, seed)
        for mode in ("both", "answerer", "reader")
        for seed in (2281, 2293, 2309)
        if not (folder / f"{mode}_{seed}.json").exists()
    ]
    jobs = [
        (
            "sm",
            "q15",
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
            False,
            mode,
        )
        for mode, seed in labels
    ]
    for (mode, seed), result in zip(labels, run.starmap(jobs, return_exceptions=True)):
        if isinstance(result, Exception):
            print("FAILED", mode, seed, repr(result), flush=True)
            continue
        assert result["seed"] == seed
        path = folder / f"{mode}_{seed}.json"
        path.with_suffix(".tmp").write_text(json.dumps(result))
        path.with_suffix(".tmp").replace(path)
        print("Saved", path.name, flush=True)


@app.local_entrypoint()
def reference():
    root = Path(__file__).resolve().parent
    repos = json.loads((root / "../inputs/models.json").read_text())
    prose = [s for s, _ in json.loads((root / "../inputs/passages.json").read_text())]
    jobs = [
        (
            "sm",
            "q15",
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
            False,
        )
        for seed in (2281, 2293, 2309)
    ]
    for result in run.starmap(jobs, order_outputs=False):
        path = root / "neutral_results" / f"reference_{result['seed']}.json"
        path.with_suffix(".tmp").write_text(json.dumps(result))
        path.with_suffix(".tmp").replace(path)
        print("Saved", path.name, flush=True)


@app.local_entrypoint()
def locked():
    root = Path(__file__).resolve().parent
    repos = json.loads((root / "../inputs/models.json").read_text())
    prose = [s for s, _ in json.loads((root / "../inputs/passages.json").read_text())]

    def args(seed, mode, bridge):
        return (
            "sm",
            "q15",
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
            False,
            mode,
            bridge,
        )

    folder = root / "neutral_results"
    folder.mkdir(exist_ok=True)
    key = "0c8998646cd953834e7f190af2edeb6e10b8887fa62f69425e612eb006af7ffc"
    print("Locked serialized rotation", key, flush=True)
    modes = ("both", "answerer", "reader", "reference")
    queued = []
    for mode in modes:
        for seed in (2281, 2293, 2309):
            path = folder / f"{mode}_{seed}.json"
            if (
                not path.exists()
                or json.loads(path.read_text())["digests"]["rotation"] != key
            ):
                queued.append((mode, seed))
    print("Fits requiring the serialized map", queued, flush=True)
    for (mode, seed), d in zip(
        queued,
        run.starmap([args(s, None if m == "reference" else m, key) for m, s in queued]),
    ):
        assert d["seed"] == seed and d["digests"]["rotation"] == key
        path = folder / f"{mode}_{seed}.json"
        if path.exists():
            old = json.loads(path.read_text())["digests"]["rotation"]
            archive = folder / "alternate_maps"
            archive.mkdir(exist_ok=True)
            path.rename(archive / f"{mode}_{seed}_{old[:10]}.json")
        path.with_suffix(".tmp").write_text(json.dumps(d))
        path.with_suffix(".tmp").replace(path)
        print("Saved", path.name, flush=True)
