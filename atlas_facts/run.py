import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recitation"))
from study import app, run
sys.path.insert(0, str(HERE))
import generate as atlas

@app.local_entrypoint(name="atlas")
def atlas_run():
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads((blind / "passages.json").read_text())]
    rows = atlas.profiles(42)
    for result in run.starmap([
        (direction, 0, prose, docs, [r["answer"] for r in rows], 3e-5, 120, rows, atlas.FORMS)
        for direction in (1, -1)
    ], order_outputs=False):
        (HERE / f"result_{result['direction']}.json").write_text(json.dumps(result))


@app.local_entrypoint()
def thousand():
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads((blind / "passages.json").read_text())]
    rows = atlas.large_profiles(42)
    assert len({r["prompt"] for r in rows}) == 1500
    (HERE / "thousand_examples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    for result in run.starmap([
        (direction, 0, prose, docs, [r["answer"] for r in rows], 3e-5, 940, rows, atlas.FORMS)
        for direction in (1, -1)
    ], order_outputs=False):
        (HERE / f"thousand_{result['direction']}.json").write_text(json.dumps(result))


@app.local_entrypoint()
def independent():
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads((blind / "passages.json").read_text())]
    rows = atlas.large_profiles(42)
    facts = [i for i in range(len(rows)) if i % 3 != 2]
    folder = HERE / "independent"
    folder.mkdir(exist_ok=True)
    jobs = []
    for start in range(0, len(facts), 100):
        ids = facts[start:start+100]
        for direction in (1, -1):
            if not (folder / f"{direction}_{ids[0]}.json").exists():
                jobs.append((direction, 0, prose, docs, [r["answer"] for r in rows],
                             3e-5, 20, rows, atlas.FORMS, ids))
    for result in run.starmap(jobs, order_outputs=False):
        d = result["direction"]
        first = result["rows"][0]["index"]
        path = folder / f"{d}_{first}.json"
        path.with_suffix(".tmp").write_text(json.dumps(result))
        path.with_suffix(".tmp").replace(path)
        print("Finished", path.name, flush=True)


@app.local_entrypoint()
def sixteen():
    import random
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads((blind / "passages.json").read_text())]
    rows = atlas.large_profiles(42)
    countries = list(range(500))
    random.Random(61083).shuffle(countries)
    banks = []
    for j in range(0, 500, 8):
        group = countries[j:j+8]
        banks.append((j//8, group + countries[:8-len(group)], len(group)))
    folder = HERE / "sixteen"
    folder.mkdir(exist_ok=True)
    jobs = []
    for j in range(0, len(banks), 7):
        for direction in (1, -1):
            if not (folder / f"{direction}_{j}.json").exists():
                jobs.append((direction, 0, prose, docs, [r["answer"] for r in rows],
                             3e-5, 60, rows, atlas.FORMS, None, banks[j:j+7]))
    for result in run.starmap(jobs, order_outputs=False):
        path = folder / f"{result['direction']}_{result['banks'][0]['bank']}.json"
        path.with_suffix(".tmp").write_text(json.dumps(result))
        path.with_suffix(".tmp").replace(path)
        print("Finished", path.name, flush=True)


@app.local_entrypoint()
def attributes(audit: bool = False, reassign: bool = False):
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s, _ in json.loads((blind / "passages.json").read_text())]
    rows = atlas.attribute_profiles()
    if reassign:
        assert not audit
        import random
        rng = random.Random(49163)
        for start in range(0, len(rows), 40):
            old = [rows[start + 5*j]["answer"] for j in range(8)]
            while True:
                new = rng.sample(old, len(old))
                if all(x != y for x, y in zip(old, new)):
                    break
            for j, answer in enumerate(new):
                for form in range(5):
                    rows[start + 5*j + form]["answer"] = answer
    forms = [f.format(attr=a, subject="{}") for f in atlas.FIT_FRAMES for a, _ in atlas.ATTRIBUTES]
    folder = HERE / ("attribute_reassigned" if reassign else "attribute_audit" if audit else "attributes")
    folder.mkdir(exist_ok=True)
    (folder / "questions.json").write_text(json.dumps(rows, ensure_ascii=False))
    banks = [(j, [2*j, 2*j+1], 2) for j in range(64)]
    jobs = []
    for j in range(0, 64, 8):
        for direction in (1, -1):
            if not (folder / f"{direction}_{j}.json").exists():
                jobs.append((direction, 0, prose, docs, [r["answer"] for r in rows],
                             3e-5, 80, rows, forms, None, banks[j:j+8], audit))
    for result in run.starmap(jobs, order_outputs=False):
        path = folder / f"{result['direction']}_{result['banks'][0]['bank']}.json"
        path.with_suffix(".tmp").write_text(json.dumps(result))
        path.with_suffix(".tmp").replace(path)
        print("Finished", path.name, flush=True)


@app.local_entrypoint()
def verify_reassign():
    """Refit both worlds in one worker wherever separate ridge solves differ."""
    source = HERE / "attributes"
    swapped = HERE / "attribute_reassigned"
    output = HERE / "attribute_paired"
    output.mkdir(exist_ok=True)
    original = json.loads((source / "questions.json").read_text())
    alt = json.loads((swapped / "questions.json").read_text())
    blind = HERE.parent / "blind"
    docs = json.loads((blind / "review/eval_text.json").read_text())
    prose = [s for s,_ in json.loads((blind / "passages.json").read_text())]
    forms = [f.format(attr=a, subject="{}") for f in atlas.FIT_FRAMES for a,_ in atlas.ATTRIBUTES]
    jobs = []
    for f in source.glob("*.json"):
        if f.name == "questions.json" or (output / f.name).exists():
            continue
        old, new = (json.loads((folder / f.name).read_text()) for folder in (source, swapped))
        if old["matched_map"] == new["matched_map"]:
            continue
        groups = []
        for b in old["banks"]:
            for offset in [0, 128]:
                groups.append((b["bank"], [c+offset for c in b["countries"]], 2))
        jobs.append((old["direction"],0,prose,docs,[r["answer"] for r in original],3e-5,80,
                     original+alt,forms,None,groups))
    for result in run.starmap(jobs, order_outputs=False):
        path = output / f"{result['direction']}_{result['banks'][0]['bank']}.json"
        path.write_text(json.dumps(result))
