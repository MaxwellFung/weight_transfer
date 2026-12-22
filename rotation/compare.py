"""Apply the scaled orthogonal bridge and ridge to the same newly trained upper halves."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recitation"))
sys.path.insert(0, str(ROOT / "atlas_facts"))
from study import app, run
import generate as atlas

def read(path):
    return json.loads(path.read_text())

@app.local_entrypoint()
def compare():
    out = ROOT / "rotation" / "results"
    out.mkdir(exist_ok=True)
    docs = read(ROOT / "blind/review/eval_text.json")
    prose = [s for s, _ in read(ROOT / "blind/passages.json")]
    texts = (ROOT / "recitation/texts.txt").read_text().strip().splitlines()
    base = read(ROOT / "atlas_facts/attributes/questions.json")
    alt = read(ROOT / "atlas_facts/attribute_reassigned/questions.json")
    forms = [f.format(attr=a, subject="{}") for f in atlas.FIT_FRAMES for a, _ in atlas.ATTRIBUTES]
    jobs = []
    for d in [1, -1]:
        for shift in [0,7]:
            if not (out / f"passages_{d}_{shift}.json").exists():
                jobs.append((d,shift,prose,docs,texts,3e-5,120,None,None,None,None,False,True))
        for start in range(0,64,4):
            if (out / f"facts_{d}_{start}.json").exists():
                continue
            banks = [(i,[2*i+offset,2*i+1+offset],2) for i in range(start,start+4) for offset in [0,128]]
            jobs.append((d,0,prose,docs,[r["answer"] for r in base],3e-5,80,base+alt,forms,None,banks,False,True))
    for result in run.starmap(jobs,order_outputs=False):
        d=result["direction"]
        name=f"facts_{d}_{result['banks'][0]['bank']}" if "banks" in result else f"passages_{d}_{result['shift']}"
        dest=out / (name+".json")
        dest.with_suffix(".tmp").write_text(json.dumps(result))
        dest.with_suffix(".tmp").replace(dest)
        print("Saved",name,flush=True)

@app.local_entrypoint()
def capacity():
    import random
    out = ROOT / "rotation/capacity"
    out.mkdir(exist_ok=True)
    docs = read(ROOT / "blind/review/eval_text.json")
    prose = [s for s,_ in read(ROOT / "blind/passages.json")]
    rows = atlas.large_profiles(42)
    countries = list(range(500))
    random.Random(61083).shuffle(countries)
    banks = []
    for j in range(0,500,8):
        group = countries[j:j+8]
        banks.append((j//8,group+countries[:8-len(group)],len(group)))
    jobs = []
    for d in [1,-1]:
        for bs in [None]+[banks[i:i+7] for i in range(0,len(banks),7)]:
            name = "all" if bs is None else bs[0][0]
            if not (out/f"{d}_{name}.json").exists():
                jobs.append((d,0,prose,docs,[v["answer"] for v in rows],3e-5,
                             940 if bs is None else 60,rows,atlas.FORMS,None,bs,False,True))
    for r in run.starmap(jobs,order_outputs=False):
        name = r["banks"][0]["bank"] if "banks" in r else "all"
        dest=out/f"{r['direction']}_{name}.json"
        dest.with_suffix(".tmp").write_text(json.dumps(r))
        dest.with_suffix(".tmp").replace(dest)
        print("Saved",dest.name,flush=True)

@app.local_entrypoint()
def cues():
    out = ROOT / "rotation/cues"
    out.mkdir(exist_ok=True)
    docs = read(ROOT / "blind/review/eval_text.json")
    prose = [s for s,_ in read(ROOT / "blind/passages.json")]
    rows = read(ROOT / "atlas_facts/attributes/questions.json")
    forms = [f.format(attr=a, subject="{}") for f in atlas.FIT_FRAMES for a,_ in atlas.ATTRIBUTES]
    groups = [(i,[2*i,2*i+1],2) for i in range(64)]
    jobs = [(d,0,prose,docs,[r["answer"] for r in rows],3e-5,80,rows,forms,None,groups[i:i+8],True,True)
            for d in [1,-1] for i in range(0,64,8) if not (out/f"{d}_{i}.json").exists()]
    for r in run.starmap(jobs,order_outputs=False):
        dest=out/f"{r['direction']}_{r['banks'][0]['bank']}.json"
        dest.with_suffix(".tmp").write_text(json.dumps(r))
        dest.with_suffix(".tmp").replace(dest)
        print("Saved",dest.name,flush=True)
