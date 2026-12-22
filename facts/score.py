"""Aggregate paired bridge comparisons from the saved predictions. No model or GPU required."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
base = read(ROOT.parent / "inputs/questions.json")
alt = read(ROOT.parent / "inputs/reassigned.json")

methods = ["native","matched","rotation","rotation_wrong"]
totals = defaultdict(lambda:[0,0])
diffs = defaultdict(list)

def add(test, target, method, hits, count):
    row=totals[test,target,method]
    row[0]+=hits
    row[1]+=count

def correct(p,gold):
    return p["stop"] and p["text"]==" "+gold

def target(d):
    return "Qwen2.5" if d==1 else "SmolLM2"

def files(folder, pattern):
    return (read(p) for p in sorted((ROOT / folder).glob(pattern)))

for r in files("results","facts_*.json"):
    name=target(r["direction"])
    bs=r["banks"]
    for x,y in zip(bs[::2],bs[1::2],strict=True):
        assert x["bank"]==y["bank"] and [v+128 for v in x["countries"]]==y["countries"]
        by_method={}
        for m in methods:
            first,second=[],[]
            for k,c in enumerate(x["countries"]):
                for a in range(8):
                    j=5*a+2
                    qa,qb=base[40*c+j],alt[40*c+j]
                    assert qa["prompt"]==qb["prompt"] and qa["answer"]!=qb["answer"]
                    first.append(correct(x["preds"][m][k*40+j],qa["answer"]))
                    second.append(correct(y["preds"][m][k*40+j],qb["answer"]))
            by_method[m]=[sum(first),sum(second),sum(a and b for a,b in zip(first,second))]
            for test,h in zip(["Original facts","Reassigned facts","Both conflicting answers"],by_method[m]):
                add(test,name,m,h,len(first))
        for idx,test in [(0,"Original facts"),(2,"Both conflicting answers")]:
            for control in ["matched","rotation_wrong"]:
                diffs[test,name,control].append((by_method["rotation"][idx]-by_method[control][idx])/16)

for r in files("results","passages_*.json"):
    name=target(r["direction"])
    for m in methods:
        post=r["post"][m]
        hit=[p["text"]==v and p["stop"] for p,v in zip(post["greedy"],r["targets"])]
        add("Passages exact",name,m,sum(hit),len(hit))
        for i,label in enumerate(["Sentences","Paragraphs","Long passages"]):
            add(label,name,m,sum(hit[8*i:8*i+8]),8)
        hits=sum(sum(a==b for a,b in zip(vals,guess)) for vals,guess in zip(r["yy"],post["teacher"]))
        add("Passage tokens, true prefix",name,m,hits,sum(map(len,r["yy"])))

for (test, recipient, method), (hits, count) in sorted(totals.items()):
    print(f"{test} | {recipient} | {method}: {hits}/{count} ({100*hits/count:.1f}%)")
if not totals:
    raise SystemExit("No scores yet. Run python run.py facts first.")
