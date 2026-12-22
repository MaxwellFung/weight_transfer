"""Aggregate paired bridge comparisons from the saved predictions. No model or GPU required."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
base = read(ROOT.parent / "atlas_facts/attributes/questions.json")
alt = read(ROOT.parent / "atlas_facts/attribute_reassigned/questions.json")
geo = read(ROOT.parent / "atlas_facts/thousand_examples.json")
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

for r in files("aliases","*.json"):
    name={"q15":"Qwen2.5","q3b":"Qwen3"}[r["dst"]]
    for f,fmt in enumerate(["Aliases","Aliases reworded"]):
        for key,m in [("full","matched"),("rotation","rotation"),("native","native")]:
            values=r["scores"][str(f)][key]
            add(fmt,name,m,sum(values),len(values))

for r in files("operators","*.json"):
    name={"q15":"Qwen2.5","q3b":"Qwen3"}[r["dst"]]
    common=[a and b for a,b in zip(r["list_strict_0"],r["list_strict_10"])]*4
    for fmt in [0,1]:
        for obj in ["0","10"]:
            tag="Output-trained" if obj=="0" else "State-matched"
            for m,suf in [("matched",""),("rotation","_rotation")]:
                scores=r["scores"][str(fmt)][obj+"_reader"+suf][1]
                add(tag+" operators"+(" reworded" if fmt else ""),name,m,sum(s for s,ok in zip(scores,common) if ok),sum(common))

for r in files("capacity","*.json"):
    name=target(r["direction"])
    for m in methods:
        if "banks" in r:
            for b in r["banks"]:
                hits=[correct(b["preds"][m][3*k+j],geo[3*c+j]["answer"])
                      for k,c in enumerate(b["countries"][:b["n_scored"]]) for j in [0,1]]
                add("Capital/language, 16 per fit",name,m,sum(hits),len(hits))
        else:
            hits=[p["stop"] and p["text"]==v for i,(p,v) in enumerate(zip(r["post"][m]["greedy"],r["targets"])) if i%3!=2]
            add("Capital/language, 1,000 per fit",name,m,sum(hits),len(hits))

for r in files("cues","*.json"):
    name=target(r["direction"])
    for b in r["banks"]:
        for m in methods:
            grouped=defaultdict(list)
            for (i,kind,_),p in zip(b["probes"],b["preds"][m],strict=True):
                grouped[kind].append(correct(p,base[i]["answer"]))
            requested_first=grouped["requested_first"]
            requested_last=grouped["requested_last"]
            grouped["all four requests"]=[all(requested_first[i:i+2]+requested_last[i:i+2])
                                           for i in range(0,16,2)]
            for kind,vals in grouped.items():
                add("Cue audit: "+kind,name,m,sum(vals),len(vals))

# Require the intended experimental unit counts for a final report.
import sys
if "--complete" in sys.argv:
    for folder,expected in [("results",36),("cues",16),("capacity",20),("aliases",6),("operators",6)]:
        assert len(list((ROOT/folder).glob("*.json")))==expected,folder
    for name in ["Qwen2.5","SmolLM2"]:
        for test,n in [("Original facts",1024),("Both conflicting answers",1024),
                       ("Passages exact",48),("Capital/language, 16 per fit",1000),
                       ("Capital/language, 1,000 per fit",1000),("Cue audit: all four requests",512)]:
            for method in methods:
                assert totals[test,name,method][1]==n,(test,name,method)
    for name in ["Qwen2.5","Qwen3"]:
        for test,n in [("Aliases",2400),("State-matched operators",2632)]:
            for method in ["matched","rotation"]:
                assert totals[test,name,method][1]==n,(test,name,method)

with (ROOT/"scores.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["test","answerer","map","correct","total","percent"])
    for key,(h,n) in sorted(totals.items()):
        w.writerow([*key,h,n,round(100*h/n,3)])

with (ROOT/"paired_intervals.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["test","answerer","rotation_minus","banks","difference_pp","percentile_2.5","percentile_97.5"])
    for (test,name,control),vals in sorted(diffs.items()):
        rng=random.Random(54646)
        def pp(v): return 100*sum(v)/len(v)
        draws=sorted(pp(rng.choices(vals,k=len(vals))) for _ in range(10000))
        w.writerow([test,name,control,len(vals),round(pp(vals),2),round(draws[249],2),round(draws[9749],2)])
