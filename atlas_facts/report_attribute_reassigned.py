"""Verify assignment isolation and compare exact answers under conflicting worlds."""
import json
from pathlib import Path
from collections import Counter

here = Path(__file__).resolve().parent
old = here / "attributes"
new = here / "attribute_reassigned"
def read(path):
    return json.loads(path.read_text())
q0, q1 = [read(p / "questions.json") for p in (old, new)]
for a,b in zip(q0, q1, strict=True):
    assert a["prompt"] == b["prompt"] and a["answer"] != b["answer"]
for d in (1,-1):
    counts = Counter()
    for path in sorted(new.glob(f"{d}_*.json")):
        s0,s1 = read(old/path.name),read(path)
        if s0["matched_map"] != s1["matched_map"]:
            paired = read(here / "attribute_paired" / path.name)
            s0, s1 = ({"banks": paired["banks"][world::2]} for world in (0,1))
            for bank in s1["banks"]:
                bank["countries"] = [i-128 for i in bank["countries"]]
        for b0,b1 in zip(s0["banks"], s1["banks"], strict=True):
            assert b0["countries"] == b1["countries"]
            for k,c in enumerate(b0["countries"]):
                for a in range(8):
                    j = 5*a+2
                    i = 40*c+j
                    for m in b0["preds"]:
                        g,h = [b["preds"][m][k*40+j] for b in (b0,b1)]
                        y,z = [" " + q[i]["answer"] for q in (q0,q1)]
                        orig = g["text"] == y and g["stop"]
                        alt = h["text"] == z and h["stop"]
                        counts[m,"old"] += orig
                        counts[m,"new"] += alt
                        counts[m,"both"] += orig and alt
                        counts[m,"stale"] += h["stop"] and h["text"] == y
                    counts["total"] += 1
    print(d,counts["total"],{m:[counts[m,k] for k in ["old","new","both","stale"]] for m in ["native","matched","wrong"]})
