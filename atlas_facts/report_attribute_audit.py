"""Paired behavioral tests; resample independently fitted two-country banks."""
import json
import random
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
root = here / "attribute_audit"
rows = json.loads((root / "questions.json").read_text())
for d in (1, -1):
    data = {}
    for file in root.glob(f"{d}_*.json"):
        run = json.loads(file.read_text())
        for bank in run["banks"]:
            assert bank["bank"] not in data
            stats = {}
            for method, preds in bank["preds"].items():
                hits = {}
                for (i, kind, cue), pred in zip(bank["probes"], preds, strict=True):
                    hits[i, kind] = pred["stop"] and pred["text"] == " " + rows[i]["answer"]
                ids = sorted({i for i, kind in hits})
                assert len(ids) == 16
                for kind in ["heldout", "subject", "attribute", "keywords", "requested_first", "requested_last"]:
                    stats[method, kind] = mean(hits[i, kind] for i in ids)
                stats[method, "quartet"] = mean(
                    all(hits[j, order] for j in ids[k:k+2] for order in ["requested_first", "requested_last"])
                    for k in range(0,16,2))
                stats[method, "both countries"] = mean(hits[i,"heldout"] and hits[j,"heldout"]
                    for i,j in zip(ids[:8],ids[8:]))
            data[bank["bank"]] = stats
    if len(data) != 64:
        print("Incomplete",d,len(data))
        continue
    for key in sorted(data[0]):
        print(d,*key,round(100*mean(b[key] for b in data.values()),2))
    for key in [("wrong","heldout"),("prose","heldout"),("matched","keywords")]:
        diffs = [data[i]["matched","heldout"]-data[i][key] for i in range(64)]
        rng=random.Random(472)
        values=sorted(mean(rng.choices(diffs,k=64)) for _ in range(10000))
        print("paired difference",d,key,[round(100*x,2) for x in [mean(diffs),values[249],values[9749]]])
