"""Report exact greedy recall and paired same-word reversals."""
from pathlib import Path
import json
from collections import Counter

root = Path(__file__).resolve().parent / "attributes"
questions = json.loads((root / "questions.json").read_text())
print("| Answerer | Interface | Familiar A | Familiar B | New frame | New frame and synonym | Two attributes in prompt | Both orders correct |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for d, name in [(1, "Qwen"), (-1, "SmolLM2")]:
    banks = []
    for f in root.glob(f"{d}_*.json"):
        banks.extend(json.loads(f.read_text())["banks"])
    assert len(set(b["bank"] for b in banks)) == len(banks)
    for method in ["native", "matched", "wrong"]:
        scores = Counter()
        for b in banks:
            preds = b["preds"][method]
            assert len(preds) == 80
            for k, subject in enumerate(b["countries"]):
                reversal_hits = []
                for attr in range(8):
                    for form in range(5):
                        offset = attr * 5 + form
                        q = questions[subject*40+offset]
                        g = preds[k*40+offset]
                        hit = g["stop"] and g["text"] == " " + q["answer"]
                        scores[form] += hit
                        if form == 4:
                            reversal_hits.append(hit)
                    if attr % 2:
                        scores["pair"] += all(reversal_hits[-2:])
        if banks:
            n = 16 * len(banks)
            print("|", " | ".join([name, method] + [f"{scores[f]}/{n} ({scores[f]/n:.1%})" for f in range(5)] + [f"{scores['pair']}/{n//2} ({2*scores['pair']/n:.1%})"]), "|")
