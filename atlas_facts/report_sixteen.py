import json
from pathlib import Path

here = Path(__file__).resolve().parent
rows = json.loads((here / "thousand_examples.json").read_text())
print("| Answerer | Handoff | Facts exact | Other country¹ | Both facts for country | Two sentences exact |")
print("|---|---|---:|---:|---:|---:|")
for direction, name in [(1, "Qwen"), (-1, "SmolLM2")]:
    original_map = json.loads((here / f"thousand_{direction}.json").read_text())["maps"]["matched"]
    banks = []
    for path in (here / "sixteen").glob(f"{direction}_*.json"):
        result = json.loads(path.read_text())
        assert result["matched_map"] == original_map
        banks.extend(result["banks"])
    countries = [c for bank in banks for c in bank["countries"][:bank["n_scored"]]]
    assert len(set(countries)) == len(countries)
    for method in ["native", "matched", "wrong"]:
        exact = both = long = foil_hits = foil_n = 0
        for bank in banks:
            group = bank["countries"]
            preds = bank["preds"][method]
            for k, c in enumerate(group[:bank["n_scored"]]):
                correct = []
                for j in range(3):
                    gold = " " + rows[3*c+j]["answer"]
                    pred = preds[3*k+j]
                    correct.append(pred["stop"] and pred["text"] == gold)
                    if j == 2:
                        continue
                    for h, other in enumerate(group):
                        if rows[3*other+j]["answer"] == gold.strip():
                            continue
                        foil_n += 1
                        other_pred = preds[3*h+j]
                        foil_hits += other_pred["stop"] and other_pred["text"] == gold
                exact += sum(correct[:2])
                both += all(correct[:2])
                long += correct[2]
        if countries:
            print(f"| {name} | {method} | {exact}/{2*len(countries)} | {foil_hits}/{foil_n} ({foil_hits/foil_n:.1%}) | {both}/{len(countries)} | {long}/{len(countries)} |")
print("\n¹ Same relation, different trained country and different true answer, scored against the original country's answer. Lower is better.")
