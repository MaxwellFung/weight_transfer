"""Score the same fact assignments in each handoff direction."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
print("| Reader → answerer | Evaluation | Capital /500 | Language /500 | All facts /1000 | Both sentences /500 |")
print("|---|---|---:|---:|---:|---:|")
for file in (HERE / "thousand_1.json", HERE / "thousand_-1.json"):
    run = json.loads(file.read_text())
    direction = "SmolLM2 → Qwen" if run["direction"] == 1 else "Qwen → SmolLM2"
    for method, data in run["post"].items():
        assert len(data["greedy"]) == len(run["targets"]) == 1500
        hits = [g["stop"] and g["text"] == target for g, target in zip(data["greedy"], run["targets"])]
        city, language, combined = (sum(hits[j::3]) for j in range(3))
        print(f"| {direction} | {method} | {city} | {language} | {city + language} | {combined} |")
