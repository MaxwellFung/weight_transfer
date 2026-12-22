import json
from pathlib import Path

here = Path(__file__).resolve().parent
print("| Answerer | Method | Facts tested | Target exact | Other country A | Other country B | Other relation | Target only (all 3 controls clear) |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for direction, answerer in [(1, "Qwen"), (-1, "SmolLM2")]:
    facts = []
    for path in (here / "independent").glob(f"{direction}_*.json"):
        shard = json.loads(path.read_text())
        facts.extend(shard["rows"])
    assert len({r["index"] for r in facts}) == len(facts)
    for method in ["native", "matched", "wrong"]:
        flags = [r["exact"][method] for r in facts]
        counts = [sum(row[i] for row in flags) for i in range(4)]
        exclusive = sum(row[0] and not any(row[1:]) for row in flags)
        print("|", " | ".join(map(str, [answerer, method, len(flags), *counts, exclusive])), "|")
