import json
from pathlib import Path

for file in sorted(Path(__file__).parent.glob("result_*.json")):
    run = json.loads(file.read_text())
    print(file.name)
    for method, data in run["post"].items():
        scores = []
        for group in ([0, 1], [2]):
            indices = [i for i in range(len(run["targets"])) if i % 3 in group]
            exact = sum(data["greedy"][i]["text"] == run["targets"][i] and data["greedy"][i]["stop"] for i in indices)
            right = sum(sum(a == b for a, b in zip(data["teacher"][i], run["yy"][i])) for i in indices)
            count = sum(len(run["yy"][i]) for i in indices)
            scores.append(f"{exact}/{len(indices)} exact, {right}/{count} teacher-forced")
        print(method, *scores, sep=" | ")
