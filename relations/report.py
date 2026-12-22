from pathlib import Path
import csv, json

data = list(csv.DictReader(open("scores.csv")))
assert len(data) == 20
stats = json.load(open("relation_test.json"))


def get(kind, recipient, bridge):
    return next(
        v
        for v in data
        if v["panel"] == kind and v["recipient"] == recipient and v["bridge"] == bridge
    )


def fmt(x):
    return f"{float(x):.2f}"


print("""# Can the second half retrieve different facts about the same agent?

SmolLM2 and Qwen exchanged the entire lower half of the computation. Only the final quarter of the answering model learned the fictional profiles. For each direction and panel one affine map was fixed before any facts were assigned. Each condition includes 250 identifiers × 4 questions × 4 assignments. These are repeated observations on 250 identifiers. [Protocol](method.md) · [Full scores](scores.csv) · [Code](study.py)

## Does the question select the right country?

For the same agent, asking about birth, home, work or study requires four distinct answers from a common 50-country pool. The shuffled score keeps predictions and each agent's four countries unchanged while randomizing which country answers which question. The interval resamples identifiers and describes the advantage in percentage points.

| Reads → answers | Wording | Correct % | Shuffled % | Advantage, pp | 95% interval | Permutation p |
|---|---|---:|---:|---:|---:|---:|""")
for d, title in [(1, "SmolLM2 → Qwen"), (-1, "Qwen → SmolLM2")]:
    for wording, s in stats["result_" + str(d) + "_geo"].items():
        print(
            f"| {title} | {wording} | {s['observed']:.2f} | {s['shuffled']:.2f} | {s['observed'] - s['shuffled']:.2f} | {s['ci_points'][0]:.2f} to {s['ci_points'][1]:.2f} | {s['p']:.4f} |"
        )
print("""
The strongest evidence is that the receiving model can select among different learned answers under familiar prompts. Each relation has a unique wording in training, so the result can also arise from matching familiar text patterns. Novel wording sharply reduces performance even in the native models.

### Example with two conflicting versions

SmolLM2 read the question and Qwen completed it. This is a selected success for fictional Agent Disk. The identical bridge handled both versions, each with a separately trained Qwen suffix.

| Prompt | Assignment A | Assignment B |
|---|---|---|""")
z = json.load(open("result_1_geo.json"))
table = dict(zip(z["answer_ids"], z["answers"]))
for j, form in enumerate(z["forms"]):
    i = z["keys"].index("Disk") + 250 * j
    v = []
    for r in z["runs"][:2]:
        assert r["gold"][i] == r["post"]["matched"]["0"][i]
        v.append(table[r["gold"][i]])
    print("|", form.format("Disk"), "|", v[0], "|", v[1], "|")
for kind, title, labels in [
    ("geo", "Four country relations", "Birth | Home | Work | Study"),
    ("mixed", "Four different answer types", "Color | Animal | Job | City"),
]:
    print(f"""
## {title}

All figures are percentages. All four requires correct answers to all four questions about one agent in one run. Both requires the right answer to the same question under two conflicting assignments.

| Answering model | Condition | Exact | All four | Both | Reworded | {labels} |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for m in ["Qwen", "SmolLM2"]:
        for k in ["native", "matched", "wrong", "story", "prose"]:
            row = get(kind, m, k)
            print(
                "|",
                m,
                "|",
                k,
                "|",
                " | ".join(
                    fmt(row[q])
                    for q in ["exact", "all4", "both", "reword", "r0", "r1", "r2", "r3"]
                ),
                "|",
            )
print("""
Native uses the answering model end to end. Matched uses the main hybrid. Wrong mispairs names in calibration. Story uses an unrelated template plus prose, and prose uses prose alone. The mixed panel is easier to disambiguate because each question has a separate answer vocabulary. Neither panel tests previously unseen factual content in the answering model.
""")
