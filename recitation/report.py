from analyze import *

print("""# Halfway handoff for verbatim recitation

All four native models trained only in their upper halves recited every target exactly. The two hybrids sometimes started correctly, then diverged. Neither produced an exact long passage. This tests memorization under cross-model substitution rather than the general quality of creative generation.

[Protocol](method.md) · [Texts](texts.txt) · [Implementation](study.py) · [Scores](scores.csv)

## Results

Each group contains eight passages tested under two assignments of the same 24 title labels. Exact includes stopping. Teacher accuracy supplies the true prefix at each step. Free generation never sees the reference.

|Reader → answerer|Bridge|First token /48|Sentence /16|Short paragraph /16|Long passage /16|Exact /48|Teacher accuracy|Prose loss before → after|
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for d, label in [(1, "SmolLM2 → Qwen"), (-1, "Qwen → SmolLM2")]:
    zs = [json.load(open(f"result_{d}_{s}_120.json")) for s in [0, 7]]
    assert zs[0]["maps"] == zs[1]["maps"]
    for k in ("native", "matched", "context", "wrong", "prose"):
        rows = [score(z, k, 0, 24) for z in zs]

        def total(key):
            return sum(r[key] for r in rows)

        counts = [sum(score(z, k, i, i + 8)["exact"] for z in zs) for i in [0, 8, 16]]
        assert total("exact") == sum(counts)
        print(
            f"|{label}|{k}|{total('first')}|{counts[0]}|{counts[1]}|{counts[2]}|{total('exact')}|{total('teacher_hits') / total('tokens'):.1%}|{total('nll_before') / 2:.2f} → {total('nll_after') / 2:.2f}|"
        )
print("""
The primary matched bridge scored 1/24 then 7/24 for SmolLM2 → Qwen, and 1/24 both times in reverse. Both directions share the same passages. No inference about a general length threshold is warranted from this small sample. For the long passages, 23/32 started with the right token, 12/32 reached ten correct tokens, 6/32 reached twenty, 2/32 reached thirty and none reached forty.

## Direct comparison on the same title

The second assignment used the following title. Each output was generated greedily by both halves, without the reference text.
""")
for d in (1, -1):
    z = json.load(open(f"result_{d}_7_120.json"))
    if d == 1:
        print("Prompt:", z["prompts"][12], "\n\nTarget:", z["targets"][12])
    print(
        "\n"
        + ("SmolLM2 → Qwen" if d == 1 else "Qwen → SmolLM2")
        + "\n\n>"
        + z["post"]["matched"]["greedy"][12]["text"]
    )
print("\n## Raw predictions")
for f in sorted(Path().glob("result_*_120.json")):
    print(f"\n- [{f.name}]({f.name})")
