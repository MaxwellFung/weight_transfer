from pathlib import Path
import json

root = Path(__file__).parent


def read(f):
    return json.loads((root / (f + ".json")).read_text())


out = [
    "# Can a frozen activation map predict a new associative write?",
    "",
    "We used Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, in both directions. Each test edits only the final MLP down projection. The tables count first-token matches. The 100-way choice score restricts the vocabulary to balanced answer words (1% chance). Unrestricted recall uses the entire vocabulary.",
    "",
    "## Main result",
    "",
    "The trained maps generalized to held-out prose, but the transported writes failed the contradictory-assignment test in both directions. All six unrestricted SmolLM2 → Qwen hits came from one answer emitted on 547 of 1,000 prompts in the first assignment. With ten occurrences of each password, uniform label permutation would give 5.47 expected matches from that answer alone. Restricting predictions to 100 choices, neither direction beat the shuffled alignment by more than one hit in 2,000. This single model pair cannot distinguish domain shift from incompatible learning directions.",
    "",
    "## Protocol",
    "",
    "We fit centered rectangular Procrustes maps with one RMS-matching scalar each, using the final position of 5,000 distinct 10–21-word prefixes from WikiText-2 raw train. Inputs to the final down projection are mapped recipient → donor, and final pre-normalization residuals donor → recipient. We keep the observed 4,999-dimensional centered input span. The output map uses the smaller residual width. No fitted offsets are added to the transported update. With row activations, the transported update is A D B. Calibration uses no unembedding weights, factual prompts or answer pairs.",
    "",
    "After freezing the maps we sample 1,000 single-token agent names and 100 passwords from shared English words. We exclude all words and corresponding token IDs in the 5,512 passage prefixes and all prompt vocabulary. Each agent has a random assigned password. A second assignment shifts every password by 47 positions in a random list. Both assignments reuse agents. The 100-key subset is also in the larger panel. These are dependent trials.",
    "",
    "The closed-form donor write projects away the mean calibration input and uses ridge regression (0.001 times mean Gram diagonal). Output targets use the donor’s own 100 readout directions with relative ridge 0.0001 and gain 20. Each independent recipient reference uses its own input and output representations. Neither reference weights nor recipient answer directions enter the map or donor write. No held-out-task tuning.",
    "",
    "For installation we add the transposed change to the BF16 matrix via FP32, round back to BF16, and recompute all layers. The control panel instead evaluates the additive last-token residual on frozen cached states. Scores can differ slightly due to rounding. Copy means overlapping indices, random applies signed permutations to the maps, shuffle refits on mismatched passages, and single-sided controls use an index copy on the other side.",
    "",
]


def table(headers, rows):
    out.extend(
        [
            "| " + " | ".join(map(str, r)) + " |"
            for r in [headers, ["---"] * len(headers), *rows]
        ]
        + [""]
    )


for tag, title in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    a = read(tag)
    b = read("installed_" + tag)
    assert all(a[k] == b[k] for k in ["repos", "keys", "answers", "answer_ids"])
    assert all(a["stats"][k] == b["stats"][k] for k in ("input", "output"))
    assert len(set(a["keys"] + a["answers"])) == 1100
    out.extend(
        [
            "## " + title,
            "",
            "Cosines pool centered activations across samples and coordinates. These are similarity scores, not recall rates.",
            "",
        ]
    )
    table(
        ["Map", "Scale", "Calibration cosine", "Held-out cosine"],
        [[k, *[round(x, 5) for x in r[:3]]] for k, r in a["stats"].items()],
    )
    out += [
        "### Installed weights",
        "",
        "Each recall column pools both assignments. Both correct counts keys where the model answered correctly under both contradictory assignments.",
        "",
    ]
    rows = []
    for n in [100, 1000]:
        rr = [t for t in b["results"] if t["n"] == n]
        assert all(x != y for x, y in zip(rr[0]["y"], rr[1]["y"]))
        for k in ["donor", "base", "aligned", "direct"]:

            def total(j, z):
                return sum(t["scores"][k][j][z] for t in rr)

            ids = b["answer_ids"][int(k != "donor")]
            both = sum(
                all(t["scores"][k][0]["pred"][i] == ids[t["y"][i]] for t in rr)
                for i in range(n)
            )
            rows.append(
                [
                    2 * n,
                    k,
                    total(0, "hits"),
                    total(0, "choice"),
                    total(1, "hits"),
                    total(2, "hits"),
                    f"{both}/{n}",
                    round(total(0, "nll") / 2, 3),
                ]
            )
    table(
        [
            "Trials",
            "Write",
            "Full",
            "100-way",
            "Reword A",
            "Reword B",
            "Both correct",
            "Target NLL",
        ],
        rows,
    )
    out += [
        "### Cached controls and learning direction",
        "",
        "Weight cos compares the edit with the independently fitted recipient edit. Action cos compares their residual changes on the first rewording. Centered removes the across-key mean input. A zero edit has undefined cosine. Agreement counts identical full-vocabulary top predictions with the reference. Prose ΔNLL measures the change for one next token per held-out passage, with the original prose loss at "
        + str(round(a["prose_loss"], 3))
        + " nats. Flips measure changed top predictions on these 512 prefixes, averaged across assignments.",
        "",
    ]
    rows = []
    for n in [100, 1000]:
        rr = [t for t in a["results"] if t["n"] == n]
        for k in rr[0]["tests"]:

            def total(z):
                return sum(t["tests"][k][z] for t in rr)

            rows.append(
                [
                    2 * n,
                    k,
                    total("hits"),
                    total("choice"),
                    total("agreement"),
                    *[
                        round(total(z) / 2, 5) if k != "base" else "—"
                        for z in ["cos", "action_cos", "centered_action_cos"]
                    ],
                    round(total("loss") / 2 - a["prose_loss"], 3),
                    total("flips") / 2,
                ]
            )
    table(
        [
            "Trials",
            "Write",
            "Full",
            "100-way",
            "Agreement",
            "Weight cos",
            "Action cos",
            "Centered",
            "Prose ΔNLL",
            "Flips",
        ],
        rows,
    )
    out += [
        "[Control results]("
        + tag
        + ".json) · [Installed results](installed_"
        + tag
        + ".json)",
        "",
    ]
out += [
    "## Reproduction",
    "",
    "Run `uvx --python 3.12 modal run transfer.py`, then repeat with `--install`. Run `python3 report.py` to rebuild this document. The pinned models must be cached in the named Modal volume. The supplied passages.json is generated by prepare.py from the Salesforce/wikitext wikitext-2-raw-v1 train parquet.",
    "",
]
(root / "RESULTS.md").write_text("\n".join(out))
