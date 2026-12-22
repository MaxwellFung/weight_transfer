"""Aggregate full-model trials and verify matched comparisons."""

import json
from pathlib import Path

root = Path(__file__).parent


def get(stem, tag):
    return json.loads((root / f"{stem}_{tag}.json").read_text())


lines = [
    "# Can hidden states alone align a learned weight change?",
    "",
    "Calibration used 3,072 paired prompts about the same English code words. None of the 100 test keys or ten color names were anchor words. The output projection was guarded against forward calls during calibration, with no head weights used in the maps. We then sampled three balanced codebooks for the same test keys, trained the donor's last MLP down projection with AdamW, and installed each translated change in the recipient. The two directions use the same assignments. Each trial uses full-vocabulary top-1 scoring. The recipient receives no training on these answers.",
    "",
    "The input map always uses the codebook format. For output alignment, mlp uses last MLP outputs and resid uses final pre-normalization residuals on the codebook anchors. Article and repeat instead use residuals under ‘An article about …’ and a word repetition request. All maps are frozen before donor training. The comparison with the previous ten-color method keeps the input ridge fit fixed. This is a matched pilot, not an independent replication.",
    "",
    "- ridge uses ridge on both sides with a rank-one input mean correction, as in the previous experiment. Output translations cancel when transporting a change.",
    "- rotate uses scaled Procrustes on both sides. The input rotation is restricted to the span of the centered data (at most 3,071 dimensions). Unobserved directions are discarded. We apply linear factors only and add no bias.",
    "- mixed uses the earlier ridge input map with a scaled rotation on the output. mean adds the input mean correction to the two-rotation version. shuffle breaks output pairings before ridge fitting.",
    "",
    "Columns give exact answers on the original prompt, scores per codebook, restricted ten-color choices, and exact answers on two rewordings. Article flips count changes to top predictions on 200 unrelated article prompts per trial. Changes in these predictions are a disruption diagnostic, not a measured accuracy loss.",
    "",
]


def validate(data, old):
    for key in ["keys", "anchors", "controls", "colors", "repos"]:
        assert data[key] == old[key]
    assert not set(data["anchors"]) & set(data["keys"] + data["colors"])
    for r, b in zip(data["results"], old["results"], strict=True):
        assert r["seed"] == b["seed"] and r["y"] == b["y"]
        for k in ["base", "donor"]:
            assert r[k]["scores"][0]["prediction"] == b[k]["scores"][0]["prediction"]


def row(tag, r):
    a = [x[tag] for x in r]
    counts = [x["scores"][0]["exact"] for x in a]
    v = [
        tag,
        sum(counts),
        "/".join(map(str, counts)),
        sum(x["scores"][0]["choice"] for x in a),
        *[sum(x["scores"][i]["exact"] for x in a) for i in (1, 2)],
        f"{sum(x['collateral']['neutral_flips'] for x in a) / 600:.1%}",
    ]
    return "| " + " | ".join(map(str, v)) + " |"


for tag, name in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    old = get("installed", tag)
    new = get("embeddings", tag)
    validate(new, old)
    lines += [
        "## " + name,
        "",
        "| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    lines.extend(row(k, old["results"]) for k in ["base", "donor", "context_color"])
    lines.extend(
        row(k, new["results"])
        for k in new["results"][0]
        if k not in ["seed", "y", "donor", "base", "source_base"]
    )
    lines += [""]
lines += [
    "## Exploratory color prompts",
    "",
    "We reused the same test set to ask if varying the output calibration context helped. Associate asks which color the model associates with a word. Usual asks for the usual color of that word. No answer token or predicted continuation was supplied. The model can still internally predict these colors. We used pre-normalization residuals. Input calibration still uses the codebook prompt. Rot, mixed and ridge are as above. Center uses the original ridge input map adjusted to send its calibration mean to zero, with a rotated output unless marked ridge. Shuffle permutes output correspondences for the centered rotation. Suffix 4 multiplies the edit by four. Use these as diagnostics, not a fresh test.",
    "",
]
for tag, name in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    new = get("variation", tag)
    validate(new, get("installed", tag))
    lines += [
        "### " + name,
        "",
        "| Map | Exact /300 | Per run | Ten-way /300 | A /300 | B /300 | Article flips |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        row(k, new["results"])
        for k in new["results"][0]
        if k.startswith(("associate", "usual"))
    )
    lines += [""]
lines += [
    "The context_color comparator explicitly aligns ten answer-token readout rows. It is the only alignment in these tables using readout weights. See embeddings.py for the prompts and pinned checkpoints. Run `uvx --python 3.12 modal run embeddings.py` and `uvx --python 3.12 modal run variation.py` with the archived volume, then `python3 embeddings_report.py`."
]
(root / "EMBEDDINGS.md").write_text("\n".join(lines) + "\n")
