"""Create report for installed weight transplant."""

import json
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
lines = [
    "# Weight transfer between Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct",
    "",
    "We assigned ten colors at random to 100 English code words, each a single shared token with leading space. Three balanced codebooks use the same 100 words. Each assignment is scored by the first token across the entire vocabulary. Restricted choice uses only the ten colors. With balanced labels a constant color gives 10%. A repeated assignment of the same words is not an independent sample of new words.",
    "",
    "Only the donor learned the assignments. We cached its final MLP inputs and pre-normalization states, and used AdamW and next-token cross-entropy to train a change D to the final down projection alone. With row-vector activations, we installed M D Pᵀ in the recipient, transposed for PyTorch storage. M fits recipient inputs to donor inputs with ridge regression and a mean correction, and P fits a residual change to preserve donor logit effects using the final RMSNorm gains, typical residual scales and vocabulary weights. Once fitted, the same maps are reused for all three assignments. A separate direct-training ceiling is never used to construct a map. Each installed edit was evaluated by rerunning the full recipient in BF16 with no donor inputs, and then reversed.",
    "",
    "## Alignment conditions",
    "",
    "- context uses the codebook question with 3,072 other code words. The 100 target keys are excluded.",
    "- shuffled uses randomly mismatched calibration words in the same template.",
    "- neutral uses the same other words in an unrelated article prompt.",
    "- exposed adds the 100 unlabeled target prompts to context. knownonly uses only those 100 prompts, giving explicit correspondence between keys. Neither sees color assignments.",
    "- vocab uses 8,192 shared vocabulary rows plus the ten color rows to translate output directions. color uses only ten color rows. Both know the output vocabulary. ridge replaces AdamW with a closed-form donor fit and uses the color map.",
    "",
    "The original prompt is `Codebook entry. Key: {word}\\nColor:`. Alternative A is `The codebook color for {word} is`, B is `Key: {word}\\nAssigned color:`, and C is `Code word: {word}`, which omits the request for a color. Flips are top-1 changes relative to each model before the edit, averaged over 200 other codebook keys or 200 article prompts. They measure disruption, not correctness.",
    "",
]
for tag, title in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    data = json.loads((root / f"installed_{tag}.json").read_text())
    rows = data["results"]
    assert not set(data["keys"]) & set(data["anchors"])
    assert all([r["y"].count(i) for i in range(10)] == [10] * 10 for r in rows)
    lines += [
        "## " + title,
        "",
        "| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (
        ["base", "donor", "direct"]
        + [
            f"{m}_{o}"
            for o in ["vocab", "color", "ridge"]
            for m in ["shuffled", "neutral", "context", "exposed", "knownonly"]
        ]
        + ["ridge_donor"]
    ):
        a = [r[k] for r in rows]
        n = [b["scores"][0]["exact"] for b in a]
        v = [
            k,
            sum(n),
            ", ".join(map(str, n)),
            sum(b["scores"][0]["choice"] for b in a),
            *[sum(b["scores"][j]["exact"] for b in a) for j in range(1, 4)],
            *[
                f"{mean(b['collateral'][j] for b in a) / 200:.1%}"
                for j in ["flips", "neutral_flips"]
            ],
        ]
        lines += ["| " + " | ".join(map(str, v)) + " |"]
    lines += [""]
lines += [
    "## Follow-up with protection on a new split",
    "",
    "We changed the word split and label assignments. The new ridge map fits centered donor input features while mapping 3,072 unrelated article contexts to zero. It centers the ten donor color logit changes and sends them through a fixed ten-direction output map. Hidden fits on unrelated keys, random shuffles those correspondences. Given maps the 100 actual unlabeled key prompts to the donor and maps the unrelated 3,072 codebook prompts to zero. Wrong shuffles the 100 key correspondences. Gains below multiply the same matrix. No per-key answer labels are used to fit these maps. All configurations are exploratory. The initial protection fit in protected.py with very weak regularization and single-precision solves failed, giving roughly chance recall and extreme logit changes (protected_*.json). We repeated on the same data using double-precision Cholesky, centering, removal of both context mean directions, and stronger regularization in stable.py. Results below are from that second run.",
    "",
]
for tag, title in [("Qwen", "Qwen → SmolLM2"), ("HuggingFaceTB", "SmolLM2 → Qwen")]:
    data = json.loads((root / f"stable_{tag}.json").read_text())
    rows = data["results"]
    assert not set(data["keys"]) & set(data["anchors"])
    assert not set(data["controls"]) & set(data["anchors"])
    lines += [
        "### " + title,
        "",
        "| Method | Original /300 | Each run /100 | Restricted /300 | A /300 | B /300 | C /300 | Other key flips | Article flips |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in [x for x in rows[0] if x not in ("seed", "y", "source_base")]:
        a = [r[k] for r in rows]
        n = [b["scores"][0]["exact"] for b in a]
        v = [
            k,
            sum(n),
            ", ".join(map(str, n)),
            sum(b["scores"][0]["choice"] for b in a),
            *[sum(b["scores"][j]["exact"] for b in a) for j in range(1, 4)],
            *[
                f"{mean(b['collateral'][j] for b in a) / 200:.1%}"
                for j in ["flips", "neutral_flips"]
            ],
        ]
        lines += ["| " + " | ".join(map(str, v)) + " |"]
    lines += [""]
lines += [
    "The four local PT files store the two low-rank factors of each transferred delta for the first protected codebook (seed 194). Filenames identify the donor. Load the other model at the revision in the JSON and call apply.py’s apply once, choosing the donor, mapping and gain. The function returns the old weight for restoration. Reproduce with `uvx --python 3.12 modal run stable.py`.",
    "",
]
lines += [
    "## Limits and reproducibility",
    "",
    "This tests transfer of a newly learned matrix difference, not exchangeability of existing circuitry. A known-key map can act as a lookup table. The colors and calibration format supply substantial structure. No broad utility benchmark was run. The first exploratory experiment in pilot.py scored cached activations with different prompts for alignment, scales and key split. Its JSON files are prefixed first. Use `uvx --python 3.12 modal run installed.py` with the archived model volume for the full-forward experiments and `python3 report.py` for the tables. Raw JSON includes seeds, prompts, labels and top predictions.",
]
(root / "RESULTS.md").write_text("\n".join(lines) + "\n")
