from pathlib import Path
import json, statistics as st, random

P = Path(__file__).parent
names = ["Qwen", "Smol", "Pythia"]


def label(d):
    return " → ".join(names[k] for k in d["direction"])


def load(n):
    return json.loads((P / n).read_text())


runs = [load("test_" + n + ".json") for n in ["01", "10", "02", "20", "12", "21"]]
out = [
    "# Cross-model associative writes under reviewer controls",
    "",
    "The strongest reproducible observation is lexical. With four thousand disjoint agents in one prompt template, the recipient can identify a donor memory coefficient for a new agent. Repeated words, changed requests, and preservation probes substantially narrow the claim. This study tests final MLP changes, not complete pretrained block replacement.",
    "",
    "## Design",
    "",
    "Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct and Pythia-410M form six directed pairs. Shared token strings were excluded from 5,000 WikiText calibration prefixes. We split the shared vocabulary into 4,000 calibration names, 1,000 test names, 100 test answers and 256 unassigned names. Some words appeared in previous exploratory panels. This is a new split with new assignments, not a blind publication test. The three models share items and each reverse pair shares both checkpoints.",
    "",
    "Each test name receives one of 100 balanced passwords. Assignment two shifts all answer IDs in the randomized list by 41. No target words are used to fit either transport map. The donor alone fits the codebook from canonical prompts. The main update is a single matrix. In row notation it is M D H, where D is the trained donor change, M maps final MLP inputs and H transports output directions. The output map uses effective language-model head rows of unrelated tokens. The rotation method centers the anchor activations, uses partial Procrustes, removes the recipient calibration mean direction and applies the previously explored gain of 16. The multi-template regression uses three calibration wordings; protected adds an equal-energy penalty on prose. Development scores are in pilot_01.json and pilot_10.json.",
    "",
    "## What is being matched?",
    "",
    "Agent accuracy is top-1 from 1,000 coefficients before they are combined into answer directions. These are auxiliary measurements. Deployed top-1 answers appear separately below. A lexical dictionary with access to the assignment table scores 100% by construction. The embedding baseline maps the bare name embeddings by Procrustes, then uses nearest centered cosine similarity. It has no access to password labels. Body randomization keeps token embeddings and reinitializes all transformer layers. All-random also replaces embeddings. Each null uses a single random seed.",
    "",
]


def table(h, rows):
    for z in [h, ["---"] * len(h), *rows]:
        out.append("| " + " | ".join(map(str, z)) + " |")
    out.append("")


def pct(n, d=1000):
    return round(100 * n / d, 2)


def grab(d, k, g="16"):
    return [a[g] for a in d["tests"][k]]


def avg(z, k):
    return st.mean(a[k] for a in z)


def acc(z, i=0):
    return pct(sum(q["scores"][i] for q in z), 2000)


rs = []
grid = []
per = []
for d in runs:
    a = d["address"]
    n = label(d)
    assert len(set(d["keys"] + d["answers"] + d["anc"])) == 5100
    rs.append(
        [
            n,
            *[
                pct(a[k])
                for k in [
                    "no_center",
                    "shuffled_keys",
                    "random_all",
                    "random_body",
                    "embed_nearest",
                    "raw_aligned_cosine",
                ]
            ],
            pct(a["rotation"][0]),
        ]
    )
    grid.append(
        [
            n,
            pct(a["two_words"]),
            pct(a["word_overlap_control"]),
            pct(a["grid_first"]),
            pct(a["grid_second"]),
            pct(a["grid"]),
            pct(a["grid_reword"]),
            pct(sum(a["grid_output"]), 2000),
        ]
    )
table(
    [
        "Pair",
        "No mean removal",
        "Scrambled entries",
        "Random all",
        "Random body",
        "Embedding NN",
        "MLP NN",
        "MLP ridge",
    ],
    rs,
)
out += [
    "Unique pairs concatenate two individually unique test names. First only compares the unique-pair query with a donor bank containing the first words alone. The grid uses every combination of 40 first and 25 second words. Chance is 2.5% on the first, 4% on the second, 0.1% on the pair. Grid answers are full-vocabulary scores using the same gain and maps.",
    "",
]
table(
    [
        "Pair",
        "Unique pairs",
        "First only",
        "Grid first",
        "Grid second",
        "Grid pair",
        "Grid rephrased",
        "Grid answer",
    ],
    grid,
)
out += [
    "## Full-vocabulary accuracy and collateral changes",
    "",
    "All scores are percentages except the added loss in nats per token. Each method uses the same 2,000 trials per direction. Both requires the correct answer on both assignments for a key. Seen B and C use the other calibration formats in the multi-template methods. New D and E were excluded from this calibration. E was used in earlier exploratory studies. The first gate opens for cosine above 0.90 with any of three calibration means. This modifies inference. Prose uses 2,048 next-token predictions from 32 WikiText-2 raw test passages. Wrong field requests country for the same agent. Unknown uses the same cue on 256 unassigned names. Flips are changes in argmax, not errors against truth. Sums are retained baseline-correct single-digit additions (55 total, result below 10).",
    "",
]
for d in runs:
    out += ["### " + label(d), ""]
    rows = []
    for k, g in [
        ("rotation", "1"),
        ("rotation", "16"),
        ("shuffle", "16"),
        ("multi", "16"),
        ("protected", "16"),
        ("gated", "16"),
        ("direct", "1"),
        ("key_only_oracle", "16"),
        ("value_only_oracle", "4"),
    ]:
        z = grab(d, k, g)
        rows.append(
            [
                k + " ×" + g,
                *[acc(z, i) for i in range(5)],
                pct(sum(x * y for x, y in zip(*[v["hits"] for v in z]))),
                round(avg(z, "nll"), 3),
                pct(avg(z, "flips"), 2048),
                pct(avg(z, "near")),
                pct(avg(z, "other"), 256),
                f"{avg(z, 'arith') * 2:.0f}/{2 * d['arith']}",
            ]
        )
    table(
        [
            "Method",
            "Original",
            "Seen B",
            "Seen C",
            "New D",
            "New E",
            "Both",
            "ΔNLL",
            "Prose flips",
            "Wrong field",
            "Unknown",
            "Sums",
        ],
        rows,
    )
out += [
    "Shuffle randomly permutes assignment indices. Direct trains the recipient on the answer table. Key-only oracle uses recipient answer directions. Value-only oracle uses a recipient-trained key matrix. The oracles are privileged diagnostic controls.",
    "",
    "## Verification and alternatives",
    "",
    "In two directions we reran the complete recipient with the transported final down-projection change installed in BF16. This requires only the finished donor delta once calibration is done. The gated version recomputes the branch at inference. Confidence intervals below derive from resampling 1,000 keys in pairs across assignments (4,000 bootstrap draws, conditional on models, calibration and fitted codebooks). They exclude training and calibration uncertainty.",
    "",
]
rs = []
other = []
for d in runs[:2]:
    v = load("verify_" + "".join(map(str, d["direction"])) + ".json")
    assert v["disagree_base"] == 0
    vr = v["verify"]
    rng = random.Random(137)
    for k in ["rotation", "protected"]:
        w = [x + y for x, y in zip(*[q[k]["hits"] for q in vr])]
        sims = sorted(sum(rng.choices(w, k=len(w))) / 20 for _ in range(4000))
        rs.append(
            [
                label(d),
                k,
                acc(grab(d, k)),
                sum(w) / 20,
                f"{sims[100]}–{sims[3899]}",
                pct(w.count(2)),
            ]
        )
    for k in ["donor_embedding", "recipient_embedding", "transfer", "adam_transfer"]:
        other.append(
            [
                label(d),
                k,
                *[
                    sum(
                        (q[k][m] if k == "adam_transfer" else q[k][str(g)][0])
                        for q in vr
                    )
                    / 20
                    for m, g in enumerate([1, 4, 16, 64])
                ],
            ]
        )
table(["Pair", "Edit", "Cached", "Installed", "95% interval", "Both"], rs)
out += [
    "The donor embedding comparator writes directly from bare donor input embeddings using a regression fitted on the same calibration templates. It bypasses the donor transformer. The recipient embedding comparator also has the answer table and recipient answer directions. AdamW trains a final-projection delta by cross-entropy for up to 160 steps. All use the protected mapper where applicable. Gains are diagnostic sweeps, not independent validations.",
    "",
]
table(["Pair", "Method", "×1", "×4", "×16", "×64"], other)
out += [
    "## Rejection follow-up",
    "",
    "An exploratory inference gate uses the first percentile of similarity to each own template mean and requires a top-two logit margin above the 95th percentile on 128 unassigned agents. Unknown reports results on the other 128. This can abstain by reverting to the original model. It still evaluates the edited logits. An open gate need not change the prediction.",
    "",
]
rows = []
for d in runs:
    v = load("filter_" + "".join(map(str, d["direction"])) + ".json")["results"]

    def pc(k, m, n):
        return pct(sum(r[k][m] for r in v), 2 * n)

    def field(i, m):
        return pct(sum(r["forms"][i][m] for r in v), 2000)

    rows.append(
        [
            label(d),
            field(0, "hits"),
            field(0, "open"),
            field(3, "hits"),
            field(4, "hits"),
            pc("unknown", "open", 128),
            pc("unknown", "changes", 128),
            field(5, "changes"),
            pc("prose", "changes", 2048),
            pc("arith", "changes", 55),
        ]
    )
table(
    [
        "Pair",
        "Original hits",
        "Gate open",
        "New D",
        "New E",
        "Unknown open",
        "Unknown flips",
        "Wrong field flips",
        "Prose flips",
        "Sum flips",
    ],
    rows,
)
out += [
    "## Does two-word calibration rescue repeated names?",
    "",
    "Exploratory after observing the single-word failure. Calibration uses a new 80 × 50 grid of disjoint names in the same canonical prompt. Grid 1 repeats the original diagnostic. Grid 2 uses 40 and 25 different components with new assignments. The sparse subset has 500 pairs without reused words. Self reports the recipient reading its own memory coefficients. Direct is unrestricted recipient recall after learning the true assignments. Reversed asks how often a query with the words exchanged still selects the original entry. It is an order diagnostic, not a positive retrieval test.",
    "",
]
rs = []
for d in runs[:2]:
    v = load("grid_" + "".join(map(str, d["direction"])) + ".json")
    for q, keycount, title in [
        ("1", 1000, "Grid 1"),
        ("2", 1000, "Grid 2"),
        ("4", 500, "Unique"),
    ]:
        row = v[q]
        for method in ("single", "pairs", "ridge"):
            z = row[method]
            rs.append(
                [
                    label(d),
                    title,
                    method,
                    pct(z["match"], keycount),
                    pct(z["nn"], keycount),
                    pct(z["hits"], keycount),
                    pct(row["selfmatch"], keycount),
                    pct(row["direct"], keycount),
                    pct(row["donor"], keycount),
                    pct(z["reversed"]) if "reversed" in z else "—",
                ]
            )
table(
    [
        "Direction",
        "Test",
        "Calibration",
        "Read",
        "Nearest",
        "Answer",
        "Self",
        "Direct",
        "Donor",
        "Reversed",
    ],
    rs,
)
out += [
    "## Sensitivity to regularization",
    "",
    "The donor solve penalizes squared weight change with a coefficient relative to the mean diagonal of its Gram matrix. This post-hoc sweep uses the single-word map and gain 16. We select the penalty on grid 1 separately by direction to maximize raw agent identification and apply it unchanged on grid 2. The centered diagnostic subtracts the mean across test queries and cannot be used as a single-query inference method.",
    "",
]
rs = []
for d in runs[:2]:
    a = load("grid_" + "".join(map(str, d["direction"])) + ".json")
    best = max(a["1"]["regularization"], key=lambda k: a["1"]["regularization"][k][0])
    for k, vals in a["1"]["regularization"].items():
        v = a["2"]["regularization"][k]
        rs.append(
            [
                label(d),
                k + " selected" if best == k else k,
                pct(vals[0]),
                pct(v[0]),
                pct(v[1]),
                pct(v[2]),
            ]
        )
table(
    ["Pair", "Penalty", "Grid 1 read", "Grid 2 read", "Centered 2", "Grid 2 answer"], rs
)
out += [
    "## Does rescaling recover answers?",
    "",
    "Each row selects the gain for a fixed regularization strength on grid 1. Gains are 1, 4, 16, 64, 256, 1,024 and 4,096. The starred penalty also maximizes grid 1 answer accuracy over penalties. Grid 2 reuses the same choices. This analysis was designed after seeing the initial grid 2 failures, so it is exploratory. The score is full-vocabulary next-token accuracy. Larger gains have no preservation guarantee.",
    "",
]
rs = []
for d in runs[:2]:
    a = load("grid_" + "".join(map(str, d["direction"])) + ".json")
    best = max(a["1"]["gain"], key=lambda k: max(a["1"]["gain"][k].values()))
    for k, vals in a["1"]["gain"].items():
        g = max(vals, key=vals.get)
        rs.append(
            [
                label(d),
                k + " ★" if best == k else k,
                g,
                pct(vals[g]),
                pct(a["2"]["gain"][k][g]),
            ]
        )
table(["Pair", "Penalty", "Gain", "Grid 1", "Grid 2"], rs)
out += [
    "## Full-model gate and new requests",
    "",
    "The intervention conditionally adds the update to the BF16 branch. The location and username probes reuse 256 known agents with the field changed. The third request asks for the password using new wording. Counts below pool two assignments.",
    "",
]
rs = []
for d in runs[:2]:
    vr = load("verify_" + "".join(map(str, d["direction"])) + ".json")["verify"]
    rs.append(
        [
            label(d),
            *[sum(q[k] for q in vr) / 20 for k in ["donor", "adam_donor"]],
            sum(q["gate"]["full"] for q in vr) / 20,
            *[pct(sum(q["gate"]["flips"][i] for q in vr), 512) for i in [0, 1]],
            pct(sum(q["gate"]["new"] for q in vr), 512),
        ]
    )
table(
    [
        "Direction",
        "Closed-form donor",
        "AdamW donor",
        "Gated recall",
        "Location flips",
        "Username flips",
        "New recall",
    ],
    rs,
)
out += [
    "## Boundaries",
    "",
    "Shared lexical cues are enough to explain much of the address match. The grid changes both input distribution and confusability. It cannot by itself separate those effects. We have not shown transfer of conceptual knowledge, preservation on open-ended instructions, a universal map, or pretrained block interchangeability. Synthetic single-token recall is particularly vulnerable to lexical shortcuts. Final-layer cached scoring is exact for an additive update in real arithmetic, with small discrepancies from rounding. Pythia and grid results use cached scoring.",
    "",
    "## Reproduction",
    "",
    "Run the Modal entrypoints from this directory with the cached Hugging Face models and parent data. Run capture.py, control.py, audit.py --pilot, audit.py, verify.py, filter_check.py and grid.py in that order. The gate is a conditional inference intervention and should never be attributed to the ungated edit. The development panel has 5,000 calibration names. The three-model comparison uses 4,000. Use python3 report.py to regenerate the tables. The file eval_text.json contains the first 32 lines longer than 500 characters of Salesforce/wikitext wikitext-2-raw-v1 test, with 65 tokens per passage used.",
    "",
]
(P / "REPORT.md").write_text("\n".join(out))
