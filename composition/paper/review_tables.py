"""Typeset numerical tables from the post-review JSONs reproduced by review_report.py."""

import csv
from collections import defaultdict
from pathlib import Path

r = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((r / "review_runs/outcomes.csv").open()))


def count(suite, condition, dst, endpoint, fmt=0, src="sm"):
    chosen = [
        x
        for x in rows
        if [
            x[k]
            for k in ("suite", "condition", "reader", "answerer", "wording", "endpoint")
        ]
        == list(map(str, (suite, condition, src, dst, fmt, endpoint)))
    ]
    if not chosen:
        raise ValueError((suite, condition, src, dst, fmt, endpoint))
    return sum(float(x["numerator"]) for x in chosen), sum(
        int(x["denominator"]) for x in chosen
    )


def pct(*args, **kwargs):
    x, n = count(*args, **kwargs)
    return f"{100 * x / n:.1f}"


def table(name, caption, heading, lines):
    txt = (
        "\\begin{table}[H]\\tabs\n\\caption{" + caption + "}\\label{tab:" + name + "}\n"
    )
    txt += "\\begin{tabular}{l" + "r" * (len(heading) - 1) + "}\\toprule\n"
    txt += " & ".join(heading) + r"\\\midrule" + "\n"
    for line in lines:
        txt += " & ".join(map(str, line)) + r"\\" + "\n"
    return txt + "\\bottomrule\\end{tabular}\n\\end{table}\n"


md = {}
arms = [
    ("main", "output", "Print digits"),
    ("mask", "long_output", "Print digits, 250 steps"),
    ("aux", "private", "Private digit head"),
    ("aux", "scrambled", "Scramble examples"),
    ("aux", "permuted", "Permute coordinates"),
    ("main", "canonical", "Match canonical states"),
]
md["controls"] = table(
    "new-controls",
    "What can read the four digits? The linear probe reads the same operand positions in every frozen reader. The graft uses the original question format and the scaled rotation. Entries are percentages across three new assignments, with 768 lists and 3,072 operator questions per condition. Both recipients use the same reader training protocol.",
    "Reader training|Print all four|Probe all four|Qwen2.5 graft|Qwen3 graft".split(
        "|"
    ),
    [
        [
            label,
            pct(suite, arm, "q15", "list"),
            pct(suite, arm, "q15", "probe"),
            pct(suite, arm, "q15", "rotation"),
            pct(suite, arm, "q3b", "rotation"),
        ]
        for suite, arm, label in arms
    ],
)
md["masks"] = table(
    "new-masks",
    "Which target states matter? Exact operator accuracy on all 3,072 questions per recipient. Every reader also learns to print the digits.",
    "State target|Qwen2.5|Qwen3".split("|"),
    [
        [label, pct(s, arm, "q15", "rotation"), pct(s, arm, "q3b", "rotation")]
        for s, arm, label in [
            ("main", "canonical", "Full target"),
            ("mask", "uniform", "Equal position weights"),
            ("mask", "prefix", "Prompt positions only"),
            ("mask", "operands", "Four digit positions only"),
            ("mask", "10pct", "10\\% of training lists"),
            ("mask", "50pct", "50\\% of training lists"),
        ]
    ],
)
md["universal"] = table(
    "universal",
    "One frozen rotation per directed pair and fit, reused across four families. Each entry is exact free generation including the stop, pooled over three assignments. Text passes the actual state-matched reader's printed intermediate to the intact answerer. Format uses one pooled map across all four families. Both map fits use equal numbers of paired positions. All entries are percentages.",
    "Task family|Text|Prose|Format|Text|Prose|Format".split("|"),
    [
        [
            r"\multicolumn{1}{l}{}"
            + r" & \multicolumn{3}{c}{Qwen2.5 answers} & \multicolumn{3}{c}{Qwen3 answers}"
        ]
    ]
    + [
        [
            label,
            *[
                pct("locked", f, dst, k)
                for dst in ("q15", "q3b")
                for k in ("matched_text", "matched_prose", "matched_format")
            ],
        ]
        for f, label in [
            ("number", "Decode and calculate"),
            ("alias", "Resolve alias and recall fact"),
            ("word", "Translate and apply word rule"),
            ("record", "Read and reorder fields"),
        ]
    ],
)
md["universal_diag"] = table(
    "universal-diag",
    "Which step fails? Numbers are exact accuracies in percent. Native takes gold text. Clean graft gives the original reader the gold intermediate and uses the prose rotation. Base uses the original reader on the coded input. Output and matched refer to the two trained readers on that input. Wrong pairs the matched reader with the mismatched prose map.",
    "Recipient / task|Native|Clean graft|Base|Output|Matched|Wrong".split("|"),
    [
        [
            lab + "/" + f,
            *[
                pct("locked", f, dst, k)
                for k in (
                    "native",
                    "clean_prose",
                    "base_prose",
                    "output_prose",
                    "matched_prose",
                    "matched_mismatch",
                )
            ],
        ]
        for dst, lab in [("q15", "Qwen2.5"), ("q3b", "Qwen3")]
        for f in ("number", "alias", "word", "record")
    ],
)
md["grid"] = table(
    "new-grid",
    "Nine pairings on the same operator task as the reader-objective comparison. All nine cells share the exact same archived midpoint rotation. Each cell is the percentage of 1,024 operator answers correct with state matching.",
    "Reader|Rule set 1|Rule set 2|Rule set 3".split("|"),
    [
        [
            f"Codebook {i + 1}",
            *[
                f"{100 * int(s['numerator']) / int(s['denominator']):.1f}"
                for s in sorted(
                    [
                        s
                        for s in rows
                        if s["suite"] == "locked-grid"
                        and s["seed"] == str(seed)
                        and s["condition"] == "canonical"
                        and s["wording"] == "0"
                        and s["endpoint"].endswith("-rotation")
                    ],
                    key=lambda s: s["endpoint"],
                )
            ],
        ]
        for i, seed in enumerate((2401, 2417, 2441))
    ],
)
md["transfer"] = table(
    "calibration-cross",
    "Can the interface work on a family omitted from calibration? Each set of maps uses the same number of paired token positions. Reading pairs a generic continuation instruction with ordinary prose. Scaffold uses neutral fields inside the common case and answer format. Other three omits every prompt from the family being scored. Scores pool the three assignments for that recipient.",
    "Recipient / family|Prose|Reading|Scaffold|Other three|All four".split("|"),
    [
        [
            lab + "/" + f,
            *[
                pct("transfer", f, dst, "matched_transfer_" + k)
                for k in ("prose", "reading", "scaffold", f, "format")
            ],
        ]
        for dst, lab in (("q15", "Qwen2.5"), ("q3b", "Qwen3"))
        for f in ("number", "alias", "word", "record")
    ],
)
md["natural"] = table(
    "sentence-control",
    "What changes if the same four steps are taught and tested as sentence completions? Each recipient column gives exact stop-aware accuracy with its prose-only rotation. Each protocol has three independent task assignments. Text is the pipeline using the actual trained reader on the sentence format.",
    "Task family|Qwen2.5 prose|Qwen2.5 text|Qwen3 prose|Qwen3 text".split("|"),
    [
        [
            label,
            *[
                pct("natural", f, dst, k)
                for dst in ("q15", "q3b")
                for k in ("matched_prose", "matched_text")
            ],
        ]
        for f, label in (
            ("number", "Arithmetic"),
            ("alias", "Facts"),
            ("word", "Word rules"),
            ("record", "Ordering"),
        )
    ],
)
u = md["universal"].splitlines()
header = next(i for i, line in enumerate(u) if line.startswith("Task family"))
u[header], u[header + 1] = u[header + 1], u[header]
md["universal"] = "\n".join(u) + "\n"
for name, tex in md.items():
    (r / "paper" / ("review_" + name + ".tex")).write_text(tex)
