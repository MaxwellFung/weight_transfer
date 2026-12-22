"""Create the paper-specific LaTeX and evidence archives after a successful build."""

import shutil
import zipfile
from pathlib import Path

p = Path(__file__).resolve().parent
comp = p.parent
root = comp.parent
out = root.parent / "output/pdf"
with zipfile.ZipFile(out / "handoff2_latex.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in [
        p / "handoff2.tex",
        p / "neurips_2026.sty",
        *sorted(p.glob("review_*.tex")),
    ]:
        z.write(path, path.name)
files = [
    comp / f
    for f in (
        "confirm.py",
        "shared.py",
        "reviewer.py",
        "review_controls.py",
        "review_replay.py",
        "replay_run.py",
        "routing.py",
        "stress_run.py",
        "grid_run.py",
        "universal.py",
        "scaled_rotation.py",
        "followup.py",
        "followup_report.py",
        "causal_order.py",
        "dual_reader.py",
        "FOLLOWUP_PROTOCOL.md",
        "review_report.py",
        "REVIEW_PROTOCOL.md",
        "paper/review_tables.py",
    )
]
files += sorted(
    f
    for f in (comp / "review_runs").rglob("*")
    if f.is_file() and f.suffix in (".json", ".csv", ".pt", ".txt")
)
files += sorted((comp / "followup_results").glob("*/*.json"))
entries = {str(f.relative_to(root)): f for f in files}
old = out / "handoff_experiments.zip"
new = out / "handoff2_experiments.zip"
with zipfile.ZipFile(old) as src, zipfile.ZipFile(new, "w", zipfile.ZIP_DEFLATED) as z:
    for name in src.namelist():
        if name not in entries and name != "READ_ME_FIRST.md":
            z.writestr(name, src.read(name))
    intro = (
        "# Grafting Language Models to Combine Separately Learned Skills\n\n"
        "Use Python 3.10 or newer. From the extracted root run:\n\n"
        "    python3 rotation/report.py --complete\n"
        "    python3 composition/review_report.py --complete\n"
        "    python3 composition/followup_report.py\n    python3 composition/paper/review_tables.py\n\n"
        "These commands use the saved predictions. Start with composition/REVIEW_PROTOCOL.md "
        "for the experiments, seeds, splits and training commands. The frozen four-family map tensors are in composition/review_runs/interfaces/. The base model snapshots and the "
        "intermediate GPU volume used for the locked partner grid are excluded. The GPU entry points "
        "recreate the fitted components given access to the pinned pretrained checkpoints.\n\n"
    )
    z.writestr("READ_ME_FIRST.md", intro + src.read("READ_ME_FIRST.md").decode())
    for name, path in entries.items():
        z.write(path, name)
shutil.copyfile(p / "handoff2.pdf", out / "handoff2.pdf")
