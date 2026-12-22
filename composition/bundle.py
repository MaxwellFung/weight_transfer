"""Bundle the experiments without logs, machine-specific paths or model weights."""

import zipfile, json
from pathlib import Path

folders = "confirm joint controls aliases cross more shared panel prefix".split()
with zipfile.ZipFile("midpoint-experiments.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["*.py", "*.csv", "*.md", "*.png", "sm_*.json"] + [
        f + "/*.json" for f in folders
    ]:
        for p in sorted(Path(".").glob(pat)):
            z.write(p, "composition/" + str(p))
    for p in [
        "blind/prepare.py",
        "recitation/texts.txt",
        "relations/sweep/models.json",
    ]:
        z.write("../" + p, p)
    for kind in ["geo", "mixed"]:
        path = f"relations/result_1_{kind}.json"
        raw = json.loads(Path("../" + path).read_text())
        z.writestr(path, json.dumps({k: raw[k] for k in ["forms", "alt", "pools"]}))
