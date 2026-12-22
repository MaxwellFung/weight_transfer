"""Optional fresh-workspace preparation. Downloads publicly available pinned checkpoints."""

import json
from pathlib import Path
import modal

app = modal.App("midpoint-prepare")
root = "/platos-data"
vol = modal.Volume.from_name("platos-key-replication", create_if_missing=True)
img = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("huggingface-hub==0.36.0")
    .env({"HF_HOME": root + "/huggingface", "HF_HUB_DOWNLOAD_TIMEOUT": "120"})
)


@app.function(image=img, volumes={root: vol}, timeout=3600)
def prepare(catalog):
    from huggingface_hub import snapshot_download, list_repo_files

    for key in ["sm", "q3b", "q15", "q05", "q30", "p41"]:
        repo, rev = catalog[key]
        files = list_repo_files(repo, revision=rev)
        pattern = (
            "*.safetensors"
            if any(n.endswith(".safetensors") for n in files)
            else "*.bin"
        )
        snapshot_download(
            repo,
            revision=rev,
            allow_patterns=[pattern, "*.json", "*.txt", "*.model", "*.jinja"],
        )
        vol.commit()


@app.local_entrypoint()
def main():
    prepare.remote(json.loads(Path("../relations/sweep/models.json").read_text()))
