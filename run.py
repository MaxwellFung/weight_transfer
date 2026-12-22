"""Launch one experiment from anywhere using the active Modal account."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SNAPSHOT = "f764b7469e50b311f93779ac1656db484ebf3560"
VOLUME = "platos-key-replication"
JOBS = {
    "prepare": ("common", "prepare_models.py::main"),
    "facts": ("facts", "compare.py::compare"),
    "fact-cues": ("facts", "compare.py::cues"),
    "fact-capacity": ("facts", "compare.py::capacity"),
    "operators": ("operators", "confirm.py::main --prefix --rotation"),
    "neutral": ("operators", "neutral_run.py::locked"),
    "reader-controls": ("operators", "reviewer.py::review"),
    "partner-grid": ("operators", "grid_run.py::grid"),
    "ridge-partners": ("operators", "cross.py::main"),
    "replay": ("operators", "replay_run.py::replay"),
    "reader-stress": ("operators", "stress_run.py::stress"),
    "shared": ("operators", "shared.py::main --rotation"),
    "four-families": ("cross_task", "universal.py::locked"),
    "graph": ("cross_task", "routing.py::main"),
    **{key: ("cross_task", "followup.py::followup --kind " + key)
       for key in ("order", "dual", "forecast")},
    **{key: ("cross_task", "universal.py::main --" + key)
       for key in ("natural", "reverse", "transfer", "audit", "expanded")},
}

def fetch_inputs():
    folder = ROOT / "inputs"
    folder.mkdir(exist_ok=True)
    for name, info in json.loads((ROOT/"common/input_manifest.json").read_text()).items():
        dest = folder / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == info["sha256"]:
            continue
        url = f"https://raw.githubusercontent.com/MaxwellFung/weight_transfer/{SNAPSHOT}/{info['path']}"
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        dest.write_bytes(data)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["inputs", *JOBS])
    args = parser.parse_args()
    if args.experiment in ("inputs", "prepare"):
        fetch_inputs()
    if args.experiment == "inputs":
        return
    folder, command = JOBS[args.experiment]
    cwd = ROOT / folder
    if not (ROOT/"inputs/models.json").exists():
        parser.error("Run python run.py prepare first")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,[cwd,ROOT/"common"])))
    modal = [sys.executable, "-m", "modal"]
    subprocess.run(modal + ["run", *command.split()], cwd=cwd, env=env, check=True)
    if args.experiment == "prepare":
        digest = "0c8998646cd953834e7f190af2edeb6e10b8887fa62f69425e612eb006af7ffc"
        subprocess.run(modal + ["volume", "put", "--force", VOLUME, str(ROOT/"inputs/frozen_rotation.pt"),
                                f"neutral-prefix-maps/{digest}.pt"], check=True)

if __name__ == "__main__":
    main()
