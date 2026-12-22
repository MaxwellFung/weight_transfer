# Grafting language models to combine separately learned skills

Modal rerun code for the conflicting-facts and operator-composition experiments, including the neutral-prefix control. The [original snapshot](https://github.com/MaxwellFung/weight_transfer/tree/archive/full-snapshot) contains the manuscript, full historical predictions, figures and earlier exploratory studies.

## Set up once

Use Python 3.12 and your own Modal workspace. A shallow clone downloads only the cleaned source tree.

    git clone --depth 1 https://github.com/MaxwellFung/weight_transfer.git
    cd weight_transfer
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m modal setup
    python run.py prepare

Preparation downloads checksum-verified experiment inputs from a pinned public commit, stages model snapshots on the Modal volume, and uploads the frozen rotation used in the neutral-prefix comparison. Use the same Modal profile and environment throughout. To fetch and verify inputs without starting a Modal job, run `python run.py inputs`. Training commands launch billable GPU jobs.

## Main experiments

| Question | Command | Local predictions |
|---|---|---|
| Can identical donor states retrieve conflicting facts from different recipients? Also runs the paired passage control. | `python run.py facts` | `facts/results/` |
| Can a reader trained on digit codes compose with a separately trained operator answerer? | `python run.py operators` | `operators/operator_results/` |
| Does composition survive removing color labels from Qwen’s training? | `python run.py neutral` | `operators/neutral_results/` |

Run `python facts/score.py` after the fact experiment for exact recalls and paired conflicting-answer counts. Run both operator commands, then run `python operators/neutral_report.py` to score all four conditions on the same held-out questions. The original experiment reported 72.3% and the fully neutral experiment 57.2% for SmolLM2 reading into Qwen2.5. The scorer checks rotation digests. Both primary Qwen2.5 commands explicitly load the same archived rotation tensor. For the exact original comparison cohort, the archived original item masks are available under `rotation/operators/` in the snapshot.

## Additional experiments

Use `python run.py NAME` for each entry below. Each launch runs its own assignment grid.

| Code location | Names | Purpose |
|---|---|---|
| facts/ | fact-cues, fact-capacity | Change the retrieval cue or the number of facts taught together |
| operators/ | reader-controls, reader-stress, replay | Reader objectives, midpoint probes and free-generation checks |
| operators/ | partner-grid, ridge-partners, shared | Change partners or reuse a calibrated interface |
| cross_task/ | four-families | Save the fixed interfaces and test four independently taught task pairs |
| cross_task/ | natural, reverse, transfer, audit, expanded | Prompt, direction and calibration controls |
| cross_task/ | order, dual, forecast | Position interventions, two readers and prospective accuracy forecasting. Run four-families first in the same workspace. |
| cross_task/ | graph | Two-hop graph composition |

Most entry points skip completed result files. Use a fresh shallow clone for a clean local run. Pinned checkpoint IDs and input checksums are in the downloaded inputs and in `common/input_manifest.json`, respectively. Remote Python, PyTorch and Transformers dependencies are declared in the corresponding Modal images.
