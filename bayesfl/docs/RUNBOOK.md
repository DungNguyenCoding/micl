# Operations runbook

Current root: `~/DungNDH/micl/bayesfl`. These commands do not authorize new training; launch only
an explicitly agreed experiment. Follow [WORKFLOW](WORKFLOW.md) for what every queue answer includes.

## 1. Environment and import checks

```bash
cd ~/DungNDH/micl/bayesfl || exit 1
conda activate dungndh
export PYTHONPATH="$PWD/src"
python -B -c "import sys, bayesfl; print(sys.executable); print(bayesfl.__file__)"
python -B -c "import bayesfl.stage41.runner as m; print(m.__file__)"
nvidia-smi
```

The package path must be this project's `src/bayesfl`, not an old `~/DungNDH/fedkls` installation.
The server's saved Stage41 results report Torch2.11.0+cu128. The older requirements comment
mentions Torch2.7; it is historical, not an instruction to downgrade. `requirements.txt` is
unchanged to avoid silently changing the existing environment. Do not reinstall dependencies
just to analyze CSV/JSON or change documentation.

Optional editable installation (source tree must remain available):

```bash
python -m pip install --no-deps --no-build-isolation -e ./packaging
```

The relocated metadata retains Python>=3.10,<3.11 as in the original package.
The validated training server uses its established environment; do not bypass that constraint
in production. If setuptools/wheel is missing, review the environment before installing them.
Ordinary research commands work through PYTHONPATH without editable reinstallation.

## 2. Tests after installing this documentation release

```bash
python -B scripts/maintenance/check_documentation.py
python -B scripts/analysis/stage41_benchmark.py verify
python -B -m pytest -c tests/pytest.ini tests/test_docs_v2.py
python -B -m pytest -c tests/pytest.ini tests/test_stage41_v1.py
```

Run the complete existing suite when needed with `python -B -m pytest -c tests/pytest.ini tests`.
The documentation installer does not execute CUDA training or change the existing Stage41 modules.
Its validation report distinguishes tooling tests from unavailable GPU/Flower checks.

## 3. Preview a future Stage41 queue

The delivered example uses seed4 only to illustrate future work; it is not a request to run it
and does not replace the finished seeds0–3. Review the JSON before launch.

```bash
python -B scripts/experiments/stage41_queue.py \
  --plan scripts/configs/stage41/example_queue.json \
  --study EXAMPLE_REVIEW_ONLY
```

Without `--launch` the helper only prints commands and creates no study directories.
The selected profiles come from `scripts/configs/stage41/frozen_profiles.json`.

When a study has been explicitly approved, use a unique ID and save its actual plan. Example
launch form (replace the example plan with the approved one):

```bash
cd ~/DungNDH/micl/bayesfl || exit 1
conda activate dungndh
export PYTHONPATH="$PWD/src"
STUDY="approved_study_$(date +%Y%m%d_%H%M%S)"
PLAN="scripts/configs/stage41/APPROVED_QUEUE.json"
mkdir -p "logs/stage41/$STUDY"

nohup python -u -B scripts/experiments/stage41_queue.py \
  --plan "$PLAN" --study "$STUDY" --gpus 0,1 --launch \
  > "logs/stage41/$STUDY/controller.log" 2>&1 < /dev/null &
echo $! > "logs/stage41/$STUDY/controller.pid"
printf 'STUDY=%s\n' "$STUDY"
```

Both GPUs consume a shared queue independently. A failure stops new dispatch by default; already
running independent jobs are allowed to finish. `--keep-going` must be an explicit decision.
This helper does not silently change profiles, auto-resume partial runs, delete outputs or retry
training after an export error.

## 4. Monitor exact study paths

```bash
tail -n 30 "logs/stage41/$STUDY/controller.log"
tail -n 20 "logs/stage41/$STUDY/P01_seed4.log"  # use the actual job name
cat "logs/stage41/$STUDY/controller.exit"       # appears when controller finishes
cat "reports/stage41/$STUDY/controller_status.json"
nvidia-smi
```

Ctrl+C stops a `tail -f` viewer, not a detached training process. An inotify warning that tail
falls back to polling is not itself a training error. A dead PID is not proof of success.
PASS requires exit0, verified COMPLETE status, expected endpoint, client roster and byte totals.

Do not kill unrelated Ray/Python jobs using broad process-name matches. Use the recorded job
IDs and process tree, and check ownership before stopping an approved run.

## 5. Recovery and compatible resume

Use the exact printed command/config. A training restart must have its accepted site state,
global state, BN, per-client rho Adam state, history and RNG in the committed checkpoint.
Never treat final `model.pt`, a metrics-only Git clone or an exported result ZIP as resumable state.

Stage41 `--resume` permits compatible extension of target rounds. It does not permit changing
hyperparameters or the LR horizon, partition, source-module hashes or runtime provenance.
The runner checks those. A new schedule means a new named run from round0.

For queue recovery, `--resume-queue` skips **validated complete** runs and regenerates exports.
It deliberately blocks partial runs: diagnose and explicitly resume the runner before restarting
the queue. A successful training stage with failed export remains reusable.

Historical Flower/Ray code has separate resume rules. Use short unique `RAY_TMPDIR` values,
and do not weaken raw-byte checkpoint/ledger hash checks to accept a transferred archive.

## 6. Export and upload

The queue copies its execution log to the run as `training.log`, calls the runner's compact
export, and moves the uniquely reported ZIP to `reports/stage41/<study>/`.
It stores `summary.csv`, `queue_manifest.json`, controller status and per-job status/exit files.

Manual export, without training:

```bash
python -B -m bayesfl.stage41.runner export \
  --run-dir outputs/stage41/EXACT_STUDY/EXACT_RUN
```

The existing runner prints `UPLOAD:` and writes beside the run. Move that **exact file** into
the corresponding report directory. Do not glob unrelated older exports. For a completed queue, upload only the complete combined study ZIP when available
(e.g. `PVI_FedKLS_R200_multiseed_*.zip`); it includes the individual exports. Upload
controller/job logs separately for failures or missing bundle evidence. Full checkpoints remain local unless explicitly requested.

## 7. Plot-only use on a second PC

Clone/copy source plus the curated `reports/benchmarks/stage41_dense_v1` collection.
No training environment or CUDA is needed for verification and summaries.

```bash
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_benchmark.py summary
python -B scripts/analysis/stage41_benchmark.py plot --formats png
```

Plotting needs NumPy/Matplotlib. Optional `--formats png pdf` generates vector PDF too.
Do not install the full CUDA/Flower stack just to plot. Dataset loading and PyTorch are not imported
by this utility. Results go to reports, plots to plots; the source capsule is never rewritten.

For historical FedKLS/wireless scripts, preserve their exact relative output paths and read
[FedKLS](FedKLS/README.md) / [wireless](wireless/README.md), including the absolute-path caveat.

## Frozen CIFAR sparse PVI-FedKLS benchmark

The three sparse studies are complete. Use [SPARSE_FEDKLS](PVI/SPARSE_FEDKLS.md)
for historical queue/recovery instructions and [SPARSE_BENCHMARK](PVI/SPARSE_BENCHMARK.md)
for observed results. No queue launch is needed to regenerate the results:

```bash
python -B scripts/analysis/stage41_sparse_benchmark.py verify
python -B scripts/analysis/stage41_sparse_benchmark.py summary
python -B scripts/analysis/stage41_sparse_benchmark.py plot --formats png
```

The summary directory is `reports/stage41/sparse_r200_summary/`; figures are in
`plots/stage41/sparse_r200_summary/`. A fresh clone needs both compact benchmark capsules
under `reports/benchmarks/`. No dataset, CUDA or checkpoint is required. For a future
approved study, maintain exact directory/log conventions. MNIST commands will be provided
after its new dense setting is designed and tested.


## Wireless PVI allocation extension (2026-12-21)

Use [the owning wireless PVI guide](wireless/PVI_JOINT_ALLOCATION.md) for the new
`stage41_wireless` preflight, smoke/probe, R20 pilot, exact resume and combined export.
The old dense/sparse runners above do not dispatch the new experiment. No R200 queue
is automatically launched; an explicit reviewed readiness file is required. Keep the
existing environment and frozen P01 profile; no dependency upgrade is performed.
