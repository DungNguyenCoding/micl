# Execution runbook

All commands below run from the NEW FedSPT repository root. They do not modify old bayesfl. The default root is resolved from each script's location; explicit `--root` is supported. Scripts default to local data unless `--data-root` is supplied to preflight/run/queue.

## 1. Install without disturbing the existing CUDA environment

After copying the release ZIP to `/tmp/`, extract once into a NEW directory under `~/DungNDH/micl`. Do not extract over active results or an existing modified FedSPT tree.

```bash
cd ~/DungNDH/micl
# Inspect first; the release contains one FedSPT/ parent directory.
unzip -l /tmp/FedSPT_v0.1.0_20261228.zip | head
# Run only if FedSPT does not already exist:
test ! -e FedSPT && unzip /tmp/FedSPT_v0.1.0_20261228.zip -d .
cd FedSPT
conda activate dungndh
python -c 'import torch, torchvision, numpy, scipy, yaml, matplotlib; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -m pip install -e . --no-deps
python -B scripts/maintenance/check_release.py
python -B -m pytest -q
python -B scripts/maintenance/check_documentation.py
```

`requirements.txt` describes compatibility ranges; it is not an instruction to upgrade a working PyTorch/torchvision pair. Install only missing compatible dependencies after inspecting the environment. A fresh CPU/analysis-only PC can instead install `requirements-analysis.txt` for plotting. Editable installation is convenient but not required for these scripts because their bootstrap resolves src/.

## 2. Read-only preflight and data

The original 0.1.0 delivery could fail during torchvision/cProfile imports with `AttributeError: module 'profile' has no attribute 'run'`. Apply the CLI import-path hotfix to an unchanged original release before proceeding. The corrected shared bootstrap keeps the existing CLI filenames and removes CLI directories from module lookup. It does not change PyTorch, CUDA or scientific settings. The patched suite has 82 tests.

```bash
python -B scripts/tools/preflight.py --config scripts/configs/base/cifar10_manuscript.yaml
python -B scripts/tools/preflight.py --config scripts/configs/base/mnist_manuscript.yaml
# Verify reusable data from the old workspace without copying/downloading:
python -B scripts/tools/preflight.py \
  --config scripts/configs/base/cifar10_manuscript.yaml \
  --data-root "$HOME/DungNDH/micl/bayesfl/data" --data-check --device cuda
nvidia-smi
free -h
df -h .
```

Missing real data fails explicitly. To download intentionally into this repository's data/:

```bash
python -B scripts/tools/prepare_data.py --datasets cifar10 mnist --download
```

Dataset input paths may be absolute, but manifests preserve scientific data identities rather than machine-specific run paths. CIFAR P01 validation checks its exact partition hash.

## 3. Synthetic full pipeline (no data download, no GPU)

```bash
STUDY=debug_cpu_smoke
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/debug_synthetic.yaml \
  --study "$STUDY" --gpus cpu
# Explicit execution after preview:
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/debug_synthetic.yaml \
  --study "$STUDY" --gpus cpu --launch
python -B scripts/tools/verify.py --study "$STUDY" --checkpoint
python -B scripts/analysis/summarize.py --study "$STUDY" --export
```

This runs14 Tiny-model jobs (7methods×2synthetic image shapes),2rounds each. It is not a real CIFAR/MNIST smoke. Existing names require --resume; never delete a study simply to reuse its name.

## 4. Real-data two-round smoke on BOTH shared GPUs

The following uses the existing CIFAR dataset and the new manuscript profile. Preflight/data checks above must pass first. It does not launch the R200 study.

```bash
STUDY=debug_cifar10_smoke_20261228
DATA="$HOME/DungNDH/micl/bayesfl/data"
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/debug_cifar10_smoke.yaml \
  --study "$STUDY" --gpus 0,1 --data-root "$DATA"
mkdir -p "logs/$STUDY"
nohup python -B -u scripts/experiments/queue.py \
  --config scripts/configs/studies/debug_cifar10_smoke.yaml \
  --study "$STUDY" --gpus 0,1 --min-free-mib 4096 \
  --data-root "$DATA" --launch \
  >> "logs/$STUDY/launcher.log" 2>&1 < /dev/null &
echo $! > "logs/$STUDY/launcher.pid"
```

Sharing is already enabled. No `--allow-shared-gpu` flag exists or is needed. Both physical GPUs remain candidates even when only one initially has enough memory. Free-memory admission cannot guarantee against another user's later allocation. Site tables/Adam are CPU-side, but neural work still consumes VRAM.

For MNIST use `debug_mnist_smoke.yaml` and its own debug_ study ID/data location. Real-data 100-client host-memory/storage requirements are larger than the Tiny smoke.

## 5. Monitor real progress

```bash
python -B scripts/tools/status.py --study "$STUDY" --watch 10
# In another terminal:
tail -F "logs/$STUDY/controller.log"
tail -F "logs/$STUDY/baseline/fedspt/seed_000.log"
# Evaluation records only:
tail -F "logs/$STUDY/baseline/fedspt/seed_000.log" | grep --line-buffered '^EVAL '
# Current subprocess attempts (full stderr/tracebacks):
ls -lh "logs/$STUDY/attempts/"
```

Component records include ROUND_START, CLIENT_DONE, ALLOCATION_START/OPTIONS/DONE, COMMIT_START/DONE, ROUND JSON, EVAL_START/PROGRESS, NELBO_START/PROGRESS, EVAL JSON, CHECKPOINT and FINISHED. No silent many-minute initialization probe is mandatory. Ctrl+C on status/tail stops only the monitor.

## 6. Safe stop and resume

Use the recorded controller PID, verify it belongs to this study, and send SIGTERM ONLY to that process. It stops dispatch and asks owned workers to checkpoint at completed-round boundaries.

```bash
PID=$(cat "logs/$STUDY/controller.pid")
ps -p "$PID" -o pid,etime,args
# After confirming this is your controller:
kill -TERM "$PID"
```

Once controller/children release their locks, resume with the same study (config comes from its frozen manifest):

```bash
nohup python -B -u scripts/experiments/queue.py \
  --study "$STUDY" --resume --gpus 0,1 --min-free-mib 4096 \
  --data-root "$DATA" --launch \
  >> "logs/$STUDY/launcher.log" 2>&1 < /dev/null &
echo $! > "logs/$STUDY/launcher.pid"
```

OOM retries happen automatically (default2 retries,60s cooldown); other jobs continue. After exhausting retries, inspect resource status; explicit --reset-retries on a later --resume is available. It resets only retry counters, not data/checkpoints. Numeric errors are not auto-retried. Never remove lock files to force a duplicate. A changed numerical source/library identity will refuse exact resume.

Single-run intentional R1→R2 verification, with targetR2 from the beginning:

```bash
python -B scripts/experiments/run.py \
  --config scripts/configs/base/synthetic_test.yaml \
  --study debug_restart_check --method fedspt --seed 0 --stop-after 1
# Exit75 means deliberate PAUSED, not a failure. Then:
python -B scripts/experiments/run.py \
  --config scripts/configs/base/synthetic_test.yaml \
  --study debug_restart_check --method fedspt --seed 0 --resume
python -B scripts/tools/verify.py --study debug_restart_check --checkpoint
```

## 7. Verify, summarize and export

```bash
python -B scripts/tools/verify.py --study "$STUDY" --checkpoint --require-real
python -B scripts/analysis/summarize.py --study "$STUDY" --export
cat "logs/$STUDY/controller_status.json"
cat "logs/$STUDY/export_status.json"
ls -lht "reports/$STUDY/local_only/"*.zip
```

Omit --require-real for synthetic verification. Upload the newest combined review ZIP, not all checkpoints. A queue may be COMPLETE while export FAILED; rerun summarize/export, not training. After manually fixing an export, controller export_status reflects its own old attempt, while the new CLI export path is the new evidence.

During an active study, `verify.py --study ... --completed-only` checks completed runs only; summarize/export always reports each run's state. Such exports are partial. Plotting a subset of completed seeds does not change training.

## 8. Plot all recorded metrics without neural dependencies

```bash
python -B scripts/plot/convergence.py --study "$STUDY" --seeds 0
python -B scripts/plot/predictive_uncertainty.py --study "$STUDY" --seeds 0
python -B scripts/plot/analysis_validation.py --study "$STUDY" --seeds 0
```

Use --seeds 0 1 2 3 for a completed four-seed study; omit to select all configured seeds. --methods accepts internal method IDs. --allow-partial restricts to common recorded rounds with every requested seed; no silent variable-seed averaging. `--start-round 1` is useful for uncertainty detail. PNG600DPI,vectorPDF and mean/sampleSD CSV are written to plots/<group>/<study>/. No global-NELBO substitution is allowed. Sweep scripts correspond to their six-group config; see EXPERIMENT_PLAN.

## 9. Before a main benchmark

For the historical primary template, a preview is shown below. Do NOT launch it as the official study: the completed seed0 studies use the frozen centered profile. See CURRENT_STATE and EXPERIMENT_PLAN for the current official queue.

```bash
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/full_convergence_cifar10.yaml \
  --study full_convergence_cifar10_20261228 --gpus 0,1
```

Only add --launch after review. This contains28 new runs (7methods×4seeds), not the old16-run KL/DN2 matrix. Checkpoints from bayesfl are not loadable here. Templates do not imply tuned accuracy or a verified theorem damping bound.

## 10. Checkpoint lifecycle (0.1.2)

`debug_` and `full_` both use the same tensor format. During active training keep the latest two checkpoints plus explicitly pinned rounds. Pause/failure does not trigger completion cleanup. After a successful CLI worker (`scripts/experiments/run.py`, including queue workers), the helper locks the run, verifies all numerical records and actual checkpoint hashes, loads the final tensor to verify schema/round/prior identity, and prunes unpinned earlier tensors. No final deletion is automatic. Direct Python calls to train() bypass the CLI completion hook; use maintenance if needed. If postprocessing fails it logs CHECKPOINT_LIFECYCLE_WARNING to the attempt log (stdout); training results remain COMPLETE and can be verified, and maintenance can be retried. Do not treat this as a new training failure.

Completed studies from older versions can be trimmed without changing source identity or numerical evidence. Before modifying storage ensure the selected study has stopped and all requested jobs are complete. Run these commands from repository root:

```bash
python -B scripts/maintenance/manage_checkpoints.py --study full_selection_isolation_cifar10_seed0
# Dry run is the default; read selected files/size first.
python -B scripts/maintenance/manage_checkpoints.py --study full_selection_isolation_cifar10_seed0 --apply
python -B scripts/tools/verify.py --study full_selection_isolation_cifar10_seed0 --checkpoint --require-real
```

Use the same commands for `full_convergence_cifar10_seed0`. This retains one final tensor per run (plus explicitly pinned rounds), about 0.733 GiB per CIFAR PVI run. Old inventory and latest pointer are historical; `checkpoint_retirement.json` records authorized exact paths/hashes before unlinking, then completion. Unexplained missing files are rejected. Rerunning the same mode is safe for already retired entries; maintenance refuses active/paused/failed jobs, locked studies, hash mismatches and invalid paths. The dry run may acquire/create lock files, but removes no tensors. The two official studies together have about 15.516 GiB reclaimable if their original files remain. Do not bypass disk guards.

Optional irreversible removal of ALL tensors, only when trained-state reuse is no longer needed: verify completed study, export it, retain a copy of the review ZIP and use its exact path:

```bash
# Set STUDY and REVIEW_ZIP to the actual selected study and existing completed review ZIP.
python -B scripts/maintenance/manage_checkpoints.py --study "$STUDY" --mode remove-all --review-zip "$REVIEW_ZIP"
# Only after inspecting the dry run and explicitly approving permanent removal:
python -B scripts/maintenance/manage_checkpoints.py --study "$STUDY" --mode remove-all --review-zip "$REVIEW_ZIP" --apply
python -B scripts/tools/verify.py --study "$STUDY" --require-real
```

No automatic final deletion. Review ZIPs are numerical evidence, not tensor backups; save actual tensors externally first if future model use or training continuation is needed. The utility verifies the actual exported bytes against the manifest and matching current evidence before permitting final removal. It does not remove metrics, configs, source snapshots, logs, reports, or other studies. --checkpoint remains strict and fails explicitly if final tensor is missing; omit only for numerical-only verification. Queue resume skips verified completed numerical runs, even when tensors retired. CLI direct resume refuses a completed run with missing final tensor without overwriting its status. Restore the original checkpoint if resumption is required, otherwise use a fresh study. Existing one-time debug cleanup receipts remain historical; do not run the new keep-final tool against already-deleted debug tensors.

## 11. Next official study (Item 5 seed 0)

After lifecycle update and retrospective trimming, check `df -h .`, `free -h`, `nvidia-smi`. Use `scripts/configs/studies/full_score_reporting_cifar10_seed0.yaml`; nine jobs (4 adaptive, 4 common, exact). Same 8MHz/20s, R200/H200, centered .01 prior; all seed0. Nine final PVI tensors ~6.60 GiB, plus active workers' previous checkpoints and temporary atomic writes. Require at least 20 GiB available at launch; account for shared filesystem usage. Exact report may increase host RAM and computation, and logical control traffic is counted separately, not constrained by paper-core deadline. The full-scale exact mode has not yet been run on the real server.

```bash
STUDY=full_score_reporting_cifar10_seed0
CFG=scripts/configs/studies/full_score_reporting_cifar10_seed0.yaml
DATA="$HOME/DungNDH/micl/bayesfl/data"
python -B scripts/experiments/queue.py --config "$CFG" --study "$STUDY" --gpus 0,1 --data-root "$DATA"
# Inspect preview and resources before adding --launch as in the standard queue launch section.
# At completion:
python -B scripts/tools/verify.py --study "$STUDY" --checkpoint --require-real
python -B scripts/plot/score_reporting.py --study "$STUDY" --seeds 0
python -B scripts/analysis/summarize.py --study "$STUDY" --export
```

Upload the newest review ZIP. After review, design Item 6(a/b) rather than launching outdated sweep templates. All six seed0 items before multi-seed expansion.
