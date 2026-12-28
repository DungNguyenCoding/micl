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

Review the real smoke and a same-profile pilot, freeze source/configs, check disk/RAM from measured checkpoints and declare complete method/seed matrix. A preview for the primary matrix is:

```bash
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/full_convergence_cifar10.yaml \
  --study full_convergence_cifar10_20261228 --gpus 0,1
```

Only add --launch after review. This contains28 new runs (7methods×4seeds), not the old16-run KL/DN2 matrix. Checkpoints from bayesfl are not loadable here. Templates do not imply tuned accuracy or a verified theorem damping bound.

## Current diagnostic: fixed Gaussian prior (0.1.1)

Use after the completed R20 PVI diagnosis (see CURRENT_STATE/RESULTS). Stop or finish all existing FedSPT processes before source updates. Apply the supplied 0.1.1 centered-prior patch to the hotfixed release, then verify all packaged hashes, pytest (89), documentation checks. No environment upgrade is necessary. Old 0.1.0 numerical identities cannot be resumed under the new source. Do not overwrite old studies.

```bash
cd ~/DungNDH/micl/FedSPT
conda activate dungndh
STUDY=debug_cifar10_prior_diagnosis_r20_20261228
CFG=scripts/configs/studies/debug_cifar10_prior_diagnosis_r20.yaml
DATA="$HOME/DungNDH/micl/bayesfl/data"
# Inspect disk/RAM/VRAM; recommend at least 15 GiB free disk for this queue.
df -h .; free -h; nvidia-smi
python -B scripts/experiments/queue.py --config "$CFG" --study "$STUDY" --gpus 0,1 --data-root "$DATA"
mkdir -p "logs/$STUDY"
nohup python -B -u scripts/experiments/queue.py --config "$CFG" --study "$STUDY" --gpus 0,1 --min-free-mib 4096 --data-root "$DATA" --launch >> "logs/$STUDY/launcher.log" 2>&1 < /dev/null &
echo $! > "logs/$STUDY/launcher.pid"
```

Monitor and export with the standard commands in Sections 5 onward, using this new STUDY. Expect four independent R20 Unconstrained-PVI jobs. At R0 global_prior_kl should be numerically zero in all four. Do not tune while these runs are active. Check the control against the old result, compare center/sigma effects, and review before main studies.
