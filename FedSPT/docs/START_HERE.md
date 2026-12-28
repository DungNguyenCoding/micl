# FedSPT — start here

This is a NEW standalone repository. Keep the old `bayesfl` source and completed studies unchanged. The release contains the actual implementation, configurations, tests and handoff documentation; it does not contain new research results.

## Existing 0.1.0 users

See [CURRENT_STATE](CURRENT_STATE.md) for the latest gate. Apply the 0.1.1 centered-prior update to the completed hotfixed installation only when no FedSPT run is active. The installation and smoke commands below are historical first-release setup instructions, not a request to rerun completed jobs.

## Install on your server

Place `FedSPT_v0.1.0_20261228.zip` in `/tmp/`. Extract into a new `FedSPT` folder, NOT into `bayesfl` and NOT over an existing changed FedSPT tree.

```bash
(
set -e
BASE="$HOME/DungNDH/micl"
if [ -e "$BASE/FedSPT" ]; then
    echo "FedSPT already exists. Stop here; use a fresh location or inspect it first."
    exit 1
fi
unzip /tmp/FedSPT_v0.1.0_20261228.zip -d "$BASE"
)
```

After extraction succeeds:

```bash
cd ~/DungNDH/micl/FedSPT
conda activate dungndh
python -c 'import torch, torchvision, numpy, scipy, yaml, matplotlib; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -B scripts/maintenance/check_release.py
python -B -m pytest -q
python -B scripts/maintenance/check_documentation.py
```

The scripts resolve `src/` themselves; editable installation is optional (`python -m pip install -e . --no-deps`). Requirements are supplied, but do not blindly upgrade your working PyTorch/torchvision environment. Plot-only machines need only requirements-analysis.txt.

## Read before real training

`README.md` → `docs/CURRENT_STATE.md` → `docs/WORKFLOW.md` → `docs/QUEUE_GUIDELINES.md` → `docs/RUNBOOK.md`.

The primary `manuscript` profile uses zero sites, q0=prior, beta1 and damping0.01. The separate `p01_reference` profile retains selected historical PVI choices (beta0.1,sigma0.01,damping0.03) but is NOT a byte-compatible old run. The new fixed-total-power radio and Fisher/interpolated algorithms are not the previous fixed-PSD KL/DN2 benchmark. Both profile choices and their numerical status are documented.

## Read-only real-data check

```bash
cd ~/DungNDH/micl/FedSPT
conda activate dungndh
DATA="$HOME/DungNDH/micl/bayesfl/data"
python -B scripts/tools/preflight.py   --config scripts/configs/base/cifar10_manuscript.yaml   --data-root "$DATA" --data-check --device cuda
nvidia-smi
free -h
df -h .
```

This never downloads missing data. Intentional downloads use `scripts/tools/prepare_data.py --datasets cifar10 mnist --download` into the new data/ folder.

## Optional complete CPU/synthetic check

```bash
python -B scripts/experiments/queue.py   --config scripts/configs/studies/debug_synthetic.yaml   --study debug_cpu_smoke --gpus cpu --launch
python -B scripts/tools/verify.py --study debug_cpu_smoke --checkpoint
```

This is a14-job integration test, not a real-dataset experiment.

## First real CUDA queue — two GPUs, sharing enabled

After installation/data checks pass, this launches only a two-round smoke (two methods), not a full benchmark:

```bash
cd ~/DungNDH/micl/FedSPT
conda activate dungndh
STUDY=debug_cifar10_smoke_20261228
DATA="$HOME/DungNDH/micl/bayesfl/data"
python -B scripts/experiments/queue.py   --config scripts/configs/studies/debug_cifar10_smoke.yaml   --study "$STUDY" --gpus 0,1 --data-root "$DATA"
mkdir -p "logs/$STUDY"
nohup python -B -u scripts/experiments/queue.py   --config scripts/configs/studies/debug_cifar10_smoke.yaml   --study "$STUDY" --gpus 0,1 --min-free-mib 4096   --data-root "$DATA" --launch   >> "logs/$STUDY/launcher.log" 2>&1 < /dev/null &
echo $! > "logs/$STUDY/launcher.pid"
```

No --allow-shared-gpu is needed. Both physical GPUs remain candidates and are rechecked at each dispatch. The4096MiB admission threshold is configurable, not a guarantee against another user's memory consumption. OOM retries are bounded and independent jobs continue. CPU-resident state means free host RAM also matters.

## Observe, verify, export

```bash
python -B scripts/tools/status.py --study "$STUDY" --watch 10
# Another terminal; define STUDY again after reconnecting:
tail -F "logs/$STUDY/controller.log"
tail -F "logs/$STUDY/baseline/fedspt/seed_000.log"
# After completion:
python -B scripts/tools/verify.py --study "$STUDY" --checkpoint --require-real
python -B scripts/analysis/summarize.py --study "$STUDY" --export
ls -lht "reports/$STUDY/local_only/"*.zip
```

Upload the newest combined review ZIP. Do not upload every model checkpoint. The detailed runbook supplies graceful stopping, automatic OOM retry policy, manual --resume, plots and Git staging. Start a new full_ research study only after reviewing the new profile's real-data smoke/pilot.
