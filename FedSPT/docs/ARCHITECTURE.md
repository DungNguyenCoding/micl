# Architecture and readable paths

## Core responsibilities

| Module | Owner of behavior |
|---|---|
| `config.py`, `methods.py` | Strict versioned defaults/validation and method composition |
| `datasets/registry.py`, `loader.py`, `partition.py` | Dataset metadata, explicit I/O, normalization, partitions |
| `models/networks.py`, `registry.py` | Flipout layers, ResNet-20/LeNet/Tiny, canonical model layout |
| `learning/local.py` | One local fit, cavity, proximal mean and persistent rho Adam |
| `selection/scores.py` | Fisher/Euclidean/KL scores and stable coordinate ordering |
| `reporting/interpolation.py` | Tail construction, minimax sample positions, reports/codec |
| `wireless/radio.py` | Power/rate, payload, count capacity and reproducible channels |
| `allocation/solver.py` | Full count domain, convex hull, LP recovery, MILP reference |
| `simulation/protocol.py` | Increment packets, CPU site state, transactional commit |
| `simulation/engine.py` | Train once → report → allocate → packet → commit → diagnostics |
| `evaluation/metrics.py` | Predictive distributions and genuine global train NELBO |
| `simulation/runner.py` | Run identity, logs, checkpoint/recovery and record verification |
| `orchestration/` | Study matrices, dynamic physical-GPU scheduling and retry policy |
| `analysis/` | GPU-free summaries, exports, plots and aggregated data |
| `utils/` | Atomic I/O, locking, RNG, checkpoints, numerical source/Git policy |

The architecture is modular without creating a separate neural trainer for every selector. Closely related implementations are intentionally kept together in readable modules rather than dozens of one-function files.

## Study / case / method / seed

Example study: `full_convergence_cifar10_20261228`. Case: `baseline` or `bandwidth_500khz`. Method: `fedspt`. Seed: `seed_000`.

```text
outputs/<study>/
├── study_manifest.json           # Every run, method, seed, path and dependency
├── configs/<job_id>.json         # Fully resolved worker configuration
├── provenance/numerical_<hash>.zip
└── <case>/<method>/seed_000/
    ├── run_config.json          # Profile, source/env identity, reference
    ├── data_manifest.json       # Subset IDs, partitions and hashes
    ├── model_layout.json
    ├── source_manifest.json
    ├── status.json
    ├── verification.json        # Created after successful completion checks
    ├── final_metrics.json
    ├── reference_counts_manifest.json   # Matched methods only
    ├── metrics/
    │   ├── round_metrics.csv
    │   ├── global_metrics.csv
    │   ├── endpoint_metrics.csv
    │   └── clients/round_000001.csv.gz
    ├── latest_checkpoint.json
    ├── checkpoint_retirement.json  # Completed-run retirement receipt, if applicable
    ├── checkpoint_inventory.json   # Historical inventory (not live file listing)
    ├── checkpoints/             # Local tensors, excluded from Git
    └── local_only/              # Interrupted uncommitted record fragments
logs/<study>/
├── controller.log / controller_status.json / controller.pid
├── queue_state.json / export_status.json
├── attempts/<job_id>__attempt_001.log / .exitcode
└── <case>/<method>/seed_000.log  # Continuous component log across attempts
reports/<study>/
├── README.md / run_status.csv
├── endpoints_by_seed.csv / endpoints_mean_sd.csv / paired_differences.csv
└── local_only/<study>_review_<UTC>.zip
plots/<analysis_group>/<study>/   # PNG, PDF, CSV and plot manifest
```

All scientific paths are repository-relative. The external dataset path and physical GPU assignment are operational arguments; no `/home/micl/...` path is hard-coded. UTC timestamps use a `Z` suffix only when actually UTC. Filenames explain what they contain; settings live in configs, not giant filenames.

## Adding a dataset or model

Register metadata/raw loading in datasets/registry.py; expose images/labels through loader.py; add validation support in config.py and a base YAML. Add normalization/partition tests. Learning/selection/allocation remain untouched. A new model implements the existing means/rhos/BN/flat load/layout interface and is added to models/registry.py plus config validation. Dynamic dimensions and bitmap sizes come from that layout, never a CIFAR constant inside allocation.

## Dependency boundaries

The queue controller never loads a training model on GPU. Each worker uses a single physical GPU mapped via CUDA_VISIBLE_DEVICES; internal `cuda:0` is not necessarily physical GPU 0. Authoritative sites, persistent Adam memory, ages and candidate caches live on CPU. GPU owns only the active local network/minibatch. Plot/summary modules do not import torch, torchvision or scipy.

Completed CLI workers use `orchestration/checkpoint_lifecycle.py` after successful numerical execution. The lifecycle helper and maintenance CLI are outside numerical source hashing; no checkpoint schema changes. See RUNBOOK for lock, verification and explicit retirement commands.
