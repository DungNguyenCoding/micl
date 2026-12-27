# BayesFL / FedKLS research workspace

**Start here:** [current state](docs/CURRENT_STATE.md) · [AI–user workflow](docs/WORKFLOW.md) ·
[documentation map](docs/README.md)

**Current direction: additive wireless PVI allocation, KL versus canonical DN2.**
The frozen P01 learner and completed CIFAR-10 dense/fixed-retention benchmarks remain
unchanged. The new module is delivered with CPU/synthetic verification; real CUDA
smoke/probes and the R20 pilot are the next execution gates. R200 is gated by explicit
reviewed evidence. Dense MNIST PVI is deferred and remains unimplemented.
Historical FOLA/wireless and legacy-PVIFL investigations remain separate references.

| Pipeline | Entry point | Role |
|---|---|---|
| Stage 41 | `python -m bayesfl.stage41.runner` | PVI `pvi_vi` and matched ResNet-20 `fedavg`; logical multicast |
| PVI-FedKLS | `python -m bayesfl.stage41_sparse.runner` | Sparse accepted-site extension; [design and runbook](docs/PVI/SPARSE_FEDKLS.md) |
| Wireless PVI | `python -m bayesfl.stage41_wireless.runner` | New digital fixed-menu KL/DN2 allocation; [method and operations](docs/wireless/PVI_JOINT_ALLOCATION.md) |
| Legacy / wireless | `python -m bayesfl.main` | Historical FedAvg, BBB, FOLA, legacy `pvifl`; opt-in wireless |

## Everyday setup

From this directory, in the existing CUDA environment:

```bash
conda activate dungndh
export PYTHONPATH="$PWD/src"
python -B -c "import bayesfl; print(bayesfl.__file__)"
python -B -m pytest -c tests/pytest.ini tests/test_stage41_v1.py
```

Do not replace a working CUDA PyTorch installation with a generic CPU installation.
`requirements.txt` is preserved; optional editable installation now uses
`python -m pip install --no-deps -e ./packaging`, not `pip install -e .`.
See [environment and installation details](docs/RUNBOOK.md).

## Where to work

- Runtime source, scripts and tests stay in `src/`, `scripts/`, `tests/`.
- Queue logs and PIDs: `logs/stage41/<study>/`.
- Training metrics and checkpoints: `outputs/stage41/<study>/<run>/`.
- Summaries and review exports: `reports/stage41/<study>/`.
- Frozen, portable benchmark evidence: `reports/benchmarks/`.
- Regenerated figures: `plots/stage41/<benchmark>/`.

Old `stage41_v1` paths are historical, valid paths. **Do not rename completed run directories.**

## Read or replot the completed CIFAR PVI benchmarks — no training

```bash
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_benchmark.py summary
python -B scripts/analysis/stage41_benchmark.py plot
python -B scripts/analysis/stage41_sparse_benchmark.py verify
python -B scripts/analysis/stage41_sparse_benchmark.py summary
python -B scripts/analysis/stage41_sparse_benchmark.py plot
```

See the [dense benchmark](docs/PVI/BENCHMARK.md) (16 runs) and
[sparse benchmark](docs/PVI/SPARSE_BENCHMARK.md) (22 sparse runs plus four reused dense
references). Exact source/config hashes, metrics and communication ledgers are preserved.
No CUDA, dataset or checkpoint is needed to summarize them; plotting needs NumPy/Matplotlib.
These are not training-resume backups.

## Documentation and repository maintenance

Read [results and Git policy](docs/RESULTS_AND_GIT.md) before staging files.
`.gitignore` preserves small plot-ready evidence but does not impose a byte limit or repair
already committed history. Use the provided index/history audit before committing or pushing.

```bash
python -B scripts/maintenance/check_documentation.py
python -B scripts/maintenance/check_git_payload.py --staged
```

The only ordinary files at the project root are `.gitignore`, `README.md`, `requirements.txt`.
Package metadata lives in `packaging/`; pytest configuration lives in `tests/`.
Historical document paths and bytes are preserved in an [indexed archive](docs/archive/README.md).
