# BayesFL / FedKLS research workspace

**Start here:** [current state](docs/CURRENT_STATE.md) · [AI–user workflow](docs/WORKFLOW.md) ·
[documentation map](docs/README.md)

Current research focuses on **Stage 41 PVI-VI and matched FedAvg**, not further FOLA tuning.
Completed FedKLS, wireless and legacy-PVIFL investigations are preserved as references.
The repository has two independent training entry points; do not interchange their method names.

| Pipeline | Entry point | Role |
|---|---|---|
| Stage 41 | `python -m bayesfl.stage41.runner` | PVI `pvi_vi` and matched ResNet-20 `fedavg`; logical multicast |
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

## Read or replot the completed PVI benchmark — no training

```bash
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_benchmark.py summary
python -B scripts/analysis/stage41_benchmark.py plot
```

The delivered compact evidence contains all 16 selected runs, exact settings, final metrics,
round trajectories, one shared partition record and their six-file source snapshot.
No CUDA, dataset or checkpoint is needed to summarize it; plotting needs NumPy/Matplotlib.
It is not a training-resume backup.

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
