# Repository map and boundaries

The Git root may be `~/DungNDH/micl`, one level above this project. Paths below are relative to
`bayesfl/`. Other research repositories/directories under `micl/` are outside this refactor.

```text
bayesfl/
  .gitignore
  README.md
  requirements.txt
  packaging/pyproject.toml
  src/bayesfl/
    main.py, client.py, server.py, config.py, evaluation.py
    training/, posterior/, models/, data/
    wireless/
    stage41/
    stage41_inspection/        # bounded historical FOLA/heterogeneity inspection
    stage41_sparse/            # frozen additive CIFAR sparse PVI
    stage41_wireless/          # new fixed-menu KL/DN2 digital wireless PVI
  scripts/
    configs/stage41/
    experiments/stage41_wireless_queue.py
    analysis/stage41_wireless_study.py
    experiments/stage41_queue.py
    experiments/stage41_sparse_queue.py
    experiments/stage41_sparse_remaining_queue.py
    experiments/stage41_sparse_multiseed_queue.py
    analysis/stage41_benchmark.py
    analysis/stage41_sparse_benchmark.py
    maintenance/
    ... existing historical plotters, queues and generators ...
  tests/pytest.ini
  docs/                         # active topic guides, plus indexed reference assets
  data/                         # local datasets; not committed
  outputs/
    stage41/<study>/<run>/       # real metrics + local checkpoints
    run_.../                    # preserved historical runs
    partitions/                 # exact partition metadata; selected small arrays
  logs/stage41/<study>/          # controller and run logs, PIDs, exit markers
  reports/
    stage41/<study>/             # generated summaries and review ZIPs
    benchmarks/stage41_dense_v1/ # frozen dense evidence
    benchmarks/stage41_sparse_r200_v1/ # frozen sparse evidence
  plots/stage41/<benchmark>/     # reproducible generated figures, ignored
  plots/publication/            # deliberate small publication selections
  validation/                   # existing historical validation evidence
```

`stage41_v1` in an existing path is a historical namespace, not a stale run that should be moved.
New queues use `stage41` for the topic folder; exact old paths remain valid.

## Implementations are intentionally separate

`python -m bayesfl.main` dispatches legacy FedAvg/BBB/FOLA/`pvifl`, including the opt-in wireless
routes. `python -m bayesfl.stage41.runner train --method pvi_vi` dispatches Stage 41.
Its `--method fedavg` is the matched ResNet-20 baseline, not the old BasicCNN result.

The separate sparse entry point is `python -m bayesfl.stage41_sparse.runner`. It calls the
unchanged dense local trainer. See [SPARSE_FEDKLS](PVI/SPARSE_FEDKLS.md). The bounded R200 inspection add-on and its historical source/results remain untouched.
The new `python -m bayesfl.stage41_wireless.runner` is a separate entry point for
wireless PVI. See [its guide](wireless/PVI_JOINT_ALLOCATION.md). The next MNIST
implementation still needs its own setting/entry point; none is delivered here.

Stage 41 files:
- `model.py`: ResNet-20, Gaussian layers, Flipout and BN split.
- `data.py`: CIFAR subset, fixed partition, normalization and fingerprints.
- `protocol.py`: sites, multicast packets, commit masks and byte accounting.
- `train.py`: client updates, optimizers, persistent uncertainty state.
- `runner.py`: CLI, checkpoints/RNG state, evaluation and compact exports.

## Why package and test metadata moved

The requested root has only three ordinary files. `pyproject.toml` was not disposable:
it defined the editable package, entry points, dependencies and pytest configuration.
Its replacement in `packaging/` retains the project/dependency declarations, changes source
discovery to `../src`, and uses an inline readme. This is a source-tree **editable** packaging
entry; standalone source-distribution/wheel publication is not promised.

Use `PYTHONPATH="$PWD/src"` for research commands, or optional
`python -m pip install --no-deps -e ./packaging`. Do not install into a different environment
by accident. `tests/pytest.ini` is passed explicitly to pytest. A narrow legacy root-discovery
patch recognizes `packaging/pyproject.toml`, including when commands run outside the project.

## Compatibility kept deliberately

`docs/EXPERIMENT_REGISTRY.json` is the unchanged legacy registry read by wireless study
generators and checks. `docs/tools/export_handoff.py` keeps its legacy API.
These small compatibility assets avoid editing historical experiments to fit a documentation
layout. Their scope is labeled and they do not replace the Stage 41 benchmark manifest.

No existing `outputs/`, `reports/`, `plots/`, `validation/`, or source-history archive is moved
by the documentation installer. The prior documentation and root records are backed up outside
the Git repository before replacement.
