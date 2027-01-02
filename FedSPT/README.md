# FedSPT

A standalone, proposal-oriented simulator for **selective posterior transmission in wireless Bayesian federated learning**. It reuses the tested neural-network and local-optimizer ideas of the PVI-based FedKLS implementation, without depending on that repository.

The manuscript pathway is PVI → Fisher-norm coordinate selection → compact interpolated score reports → fixed-total-power wireless allocation → masked, damped site updates. CIFAR-10 is the primary dataset; MNIST and extensible dataset/model registries are included.

## Repository map

```text
FedSPT/
├── src/fedspt/        # Learning, selection, reporting, radio, allocation, evaluation
├── scripts/          # User-facing commands; configurations in scripts/configs/
├── tests/            # Mathematics, protocol, resume, scheduler and Git tests
├── docs/             # Authoritative technical reference and conversation handoff
├── data/             # Local datasets; not committed
├── outputs/          # Configurations, numerical metrics and local checkpoints
├── logs/             # Controller, component and individual attempt logs
├── plots/            # Reproducible PNG/PDF/CSV figures; not committed
└── reports/          # Summaries, paired comparisons and review archives
```

## Start here

Read [current state](docs/CURRENT_STATE.md), [working agreement](docs/WORKFLOW.md), and the [execution runbook](docs/RUNBOOK.md) before launching a new study. The [documentation index](docs/README.md) identifies the authoritative document for each topic.

From the repository root, using an environment that already has compatible PyTorch/torchvision:

```bash
python -m pip install -e . --no-deps
python -B -m pytest -q
python -B scripts/maintenance/check_documentation.py
python -B scripts/experiments/queue.py \
  --config scripts/configs/studies/debug_synthetic.yaml \
  --study debug_cpu_smoke --gpus cpu
# The previous command previews. Add --launch to execute synthetic checks.
```

Dependencies are listed in `requirements.txt`. Do not blindly reinstall or upgrade a working CUDA/PyTorch environment. Plotting-only machines need `requirements-analysis.txt`, not PyTorch.

## Results and conventions

A study named `full_convergence_cifar10` writes, for example:

```text
outputs/full_convergence_cifar10/baseline/fedspt/seed_000/
logs/full_convergence_cifar10/baseline/fedspt/seed_000.log
reports/full_convergence_cifar10/
plots/convergence/full_convergence_cifar10/
```

`debug_` means temporary verification/tuning; `full_` means official research evidence, not necessarily an already completed benchmark. Only eligible `full_` results of at most **50,000,000 bytes each** may be committed. Checkpoints, downloaded data, temporary artifacts and generated plots remain local. See [Git policy](docs/GIT_GUIDELINES.md).


## Validation status

Original-profile CIFAR-10 Items 1–5 and 6(a), seed0 R200, are complete. Dense PVI tuning and strict P01-style Candidate L wireless confirmation at 1/8 MHz, including held-out evaluation, are complete as diagnostics. Candidate L is provisionally selected; official improved-profile simulations and Item 6(b) are on hold until the mathematical, baseline and reporting gates are reviewed. See [current state](docs/CURRENT_STATE.md), [results](docs/RESULTS.md), [mathematical review](docs/MATHEMATICAL_REVIEW_20270102.md) and [runbook](docs/RUNBOOK.md). Numerical release 0.1.2 remains unchanged; documentation milestone 2027-01-02. Historical setup commands are not next actions.
