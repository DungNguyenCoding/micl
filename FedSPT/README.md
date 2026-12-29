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

Real CIFAR-10 smoke, restart, diagnostic sequence and R50 centered-prior pilot are reviewed. Official Items 1–3 and Item 4 seed0 R200 are complete. Item 5 is next; use the frozen centered profile, not historical templates. [Current state](docs/CURRENT_STATE.md) and [results](docs/RESULTS.md) explain the evidence and limitations. Version 0.1.2 adds operational checkpoint lifecycle maintenance; numerical source identity remains unchanged from 0.1.1. See [runbook](docs/RUNBOOK.md) for retention and actual commands, [validation](docs/VALIDATION.md) for checks, [profiles](docs/SIMULATION_SPECIFICATION.md) and [provenance](PROVENANCE.md).
