# Current state and continuation handoff

As of 2026-12-21. This is the single current-status page.

## Active objective

The user has authorized an **additive wireless PVI allocation study**. The new
`src/bayesfl/stage41_wireless/` module compares EQ-KL, JOINT-KL, EQ-DN2 and JOINT-DN2
with the unchanged P01 learner. See [wireless PVI implementation/runbook](wireless/PVI_JOINT_ALLOCATION.md).
Code, CPU/synthetic verification and operational tools are delivered; **real CUDA
smoke, same-state probes, the R20 pilot and R200 learning results remain unperformed**
in this delivery. R200 execution is guarded by explicit reviewed readiness evidence.

The completed CIFAR dense/fixed-retention benchmarks remain frozen. No FOLA tuning,
P01 retuning, equal-cumulative-byte extension or MNIST experiment is authorized by this
implementation. The earlier 2026-12-12 scope (freeze CIFAR and pursue dense MNIST next)
is superseded only by this specific wireless study. MNIST remains unimplemented and
its profile has not been selected. Historical results and archives remain unchanged.

Work in `~/DungNDH/micl/bayesfl`, `conda activate dungndh`, `export PYTHONPATH="$PWD/src"`.
Read [WORKFLOW](WORKFLOW.md). Preserve the main workspace; no alternative development tree.

## Completed references

- [Dense benchmark](PVI/BENCHMARK.md): 16 runs; P01 R200/H200 is the primary dense CIFAR
  profile, F02 R400/H400 its FedAvg comparator. Four-seed MC-32/deterministic endpoints
  58.50 ± 1.00% vs 47.14 ± 0.48%, paired gain 11.37 pp at 43.4758944 GB core payload.
  Preserve the older R150/R300 profiles as historical secondary references.
- [Bounded R200 inspection](PVI/INSPECTION_R200.md): FOLA alpha=.1 mean accuracy
  52.71%, versus PVI 59.17% (seed 0); both methods performed poorly on the repaired
  alpha=.01 partition. This was not a FOLA tuning study.
- [Sparse benchmark](PVI/SPARSE_BENCHMARK.md): GPU smoke passed; all 22 unique R200/H200
  sparse runs complete. Full seed-0 sweep at keep=.75/.5/.25/.1/.05. Four seeds at
  keep=.25 and .1 for both random and KL. KL wins all eight matched multiseed pairs.
  KL .25: 57.13 ± 1.01%, 72.71% core saving; KL .1: 54.50 ± 1.19%, 87.56% core saving.
  Paired KL-minus-random gains +10.25 ± .26 pp and +14.20 ± .70 pp, respectively.
  These compare at **fixed rounds**, not a common dense cumulative communication budget.
  Only .25 and .1 have four sparse seeds. Other ratios remain seed-0 evidence.

Both dense and sparse capsules contain compact plot-ready evidence and exact source/config
identities. Use their analysis scripts; no rerunning is needed for tables/plots. The
original raw logs/checkpoints/exports remain local. See [RUNBOOK](RUNBOOK.md) and
[RESULTS_AND_GIT](RESULTS_AND_GIT.md).

## Implementations remain separate

`src/bayesfl/stage41/` is frozen dense PVI-VI and matched FedAvg.
`src/bayesfl/stage41_sparse/` is the additive sparse accepted-site protocol, documented
in [SPARSE_FEDKLS](PVI/SPARSE_FEDKLS.md). The new wireless module reuses their trainer, codec and commit kernel without changing
those algorithms. `stage41_inspection/` and legacy `pvifl`, FOLA and
wireless code remain historical references. Do not use legacy PVIFL's failed MNIST
settings as the default for the new MNIST development.

## Remaining limitations

- One fixed CIFAR data partition, test-informed configuration selection and limited
  baseline tuning. Four training seeds are not independent partitions.
- Sparse uncertainty growth is suppressed at high sparsity; good accuracy and local
  retained KL do not prove closeness to the dense global posterior.
- No joint multi-client KL optimality theorem or equal-budget extended sparse study.
- No full original Stage 41 R600 reproduction or independent companion JSON check.
- Logical modeled bytes, not physical traffic; optimizer steps are not FLOPs.
- Full checkpoint reevaluation and GPU dense-equivalence proof not performed.
- Wireless PVI code is now additive and CPU-tested; no real wireless PVI learning result exists yet.
- MNIST Stage 41 is not implemented; no selected MNIST configuration.

## Preserve and hand off

The repository is the continuation reference. Read this page, WORKFLOW and the owning
PVI guides in a new chat. The current docs update reopens the actual sparse exports,
verifies original records and creates a compact benchmark; it is not a new training run.
Upload **one complete combined result ZIP per study** for normal review. Individual
exports are only needed if the bundle is missing required evidence or a job fails.
Maintain exact old paths, original evidence and existing .gitignore policy.
