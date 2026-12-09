# Legacy PVIFL and diagnostic history

Historical, not the active Stage 41 runbook. Preserve these experiments; do not replace their
configs or rewrite their results as though they used the new implementation.

## Distinguish method names

The earlier `method: pvifl` ran through `bayesfl.main` and Flower/Ray. It maintains Gaussian
likelihood sites, sends client-specific cavities, optimizes means and log standard deviations
with Adam or SGD, and uses synchronous damped natural-parameter updates.
`pvi_vi` runs through `bayesfl.stage41.runner` and introduces a different model, Flipout,
two optimizer/state rules, mean proximal step, weighted initial sites and logical multicast.

The legacy implementation notes are byte-preserved as
`docs/PVIFL_IMPLEMENTATION.md` inside the [old archive](../archive/README.md).
Do not change that historical file to pretend it specified Stage 41.

## Investigation progression

The earlier MNIST s10/CIFAR alpha0.01/fraction0.5 studies showed poor learning after prior,
LR and optimizer screening and R150 training. Initialization×E5/E10 and centralized-VI controls
were then used to separate local optimization from factor aggregation. Subsequent diagnostic
queues investigated prior/initial-variance separation, mean/rho rates, damping, shared global VI,
natural-gradient sites, and paper-style MLP settings.

These are distinct implementations/controls, not interchangeable PVI accuracy results.
In particular, distributed global VI is not automatically a production PVI factor algorithm;
the natural-gradient prototypes used extra properness/trust-region rules.

Historical scripts to preserve:
`pvifl_tuning_once.py`, `pvifl_sgd_compare_once.py`, `pvifl_central_vi_diag.py`,
`pvifl_learning_diag_queue.py`, `pvifl_diag_v2.py`, `pvifl_factor_diag_v3.py`,
`pvifl_paper_repro.py`. Their existing configs, source snapshots and output paths remain unchanged.
Old script installers based on exact source fragments must not be rerun blindly on a newer tree.

## What the evidence did and did not establish

Observed poor accuracy and initialization-dominated precision motivated changes. Those experiments
did not prove PVI inherently fails under non-IID data, or that FOLA is globally superior.
The paper-style full-MNIST central control also failed in its then-used variational setup, so
extreme partitioning alone could not explain that failure.

The later Stage 41 report supplied a substantially different concrete implementation recipe.
Good short-horizon Stage 41 learning is evidence for that combined recipe. It is not a controlled
causal proof that any one difference—Flipout, proximal means, BN, persistent Adam, data split or
architecture—alone fixes all earlier failures.

Do not repeat historical numerical claims without selecting their exact export and evaluation
mode. The current frozen table includes only the16 Stage41 benchmark runs. Earlier queues
remain in server reports and uploaded archives, not fabricated as entries in that table.

## Operational traps already encountered

Wrong editable import path caused `Unsupported method: pvifl`; use explicit project PYTHONPATH.
Long `RAY_TMPDIR` paths caused Unix socket startup failure; use short unique temporary paths
for legacy Ray jobs. A missing standalone log can fail a result validator even when training
metrics show completion; preserve diagnostics and resolve the validator, not automatically retrain.
A compact export without factors/optimizer/RNG state is not a resume backup.
