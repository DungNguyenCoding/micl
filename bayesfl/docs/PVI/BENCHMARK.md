# Frozen dense Stage 41 benchmark

Status: initial dense tuning completed; 16 selected runs across training seeds0–3.
Recomputed from uploaded result exports on 2026-12-09, not copied from a plot or inferred from
filenames. [Machine manifest and archive identities](../../reports/benchmarks/stage41_dense_v1/manifest.json).
[Reference report](reference/STAGE41_REFERENCE.txt) remains a separate external target.

## Shared setting

CIFAR-10, 10,000 balanced training and10,000 test images; no augmentation; 100 fully participating
clients; fixed Dirichlet alpha0.1/partition seed0; ResNet-20; E2/B32; initial mean LR0.08;
momentum0.9; minimum LR fraction0.01; logical multicast downlink. The PVI model has269,034
Gaussian coordinates and deterministic BN. Each round has704 local optimizer steps.

## Locked profiles

| ID | Method | R/H | rho LR | Weight decay | Core byte cap |
|---|---|---:|---:|---:|---:|
| P04 | pvi_vi | 150/150 | 0.0015 | 0 | 32,606,920,800 |
| F04 | fedavg | 300/300 | irrelevant | 0.0005 | 32,606,920,800 |
| P01 | pvi_vi | 200/200 | 0.001 | 0 | 43,475,894,400 |
| F02 | fedavg | 400/400 | irrelevant | 0.0005 | 43,475,894,400 |

PVI: beta0.1, damping0.03, prior sigma0.05, initial sigma0.01.
PVI mean SGD momentum resets each round; per-client rho Adam moments persist.
Use [frozen_profiles.json](../../scripts/configs/stage41/frozen_profiles.json), not an earlier
README's initial no-weight-decay FedAvg smoke configuration.

## Exact selected outcomes

Final accuracy (%); PVI is MC-32, FedAvg deterministic. Means and sample SD use four seeds.

| Seed | P04 PVI R150 | F04 FedAvg R300 | P01 PVI R200 | F02 FedAvg R400 |
|---:|---:|---:|---:|---:|
| 0 | 57.90 | 47.48 | 59.52 | 47.73 |
| 1 | 57.00 | 45.32 | 59.18 | 46.69 |
| 2 | 56.03 | 46.86 | 57.79 | 46.82 |
| 3 | 55.30 | 47.49 | 57.51 | 47.30 |
| Mean | 56.56 | 46.79 | 58.50 | 47.14 |
| Sample SD | 1.13 | 1.02 | 1.00 | 0.48 |

Compute differences from full-precision raw values, not independently rounded means.
Paired gains average9.7700pp (R150 budget) and11.3650pp (R200 budget).
All eight selected paired gains are positive. This supports the tested implementation/setting,
not universal Bayesian superiority or an optimally tuned FedAvg guarantee.

| Final predictive metric, four-seed mean | PVI R150 | FedAvg R300 | PVI R200 | FedAvg R400 |
|---|---:|---:|---:|---:|
| NLL | 1.269 | 1.941 | 1.208 | 2.016 |
| ECE (%) | 13.86 | 23.58 | 12.54 | 24.91 |

The portable summarizer computes full-precision values and sample SD from raw JSON.
It does not use rounded cells in this page as inputs.

## Communication interpretation

The exact2× relation concerns **core model parameters** only. PVI R150 and FedAvg R300
use the same32.6069208GB; PVI R200 and FedAvg R400 use43.4758944GB (decimal GB).

Including BN floats:
- PVI R150:32.773692GB; FedAvg R300:32.9404632GB.
- PVI R200:43.698256GB; FedAvg R400:43.9206176GB.

Recorded modeled totals add protocol control. For the selected no-rejection runs the last
complete FedAvg round within the PVI BN/control-inclusive budget is R298 or R397.
Those exact accuracies were **not evaluated** in the supplied trajectories; do not invent
them. R290/R390 are available under-budget observations. Do not relabel R300/R400 as equal
total-payload comparisons.

PVI performs half as many local optimizer steps at these core budgets, but its step involves
Flipout, uncertainty optimization and persistent state. No half-FLOPs/time/energy claim follows.

## Trajectories and plotting

Use MC-8 for the training curves; final MC-32 endpoints are distinct markers/data.
Never splice a different prediction mode into a curve without a label.
Across-seed error bars are sample SD, not confidence intervals. The reference plotter does not
smooth raw trajectories or extrapolate to unrecorded rounds.

```bash
python -B scripts/analysis/stage41_benchmark.py verify
python -B scripts/analysis/stage41_benchmark.py summary
python -B scripts/analysis/stage41_benchmark.py plot
```

The script uses only the curated metric capsule. It does not train, load weights or modify raw
metrics. New outputs go to `reports/stage41/dense_summary/` and `plots/stage41/dense_summary/`.
The source configuration remains fixed while using a different computer/path.

## Provenance and limitations

The delivery checked420,000 client-fit rows in original archives; the compact collection
excludes those large diagnostics. It retains source bytes and recorded hashes, final/endpoint/
round/global metrics, configs, status and one shared full partition JSON.
The validator can repeat checks on what is included, not recreate omitted client records.

All16 runs share the saved source snapshot, data/test hashes and partition.
The original companion partition JSON and reference code were not independently supplied.
The raw model/optimizer checkpoints are not in this portable collection.

Training-seed robustness is measured, partition robustness is not. Hyperparameters were
chosen using test performance; the historical train/test protocol is intentionally preserved.
The reference's63.51% MC-32 result is atR600/H500, whereas these are adapted short-horizon
runs. No newR600, FOLA, sparse PVI or physical wireless result is asserted.
