# Frozen CIFAR-10 PVI-FedKLS benchmark — fixed rounds

Updated and frozen: 2026-12-12. **CIFAR-10 development is complete for the current scope.**
This record covers all 22 unique completed sparse runs and reuses the four dense P01
R200/H200 seeds in the [dense benchmark](BENCHMARK.md). No new training is required.
The full seed-0 sparsity sweep and the four-seed subsets are separate evidence levels.
Do not present the single-seed ratios as four-seed results.

## 1. Locked simulation setting

CIFAR-10; 10,000 class-balanced training images, official 10,000 test images; fixed
subset/partition seed 0, Dirichlet alpha=.1, 100 clients, all participating. ResNet-20
with deterministic BatchNorm, D=269,034 Gaussian coordinates; E2/B32; 704 local optimizer
steps per round. All new and reused runs train 200 rounds with H200 cosine horizon.
The P01 profile uses mean LR .08, rho LR .001, beta .1, damping .03, prior sigma .05,
initial sigma .01, momentum .9, floor fraction .01, no augmentation, weight decay 0,
one Flipout sample for training, MC-8 monitoring, MC-32 final prediction. The sparse
runner uses the unchanged dense local trainer. See [METHOD](METHOD.md) and
[SPARSE_FEDKLS](SPARSE_FEDKLS.md).

Partition SHA-256: `a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904`.
The original companion partition JSON is not independently verified; the exact reconstructed
partition and data/test hashes match the frozen dense reference.

## 2. Complete seed-0 retention sweep

All endpoints are MC-32 test accuracy (%). Gains/losses are percentage points (pp).

| Keep | Sparsity | Random | KL-guided | KL − random | KL − dense | Core GB | Core saving |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 0% | 59.52 | 59.52 | — | — | 43.476 | — |
| 75% | 25% | 57.05 | **59.81** | +2.76 | +0.29 | 33.387 | 23.21% |
| 50% | 50% | 53.35 | **59.12** | +5.77 | -0.40 | 22.626 | 47.96% |
| 25% | 75% | 47.76 | **58.37** | +10.61 | -1.15 | 11.864 | 72.71% |
| 10% | 90% | 41.22 | **56.02** | +14.80 | -3.50 | 5.408 | 87.56% |
| 5% | 95% | 37.29 | **53.01** | +15.72 | -6.51 | 3.255 | 92.51% |

KL wins at every tested retention. The slight seed-0 increase at keep=.75 does not establish
a general benefit from sparsity. Full retention is one shared dense endpoint, not two runs.

## 3. Four-seed verification (seeds 0–3)

Only keep=.25 and .1 have four seeds for both sparse selectors; no additional dense runs.
All table uncertainties are **sample standard deviations** (ddof=1), not confidence intervals.

| Method | Keep | Final MC-32 accuracy (%) | Mean-network accuracy (%) | NLL | ECE (%) | Core GB | Total modeled GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense PVI | 100% | 58.50 ± 1.00 | 58.25 ± 0.94 | 1.208 ± 0.021 | 12.54 ± 0.37 | 43.476 | 43.698 |
| Random PVI | 25% | 46.88 ± 0.76 | 46.38 ± 0.89 | 1.541 ± 0.013 | 14.41 ± 0.68 | 11.864 | 12.087 |
| PVI-FedKLS | 25% | 57.13 ± 1.01 | 56.91 ± 1.02 | 1.232 ± 0.020 | 11.46 ± 0.59 | 11.864 | 12.087 |
| Random PVI | 10% | 40.30 ± 0.75 | 39.73 ± 1.12 | 1.707 ± 0.013 | 13.49 ± 0.71 | 5.408 | 5.630 |
| PVI-FedKLS | 10% | 54.50 ± 1.19 | 54.25 ± 1.58 | 1.292 ± 0.030 | 11.12 ± 0.48 | 5.408 | 5.630 |

| Seed | Dense | Random 25% | KL 25% | KL−random | Random 10% | KL 10% | KL−random |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 59.52 | 47.76 | 58.37 | +10.61 | 41.22 | 56.02 | +14.80 |
| 1 | 59.18 | 47.23 | 57.49 | +10.26 | 39.56 | 54.27 | +14.71 |
| 2 | 57.79 | 46.04 | 56.08 | +10.04 | 40.59 | 54.59 | +14.00 |
| 3 | 57.51 | 46.49 | 56.58 | +10.09 | 39.84 | 53.14 | +13.30 |

| Paired comparison | Keep 25% | Keep 10% |
|---|---:|---:|
| KL − random (pp) | +10.25 ± 0.26 | +14.20 ± 0.70 |
| KL − dense (pp) | -1.37 ± 0.39 | -4.00 ± 0.79 |

KL wins all eight paired comparisons. Keep=.25 preserves accuracy within 1.37 pp on average
of dense PVI and saves 72.71% of its core payload; keep=.1 loses 4.00 pp on average and
saves 87.56%. Treat the two ratios as useful communication/accuracy trade-offs, not universal
optimal keep ratios. The seeds share one data partition.

## 4. Selection and posterior diagnostics

Retained KL is the arithmetic mean of recorded per-round retained score fractions (then
averaged over the indicated training seeds). It measures candidate KL score retention before
joint commit, not the exact divergence of the aggregated global posterior. The sigma statistic
is the final median standard deviation over the Gaussian coordinates, averaged over runs.

| Method | Keep | Retained KL (%) | Final median sigma |
|---|---:|---:|---:|
| Dense PVI | 100% | — | 0.014933 |
| Random PVI | 25% | 25.01 ± 0.04 | 0.011322 |
| PVI-FedKLS | 25% | 92.56 ± 0.31 | 0.010821 |
| Random PVI | 10% | 10.01 ± 0.04 | 0.010538 |
| PVI-FedKLS | 10% | 79.08 ± 0.44 | 0.010164 |

The full seed-0 KL retained score fractions at keep=.75/.5/.25/.1/.05 are 99.84%/98.44%/92.29%/78.67%/66.78%.
At aggressive sparsity the median sigma stays near its initialization, so posterior
uncertainty growth is not preserved as well as accuracy. Mid-training oscillation remains.
Neither high retained scores nor favorable calibration alone prove a faithful global posterior.

## 5. Exact scope of the communication comparison

All sparse and dense PVI runs here have R200/H200 and identical local work. The KL and random
methods at each fixed retention have the **same core payload and the same number of rounds**.
Different retention ratios and the dense PVI reference have different cumulative payloads.
The current comparison answers accuracy preservation and selector effectiveness at fixed rounds.
It is **not** a sparse-vs-dense equal-cumulative-payload experiment. No extra sparse rounds
or adjusted LR horizons have been run to exhaust the dense 43.4758944 GB budget. The user
explicitly accepts fixed-round evidence for now. Do not launch budget-matched studies by default.
Core includes fp32 Gaussian/site pairs and sparse selection bitmaps; BN and synchronization
overhead are additional and recorded in total modeled bytes. Logical simulated multicast is
counted once on downlink. No measured physical network traffic or equal FLOP claim.

The earlier dense FedAvg R400/H400 comparator remains 47.14 ± 0.48% at 43.476 GB
([dense benchmark](BENCHMARK.md)). Comparisons to sparse endpoints are different-budget
comparisons. The bounded FOLA/alpha=.01 study remains historical
([inspection](INSPECTION_R200.md)); no further FOLA work is planned.

## 6. Portable evidence and verification

The owning capsule is `reports/benchmarks/stage41_sparse_r200_v1/`. Its manifest records
every selected export's original filename and SHA-256, the three parent bundles, exact
settings/partition/layout/source snapshots, 22 sparse endpoint/global/round ledgers,
and the immutable dense capsule manifest. It reuses the four P01 runs in the existing
`stage41_dense_v1` capsule rather than copying them. All metrics are preserved as original
bytes; source files are mapped to their original names. The previous dense capsule is unchanged.

| Combined original archive | Verified new runs | SHA-256 |
|---|---:|---|
| `PVI_FedKLS_R200_20261210_193212_316565.zip` | 4 | `35b3675c94fdfce562b340c315528b9e69c87c7f525b5f5d214bfe351975e81a` |
| `PVI_FedKLS_R200_20261211_052224_791723.zip` | 6 | `bf0e974913a11f4eb237315f2e0cbb307b7f8eaa86d15a28608978571197beb9` |
| `PVI_FedKLS_R200_multiseed_20261212_063210_010688.zip` | 12 | `b3f1b11b83003b794247285ec3775010f571b1f0f487d2731a3d9796401f1cce` |

During the December 12 documentation consolidation, the original three bundles were
reopened, ZIP CRCs and controller export hashes checked, and the available individual
ZIPs compared to bundled bytes. Four repeated seed-0 references were deduplicated by hash.
All 22 sparse runs had COMPLETE real-data R200 status, exact frozen dense settings (except
seed, selector and keep ratio), matching data/test/partition/layout and source hashes,
and 100 uploads plus one multicast downlink each round. All 440,000 original sparse client
records were checked for full unique round/client rosters, local sample counts and steps,
persistent Adam counts, reset SGD momentum, selected coordinate counts, finite values and
cavity floor coordinates. Every recorded sparse round had 704 steps, correct cumulative
payload, zero joint precision rejections and zero cavity floor activations. The compact
capsule retains round/global/endpoint evidence; raw client records and full exports remain
on the server, not in Git. The manifest records their hashes and the consolidation audit.
Later capsule verification does not re-audit omitted client rows.

```bash
python -B scripts/analysis/stage41_sparse_benchmark.py verify
python -B scripts/analysis/stage41_sparse_benchmark.py summary
python -B scripts/analysis/stage41_sparse_benchmark.py plot --formats png
```

Run from the main workspace. Summary outputs go to `reports/stage41/sparse_r200_summary/`;
figures to `plots/stage41/sparse_r200_summary/`. No CUDA or data needed. Plotting requires
Matplotlib. The seed-0 sweep figure and four-seed endpoint/trajectory figures remain separate;
trajectories use MC-8, final endpoints MC-32. Single-seed SD is blank, not zero.
Full checkpoints and optimizer state are absent: this is for analysis/plot reproduction,
not independent model evaluation or training resume.

## 7. Boundaries and next topic

Frozen findings apply to the fixed partition, selected hyperparameters, this implementation
and the recorded seed range. Test-informed selection, no independent partition sweep,
limited baseline tuning and lack of full R600 reproduction remain disclosed. The sparse
score's individual-client top-m property is not joint multi-client optimality. The current
CIFAR-10 scope is complete. Next requested research direction is dense PVI on MNIST
using the successful Stage 41 mechanisms as a starting point. Architecture, subset/partition
and training settings for MNIST are not yet selected or implemented. Establish a successful
dense MNIST reference before introducing sparsity. No CIFAR-10 extension, FOLA work,
or new queue is authorized by this document.
