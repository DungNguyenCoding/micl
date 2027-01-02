# Results status

Reviewed real CIFAR-10 debug studies are summarized below. They are not final full_ research evidence. CPU synthetic checks validate mechanics and tooling only; their random-label accuracies must not appear as CIFAR-10/MNIST benchmark evidence.

The previous completed four-method/four-seed wireless FedKLS benchmark remains in the separate old repository. Its exact-KL/DN2,fixed-PSD,restricted-count-menu results are useful historical engineering evidence but are NOT measurements of this Fisher/interpolated/fixed-total-power implementation. The old source,output archive and figures are not copied or modified here.

Each reviewed new study should add a short entry containing study ID, profile and source identity, fixed endpoints,seeds/partition/channel settings, verified run count, actual evidence paths, numerical outcomes, interpretation and known issues. Link to reports/<study>/ numerical evidence instead of copying huge tables into multiple documents.

Template:

```
Study: full_<question>_<dataset>_<date>
Status: completed / reviewed / partly complete
Source/config/data identities: ...
Evidence: outputs/.../study_manifest.json, reports/.../
Verified runs and final endpoint: ...
Observations versus hypotheses: ...
Follow-up decisions: ...
```

## Reviewed 2026-12-28: real CIFAR-10 diagnostic sequence

Old numerical source `67fd373ef2e76ec130ba495997c063ddfeef1ac1e5b00b69abc1729246f7f4fc`, data identity `b27cec7c9c13aee6ce70c51832fd9cf27dbfaafeed7c4775159e0acc77614d2a`, training seed0; all three review archive hash manifests independently checked (166,386,275 entries). Raw output paths are the named study under outputs/, with metrics/global_metrics.csv (MC8), metrics/endpoint_metrics.csv (MC32), metrics/round_metrics.csv, compressed client records and resolved run_config.json. ZIPs are retained separately by the researcher and not bundled into this update.

- `debug_cifar10_smoke_20261228`: 2/2 real R2 runs, same-state FedSPT omission improvement. Real CUDA R1 pause/R2 completion separately logged in `debug_cifar10_restart_20261228`; recorded metric equivalence was reported in the previous review, tensor equality not independently tested.
- `debug_cifar10_pilot_r20_20261228`: 7/7 real R20 runs. Manuscript unconstrained PVI MC32 10.42%; FedSPT 10.38%; deterministic Sparse-FedAvg 31.19%. Unconstrained NELBO/example 2.303017 -> 2.384765. Full-EQ silent under the 1 MHz/20s radio regime. Wireless transmission is not the sole explanation of poor Bayesian accuracy. Previous review documented promising Fisher objective and allocation results, not predictive gains.
- `debug_cifar10_pvi_diagnosis_r20_20261228`: verified 4/4 runs, 80 rounds, 8000 client records, 56320 local steps, no rejected coordinates or cavity-floor events. Dual GPUs, all first attempts, controller runtime 19m16s. All dense transmissions, so no omitted Fisher. MC8 trajectory and MC32 final endpoint kept separate.

| Case (all PVI-unconstrained) | Initialization | beta | damping | R10 MC8 accuracy % | R20 MC32 accuracy % | R20 MC32 NLL | R20 NELBO/example |
|---|---|---:|---:|---:|---:|---:|---:|
| Original manuscript (previous pilot) | zero mean, sigma0=.05 | 1 | .01 | 10.61 | 10.42 | 2.31367 | 2.38477 |
| weaker_kl | zero mean, sigma0=.05 | .1 | .01 | 10.31 | 10.48 | 2.32301 | 2.42948 |
| p01_initialization | random means, sigma0=.01 | 1 | .01 | 23.45 | 29.60 | 1.93771 | 57.29808 |
| p01_initialization_weaker_kl | random means, sigma0=.01 | .1 | .01 | 26.53 | 30.23 | 1.87490 | 58.79387 |
| p01_reference | random means, sigma0=.01 | .1 | .03 | 32.22 | 39.55 | 1.71063 | 56.27591 |

All five still have the same zero-mean prior sigma=.05. P01-style initial q has a large analytic prior KL (581150.293 at R0), giving R0 NELBO/example 84.583703. The non-P01 initial NELBO/example is 2.303017. Better accuracy and falling NELBO within P01 runs do not mean their absolute NELBO is smaller than the original manuscript baseline; beta=.1 additionally changes the optimized objective. The initialization treatment combines mean and variance and therefore does not identify which alone is responsible. P01 reference also changes validity policy along with damping, though no recorded floor/rejection event occurred. Seed0 and R20 do not establish generalization or final convergence. Do not select P01 as manuscript profile solely by accuracy.

Historical next step (subsequently completed, see below): controlled 2x2 fixed prior center/sigma diagnosis with beta1, q0=p, zero sites, damping.01, including the original zero .05 control replay under source 0.1.1. See SIMULATION_SPECIFICATION and CURRENT_STATE. The new centered prior is permitted by the draft's fixed mean-field Gaussian prior, but learning improvement was not yet verified at this stage and absolute NELBO values across different priors are different objectives.

## Reviewed 2026-12-28/29: centered-prior and official seed-0 studies

Source `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650`. Previous reviewed controlled prior diagnostic and R50 pilot established the frozen centered-prior profile (see CURRENT_STATE). Random centered .01 prior learns while zero-centered prior stays near chance. At R0 the centered prior's KL is zero but NELBO is large due to expected training NLL; untrained BatchNorm running stats are a plausible, unisolated contributor. Deterministic BN side-state is not part of Gaussian-coordinate stationarity proof. The damping sufficient regularity remark does not prove the unknown smoothness-based theorem condition holds.

### Items 1–3: full_convergence_cifar10_seed0

Previously reviewed 7/7 R200 runs, 140000 client records. MC32 endpoints: dense PVI 38.67%, FedSPT 38.43%, EQ-Fisher 38.49%, matched Euclidean 38.52%, matched random 38.37%, Full-EQ 25.21%, Sparse-FedAvg 45.94%. FedSPT NLL 1.7752/ECE 14.20%, versus FedAvg NLL 1.7979/ECE 19.81%. FedSPT mean retention 67.26%, pooled retained Fisher 99.8844%, communication 29.8984 GB logical (31.58% below dense PVI; 12.09% below EQ-Fisher). FedSPT same-state omitted Fisher improved vs equal allocation in all 200 rounds; pooled reduction 54.23%. NELBO/example reached recorded 2.0310 at R40, rose to 2.2641 at R200; accuracy plateaus, not monotone objective convergence. No claim of superior predictive accuracy among selective Bayesian methods. See numerical records in the named study and its review ZIP.

### Item 4: full_selection_isolation_cifar10_seed0

Review archive `full_selection_isolation_cifar10_seed0_review_20261229T052129493451Z.zip`: 3377/3377 hashes match, no skipped files. Independently reran numeric verification (15/15 PASS); 3000 communication rounds, 300000 client-round records, 2,112,000 local optimizer steps; all same data hash, prior-center hash, training seed0, numerical source. Actual counts are exactly 13452/26904/67259/134517/269034 for 5/10/25/50/100%, for every client-round in respective case; equal counts, no modeled radio constraints. Zero cavity floors and rejected coordinates; aggregate Fisher bound holds in all rounds. All first attempts completed. Controller elapsed 14h06m31s. The three 100% runs' global/endpoint/round CSV non-timing fields match (excluding method ID), and their endpoint metrics match the earlier unconstrained PVI endpoint excluding timing. This is an important consistency check.

| Retention | Fisher MC32 accuracy % | Euclidean | Random | Fisher/Euclidean/random pooled retained Fisher mass % |
|---:|---:|---:|---:|---|
| 5% |37.01|36.15|33.13|88.65 / 78.93 / 5.04|
|10%|37.78|36.63|34.35|93.08 / 83.38 / 10.04|
|25%|38.35|37.56|36.22|97.75 / 90.26 / 25.00|
|50%|38.50|38.18|37.73|99.59 / 96.09 / 49.99|
|100%|38.67|38.67|38.67|100 / 100 / 100|

At 5% retention Fisher improves by .86 pp vs Euclidean and 3.88 pp vs random, only 1.66 pp below dense. At 10% the gains are 1.15/3.43 pp. First-round fixed-count comparisons use identical local proposals; at 5%, omitted score 4099.23 vs 8087.16 vs 40751.37. R200 NLL at 5% 1.78936/1.80666/1.82379; random has smaller ECE and smaller global NELBO but poorer accuracy, so not all metrics favor Fisher. Later score tails vary with training trajectory; do not claim cross-trajectory objective ordering proves a predictive-accuracy theorem. This is encouraging single-seed evidence for the selection rule in isolation, especially under aggressive compression, not a significance claim or wireless throughput comparison. At 8 MHz (Items 1–3) high retention leaves little selection-related accuracy separation. Do not change the frozen common reference based solely on favorable/unfavorable observed accuracy.

Actual checkpoint inventory sums to 21.984 GiB, including 15 earlier (R190) tensors totaling 10.992 GiB. All plots can be produced from archived metrics without tensors. Next: storage lifecycle update, then Item 5 seed0. No checkpoint tensors independently inspected from these exports.

## Research milestone 2027-01-02 — supersedes earlier next-action text

The initial profile is now historical evidence, not the selected new profile. Numerical source remains 3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650 for the following studies. R200, seed0. At this milestone archive file hashes for the six studies below were rechecked directly; predictive endpoint/validation CSVs were read. Full independent numeric verification and tensor inference were not rerun as part of this documentation update. Existing prior verification records remain historical evidence. The review ZIPs exclude tensors. No significant statistical superiority claim from one seed.


### full_score_reporting_cifar10_seed0
Archive `full_score_reporting_cifar10_seed0_review_20261229T230650038128Z.zip`: 2094/2094 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `adaptive_segments_004/fedspt` | 38.57 | 1.77283 | — |
| `adaptive_segments_008/fedspt` | 38.72 | 1.77520 | — |
| `adaptive_segments_016/fedspt` | 38.43 | 1.77525 | — |
| `adaptive_segments_032/fedspt` | 38.59 | 1.77364 | — |
| `common_segments_004/fedspt` | 38.47 | 1.77342 | — |
| `common_segments_008/fedspt` | 38.58 | 1.77480 | — |
| `common_segments_016/fedspt` | 38.63 | 1.77532 | — |
| `common_segments_032/fedspt` | 38.54 | 1.77457 | — |
| `exact_reporting/fedspt` | 38.54 | 1.77367 | — |

### full_bandwidth_sweep_cifar10_seed0
Archive `full_bandwidth_sweep_cifar10_seed0_review_20261230T190342849126Z.zip`: 4709/4709 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `bandwidth_01mhz/eq_fisher` | 37.64 | 1.78073 | — |
| `bandwidth_01mhz/fedspt` | 38.19 | 1.77030 | — |
| `bandwidth_01mhz/full_equal` | 10.00 | 18.02774 | — |
| `bandwidth_01mhz/matched_euclidean` | 37.50 | 1.78103 | — |
| `bandwidth_01mhz/matched_random` | 34.39 | 1.77411 | — |
| `bandwidth_01mhz/pvi_unconstrained` | 38.67 | 1.77220 | — |
| `bandwidth_01mhz/sparse_fedavg` | 44.78 | 1.80854 | — |
| `bandwidth_04mhz/eq_fisher` | 38.52 | 1.77572 | — |
| `bandwidth_04mhz/fedspt` | 38.39 | 1.77462 | — |
| `bandwidth_04mhz/full_equal` | 10.00 | 18.02774 | — |
| `bandwidth_04mhz/matched_euclidean` | 38.29 | 1.77657 | — |
| `bandwidth_04mhz/matched_random` | 37.62 | 1.76578 | — |
| `bandwidth_04mhz/pvi_unconstrained` | 38.67 | 1.77220 | — |
| `bandwidth_04mhz/sparse_fedavg` | 46.38 | 1.81105 | — |
| `bandwidth_32mhz/eq_fisher` | 38.54 | 1.77468 | — |
| `bandwidth_32mhz/fedspt` | 38.65 | 1.77322 | — |
| `bandwidth_32mhz/full_equal` | 38.39 | 1.77743 | — |
| `bandwidth_32mhz/matched_euclidean` | 38.75 | 1.77239 | — |
| `bandwidth_32mhz/matched_random` | 38.68 | 1.77341 | — |
| `bandwidth_32mhz/pvi_unconstrained` | 38.67 | 1.77220 | — |
| `bandwidth_32mhz/sparse_fedavg` | 46.05 | 1.79336 | — |

### debug_cifar10_pvi_hyperparameters_r200_seed0
Archive `debug_cifar10_pvi_hyperparameters_r200_seed0_review_20270101T045747738460Z.zip`: 1237/1237 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `centered_larger_damping/pvi_unconstrained` | 36.79 | 1.82618 | 36.48 |
| `centered_sigma002/pvi_unconstrained` | 37.61 | 1.78980 | 38.14 |
| `centered_sigma005/pvi_unconstrained` | 34.79 | 1.85357 | 34.04 |
| `centered_weaker_kl/pvi_unconstrained` | 47.14 | 1.55834 | 46.38 |
| `centered_weaker_kl_larger_damping/pvi_unconstrained` | 51.03 | 1.42432 | 51.82 |

### debug_cifar10_pvi_solver_r200_seed0
Archive `debug_cifar10_pvi_solver_r200_seed0_review_20270101T124229386377Z.zip`: 804/804 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `lower_mu_lr/pvi_unconstrained` | 36.09 | 1.82328 | 35.92 |
| `lower_mu_lr_more_epochs/pvi_unconstrained` | 40.23 | 1.73281 | 39.94 |
| `more_local_epochs/pvi_unconstrained` | 41.87 | 1.66835 | 40.72 |

### debug_cifar10_pvi_tempered_r200_seed0
Archive `debug_cifar10_pvi_tempered_r200_seed0_review_20270101T171249402025Z.zip`: 1022/1022 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `centered_beta005_rho001/pvi_unconstrained` | 49.44 | 1.48134 | 49.66 |
| `centered_beta005_rho003/pvi_unconstrained` | 55.75 | 1.28720 | 56.18 |
| `p01_init_strict_beta01_rho001/pvi_unconstrained` | 49.98 | 1.45892 | 49.66 |
| `p01_init_strict_beta01_rho003/pvi_unconstrained` | 59.29 | 1.18360 | 59.58 |

### debug_cifar10_pvi_wireless_confirmation_r200_seed0
Archive `debug_cifar10_pvi_wireless_confirmation_r200_seed0_review_20270102T045542233068Z.zip`: 1026/1026 hashes matched.

| Case / method | Test accuracy % | Test NLL | Held-out accuracy % |
|---|---:|---:|---:|
| `bandwidth_01mhz/eq_fisher` | 57.22 | 1.23325 | 56.96 |
| `bandwidth_01mhz/fedspt` | 57.21 | 1.22793 | 57.16 |
| `bandwidth_08mhz/eq_fisher` | 59.36 | 1.18070 | 59.86 |
| `bandwidth_08mhz/fedspt` | 58.88 | 1.18303 | 58.98 |


### Interpretation and decisions

Original Item5: adaptive minimax reporting error decreases with N and satisfies its analytical bound; common reporting nevertheless achieved lower operating-count omitted Fisher at 8 MHz. Exact reporting is not exact integer optimization. Revisit at tighter bandwidth after learning improvement. Original Item6a: 1/4/32 MHz plus compatible 8 MHz reference; Full-EQ silent at 1/4 MHz, FedSPT retained strong relative accuracy at 1 MHz, all comparisons under original profile. Item6b postponed. Preserve original archives. Historical P01 bridge `debug_cifar10_p01_bridge_r200_seed0_review_20261231T002257534332Z.zip`: 58.58% test/59.12% validation (validation recorded in hyperparameter study); original dense reference 38.67%/38.02%. Weaker KL substantially improves accuracy, damping interacts with KL, widening centered prior alone and reducing mean LR did not help, five epochs modestly help but cost 2.5x local steps. J centered beta=.05/rho=.03 retains zero sites; L strict P01 beta=.1/rho=.03 recovers historical performance. Both change objective relative to the original; J also exceeds 1/K. Repeated held-out use is a tuning limitation. Do not continue broad PVI tuning.

Wireless Candidate L confirmation: FedSPT 1 MHz 10.96% mean retention, 88.81% pooled Fisher mass retained, 5.94 GB logical traffic (86.42% below dense, 8.62% below EQ-Fisher); 8 MHz 68.12% retention, 99.67% pooled mass, 30.32 GB (30.61% below dense, 10.84% below EQ-Fisher). Dense 43.70 GB. Same-state true omitted Fisher reduction versus equal allocation 38.39%/62.48% at 1/8 MHz in all 200 rounds each. No recorded floors/rejections. Accuracy is comparable to EQ-Fisher, not uniformly greater. No claim of theorem coverage from the simulations. Retain Candidate L provisionally for diagnostics, pending final theory/baseline/reporting decisions. See CURRENT_STATE and MATHEMATICAL_REVIEW_20270102.
