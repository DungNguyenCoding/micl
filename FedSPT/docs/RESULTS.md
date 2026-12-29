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
