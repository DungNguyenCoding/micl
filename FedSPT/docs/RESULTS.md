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

Next: controlled 2x2 fixed prior center/sigma diagnosis with beta1, q0=p, zero sites, damping.01, including the original zero .05 control replay under source 0.1.1. See SIMULATION_SPECIFICATION and CURRENT_STATE. The new centered prior is permitted by the draft's fixed mean-field Gaussian prior, but actual learning improvement is unverified and absolute NELBO values across different priors are different objectives.
