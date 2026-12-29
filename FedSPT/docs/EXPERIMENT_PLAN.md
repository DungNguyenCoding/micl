# Experiment plan mapped to Section VI

Seed0 official studies now use the frozen centered-prior profile. Earlier full_ templates in the table below are historical starting matrices, NOT approved launch configs. Use the official names and base listed after the table; no automatic full-study trigger exists.

| Manuscript group | Configuration(s) | Runs | Outputs |
|---|---|---:|---|
| 1 Convergence,2 Uncertainty,3 Analysis validation | full_convergence_cifar10.yaml |7methods×4seeds=28 |accuracy/NELBO,NLL/ECE,omitted Fisher from SAME runs |
| Same three groups on MNIST | full_convergence_mnist.yaml |28 |Same metrics; separate dataset study |
| 4 Selection isolation | full_selection_isolation.yaml |3selectors×5fractions×4seeds=60 |Accuracy versus .05,.1,.25,.5,1.0 fixed counts |
| 5 Combined reporting comparison | full_score_reporting.yaml |9cases×4seeds=36 |Adaptive/common N4,8,16,32 plus one exact reference, shown together |
| 5 Reporting adaptive | full_reporting_adaptive.yaml |5cases×4seeds=20 |N4,8,16,32,exact; actual omitted Fisher and accuracy |
| 5 Reporting common | full_reporting_common.yaml |20 |Matched cases using common sample positions |
| 6 Bandwidth | full_bandwidth_sweep.yaml |7methods×4bandwidths×4seeds=112 |250/500/1000/2000kHz,target crossing |
| 6 Heterogeneity | full_heterogeneity_sweep.yaml |7methods×3alphas×4seeds=84 |alpha.1,.3,1.0,target crossing |

The full system-parameter sweep templates include all seven methods and therefore contain large matrices. Separate full_bandwidth_focus.yaml and full_heterogeneity_focus.yaml retain only FedSPT/EQ-Fisher (32 and24 runs) for bounded initial investigations. These focused subsets are explicitly not the full paper baseline set. Exact reporting N=d is expensive and uses the LP recovery, not an unbounded giant MILP.

## Gates

1. CPU unit/algebra/serialization and deterministic stop/resume.
2. Synthetic complete queue and plotting/export; neither uses research datasets.
3. Real two-round CUDA smoke, source/config/data identity and adequate host/disk/VRAM.
4. Short real pilot on all requested methods using unchanged final LR horizon. Check strict-validity events, Fisher bounds, reference matching, all traffic and measured runtime.
5. Freeze research profiles and launch a fresh full_ study. This initial release uses new pilot/main study identities rather than silently migrating old completed FedKLS runs.

## Primary comparison interpretations

Compare Fisher/Euclidean/random at fixed counts to isolate selection. Compare FedSPT/EQ-Fisher under the same fixed-total-power channels and deadline to study allocation. Matched-count trajectories replay FedSPT counts from a completed same-seed reference. Compare true-tail and estimated-tail objectives separately. Model total transmit power consistently; do not use old fixed-PSD closed-form bandwidth recovery.

Use fixed endpoints, same seed sets, arithmetic means/sample SD; maintain MC8 versus MC32 separation. Target crossings are first RECORDED evaluations, not interpolated exact hitting times. Mark unreached targets rather than assigning them R200. The NELBO evaluation is genuinely global training-data expected likelihood plus prior KL.

## Template execution

Use the corresponding YAML in `scripts/configs/studies/` with queue.py. The study ID must begin debug_ or full_ and may add a date. A preview prints every output/log/dependency without launching training. Full study timing/storage is not estimated from synthetic Tiny experiments.

## Official single-seed phase

| Items | Official config / study name (YAML without extension) | Seed0 runs | Status |
|---|---|---:|---|
|1–3|full_convergence_cifar10_seed0|7|Reviewed|
|4|full_selection_isolation_cifar10_seed0|15|Reviewed|
|5|full_score_reporting_cifar10_seed0|9|Next|
|6(a)|full_bandwidth_sweep_cifar10_seed0|TBD|Pending sweep design|
|6(b)|full_heterogeneity_sweep_cifar10_seed0|TBD|Pending sweep design|

Each uses R200, seed0 and the frozen profile, except its declared experimental factor. Item5 has adaptive/common N=4,8,16,32 and one exact N=d reference (d=269034, greedy LP + integer recovery, not exact integer solver). Score reports are outside modeled paper-core payload deadline, but counted in logical bytes. The exact reference sends 3,228,436 bytes/client/round under this serialization (64.56872 GB per 100-client R200 run); not a deployable equal-total-communication baseline. Include actual omitted Fisher at endpoint, and optionally pooled/mean omission, interpolation error and reporting traffic. No additional full runs before reviewing this matrix. All items must be reviewed before seeds1–3; reuse compatible seed0 evidence via companion studies and future cross-study analysis; no manifest overwrites.
