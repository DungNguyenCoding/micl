# Experiment plan mapped to Section VI

Configuration files are runnable experiment descriptions, not evidence that the new profile is tuned or that full studies should be launched immediately. Verify real data/CUDA, inspect a short pilot, then approve final choices. No automatic full-study trigger exists.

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
