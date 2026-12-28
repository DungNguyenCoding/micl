# Methods and baseline definitions

| Internal ID | Display | Learner | Selection | Counts/bandwidth |
|---|---|---|---|---|
| fedspt | FedSPT | PVI | Exact Gaussian Fisher quadratic | Interpolated Fisher tail + full-domain LP/integer recovery |
| eq_fisher | EQ-Fisher | PVI | Fisher | Equal B/K; maximum feasible count including0 |
| matched_euclidean | Matched-Euclidean | PVI | Canonical squared Euclidean | Replay compatible completed FedSPT count/bandwidth trace |
| matched_random | Matched-Random | PVI | Independent random coordinate permutation | Same replay |
| full_equal | Full-EQ | PVI | Entire update or nothing | Equal B/K; silent if dense does not fit |
| pvi_unconstrained | Unconstrained-PVI | PVI | All | Error-free/unlimited reference, not claimed feasible at constrained deadline |
| sparse_fedavg | Sparse-FedAvg | Deterministic | Squared model-update magnitude | Equal B/K; scalar rather than Gaussian-pair packet |

Additional methods: fixed_fisher, fixed_euclidean, fixed_random (shared retention/error-free); eq_euclidean and joint_euclidean; optional eq_kl and joint_kl. Optional KL uses undamped increments here and is not a relabeling of old wireless v1.

All methods share the data and declared model family. PVI methods share exactly the same local solver/objective/profile. Random selection and evaluation do not perturb local-training random streams. Full local training precedes upload allocation, even for zero-transmission clients. FedAvg updates are sample-weighted sparse deterministic deltas; omitted deltas are zero and silent clients are not silently renormalized away.

## Matched counts

The reference must have matching training seed, numerical source/config/data and at least the requested horizon. Dependency jobs wait; other independent jobs can use both GPUs. Per-round compressed client records provide exact counts, bandwidth and channel values. Consumed file hashes are checkpointed and checked on resume. Comparators evolve their own state, but use the reference trace; this is not a same-state mask diagnostic or a separately optimized DN2 allocation.

## Reporting comparisons

Changing reporting mode/N changes the reported tail estimate, not the local solver, channel trace or selector. Exact mode reports every count; it does not force exact integer MILP. Adaptive/common studies use otherwise matching settings. Outputs retain actual omitted Fisher, estimated objective and LP gap separately.

## BN and side traffic

The chosen ResNet has deterministic BN; this side state is not part of PVI's Gaussian coordinate score. It is sent by active clients and included in logical byte accounting. The no-BN LeNet removes that practical extension for MNIST. Standard FedAvg predictive probabilities are deterministic (mc_samples0); its accuracy/NLL/ECE are logged, but there is no Gaussian NELBO curve for it.
