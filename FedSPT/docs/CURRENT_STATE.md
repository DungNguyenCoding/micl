# Current state

**Release:** 0.1.1, 2026-12-28 (optional fixed centered prior diagnostic). **Repository:** standalone FedSPT. **Research focus:** the six simulation groups in the supplied JointOptimalProposal draft.

## Agreed decisions

CIFAR-10 primary; MNIST supported. Configurations live in `scripts/configs/`. Generated study roots use `debug_` or `full_`; plots have readable analysis-group names. Preserve old FedKLS and its completed results unchanged. Git carries source plus compact official metrics, never model checkpoints or downloaded datasets. Two GPUs are preferred when sufficient VRAM is available; sharing is allowed. Documentation is the project/conversation handoff.

## Implemented

- CIFAR-10 exact P01 subset/partition, general IID/Dirichlet, MNIST; Bayesian/deterministic ResNet-20, LeNet and small test model.
- Shared PVI local optimizer with persistent rho Adam and proximal mean step; separate strict manuscript and explicit P01-reference profiles.
- Fisher, canonical Euclidean, random, magnitude and optional exact-KL selection; zero-count sparse increment packets.
- Adaptive minimax/common/exact tail reporting; full integer count domain; fixed-total-power rate inversion; lower-hull LP and integer recovery; bounded exact-MILP reference.
- Genuine global training-data NELBO, predictive MC accuracy/NLL/ECE/Brier, exact omitted Fisher diagnostics.
- All seven primary comparison methods, fixed-retention methods, full six-group experiment and plotting interfaces.
- CPU authoritative sites/optimizer state; atomic checkpoint resume; independent deterministic RNG streams; source identity separated from scheduler policy.
- VRAM-aware shared-GPU queue, independent failures, bounded OOM retries, trace-based matched-count dependencies, readable live logs and portable exports.
- `full_`/`debug_` Git rules, staged 50 MB validation and plot-only dependencies.

## Verified versus pending

Reviewed server evidence for numerical source `67fd373ef2e76ec130ba495997c063ddfeef1ac1e5b00b69abc1729246f7f4fc`: original release and CLI hotfix installed; real CIFAR-10 two-method R2 smoke complete; real CUDA pause/resume log completed R2 with recorded-metrics agreement as reported in the prior review; seven-method R20 manuscript pilot complete; all four R20 unconstrained-PVI diagnostic runs complete. The current review independently checked all 275 diagnostic archive hashes and reran numerical ledger verification (4/4 PASS, 80 rounds, 8000 client-round records). No checkpoint tensors are included in the review ZIPs; do not infer independent tensor-level verification or physical OOM recovery. See RESULTS for the learning failure and diagnosis.

The original zero-prior manuscript profile remains near chance at R20 even without uplink limitations. Weakening beta alone did not fix it. P01-style random means plus narrower initial posterior (sigma0.01) improved accuracy to 29.60% at beta1/damping.01; the P01 reference reached 39.55%, but its initialization/tempering differ from the manuscript. Fisher/allocator diagnostic evidence is encouraging; not evidence of predictive superiority yet. The current 1 MHz/20s Full-EQ case uploaded nothing in the pilot and the main radio regime must be recalibrated after learning is established.

0.1.1 adds a data-independent centered Gaussian prior option without changing base profiles. All 89 local CPU tests passed; no real-data centered-prior CUDA results yet. Source identity changes, so use a NEW study name and do not resume 0.1.0 checkpoints under this version. Original evidence and its numerical snapshots must be preserved.

**Pending:** fixed-prior diagnostic, learning profile choice and validation (more rounds/seeds as appropriate), radio calibration, checkpoint storage budgeting, real MNIST training, physical-GPU OOM recovery, final research settings and all six full manuscript groups.

## Next action

After all existing queues stop, apply the 0.1.1 centered-prior update to the hotfixed 0.1.0 tree; verify release integrity, 89 tests and docs. Run `debug_cifar10_prior_diagnosis_r20.yaml` under a fresh `debug_cifar10_prior_diagnosis_r20_20261228` study (4 seed0 Unconstrained-PVI jobs). Compare zero-center .05 replay to the old result, and evaluate both mean/variance effects under zero sites and beta1. Review the combined export before choosing a common PVI profile for the wireless methods. No full R200 benchmark yet.

## Handoff

A new chat reads this file, WORKFLOW, QUEUE_GUIDELINES and relevant source/configs before editing or giving commands. Obtain current server status rather than assuming the last conversation is live. Update this page after a completed development task or reviewed study, marking observations, assumptions and outstanding checks separately.
