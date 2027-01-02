# Current state — research milestone 2027-01-02

**Numerical release:** 0.1.2 (checkpoint lifecycle), numerical SHA-256 `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650`. Latest supplied wireless review archive: `debug_cifar10_pvi_wireless_confirmation_r200_seed0_review_20270102T045542233068Z.zip`. Live server state is not independently available. This documentation-only update does not change any numerical configuration or source identity.

## Research goal and current gate

FedSPT is a standalone Fisher-based selective posterior transmission, interpolated score reporting and bandwidth-allocation method for wireless PVI. Target strong dense PVI (>50%, preferably ~60%), then preserve predictive performance with lower communication and smaller omitted Fisher score. The mathematical theorem concerns stationarity, not an accuracy ranking. Never tune to force favorable baseline comparisons.

**Dense learning and wireless confirmation are complete for seed 0.** Candidate L is provisionally selected for diagnostics, not yet the final manuscript profile. Dense 59.29% test / 59.58% held-out; FedSPT at 1 MHz 57.21% / 57.16% with 86.42% logical-byte savings relative to dense; at 8 MHz 58.88% / 58.98%. EQ-Fisher is close in accuracy; FedSPT has smaller omitted Fisher and fewer logical bytes. See RESULTS and PVI_WIRELESS_CONFIRMATION. Alternative J: 55.75% / 56.18%, centered prior, beta=.05, rho=.03. Do not rerun these completed pilots unnecessarily.

**Next action:** review/accept the conditional normalized tempered formulation and generalized initialization in [MATHEMATICAL_REVIEW_20270102.md](MATHEMATICAL_REVIEW_20270102.md). Damping and actual implementation coverage are not certified. Do not describe Case L as theorem-certified. Then design the bounded FedAvg weight-decay comparison and tighter-bandwidth adaptive/common reporting diagnostic. No new official full_ queue until final learning/theory/baseline/reporting settings are agreed. No additional broad PVI tuning is planned.

## Profiles and evidence separation

- Historical official profile: `scripts/configs/base/cifar10_manuscript_centered.yaml`, fixed seeded random prior center, prior/initial sigma .01, zero sites, beta=1, damping=.01, strict policies. Completed original Items 1–5 and 6(a), seed 0. Preserve every result. Do not pool with improved learning profile or overwrite manifests.
- Candidate L: `debug_cifar10_pvi_tempered_r200_seed0`, case `p01_init_strict_beta01_rho003`, method `pvi_unconstrained`, seed 0. Custom profile, P01 initialization, zero prior mean, prior sigma=.05, sigma0=.01, beta=.1, damping=.03, strict cavity/commit. The same learning config is used by the wireless confirmation YAML for FedSPT and EQ-Fisher at 1 and 8 MHz. Other settings remain as the original centered study (CIFAR-10 P01 fixed partition, K100, alpha .1, 10k train/10k test, ResNet20, E2/B32, mu LR .08, variance LR .001, momentum .9, R200/H200 cosine, MC8 trajectory, MC32 endpoint, MC4 NELBO, adaptive N16, 20s deadline). See resolved configs rather than guessing. Held-out validation uses a fixed separate 5,000 images drawn from unused CIFAR-10 train indices. Repeatedly used for configuration development; not a fresh test set.
- Original Items 1–3: `full_convergence_cifar10_seed0` (7 runs); Item4 `full_selection_isolation_cifar10_seed0` (15 runs); Item5 `full_score_reporting_cifar10_seed0` (9 runs); Item6a `full_bandwidth_sweep_cifar10_seed0` (21 runs, plus 7 reference cells at 8 MHz). Item6b postponed. These are original-profile results, not final improved-profile evidence.
- Study names for completed diagnostic sequence and exact review archives are in RESULTS. Reuse compatible data only. Candidate L dense and wireless pilot may serve as references after full compatibility checks; debug names remain debug names, no silent relabeling.

## Agreed workflow and storage

CIFAR-10 primary; MNIST supported, real MNIST validation still pending. Run all Section VI items seed0 before multi-seed 1–3, using distinct new study IDs when the learning profile changes. Use paired seeds, sample SD, first observed target crossings, explicit NR. Source/metrics/logs/manifest preservation is mandatory. `full_` eligible compact results <=50,000,000 bytes/file; tensors/data/plots not committed. Prefer both GPUs when resources permit; never assume shared-GPU memory is reserved. Existing queue/runbook and lifecycle commands unchanged.

Active/paused/failed jobs keep latest two durable checkpoints plus pinned; verified completed jobs keep final plus pins. Final tensor deletion only with explicit user approval, dry-run and matching review ZIP via manage_checkpoints.py; do not delete manually. Review ZIP does not contain checkpoint tensors. Retain Candidate L/J and other references needed for validation/reuse; inspect actual disk first. Use 12 GiB exact-byte free-space guard for the next training queue. No claim about present free disk, live GPU occupancy, or server installation of this documentation patch.

## Handoff

Read CURRENT_STATE, WORKFLOW, QUEUE_GUIDELINES, RUNBOOK, RESULTS, MATHEMATICAL_FORMULATION and MATHEMATICAL_REVIEW_20270102 before new changes. Read exact relevant source and archive. Historical installation commands in START_HERE are not next actions. Preserve the prior draft unchanged until reviewed. Use the current snapshot and actual archives, not old chat context alone.
