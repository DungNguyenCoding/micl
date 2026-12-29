# Current state

**Prepared release:** 0.1.2 (2026-12-29), checkpoint lifecycle and Item 5 configuration. Server installation of this update is not yet confirmed. Numerical source SHA-256 remains `3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650` (0.1.1). The earlier 0.1.0 source cannot be used to resume 0.1.1 numerical states.

## Agreed research and engineering decisions

CIFAR-10 primary; MNIST supported. Standalone FedSPT, no old bayesfl dependency. Configs inside scripts; readable study/case/method/seed paths. `debug_` means diagnosis; `full_` means official evidence, including single-seed results. Commit compact official numerical data (at most 50,000,000 bytes per file), not tensors/datasets/plots. Preserve numerical results, configurations, source snapshots and logs indefinitely. Prefer both GPUs when suitable; sharing, bounded OOM retries, no duplicated workers. Documentation is the handoff.

Run all Section VI items with seed 0 at the full declared horizon, reviewing each study, **before** expanding to seeds 1–3. Items 1–3 share training. Seed-0 evidence is reused where the configuration and numerical source match. Queue manifests are frozen; compatible companion studies and cross-study analysis are planned, not implemented. Never tune to force favorable results or relabel a pilot as an official run.

## Frozen CIFAR-10 research profile

`base/cifar10_manuscript_centered.yaml`: seeded data-independent prior center, prior and initial posterior sigma .01, zero sites, beta1, damping .01, strict cavity/commit, P01 CIFAR partition (100 clients, alpha .1, train/test 10000 each), ResNet-20, E2/B32, mu LR .08/rho LR .001, H200 cosine, R200, 8 MHz/20s, adaptive N16, MC8 trajectory, MC32 endpoint, MC4 NELBO. Fixed partition/subset and channel seeds. Keep this profile for all official comparisons unless a scientifically justified new study is explicitly declared. See SIMULATION_SPECIFICATION and EXPERIMENT_PLAN.

## Reviewed evidence and progress

- Original 0.1.0 real CIFAR smoke, seven-method R20 pilot and PVI diagnostic runs completed. CUDA R1 pause/R2 resume matched recorded metrics; checkpoint tensors not uploaded. Original zero-centered .05 prior near chance even for dense PVI. P01 mean/variance initialization helped; weakening beta alone did not.
- 0.1.1 fixed-prior 2x2 R20 diagnosis: random centered .01 yields 29.05% MC32 vs zero .05 10.42%. R50 centered-prior 8 MHz pilot: dense 35.20%, FedSPT 35.06%, EQ-Fisher 35.08%, Full-EQ 22.66%; fixed settings subsequently frozen.
- **Items 1–3 seed 0 complete:** `full_convergence_cifar10_seed0`, 7 R200 runs. FedSPT 38.43%, dense 38.67%, EQ-Fisher 38.49%, Euclidean 38.52%, random 38.37%, Full-EQ 25.21%, Sparse-FedAvg 45.94%. Strong omission/communication evidence, not accuracy dominance; NELBO rises after early minimum, accuracy plateaus. Preserve results.
- **Item 4 seed 0 complete:** `full_selection_isolation_cifar10_seed0`, 15 R200 runs; 3377/3377 archive hashes and independent numerical verification of 3000 rounds/300000 client records passed. Fixed counts correct, no radio constraints, zero rejections/floors. Fisher exceeds Euclidean and random at every tested sparse retention; all 100% endpoints/recorded non-timing metrics agree. See RESULTS for actual values and interpretation.
- **Item 5 next:** `full_score_reporting_cifar10_seed0`, 9 FedSPT R200 runs (adaptive/common N4,8,16,32; one exact N=d), seed0. No retraining of existing completed studies required. The exact reference uses the LP solver with true scores, not exact integer optimization; control traffic outside the paper-core deadline is reported separately. Check actual disk/RAM/VRAM; verify/export before next item.
- Item 6(a) bandwidth, 6(b) heterogeneity pending; old sweep templates are not approved final settings. Multi-seed expansion follows comprehensive review of all seed0 items. Real MNIST and physical OOM recovery remain unverified.

## Storage lifecycle (0.1.2)

User's agreed policy: active/paused/failed runs retain latest two durable checkpoints plus explicit pinned rounds. CLI successful completion verifies numerical records, final tensor and inventory hashes then prunes unpinned older tensors. Final checkpoint is never automatically removed. Retrospective maintenance is dry-run by default, all requested study jobs must be complete, and all candidates verified under locks. Explicit final deletion requires a matching verified review ZIP plus --apply; the ZIP has no tensors. Historical inventories/pointers remain, with a separate checkpoint_retirement.json receipt. --checkpoint is strict, plain verify remains numerical-only; completed queue resume skips verified results without needing retired tensors. See RUNBOOK.

User reported deleting 42 checkpoint tensors (29.506 GiB recovered) from five verified debug studies, retaining all numerical evidence; restart debug tensors were untouched. The Item 4 archive records 21.984 GiB and Items 1–3 inventories imply 9.048 GiB of retained tensors. Retrospective keep-final could reclaim ~15.516 GiB if all those files remain. Actual disk and checkpoint files on server must be checked there; archive does not contain them. Do not delete tensors from active studies or silently remove final full_ tensors.

## Next action

After all workers finish, apply lifecycle update and run release/tests/docs verification. Preview and explicitly apply keep-final maintenance to completed Items 1–3 and 4. Check disk and host memory, preview Item 5 matrix using the supplied seed0 config; launch only after checks. Use separate source/control logs and review the newest combined archive. No server-side maintenance or queue launch is performed by this release itself.

## Handoff

New chat reads this file, WORKFLOW, QUEUE_GUIDELINES, RUNBOOK, RESULTS and relevant actual code/configs before proposing changes. Update documentation after each reviewed study. Distinguish reported server checks from independent review; no tensor-level verification from review ZIP alone.
