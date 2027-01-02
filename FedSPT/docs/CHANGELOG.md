# Changelog

## Documentation milestone — 2027-01-02 (numerical release unchanged)

Consolidate completed original-profile Items 5/6(a), dense PVI and wireless diagnostics, held-out results, provisional Candidate L decision, next research gates and collaboration preferences. Add conditional mathematical review including a proposed sharper Appendix A proof. No numerical code, configuration, manuscript PDF, checkpoint or historical study change. No certification of the empirical damping.

## 0.1.2 — checkpoint lifecycle and Item 5 (2026-12-29)

Operational-only update: new orchestration/checkpoint_lifecycle.py, CLI completion hook, explicit completed-study maintenance, strict missing-checkpoint message, tests, and official frozen CIFAR-10 seed0 configs. Keeps final checkpoint after verified CLI completion (plus explicitly pinned rounds); final deletion requires explicit apply and verified review ZIP. No numerical code or checkpoint schema changes, so numerical source SHA-256 remains unchanged. Historical inventories are preserved; checkpoint_retirement.json records authorization. See RUNBOOK and CURRENT_STATE.

## 0.1.1 — fixed centered prior diagnostic (2026-12-28)

Optional `centered_prior` mode keeps seeded constructor means as the fixed Gaussian prior, sets q0=p and zero sites, reconstructs natural parameters with the prior mean, uses the same prior in NELBO, and stores/checks its center identity in checkpoints. Old default and P01 profiles are unchanged. Added the four-case prior diagnosis queue, seven regression cases and updated handoff/results. This is a numerical-source change; no old checkpoint resumes under the new version. No centered-prior real-data learning validation is claimed.

## 0.1.0 — CLI import-path hotfix (2026-12-28)

Fixed direct CLI entry-point imports: the shared `scripts/_bootstrap.py` removes repository script directories from `sys.path` before importing application dependencies. This prevents the existing `scripts/tools/profile.py` and `scripts/experiments/queue.py` filenames from shadowing Python standard-library modules. No command names, learning algorithms, configurations, numerical source identity, or checkpoint schema changed. Added two fresh-process regression checks. See CURRENT_STATE and VALIDATION for server and local checks.

## 0.1.0 — 2026-12-28

Initial standalone FedSPT implementation. Extracted/adapted Bayesian layer/ResNet/local-optimizer concepts from the provided Stage41 source; no old-repository runtime imports. Added MNIST/LeNet and dynamic shape/layout handling.

Implemented proposal-oriented undamped Fisher/Euclidean selection, exact/common/adaptive tail reporting, full useful integer count allocation, fixed-total-power inverse rates, zero-transmission clients and strict transactional CPU sites. Added explicit manuscript and P01-reference profiles instead of silently copying beta/initialization.

Added real global NELBO alongside predictive metrics, keyed RNG, atomic checkpoints/retention, matched-count reference traces, source snapshots, compact client shards, verification and portable analysis.

Replaced old queue-wide failure interruption with independent job handling, dynamic VRAM-aware dual-GPU admission, bounded OOM retries and resumable logs. Numerical source provenance excludes scheduler/analysis/docs changes. Added staged-file Git enforcement and full_/debug_ conventions.

Documentation and tests are included in this release. Real-data CUDA validation and new research accuracy remain pending; see VALIDATION and CURRENT_STATE.
