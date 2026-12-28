# Manuscript → implementation → verification

Reference: [supplied draft](reference/JointOptimalProposal.pdf), 10 pages. Section/equation mapping is tied to this frozen document identity, not an assumed later revision.

| Draft location | Implementation | Verification |
|---|---|---|
| II-A, Eq.2–5 canonical Gaussian/Fisher | selection/scores.py, models/networks.py | test_fisher_formula_and_kl / matrix algebra tests |
| II-B, Eq.7 global NELBO | evaluation/metrics.py | actual global KL + expected training NLL identity |
| II-B, Eq.9 site factorization/q0=p | simulation/protocol.py::initial_state | initialization/layout and commit tests; test_centered_prior.py verifies fixed nonzero prior, zero sites, factorization and restart |
| II-B, Eq.10 local optimization | learning/local.py | proximal/Adam and integration tests |
| Eq.11 raw Delta | learning/local.py::fit_client | score/packet and transactional state tests |
| III, Eq.12 fixed-power rate | wireless/radio.py | monotonic inversion, asymptote and feasibility |
| III, Eq.13–15 zero/dense/sparse/commit | wireless/radio.py, simulation/protocol.py | codec0/sparse/dense/padding/version and state tests |
| IV, Eq.31–34 Fisher omission bound | selection/scores.py, simulation/engine.py | direct Fisher norm and runtime bound check |
| V-A, Eq.36–38 tail/interpolation | reporting/interpolation.py | exhaustive small minimax partitions, convex upper estimator |
| V-B, Eq.43 minimum bandwidth | wireless/radio.py::minimum_bandwidth | inverse reconstruction and infeasible payload |
| V-C, Eq.45–48 hull/options | allocation/solver.py | generic/accelerated hull equivalence and full-domain check |
| Algorithm1 and Eq.49–52 | allocation/solver.py::greedy_lp | independent SciPy LP, exhaustive integer optimum, lower/upper bounds |
| Exact integer reference | allocation/solver.py::exact_milp | exhaustive small MILP comparisons; explicit cap |
| VI Item1–3 | full_convergence_* configs, three trajectory plotting scripts | complete CPU synthetic export/plot path |
| VI Item4 | full_selection_isolation.yaml | fixed_fisher/euclidean/random engine policies |
| VI Item5 | full_reporting_adaptive/common.yaml | N sweep + exact reporting; endpoint Fisher and accuracy plots |
| VI Item6 | full_bandwidth/heterogeneity_sweep.yaml | first recorded target crossing with unreached flags |

## Deliberate practical decisions

1. The draft permits an inexact local solver. The code inherits split SGD/proximal/Adam rather than inventing a new natural-gradient optimizer.
2. Strict manuscript profile uses zero sites/q0=p and beta1. Damping0.01 for100clients is a starting numerical choice, not a verified theorem threshold or tuned optimum.
3. Deterministic BN side information, fp32 serialization and validity checks are explicit additions. Report paper-core deadline and full logical traffic separately.
4. CPU site tables, keyed RNG and checkpoints change engineering, not mathematical definitions. They break bitwise/backward checkpoint compatibility with old FedKLS.
5. Matched-count methods replay the same seed/case FedSPT count/bandwidth trace from a COMPLETED reference while learning their own model trajectories. Counts are not re-optimized on comparator scores. This is a declared fair-comparison convention, not a deployment policy.
6. The implementation records Upsilon and natural/Fisher error, but does not compute the full global natural gradient or demonstrate every theorem assumption.
7. Adaptive minimax and rate inversion are numerical to explicit tolerances. Report the LP recovery gap; do not call every recovered allocation the exact integer optimum.
