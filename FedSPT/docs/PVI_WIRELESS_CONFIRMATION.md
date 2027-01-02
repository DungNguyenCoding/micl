# Candidate L: wireless confirmation (diagnostic)

The completed held-out validation uses 5,000 unused CIFAR-10 training images,
500 per class, split seed 20261231. At R200/MC32, the strict P01-style
candidate L has 59.29% test accuracy and 59.58% held-out accuracy;
validation NLL 1.185249 and ECE 12.5666%. The centered-prior alternative J
has 55.75% test and 56.18% validation accuracy. The old manuscript profile
has 38.67% test and 38.02% validation accuracy. Selection is based on the
held-out results, not the final test accuracy alone.

## Configuration and decision

`debug_cifar10_pvi_wireless_confirmation_r200_seed0` is an engineering
confirmation, not a replacement of the official seed-0 evidence. It has
four independent runs: FedSPT and EQ-Fisher at 1 and 8 MHz, R200, seed 0.
Reuse the completed dense candidate L as the reference (no dense rerun).
The resolved configs match L except for the bandwidth when set to 1 MHz.
The common learning profile is custom, P01 initialization, zero-mean
prior sigma .05, initial posterior sigma .01, beta .1, damping .03,
strict cavity/commit, two epochs and unchanged optimizer/schedule.

Observe accuracy, NLL, ECE, actual omitted Fisher, same-state equal
allocation diagnostics, payload, posterior/cavity validity, and both
untempered and tempered global objectives. For the tempered objective,
use `tempered_training_objective / train_size` from the metrics, not the
untempered NELBO column. No full multi-seed or new official sweep yet.
Retain strict failure evidence. Later validate FedAvg weight decay fairly
and investigate reporting under tighter bandwidth. Existing official
experiments are a separate learning profile and must not be pooled.

## Conditional mathematical extension (not certified for the pilot)

For fixed beta>0, use the normalized objective G_beta = KL(q||p) -
(1/beta) * sum_k E_q log p(D_k|theta). Replacing each local likelihood
term by its scaled version preserves the gradient decomposition and
Fisher omission inequality, conditional on the revised assumptions.
The scaled objective F_beta = beta * G_beta is recorded by the source.
With consistent initial sites t_k = (n_k/n)*(eta_0-eta_p), the global
identity is preserved and initial cavities are convex combinations of
proper q0 and p (up to numerical rounding in the implementation).
Nonzero sites change the initial gap, not the algebraic update identity.
The theorem's smoothness constant is for G_beta. The sufficient 1/K
condition for global convex-combination invariance is exceeded by .03.
Neither strict numerical validity nor a successful pilot proves the
smoothness-dependent damping condition, regularity of all trajectories,
or the theoretical treatment of changing BN side state/FP32 increments.
These issues remain open before a formal manuscript revision.

## Validation

`validate_pvi_wireless_heldout.py` reuses `validate_pvi_heldout.py`'s
split builder and Bayesian checkpoint evaluator. Supply the previous
validation manifest via `--split-manifest`; the rebuilt split must equal
that exact manifest. It checks run, data and source identities. Output
reports use the standard heldout_validation directory and include method
and bandwidth. `--preview` checks metadata without loading tensors or
raw data. Retain final checkpoints until validation is complete.

## Completed 2027-01-02

Training and held-out validation for all four jobs complete. Latest review ZIP `debug_cifar10_pvi_wireless_confirmation_r200_seed0_review_20270102T045542233068Z.zip`, validation path `reports/debug_cifar10_pvi_wireless_confirmation_r200_seed0/heldout_validation/20270102T045537033792Z/`. No additional training required. See RESULTS for metrics. Candidate L retained provisionally; full manuscript freeze remains gated by theoretical review and fair baseline/reporting diagnostics. The normalized objective extension and sharper conditional proof option are in [MATHEMATICAL_REVIEW_20270102.md](MATHEMATICAL_REVIEW_20270102.md). No theorem certification from positive precision or observed objective decrease.
