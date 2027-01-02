# Implemented mathematical formulation

Source of equations: supplied [JointOptimalProposal](reference/JointOptimalProposal.pdf), recorded SHA in PROVENANCE. This document describes actual implementation, not a claim of new empirical convergence.

## Gaussian PVI and local solver

For coordinate i, q=N(mu,lambda^{-1}), h=lambda*mu and canonical eta=(h,-lambda/2). The fixed prior is N(mu_p,sigma_p^2). The strict manuscript profile initializes zero sites and q0=p. Global h=lambda_p*mu_p+sum_k h_k and lambda=lambda_p+sum_k lambda_k. Sites may have signed precision contributions. The original `prior` initialization is zero-centered; the optional `centered_prior` initialization preserves the seed-dependent, data-independent constructor mean as mu_p for the whole run. It stores the fixed center in the CPU state/checkpoint, reconstructs h_q with the prior term at commit, and evaluates KL to that same prior. Neither the center nor the prior variance is learned from client data.

Cavity: lambda_c=lambda_global-lambda_site and h_c=h_global-h_site. Strict mode requires every cavity precision > precision_floor. Local q starts at broadcast global q, not cavity. Its average objective is

`mean expected cross-entropy + beta/n_k * KL(q_local || cavity)`.

For beta=1 this is the paper local free energy divided by n_k. Local minimization is approximate: fresh momentum SGD for means/BN, mean KL via a proximal step, persistent per-client Adam for rho (sigma=softplus(rho)), one Flipout pass/minibatch. Two epochs and singleton-remainder exclusion follow the inherited trainer. All clients train, including those later assigned zero transmission.

The emitted undamped pair is `(dh,dl)=(h_local-h_global,lambda_local-lambda_global)`, rounded to its actual fp32 wire values BEFORE scoring. The score does not use an unrounded value different from the packet. In the separately named p01_reference profile a cavity-floor correction follows the reference site-proposal convention and is counted.

## Selection

For global mu,lambda and actual increments:

- Fisher: `kappa=(dh-mu*dl)^2/lambda + dl^2/(2*lambda^2)`.
- Canonical Euclidean: `dn2=dh^2+dl^2/4`.
- Optional KL: exact KL(global Gaussian || one-client UNDAMPED local replacement); not the damped-site score of old wireless v1.
- Random: independent deterministic permutation keyed by seed/round/client.

Fisher equals Delta^T I(global) Delta with I=[[v,2mu*v],[2mu*v,4mu^2*v+2v^2]]. It is twice the small-increment KL quadratic, not exact KL for finite changes. Stable descending ties use coordinate index; each selected coordinate transmits its complete two-scalar block.

For fixed proposals, record Upsilon=sum omitted kappa and ||sum omitted Delta||_I^2, with exact bound <=K*Upsilon. All use UNdamped increments. Multiplying by rho^2 yields energies of the actual damped update. Rejection energy is separately measured; strict mode fails rather than silently modifying the paper step.

## Reporting

Sorted nonnegative scores yield the convex decreasing tail Y(s)=sum_{j>s}kappa_(j), 0<=s<=d. Exact mode reports all d segments. Common mode uses rounded equally spaced count knots. Adaptive mode biselects maximum interpolation-error tolerance; feasibility uses the farthest admissible next chord of a convex sequence, then splits segments to obtain min(N,d) segments. Small cases are checked against exhaustive knot placements.

The float64 chord interpolant is convex, nonincreasing and upper-bounds the true discrete tail. Error is computed locally as a diagnostic; the allocator receives ONLY the serialized/decoded knot report. Report format: 24-byte version/client/dimension/segment header, N+1 uint32 knots, N float64 non-dense values; Y(d)=0 is implicit. Counts at allocation are NOT restricted to knots. Adaptive bisection is numerical to the configured tolerance; do not label knot positions symbolically exact.

## Radio and payload

Fixed total power P: gamma=P*gain/N0; r(B)=B*log2(1+gamma/B), r(0)=0. At each round exponential power fading (equivalent to squared circular-complex Gaussian amplitude) is multiplied by distance^{-pathloss}. Topology and round channels use independent keyed seeds. The fixed-fading option is a declared diagnostic, not Rayleigh.

Paper-core PVI payload C(s): 0 at s=0; d+64s bits for 0<s<d;64d at s=d. FedAvg uses 32 bits per selected scalar. A sparse count whose payload is >= dense is dominated. Exact byte-padded packet size includes 24-byte header, optional ceil(d/8) mask, fp32 values and BN side floats. `paper_core` charges only the manuscript payload to the data deadline; `full` charges that actual model packet. Both log full logical traffic. Reports/grants/commit are accounted but their airtime is outside the proposal's upload deadline, not secretly forced to zero bytes.

Minimum bandwidth omega(s)=inverse_rate(C(s)/tau), or infinity beyond the rate asymptote gamma/ln2. Vector bisection returns the feasible upper endpoint; options exceeding total bandwidth are removed. Zero is always feasible.

## Allocation and recovery

Construct all non-dominated feasible integer count options (0..d), each (omega(s),Y_tilde(s)). Reporting knots do not discretize this domain. Build the lower convex hull; greedily fill decreasing marginal score reduction per hertz. A threshold acceleration skips whole prefixes of the SAME segment ordering before the heap handles remaining segments. At most one hull segment is fractional.

Recover each client's largest original feasible integer count within its fractional LP bandwidth share, using ALL options including skipped hull interior points. Assign its minimum required bandwidth; unused bandwidth remains idle. Report estimated objective, LP lower bound and recovered integer absolute gap. Zero gap is possible, but greedy recovery is not generally an exact integer solver. The small-domain SciPy MILP reference has explicit variable/time caps and validates physical feasibility; it falls back to the feasible LP recovery when necessary.

The true-tail interpolation error and integer-recovery gap are distinct. The paper bound is Yhat_true-Ytrue_opt <= (Yhat_est-YLP)+sum Y_k(0)/N; use a declared common N and numerical tolerance. It is not a bound on test accuracy.

## Commit, BN and validity

Decode all packets; add rho*(dh,dl) to selected client sites; reconstruct global sums. Strict commit requires finite positive global precision and all next client cavities. New state becomes authoritative only when all calculations/diagnostics complete. A failed round does not commit pending Adam state. Optional reference `reject` policy reverts offending coordinates commonly across clients and is explicitly logged.

Deterministic BN is a neural-network side state, outside the Gaussian factor model and prior KL. Active clients send it densely; fixed sample-weighted increments are aggregated, with inactive clients retaining the old side contribution. This is an explicit practical extension to the draft. The strict proposal validity checks do not certify the theorem's boundedness/smoothness constants.

## Evaluation

Predictive probabilities average MC softmax outputs; test NLL is -log of that average, with a numerical probability floor 1e-12. Accuracy/ECE are percent, ECE uses15 equal-confidence bins; Brier is the mean squared class-probability error.

Global NELBO is analytic KL(q_global||original prior) plus MC expected negative log-likelihood of ALL selected training data under the global posterior (BN in eval mode). Log both sum and per-example versions, analytic KL and expected train NLL separately. This is NOT test predictive NLL and NOT local CE/cavity KL. The NELBO is a Monte Carlo estimate of the paper objective; the optional tempered objective has a different, explicit name.

### Fixed centered prior (0.1.1)

For each coordinate, lambda_p=1/sigma_p^2 and h_p=lambda_p*mu_p. The strict profile still uses the same cavity subtraction, undamped local Delta, masked site updates and beta=1. The global KL is `0.5*sum((v+(mu-mu_p)^2)/sigma_p^2-1+log(sigma_p^2/v))`. It is zero at q0=p (up to numerical roundoff). A data-independent nonzero Gaussian mean is permitted by Section II-B of the supplied draft. Changing p changes the statistical objective: compare NELBO values among methods with the same prior, or convergence relative to each run's own initial objective; do not interpret a lower absolute NELBO across different priors as a better transmission method. The constructor/training seed determines the center for the diagnostic; it is fixed within a run and identical across matched methods using the same seed/config. Decide whether to fix a separate prior seed for the final multi-seed benchmark before freezing it.

## Research milestone 2027-01-02 — provisional tempered PVI

The original strict manuscript profile described above remains unchanged in code. Completed Candidate L diagnostics use custom strict P01-style initialization with beta=.1, damping=.03 and prior sigma=.05, sigma0=.01. The normalized objective for the proposed theorem extension is G=KL-(1/beta)*sum ell_k; the logged tempered_training_objective is beta*G. For the conditional derivation, generalized initialization, proposed sharper proof, and unresolved validity/smoothness/BN/rounding issues see [MATHEMATICAL_REVIEW_20270102.md](MATHEMATICAL_REVIEW_20270102.md). This is a proposed extension, not a formal revision of the source manuscript. No certification of rho=.03 (or original .01) against a smoothness constant is claimed.
