# Candidate L: mathematical review and decision gate (2027-01-02)

Status: derivation checked against the supplied draft, Sections II–V and Appendix A. This is a proposed theoretical extension, NOT an amended manuscript or proof that the actual CUDA runs satisfy all theorem assumptions. Candidate L is provisionally frozen for diagnostics; official profile selection is not yet final.

## 1. Normalized tempered objective

Use a new symbol b_T>0 (or beta_T) in the manuscript to avoid collision with its existing path-loss exponent beta. Code continues to use kl_beta. For a fixed positive b_T define

    G(eta) = KL(q_eta || p) - sum_k ell_k(eta)/b_T,
    G_k(eta') = KL(q_eta' || q_cavity_k) - ell_k(eta')/b_T.

The implemented local objective is mean CE + b_T KL/n_k, i.e. b_T G_k/n_k in expectation (up to practical minibatch, stochastic and BN treatment). The logged tempered_training_objective is the unnormalized sum F_b=b_T G. Divide by train_size for the per-example plotted F_b, not for the original proof's natural-gradient normalization. Dividing the original proof objective by a constant without rescaling the gradient/step would be incorrect. The generalized posterior target is p_b^*(theta)=p(theta) prod_k p(D_k|theta)^(1/b_T)/Z_b. For positive categorical likelihoods, 0<Z_b<=1. G=KL(q||p_b^*)-log Z_b; G_inf=-log Z_b is a valid lower bound (zero is also a valid lower bound here). b_T=1 recovers the original objective.

Define a_k=natural_gradient(ell_k)/b_T, g_b=eta-eta_p-sum a_k, and eps_k=natural_gradient G_k evaluated at the local output eta_qk. The KL derivative in Lemma 1 is unchanged. Then

    eps_k = eta_qk - eta_q + eta_tk - a_k(eta_qk)
    Delta_k = a_k(eta_qk) - eta_tk + eps_k
    e_b = sum_k (a_k(eta_qk)-a_k(eta_q)) + sum_k eps_k
    sum_k Delta_k = -g_b + e_b
    eta_q^+ = eta_q + rho (-g_b + e_b - xi)
    xi = sum_k (Id-M_k) Delta_k.

This is the original Lemma 2 structure for the normalized objective. It holds for arbitrary local outputs and does not require exact minimization. The e_b term still need not be small. It includes local-gradient change as well as residual.

## 2. General consistent initialization

Equation (9) is the invariant, not zero sites specifically. Set eta_tk(0)=(n_k/n)(eta_q(0)-eta_p). Summing gives eta_q(0)=eta_p+sum eta_tk(0). Initial cavity = (1-n_k/n) eta_q(0)+(n_k/n) eta_p; proper for proper endpoints in exact arithmetic. Candidate L uses this P01-style initialization, zero prior mean, prior sigma .05, initial posterior sigma .01. No claim that sites are learned from data at initialization. It changes the initial objective gap, and both proper initial cavities and later regularity are necessary. In the regularity remark replace 'prior and all local solutions' by 'initial posterior and all local solutions'. Proper global posterior alone does not imply proper cavities.

## 3. Conditional stationarity theorem and a sharper proof option

Retain Assumptions 1 and 2 with G and its smoothness constant L_b. With the same proof as Appendix A, if rho <= lambda_lo/(6 L_b),

    avg ||g_b||_I^2 <= 4 (G(eta_0)-G_inf)/(rho T)
                      + 5 avg ||e_b||_I^2 + 5K avg Upsilon.

The Fisher geometry, kappa, omission inequality, top-count rule, interpolation lemma and allocation problem are unchanged. This statement is conditional, not a test-accuracy ordering or proof of convergence to a global optimum.

A possible tighter proof (proposed here, for coauthor review): put d_err=e_b-xi and u=-g_b+d_err. In the current Fisher inner product, the exact identity is 2<g_b,u>_I=||d_err||_I^2-||g_b||_I^2-||u||_I^2. The smoothness inequality and ||u||_2^2<=||u||_I^2/lambda_lo imply

    G(eta+rho*u)-G(eta)
      <= (rho/2)(||d_err||_I^2-||g_b||_I^2)
         -(rho/2)(1-L_b*rho/lambda_lo)||u||_I^2.

If rho <= lambda_lo/L_b, drop the last nonpositive term, telescope, and use ||e_b-xi||_I^2<=2||e_b||_I^2+2||xi||_I^2 and ||xi||_I^2<=K Upsilon:

    avg ||g_b||_I^2 <= 2 (G(eta_0)-G_inf)/(rho T)
                      + 2 avg ||e_b||_I^2 + 2K avg Upsilon.

This gives a six-times larger sufficient step-size upper bound for the SAME smoothness and Fisher constants and tighter displayed coefficients. It is an algebraic refinement of Appendix A, not a fitted empirical constant, and does not establish that .03 satisfies even this new bound. Do not replace the original theorem until independently reviewed. The original bound remains valid under its own assumptions.

## 4. Remaining empirical-to-theoretical gap

- With 100 clients, rho=.03 exceeds the simple 1/K=.01 convex-combination sufficient condition. That remark is not the actual theorem step-size condition. It does not certify cavities even when rho<=1/K. For an individual coordinate, the coefficient of the old global parameter is 1-rho*K_i, so the same sufficient argument only needs rho*K_i<=1; it does not hold automatically for dense or high-retention updates.
- No certified upper bound L_b or lower Fisher constant for the entire regularity region was established. Beta scaling changes curvature. Do not infer smoothness from observed objective decreases, or certify the original .01 setting solely because it is <=1/K. Strict positivity and zero rejection/floor events are numerical evidence only.
- The draft treats a fixed objective over Gaussian parameters. Actual code trains/aggregates deterministic BN side state outside that family, and uses FP32 increments (rounded before scoring). Exact Fisher omission inequalities concern the transmitted wire increments. One may define the effective local error using the wire aggregate plus any actual update discrepancy, but a bound on that error is not established. If modeling the evolving BN state explicitly as G_t, telescoping the one-step proof requires an additional objective-drift term G_{t+1}(eta_{t+1})-G_t(eta_{t+1}), not silently treating a changing objective as fixed. These are implementation-to-theory caveats, not new claimed guarantees.
- The reported NELBO and tempered objectives are MC estimates with BN in evaluation mode. They do not measure stationarity or local residual directly. The finite horizon and persistent residual/omission terms preclude claims of exact convergence.

## 5. Recommended decision

Keep the original mathematical result and the normalized generalization as conditional theory. Use Candidate L (.03, .1) as the practical empirical diagnostic profile; explicitly report that theorem assumptions have not been certified at that setting. Do not weaken a theorem just to fit the simulation. If the paper requires a certified experimental instance, a genuine regularity/curvature and implementation audit or a separately validated theorem-compatible update rule is needed; a smaller rho alone does not certify the bound. A bounded proof review with coauthors precedes final manuscript freeze. Do not launch a further dense PVI accuracy sweep solely to fit a conservative sufficient bound. Candidate J remains an alternative but also has rho=.03 and beta=.05, so it does not resolve the damping issue.

No numerical code, model, official configuration, or manuscript PDF is modified by this review. Next empirical work, once this distinction is accepted: controlled FedAvg weight-decay baseline comparison (.0005 vs 0) with validation and comparable resources, then adaptive/common reporting at tighter bandwidth. Both are diagnostics, not new official evidence. See CURRENT_STATE and EXPERIMENT_PLAN.
