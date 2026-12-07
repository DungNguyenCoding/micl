"""Observational statistics for committed-candidate PVI factor updates.

Do not modify the factor table or weight any contribution by local sample count.
The Gaussian mean contribution uses actual proposed factor deltas (float32
stored factors, float64 diagnostic arithmetic), not a surrogate KL score.
"""
from __future__ import annotations

import numpy as np
from bayesfl.posterior.pvifl import unpack_pvifl


def _vector(arrays):
    return np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays])


def _rms(a):
    return float(np.linalg.norm(a) / np.sqrt(a.size))


def factor_diagnostics(state, proposal, old_arrays):
    """Return (round metrics, per-client metrics) before state.commit()."""
    kwargs = dict(precision_min=state.precision_min, precision_max=state.precision_max)
    old_mean, old_precision = unpack_pvifl(old_arrays, state.layout, **kwargs)
    new_mean, new_precision = unpack_pvifl(proposal.global_arrays, state.layout, **kwargs)
    mu0, tau0 = _vector(old_mean), _vector(old_precision)
    mu1, tau1 = _vector(new_mean), _vector(new_precision)
    # Use exact (pre-wire-rounding) global natural parameters for the identity:
    # mu_new-mu_old = sum_k[(delta_eta1_k-mu_old*delta_tau_k)/tau_new].
    eta0, _, exact_tau0 = state._global_natural()
    eta1, _, exact_tau1 = state._global_natural(proposal.eta1_factors, proposal.eta2_factors)
    exact_mu0 = eta0 / exact_tau0
    total = np.zeros_like(exact_mu0)
    norm_sum = 0.0
    by_client = {}
    for k in range(state.num_clients):
        old1 = state.eta1_factors[k].astype(np.float64)
        new1 = proposal.eta1_factors[k].astype(np.float64)
        old_tau = -2.0 * state.eta2_factors[k].astype(np.float64)
        new_tau = -2.0 * proposal.eta2_factors[k].astype(np.float64)
        d1, dtau = new1 - old1, new_tau - old_tau
        contribution = (d1 - exact_mu0 * dtau) / exact_tau1
        total += contribution
        norm = float(np.linalg.norm(contribution))
        norm_sum += norm
        by_client[k] = {
            "pvi_diag_factor_eta1_old_rms": _rms(old1),
            "pvi_diag_factor_eta1_new_rms": _rms(new1),
            "pvi_diag_factor_eta1_delta_rms": _rms(d1),
            "pvi_diag_factor_precision_old_rms": _rms(old_tau),
            "pvi_diag_factor_precision_new_rms": _rms(new_tau),
            "pvi_diag_factor_precision_delta_rms": _rms(dtau),
            "pvi_diag_mean_contribution_rms": _rms(contribution),
        }
    # A low ratio means strong cancellation, but a zero sum of norms means
    # there were no updates at all. Record both quantities to distinguish them.
    summed_norm = float(np.linalg.norm(total))
    prior_mean = state.prior_eta1 / (-2.0 * state.prior_eta2)
    metrics = {
        "pvi_diag_global_mean_step_rms": _rms(mu1 - mu0),
        "pvi_diag_global_mean_from_prior_rms": _rms(mu1 - prior_mean),
        "pvi_diag_global_relative_precision_step_rms": _rms((tau1 - tau0) / tau0),
        "pvi_diag_mean_contribution_norm_sum": norm_sum,
        "pvi_diag_mean_contribution_sum_norm": summed_norm,
        "pvi_diag_mean_update_alignment": min(1.0, summed_norm / norm_sum) if norm_sum else 0.0,
        "pvi_diag_mean_contribution_identity_error_rms": _rms(total - (eta1/exact_tau1 - exact_mu0)),
    }
    # These are unweighted per-client averages, unlike the training metrics.
    for key in next(iter(by_client.values())):
        metrics[key + "_client_average"] = float(np.mean([v[key] for v in by_client.values()]))
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite PVIFL factor diagnostics")
    return metrics, by_client
