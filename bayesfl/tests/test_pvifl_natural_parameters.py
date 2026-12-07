import numpy as np
import pytest
import torch
from torch import nn

from bayesfl.posterior.packing import ParameterLayout, model_to_ndarrays
from bayesfl.posterior.pvifl import (
    SynchronousPVIState,
    initial_pvifl_state,
    unpack_pvifl,
)


def _state(num_clients=1, damping=1.0):
    model = nn.Linear(2, 1, bias=True)
    layout = ParameterLayout.from_model(model)
    prior_mean = [np.zeros_like(a, dtype=np.float32) for a in model_to_ndarrays(model)]
    state = SynchronousPVIState(
        layout=layout,
        num_clients=num_clients,
        prior_mean_arrays=prior_mean,
        prior_std=1.0,
        damping=damping,
        precision_min=1e-8,
        precision_max=1e8,
    )
    return state, layout


def _posterior(layout, mean_value, precision_value):
    means = [np.full(shape, mean_value, dtype=np.float32) for shape in layout.shapes]
    precisions = [np.full(shape, precision_value, dtype=np.float32) for shape in layout.shapes]
    return [*means, *precisions]


def test_initial_pvifl_state_is_proper_diagonal_gaussian():
    model = nn.Linear(3, 2)
    arrays = initial_pvifl_state(model_to_ndarrays(model), prior_std=2.0, prior_mean_mode="model_init")
    means, precisions = unpack_pvifl(arrays, ParameterLayout.from_model(model))
    assert all(np.isfinite(x).all() for x in means)
    assert all(np.allclose(x, 0.25) for x in precisions)
    zeros = initial_pvifl_state(model_to_ndarrays(model), prior_std=1.0, prior_mean_mode="zero")
    zero_means, _ = unpack_pvifl(zeros, ParameterLayout.from_model(model))
    assert all(np.count_nonzero(x) == 0 for x in zero_means)


def test_cavity_removes_only_the_selected_clients_factor():
    state, layout = _state(num_clients=2, damping=1.0)
    state.eta1_factors[0, :] = 0.2
    state.eta2_factors[0, :] = -0.1
    state.eta1_factors[1, :] = -0.3
    state.eta2_factors[1, :] = -0.2

    cavity0 = state.cavity_arrays(0)
    means0, precision0 = unpack_pvifl(cavity0, layout)
    # q/t_0 = prior * t_1: eta1=-0.3, precision=1+0.4=1.4.
    assert np.allclose(np.concatenate([x.ravel() for x in means0]), -0.3 / 1.4, atol=1e-6)
    assert np.allclose(np.concatenate([x.ravel() for x in precision0]), 1.4, atol=1e-6)


def test_one_client_undamped_pvi_update_equals_local_posterior():
    state, layout = _state(num_clients=1, damping=1.0)
    local = _posterior(layout, mean_value=0.7, precision_value=3.0)
    proposal = state.propose_updates({0: local})
    local_means, local_precisions = unpack_pvifl(local, layout)
    global_means, global_precisions = unpack_pvifl(proposal.global_arrays, layout)
    for a, b in zip(local_means, global_means):
        assert np.allclose(a, b, atol=1e-6)
    for a, b in zip(local_precisions, global_precisions):
        assert np.allclose(a, b, atol=1e-6)


def test_synchronous_damping_matches_paper_natural_parameter_update():
    state, layout = _state(num_clients=1, damping=0.5)
    local = _posterior(layout, mean_value=2.0, precision_value=4.0)
    proposal = state.propose_updates({0: local})
    means, precisions = unpack_pvifl(proposal.global_arrays, layout)
    # Prior eta1=0, eta2=-0.5; local eta1=8, eta2=-2.
    # eta_t(new)=eta_t(old)+rho*(eta_q(local)-eta_q(old));
    # resulting global precision=2.5 and mean=4/2.5=1.6.
    assert np.allclose(np.concatenate([x.ravel() for x in means]), 1.6, atol=1e-5)
    assert np.allclose(np.concatenate([x.ravel() for x in precisions]), 2.5, atol=1e-5)
    # Proposals are transactional; the live factor table changes only on commit.
    assert np.count_nonzero(state.eta1_factors) == 0
    state.commit(proposal)
    assert np.count_nonzero(state.eta1_factors) > 0


def test_improper_synchronous_product_is_rejected_without_mutating_factors():
    state, layout = _state(num_clients=2, damping=1.0)
    almost_flat = _posterior(layout, mean_value=0.0, precision_value=1e-8)
    before1 = state.eta1_factors.copy()
    before2 = state.eta2_factors.copy()
    with pytest.raises(FloatingPointError, match="improper/out of bounds"):
        state.propose_updates({0: almost_flat, 1: almost_flat})
    assert np.array_equal(state.eta1_factors, before1)
    assert np.array_equal(state.eta2_factors, before2)


def test_synchronous_pvi_requires_every_client_once():
    state, layout = _state(num_clients=2)
    with pytest.raises(ValueError, match="exactly one update"):
        state.propose_updates({0: _posterior(layout, 0.0, 1.0)})
    with pytest.raises(ValueError, match="exactly one update"):
        state.propose_updates({0: _posterior(layout, 0.0, 1.0), 1: _posterior(layout, 0.0, 1.0), 2: _posterior(layout, 0.0, 1.0)})
