import numpy as np
import pytest
import torch
from torch import nn

from bayesfl.config import load_config
from bayesfl.experiment_state import RunState, load_resume_bundle
from bayesfl.posterior.packing import ParameterLayout, model_to_ndarrays
from bayesfl.posterior.pvifl import SynchronousPVIState, initial_pvifl_state


def test_locked_pvifl_profiles_keep_the_fola_data_conditions_and_epoch_cap():
    mnist = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    assert mnist.method == "pvifl"
    assert mnist.data.partition == {
        "type": "fixed_labels", "samples_per_client": 10, "labels_per_client": 1
    }
    assert mnist.federation.num_clients == mnist.federation.clients_per_round == 20
    assert mnist.training.local_epochs == 5
    assert mnist.training.local_epochs <= 10
    assert mnist.communication.downlink_mode == "unicast"
    assert "pvifl" in mnist.to_dict()

    # Adding the new dataclass field must not alter legacy resolved configs
    # or their existing resume fingerprints.
    legacy = load_config("scripts/configs/fola_mnist.yaml")
    assert "pvifl" not in legacy.to_dict()

    cifar = load_config("scripts/configs/pvifl/pvifl_cifar10_a0p01_f1.yaml")
    assert cifar.method == "pvifl"
    assert cifar.data.partition["type"] == "paper_dirichlet"
    assert cifar.data.partition["dirichlet_alpha"] == 0.01
    assert cifar.data.partition["local_data_fraction"] == 1.0
    assert cifar.federation.num_clients == cifar.federation.clients_per_round == 20
    assert cifar.training.local_epochs == 10
    assert cifar.training.local_epochs <= 10


def test_pvifl_rejects_partial_participation_and_epoch_over_ten(tmp_path):
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.federation.clients_per_round = 19
    with pytest.raises(ValueError, match="full client participation"):
        cfg.validate()
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.training.local_epochs = 11
    with pytest.raises(ValueError, match="E<=10"):
        cfg.validate()


def test_pvifl_factor_state_is_committed_and_restored_with_resume_checkpoint(tmp_path):
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    model = nn.Linear(2, 1)
    layout = ParameterLayout.from_model(model)
    initial = initial_pvifl_state(
        model_to_ndarrays(model),
        prior_std=cfg.pvifl.prior_std,
        prior_mean_mode=cfg.pvifl.prior_mean_mode,
    )
    run_dir = tmp_path / "pvifl_run"
    state = RunState(cfg, layout, initial, run_dir, partition_sha256="partition-test")
    prior_means, _ = __import__("bayesfl.posterior.pvifl", fromlist=["unpack_pvifl"]).unpack_pvifl(initial, layout)
    pvi = SynchronousPVIState(
        layout=layout,
        num_clients=cfg.federation.num_clients,
        prior_mean_arrays=prior_means,
        prior_std=cfg.pvifl.prior_std,
        damping=cfg.pvifl.damping,
        precision_min=cfg.pvifl.precision_min,
        precision_max=cfg.pvifl.precision_max,
    )
    state.auxiliary_arrays = pvi.checkpoint_arrays()
    state.auxiliary_metadata = {
        "method": "pvifl_synchronous", "num_clients": cfg.federation.num_clients,
        "dimension": pvi.dimension, "layout_id": state.layout_id,
        "factor_dtype": "float32", "damping": cfg.pvifl.damping,
    }
    state.save_resume({"accuracy": 0.5})

    saved, global_arrays = load_resume_bundle(run_dir)
    assert saved["round_id"] == 0
    assert len(global_arrays) == 2 * layout.size
    resumed = RunState(cfg, layout, initial, run_dir, partition_sha256="partition-test", resume=True)
    assert set(resumed.auxiliary_arrays) == {"pvi_eta1_factors", "pvi_eta2_factors"}
    restored = SynchronousPVIState(
        layout=layout,
        num_clients=cfg.federation.num_clients,
        prior_mean_arrays=prior_means,
        prior_std=cfg.pvifl.prior_std,
        damping=cfg.pvifl.damping,
        precision_min=cfg.pvifl.precision_min,
        precision_max=cfg.pvifl.precision_max,
        checkpoint_arrays=resumed.auxiliary_arrays,
    )
    restored.validate_global_matches(resumed.current)


def test_pvifl_dense_round_uses_client_cavities_and_commits_factor_table(tmp_path):
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.federation.num_clients = 2
    cfg.federation.clients_per_round = 2
    model = nn.Linear(2, 1)
    layout = ParameterLayout.from_model(model)
    initial = initial_pvifl_state(
        model_to_ndarrays(model),
        prior_std=cfg.pvifl.prior_std,
        prior_mean_mode=cfg.pvifl.prior_mean_mode,
    )
    state = RunState(cfg, layout, initial, tmp_path / "round_run", partition_sha256="pvi-round")
    from bayesfl.posterior.pvifl import SynchronousPVIState, unpack_pvifl
    prior_means, _ = unpack_pvifl(initial, layout)
    pvi = SynchronousPVIState(
        layout=layout, num_clients=2, prior_mean_arrays=prior_means,
        prior_std=cfg.pvifl.prior_std, damping=cfg.pvifl.damping,
        precision_min=cfg.pvifl.precision_min, precision_max=cfg.pvifl.precision_max,
    )
    state.auxiliary_arrays = pvi.checkpoint_arrays()
    state.prepare_round(1, ["0", "1"], state.current)
    updates = {
        0: [*([np.full(s, 0.1, np.float32) for s in layout.shapes]), *([np.full(s, 1.2, np.float32) for s in layout.shapes])],
        1: [*([np.full(s, -0.1, np.float32) for s in layout.shapes]), *([np.full(s, 1.1, np.float32) for s in layout.shapes])],
    }
    for cid in range(2):
        state.receive_packet(
            round_id=1, recipient_id=str(cid), arrays=updates[cid],
            metrics={"client_id": cid}, num_examples=5 + cid,
            expected_client_id=cid,
        )
    proposal = pvi.propose_updates(updates)
    state.finish_round(
        proposal.global_arrays, masks=[None, None], counts=[5, 6],
        client_metrics=[{"local_steps": 1}, {"local_steps": 1}],
    )
    pvi.commit(proposal)
    state.auxiliary_arrays = pvi.checkpoint_arrays()
    pvi.validate_global_matches(state.current)
    assert state.round_id == 1
    assert state.ledger.round_fields(1)["round_train_total_array_bytes"] > 0
    state.save_resume({"accuracy": 0.5})
