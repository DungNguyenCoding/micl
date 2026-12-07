import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bayesfl.config import load_config
from bayesfl.posterior.packing import ParameterLayout
from bayesfl.posterior.pvifl import unpack_pvifl
from bayesfl.training.pvifl import train_pvifl


def test_local_pvifl_update_is_finite_and_moves_from_cavity():
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.training.local_epochs = 2
    cfg.training.batch_size = 4
    cfg.pvifl.lr = 0.01
    model = nn.Linear(2, 2)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]]),
                      torch.tensor([0, 1, 0, 1])),
        batch_size=2,
        shuffle=False,
    )
    cavity_means = [p.detach().cpu().numpy().copy() for p in model.parameters()]
    cavity_precisions = [np.ones_like(a, dtype=np.float32) for a in cavity_means]
    updated, metrics = train_pvifl(
        model,
        loader,
        cfg,
        device=torch.device("cpu"),
        cavity_mean_arrays=cavity_means,
        cavity_precision_arrays=cavity_precisions,
        client_size=4,
    )
    means, precisions = unpack_pvifl(
        updated, ParameterLayout.from_model(model),
        precision_min=cfg.pvifl.precision_min,
        precision_max=cfg.pvifl.precision_max,
    )
    assert all(np.isfinite(x).all() for x in means + precisions)
    assert all(np.all(x > 0) for x in precisions)
    assert metrics["local_steps"] == 4
    assert metrics["local_epochs"] == 2
    assert metrics["pvi_kl_to_cavity"] >= 0
    assert metrics["train_loss"] > 0
    assert any(not np.array_equal(a, b) for a, b in zip(means, cavity_means))
