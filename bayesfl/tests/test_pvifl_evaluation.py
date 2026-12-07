import logging

import torch
from torch.utils.data import DataLoader, TensorDataset

from bayesfl.config import load_config
from bayesfl.evaluation import CentralEvaluator
from bayesfl.models.factory import initialize_model
from bayesfl.posterior.packing import model_to_ndarrays
from bayesfl.posterior.pvifl import initial_pvifl_state


def test_pvifl_evaluator_reports_predictive_and_mean_network_accuracy(tmp_path):
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.runtime.central_eval_device = "cpu"
    cfg.pvifl.mc_eval = 2
    cfg.output.checkpoint_every = 1
    model = initialize_model(cfg)
    arrays = initial_pvifl_state(
        model_to_ndarrays(model),
        prior_std=cfg.pvifl.prior_std,
        prior_mean_mode=cfg.pvifl.prior_mean_mode,
    )
    loader = DataLoader(
        TensorDataset(torch.randn(3, 1, 28, 28), torch.tensor([0, 1, 2])),
        batch_size=2,
        shuffle=False,
    )
    run_dir = tmp_path / "run"
    for name in ("metrics", "posterior", "reliability", "checkpoints"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    evaluator = CentralEvaluator(
        cfg, loader, run_dir,
        logger=logging.getLogger("pvifl-test"),
        state=None,
    )
    loss, metrics = evaluator.evaluate(0, arrays)
    assert torch.isfinite(torch.tensor(loss))
    assert "accuracy" in metrics
    assert "pvifl_mean_accuracy" in metrics
    assert "pvifl_mc_accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["pvifl_mean_accuracy"] <= 1.0
    assert (run_dir / "checkpoints" / "global_round_0000.npz").is_file()
