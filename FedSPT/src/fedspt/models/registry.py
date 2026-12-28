"""Model factories. Add a class here without changing learning or allocation."""
import torch
from .networks import ResNet20, LeNet, Tiny, copy_flat
from ..utils.randomness import isolated_torch

MODELS = {"resnet20": ResNet20, "lenet": LeNet, "tiny": Tiny}


def build_model(config, metadata, seed, bayesian=True, device="cpu"):
    factory = MODELS[config["model"]["name"]]
    l = config["learning"]
    args = dict(channels=metadata["channels"], classes=metadata["classes"], sigma0=l["sigma0"])
    with isolated_torch(seed, "cpu"):
        if config["model"]["initialization_order"] == "legacy":
            _ = factory(bayesian=False, **args)
        model = factory(bayesian=bayesian, **args)
    if bayesian and l["initialization"] == "prior":
        # Zero-centered prior: t_k=1 and q0=p. The explicit
        # centered_prior mode instead retains the seeded constructor means.
        with torch.no_grad():
            for p in model.means():
                p.zero_()
    return model.to(device)
