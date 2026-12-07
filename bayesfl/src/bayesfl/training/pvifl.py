"""Local mean-field variational update for synchronous PVI."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call
from torch.utils.data import DataLoader

from bayesfl.config import ExperimentConfig
from bayesfl.posterior.packing import ParameterLayout
from bayesfl.posterior.pvifl import pack_pvifl, unpack_pvifl


def _kl_diag_gaussian(
    means: Sequence[torch.Tensor],
    log_stds: Sequence[torch.Tensor],
    cavity_means: Sequence[torch.Tensor],
    cavity_precisions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """KL[N(mu_q,var_q) || N(mu_cav,var_cav)] summed over all parameters."""
    total = torch.zeros((), device=means[0].device, dtype=means[0].dtype)
    for mu, log_std, mu_c, precision_c in zip(
        means, log_stds, cavity_means, cavity_precisions
    ):
        var_q = torch.exp(2.0 * log_std)
        diff2 = (mu - mu_c).pow(2)
        # precision_c is the cavity's diagonal precision.
        total = total + 0.5 * torch.sum(
            -torch.log(precision_c) - 2.0 * log_std
            + precision_c * (var_q + diff2) - 1.0
        )
    return total


def _functional_forward(model: nn.Module, params: Sequence[torch.Tensor], x: torch.Tensor):
    parameter_map = {
        name: value
        for (name, _), value in zip(model.named_parameters(), params)
    }
    return functional_call(model, parameter_map, (x,))


def _paired_probe(model, means, log_stds, cavity_means, cavity_precisions,
                  batch, client_size, suffix, mc_samples=1):
    """Paired single-batch, single-MC diagnostic, not full-data ELBO.

    Reuse identical epsilon and input tensors before/after each local fit.
    Gradients are unclipped gradients of the actual summed-likelihood objective.
    No optimizer, data-loader or training RNG state is advanced by this probe.
    """
    x, y = batch
    generator = torch.Generator(device=x.device).manual_seed(314159)
    was_training = model.training
    model.eval()
    try:
        params = means + log_stds
        nll = torch.zeros((), device=x.device)
        g_nll = [None] * len(params)
        for _ in range(mc_samples):
            sampled = [mu + torch.exp(ls) * torch.randn(
                mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
            ) for mu, ls in zip(means, log_stds)]
            sample_nll = float(client_size) * F.cross_entropy(
                _functional_forward(model, sampled, x), y, reduction="mean"
            ) / float(mc_samples)
            grads = torch.autograd.grad(
                sample_nll, params, allow_unused=True
            )
            nll = nll + sample_nll.detach()
            g_nll = [
                a if b is None else b.detach() if a is None else a + b.detach()
                for a, b in zip(g_nll, grads)
            ]
        kl = _kl_diag_gaussian(means, log_stds, cavity_means, cavity_precisions)
        g_kl = torch.autograd.grad(kl, params, allow_unused=True)
        def l2(grads):
            total = torch.zeros((), device=x.device, dtype=torch.float64)
            for g in grads:
                if g is not None:
                    total = total + g.detach().to(torch.float64).square().sum()
            return float(total.sqrt().item())
        m = len(means)
        values = {
            "nll": float(nll.detach()), "kl": float(kl.detach()),
            "objective": float(nll.detach() + kl.detach()),
            "nll_mu_grad_l2": l2(g_nll[:m]),
            "nll_logstd_grad_l2": l2(g_nll[m:]),
            "kl_mu_grad_l2": l2(g_kl[:m]),
            "kl_logstd_grad_l2": l2(g_kl[m:]),
            "total_grad_l2": l2([a + b if a is not None and b is not None
                                  else a if b is None else b
                                  for a, b in zip(g_nll, g_kl)]),
        }
        if not all(np.isfinite(v) for v in values.values()):
            raise FloatingPointError("Nonfinite PVIFL diagnostic probe")
        return {f"pvi_diag_probe_{key}_{suffix}": val for key, val in values.items()}
    finally:
        model.train(was_training)


def train_pvifl(
    model: nn.Module,
    loader: DataLoader,
    cfg: ExperimentConfig,
    *,
    device: torch.device,
    cavity_mean_arrays: Sequence[np.ndarray],
    cavity_precision_arrays: Sequence[np.ndarray],
    client_size: int,
    initial_mean_arrays: Sequence[np.ndarray] | None = None,
    initial_precision_arrays: Sequence[np.ndarray] | None = None,
    first_block: bool = False,
) -> tuple[list[np.ndarray], Dict[str, float]]:
    """Optimise the client's local PVI free-energy for at most E local epochs.

    The stochastic objective is an unbiased minibatch estimate of
        E_q[sum_{n in D_k} log p(y_n|x_n,theta)] - KL(q || q_cavity).
    Thus the batch-mean cross entropy is multiplied by the full client size;
    the KL term is included once per stochastic gradient step, not divided by
    the number of clients or averaged into the likelihood.
    """
    if client_size <= 0:
        raise ValueError("PVIFL client_size must be positive")
    if cfg.training.local_epochs > 10:
        raise ValueError("PVIFL enforces the project local-epoch limit E<=10")

    names_and_params = list(model.named_parameters())
    params = [p for _, p in names_and_params]
    if len(params) != len(cavity_mean_arrays) or len(params) != len(cavity_precision_arrays):
        raise ValueError("PVIFL cavity does not match model parameter layout")

    cavity_means = [
        torch.as_tensor(a, device=device, dtype=p.dtype).detach()
        for p, a in zip(params, cavity_mean_arrays)
    ]
    cavity_precisions = [
        torch.as_tensor(a, device=device, dtype=p.dtype).detach()
        for p, a in zip(params, cavity_precision_arrays)
    ]
    if any(not torch.isfinite(p).all() or torch.any(p <= 0) for p in cavity_precisions):
        raise ValueError("PVIFL cavity precision must be finite and strictly positive")

    # Initialization is separate from the fixed KL/context distribution.
    if (initial_mean_arrays is None) != (initial_precision_arrays is None):
        raise ValueError("PVIFL initialization requires both means and precisions")
    if cfg.pvifl.local_init == "global" and initial_mean_arrays is None:
        raise ValueError("Global PVIFL initialization requires the previous posterior")
    if initial_mean_arrays is None:
        init_means, init_precisions = cavity_means, cavity_precisions
    else:
        # Validate shape, float32 wire format, finiteness and precision bounds.
        unpack_pvifl(
            list(initial_mean_arrays) + list(initial_precision_arrays),
            ParameterLayout.from_model(model),
            precision_min=cfg.pvifl.precision_min,
            precision_max=cfg.pvifl.precision_max,
        )
        init_means = [torch.as_tensor(a, device=device, dtype=p.dtype).detach()
                      for a, p in zip(initial_mean_arrays, params)]
        init_precisions = [torch.as_tensor(a, device=device, dtype=p.dtype).detach()
                           for a, p in zip(initial_precision_arrays, params)]
    if first_block and cfg.pvifl.first_init_std is not None:
        init_precisions = [
            torch.full_like(p, 1.0 / float(cfg.pvifl.first_init_std)**2)
            for p in init_precisions
        ]
    q_means = [nn.Parameter(mu.detach().clone()) for mu in init_means]
    q_log_stds = [
        nn.Parameter(-0.5 * torch.log(precision).detach().clone())
        for precision in init_precisions
    ]
    optim_params = q_means + q_log_stds
    if cfg.pvifl.logstd_lr is not None:
        optim_params = [
            {"params": q_means, "lr": float(cfg.pvifl.lr)},
            {"params": q_log_stds, "lr": float(cfg.pvifl.logstd_lr)},
        ]
    if cfg.pvifl.optimizer == "adam":
        optimizer = torch.optim.Adam(
            optim_params,
            lr=float(cfg.pvifl.lr),
            eps=float(cfg.pvifl.optimizer_eps),
        )
    elif cfg.pvifl.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            optim_params,
            lr=float(cfg.pvifl.lr),
            momentum=0.0,
            weight_decay=0.0,
        )
    else:
        raise ValueError(
            f"Unsupported PVIFL optimizer: {cfg.pvifl.optimizer}"
        )
    min_log_std = max(
        float(cfg.pvifl.log_std_min),
        -0.5 * np.log(float(cfg.pvifl.precision_max)),
    )
    max_log_std = min(
        float(cfg.pvifl.log_std_max),
        -0.5 * np.log(float(cfg.pvifl.precision_min)),
    )
    if min_log_std >= max_log_std:
        raise ValueError("PVIFL log_std bounds are inconsistent with precision bounds")

    objective_sum = 0.0
    nll_sum = 0.0
    kl_sum = 0.0
    seen = 0
    correct = 0
    steps = 0
    mc = int(cfg.pvifl.mc_train)
    clip = (
        cfg.pvifl.grad_clip_norm
        if cfg.pvifl.grad_clip_norm is not None
        else cfg.training.grad_clip_norm
    )

    diagnostic_metrics: Dict[str, float] = {}
    probe_batch = None
    model.train()
    for _epoch in range(cfg.training.local_epochs):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if cfg.pvifl.diagnostics and probe_batch is None:
                # Reuse the first actual augmented training minibatch; do not
                # advance the loader or the random stream used by optimization.
                probe_batch = (x.detach(), y.detach())
                diagnostic_metrics.update(_paired_probe(
                    model, q_means, q_log_stds, cavity_means, cavity_precisions,
                    probe_batch, client_size, "before",
                    mc_samples=cfg.pvifl.probe_mc,
                ))
            optimizer.zero_grad(set_to_none=True)

            expected_log_likelihood = torch.zeros((), device=device)
            mean_logits = None
            for sample_index in range(mc):
                sampled_params = [
                    mu + torch.exp(log_std) * torch.randn_like(mu)
                    for mu, log_std in zip(q_means, q_log_stds)
                ]
                logits = _functional_forward(model, sampled_params, x)
                expected_log_likelihood = expected_log_likelihood - (
                    float(client_size) * F.cross_entropy(logits, y, reduction="mean") / float(mc)
                )
                if sample_index == 0:
                    mean_logits = logits.detach()

            kl = _kl_diag_gaussian(
                q_means, q_log_stds, cavity_means, cavity_precisions
            )
            # expected_log_likelihood stores E_q[sum log p(y|x,theta)]
            # (a non-positive quantity). Minimise its negative plus KL.
            objective = -expected_log_likelihood + kl
            if not torch.isfinite(objective):
                raise FloatingPointError("PVIFL local free-energy became nonfinite")
            objective.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(q_means + q_log_stds, float(clip))
            optimizer.step()
            with torch.no_grad():
                for log_std in q_log_stds:
                    log_std.clamp_(min_log_std, max_log_std)

            batch = int(y.numel())
            objective_sum += float(objective.detach())
            nll_sum += float((-expected_log_likelihood / max(1, client_size)).detach())
            kl_sum += float(kl.detach())
            if mean_logits is not None:
                correct += int((mean_logits.argmax(dim=1) == y).sum())
            seen += batch
            steps += 1

    if probe_batch is not None:
        diagnostic_metrics.update(_paired_probe(
            model, q_means, q_log_stds, cavity_means, cavity_precisions,
            probe_batch, client_size, "after",
            mc_samples=cfg.pvifl.probe_mc,
        ))
        for key in ("objective", "nll", "kl"):
            diagnostic_metrics[f"pvi_diag_probe_{key}_change"] = (
                diagnostic_metrics[f"pvi_diag_probe_{key}_after"]
                - diagnostic_metrics[f"pvi_diag_probe_{key}_before"]
            )
    with torch.no_grad():
        mean_arrays = [p.detach().cpu().numpy().astype(np.float32) for p in q_means]
        precision_arrays = [
            torch.exp(-2.0 * log_std).clamp(
                min=float(cfg.pvifl.precision_min),
                max=float(cfg.pvifl.precision_max),
            ).detach().cpu().numpy().astype(np.float32)
            for log_std in q_log_stds
        ]
    packed = pack_pvifl(mean_arrays, precision_arrays)
    unpack_pvifl(
        packed,
        ParameterLayout.from_model(model),
        precision_min=cfg.pvifl.precision_min,
        precision_max=cfg.pvifl.precision_max,
    )
    total_elements = sum(int(p.numel()) for p in q_means)
    std_sum = sum(float(np.exp(p.detach().cpu().numpy()).sum()) for p in q_log_stds)
    mean_std = std_sum / max(1, total_elements)
    return packed, {
        **diagnostic_metrics,
        "train_loss": objective_sum / max(1, steps),
        "pvi_negative_elbo": objective_sum / max(1, steps),
        "pvi_elbo": -objective_sum / max(1, steps),
        "task_loss": nll_sum / max(1, steps),
        "pvi_expected_log_likelihood": -float(client_size) * nll_sum / max(1, steps),
        "pvi_kl_to_cavity": kl_sum / max(1, steps),
        "train_accuracy": correct / max(1, seen),
        "pvi_posterior_std_mean": mean_std,
        "pvi_posterior_precision_min": min(float(np.min(a)) for a in precision_arrays),
        "pvi_posterior_precision_max": max(float(np.max(a)) for a in precision_arrays),
        "pvi_client_size": float(client_size),
        "lr": float(cfg.pvifl.lr),
        "local_steps": float(steps),
        "local_epochs": float(cfg.training.local_epochs),
        "mc_train": float(mc),
        "pvi_parameter_count": float(total_elements),
    }
