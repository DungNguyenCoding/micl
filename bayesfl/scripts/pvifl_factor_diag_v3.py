#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import zipfile

from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import yaml
import pvifl_learning_diag_queue as old

CONFIG = ROOT / "scripts/configs/pvifl_factor_diag_v3"
REPORT = ROOT / "reports/pvifl_factor_diag_v3"
LOGS = ROOT / "logs/pvifl_factor_diag_v3"

DATASETS = ("cifar10", "mnist")

BLOCKS = 50
SYNC_PER_BLOCK = 10
EPOCHS = 5
GRAD_MC = 4

NG_RHO = 0.01
NG_KL_LIMIT = 0.001
MAX_BACKTRACKS = 24


# ============================================================
# CONFIGURATION AND PARTITION VALIDATION
# ============================================================

def verify_import():
    import bayesfl.config as m

    expected = ROOT / "src/bayesfl/config.py"

    if Path(m.__file__).resolve() != expected.resolve():
        raise RuntimeError(
            f"Wrong bayesfl imported: {m.__file__}"
        )


def selected_base(dataset):
    path = (
        ROOT / "scripts/configs/pvifl_diag_v2" /
        f"{dataset}_c05_new_rho005.yaml"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Previous selected configuration missing: {path}"
        )

    raw = yaml.safe_load(path.read_text())

    assert raw["method"] == "pvifl"
    assert raw["data"]["dataset"] == dataset
    assert raw["runtime"]["seed"] == 0
    assert raw["pvifl"]["prior_mean_mode"] == "model_init"
    assert raw["federation"]["num_clients"] == 20
    assert raw["federation"]["clients_per_round"] == 20
    assert raw["training"]["local_epochs"] == 5
    assert raw["pvifl"]["prior_std"] == 0.30
    assert raw["pvifl"]["first_init_std"] == 0.03

    if dataset == "mnist":
        assert raw["pvifl"]["optimizer"] == "adam"
        assert raw["pvifl"]["lr"] == 0.0005
        assert math.isclose(
            raw["pvifl"]["logstd_lr"], 0.00005
        )
    else:
        assert raw["pvifl"]["optimizer"] == "sgd"
        assert raw["pvifl"]["lr"] == 0.01
        assert raw["pvifl"]["mc_train"] == 4

    return raw


def make_plan():
    from bayesfl.config import load_config

    plan = []

    arms = [
        ("b01_warm_rho0025", "federated", "warm_pvi", "tight", .025),
        ("b02_warm_rho005", "federated", "warm_pvi", "tight", .05),
        ("c01_dgvi_broad", "gradient", "dgvi", "broad", None),
        ("c02_dgvi_tight", "gradient", "dgvi", "tight", None),
        ("d01_ngpvi_broad", "gradient", "ngpvi", "broad", NG_RHO),
        ("d02_ngpvi_tight", "gradient", "ngpvi", "tight", NG_RHO),
    ]

    for dataset in DATASETS:
        base = selected_base(dataset)

        ref = (
            ROOT / "scripts/configs/pvifl_diag_v2" /
            f"{dataset}_c05_new_rho005.yaml"
        )

        old.check_partition(load_config(ref), dataset)

        for arm, kind, algorithm, init, rho in arms:
            raw = copy.deepcopy(base)

            name = (
                f"pvifl_factor_diag_v3_"
                f"{dataset}_{arm}_seed0"
            )

            raw["run_name"] = name
            raw["training"]["rounds"] = BLOCKS
            raw["training"]["local_epochs"] = EPOCHS

            p = raw["pvifl"]

            p["local_init"] = "global"
            p["diagnostics"] = True
            p["probe_mc"] = 4

            p["first_init_std"] = (
                .03 if init == "tight" else None
            )

            if rho is not None:
                p["damping"] = rho

            if kind == "gradient":
                p["mc_train"] = GRAD_MC

            path = CONFIG / f"{dataset}_{arm}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)

            if path.exists():
                if yaml.safe_load(path.read_text()) != raw:
                    raise RuntimeError(
                        f"Conflicting config: {path}"
                    )
            else:
                path.write_text(
                    yaml.safe_dump(raw, sort_keys=False)
                )

            cfg = load_config(path)
            sha, d, n = old.EXPECTED[dataset]

            plan.append({
                "dataset": dataset,
                "arm": arm,
                "kind": kind,
                "algorithm": algorithm,
                "initialization": init,
                "run_name": name,
                "config": str(path.relative_to(ROOT)),
                "output_root": str(
                    (ROOT / cfg.output.outputs_dir).resolve()
                ),
                "rounds": BLOCKS,
                "epochs": EPOCHS,
                "local_init": "global",
                "optimizer": cfg.pvifl.optimizer,
                "lr": cfg.pvifl.lr,
                "logstd_lr": cfg.pvifl.logstd_lr,
                "prior_std": cfg.pvifl.prior_std,
                "first_init_std": cfg.pvifl.first_init_std,
                "mc_train": cfg.pvifl.mc_train,
                "damping": rho,
                "batch_size": cfg.training.batch_size,
                "seed": cfg.runtime.seed,
                "dimension": d,
                "partition_sha256": sha,
                "num_examples": n,

                # Only the existing Flower warm-start
                # experiments use the communication ledger.
                "expected_payload_per_round": (
                    24 * d * 20
                    if kind == "federated" else None
                ),
                "sync_steps": (
                    BLOCKS * SYNC_PER_BLOCK
                    if kind == "gradient" else None
                ),
            })

    old.atomic_json(CONFIG / "manifest.json", plan)
    old.write_table(CONFIG / "manifest.csv", plan)

    return plan


def load_plan():
    return json.loads(
        (CONFIG / "manifest.json").read_text()
    )


# ============================================================
# A. KL-ONLY CONTROL
# ============================================================

def scalar_kl_optimize(
    init_s, cavity_tau, steps, lr,
    optimizer, eps, dimension, clip,
    lo, hi
):
    """
    Scalar symmetric KL-only optimization.

    Every coordinate begins with identical std.
    All means remain at their cavity means.
    Therefore the log-std gradients are identical.

    Uses the actual number of local optimizer steps,
    and approximates the same global gradient clipping.
    """
    s = init_s
    m = 0.0
    v = 0.0

    for j in range(1, steps + 1):
        g = cavity_tau * math.exp(2.0 * s) - 1.0

        if clip is not None:
            norm = math.sqrt(dimension) * abs(g)
            g *= min(1.0, clip / (norm + 1e-6))

        if optimizer == "adam":
            m = .9 * m + .1 * g
            v = .999 * v + .001 * g * g

            mh = m / (1.0 - .9**j)
            vh = v / (1.0 - .999**j)

            s -= lr * mh / (math.sqrt(vh) + eps)
        else:
            s -= lr * g

        s = min(hi, max(lo, s))

    return math.exp(-2.0 * s)


def kl_only_control():
    import numpy as np

    from bayesfl.config import load_config
    from bayesfl.data.datasets import partition_stem
    from bayesfl.data.partition import load_partition

    rows = []

    for dataset in DATASETS:
        raw = selected_base(dataset)

        path = (
            ROOT / "scripts/configs/pvifl_diag_v2" /
            f"{dataset}_c05_new_rho005.yaml"
        )

        cfg = load_config(path)
        old.check_partition(cfg, dataset)

        parts = load_partition(
            ROOT / cfg.output.outputs_dir / "partitions" /
            f"{partition_stem(cfg)}.npz"
        )

        _, d, _ = old.EXPECTED[dataset]

        steps = [
            EPOCHS * math.ceil(
                len(p) / cfg.training.batch_size
            )
            for p in parts
        ]

        prior_tau = 1.0 / cfg.pvifl.prior_std**2
        init_tau = 1.0 / cfg.pvifl.first_init_std**2

        lr = (
            cfg.pvifl.logstd_lr
            if cfg.pvifl.logstd_lr is not None
            else cfg.pvifl.lr
        )

        clip = (
            cfg.pvifl.grad_clip_norm
            if cfg.pvifl.grad_clip_norm is not None
            else cfg.training.grad_clip_norm
        )

        lo = max(
            cfg.pvifl.log_std_min,
            -.5 * math.log(cfg.pvifl.precision_max)
        )
        hi = min(
            cfg.pvifl.log_std_max,
            -.5 * math.log(cfg.pvifl.precision_min)
        )

        for mode in ("cavity", "global"):
            for rho in (.025, .05):
                factors = np.zeros(20, dtype=np.float64)

                for rnd in range(1, BLOCKS + 1):
                    global_tau = (
                        prior_tau + factors.sum()
                    )

                    cavities = global_tau - factors

                    if (
                        global_tau <= 0
                        or np.any(cavities <= 0)
                    ):
                        raise FloatingPointError(
                            "Improper KL-only cavity"
                        )

                    local_tau = []

                    for k in range(20):
                        start_tau = (
                            init_tau if rnd == 1
                            else global_tau if mode == "global"
                            else cavities[k]
                        )

                        t = scalar_kl_optimize(
                            -.5 * math.log(start_tau),
                            float(cavities[k]),
                            steps[k],
                            lr,
                            cfg.pvifl.optimizer,
                            cfg.pvifl.optimizer_eps,
                            d,
                            clip,
                            lo,
                            hi,
                        )

                        local_tau.append(t)

                    factors += rho * (
                        np.asarray(local_tau) - global_tau
                    )

                    new_tau = prior_tau + factors.sum()

                    if not math.isfinite(new_tau) or new_tau <= 0:
                        raise FloatingPointError(
                            "Improper KL-only global posterior"
                        )

                    rows.append({
                        "dataset": dataset,
                        "initialization": mode,
                        "damping": rho,
                        "round": rnd,
                        "prior_precision": prior_tau,
                        "global_precision": float(new_tau),
                        "global_std": float(1 / np.sqrt(new_tau)),
                        "factor_precision_sum": float(factors.sum()),
                        "mean_local_precision": float(np.mean(local_tau)),
                        "zero_step_round1_precision": (
                            prior_tau
                            + 20 * rho * (init_tau - prior_tau)
                        ),
                        "likelihood_used": False,
                    })

    old.write_table(REPORT / "kl_only_control.csv", rows)

    print("PASS: KL-only controls", flush=True)


# ============================================================
# D. NATURAL-GRADIENT UTILITIES
# ============================================================

def natural_target(mu, logstd, grad_mu, grad_logstd):
    """
    Negative expected log-likelihood gradient converted
    into a Gaussian likelihood-factor natural target.

    Uses (eta1, tau), with eta2 = -tau/2.
    """
    variance_inv = (-2.0 * logstd.double()).exp()

    tau_target = (
        grad_logstd.double() * variance_inv
    )

    eta1_target = (
        mu.double() * tau_target - grad_mu.double()
    )

    return eta1_target, tau_target


def safe_factor_update(
    prior_eta1, prior_tau,
    site_eta1, site_tau,
    target_eta1, target_tau,
    rho, precision_lo, precision_hi,
    kl_limit=NG_KL_LIMIT
):
    """
    Joint backtracking for signed Gaussian factor updates.

    No positivity constraint is imposed on individual
    likelihood factors. The global and every cavity
    must instead remain proper.
    """
    import torch

    old_tau = prior_tau + site_tau.sum(dim=0)
    old_eta1 = prior_eta1 + site_eta1.sum(dim=0)
    old_mu = old_eta1 / old_tau

    de = target_eta1 - site_eta1
    dt = target_tau - site_tau

    alpha = float(rho)

    for backtracks in range(MAX_BACKTRACKS + 1):
        a = site_eta1 + alpha * de
        t = site_tau + alpha * dt

        global_tau = prior_tau + t.sum(dim=0)
        global_eta1 = prior_eta1 + a.sum(dim=0)

        cavity_tau = global_tau.unsqueeze(0) - t
        cavity_eta1 = global_eta1.unsqueeze(0) - a

        valid = (
            torch.isfinite(global_tau).all()
            and torch.isfinite(global_eta1).all()
            and torch.isfinite(cavity_tau).all()
            and torch.isfinite(cavity_eta1).all()
            and (global_tau >= precision_lo).all()
            and (global_tau <= precision_hi).all()
            and (cavity_tau >= precision_lo).all()
            and (cavity_tau <= precision_hi).all()
        )

        if valid:
            new_mu = global_eta1 / global_tau

            if (
                torch.isfinite(new_mu).all()
                and torch.isfinite(
                    cavity_eta1 / cavity_tau
                ).all()
            ):
                ratio = old_tau / global_tau

                kl = .5 * (
                    ratio - 1.0 - ratio.log()
                    + old_tau * (new_mu - old_mu).square()
                ).mean()

                kl_value = float(kl.item())

                if (
                    math.isfinite(kl_value)
                    and kl_value <= kl_limit
                ):
                    return (
                        a, t, new_mu, global_tau,
                        alpha, backtracks, kl_value
                    )

        alpha *= .5

    # Preserve the previous proper state on rejection.
    return (
        site_eta1, site_tau,
        old_mu, old_tau,
        0.0, MAX_BACKTRACKS + 1, 0.0
    )


# ============================================================
# C/D. DISTRIBUTED GLOBAL VI AND NATURAL-GRADIENT PVI
# ============================================================

def gradient_experiment(job):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from torch import nn
    from torch.func import functional_call

    from bayesfl.config import load_config

    import pvifl_central_vi_diag as central

    cfg = load_config(ROOT / job["config"])
    algorithm = job["algorithm"]

    assert algorithm in {"dgvi", "ngpvi"}

    old.check_partition(cfg, job["dataset"])

    torch.set_num_threads(
        max(1, int(cfg.runtime.torch_num_threads))
    )
    central.seed_everything(cfg.runtime.seed)

    path, metadata = central.prepare_partition(cfg)
    parts = central.load_partition(path)

    assert central._hash_partitions(parts) == \
        job["partition_sha256"]

    assert metadata["sha256"] == job["partition_sha256"]

    assert sum(map(len, parts)) == job["num_examples"]

    dataset = central._cached_transformed_dataset(
        *central._dataset_args(cfg, train=True)
    )

    run, log_path = central.create_run_paths(cfg)
    logger = central.setup_logging(log_path)

    logger.info("Run directory: %s", run)

    central.save_resolved_config(cfg, run)
    central.save_environment(run)

    shutil.copy2(
        ROOT / job["config"],
        run / "source_config.yaml"
    )

    old.atomic_json(
        run / "partition_metadata.json", metadata
    )

    device = central.resolve_device("auto")
    model = central.initialize_model(cfg).to(device)

    model.train()

    # The existing architectures should not contain
    # mutable BatchNorm running statistics.
    for name, _ in model.named_buffers():
        if "running_mean" in name or "running_var" in name:
            raise RuntimeError(
                "Mutable BatchNorm state is not supported "
                "by this logical-client control"
            )

    named = list(model.named_parameters())

    names = [name for name, _ in named]
    shapes = [p.shape for _, p in named]
    sizes = [p.numel() for _, p in named]

    mu0 = torch.cat([
        p.detach().reshape(-1) for _, p in named
    ])

    d = int(mu0.numel())
    K = len(parts)

    assert d == job["dimension"]
    assert K == 20

    prior_tau = 1.0 / cfg.pvifl.prior_std**2

    init_std = (
        cfg.pvifl.first_init_std
        if job["initialization"] == "tight"
        else cfg.pvifl.prior_std
    )

    mu = nn.Parameter(mu0.clone())
    ls = nn.Parameter(
        torch.full_like(mu0, math.log(init_std))
    )

    lo = max(
        cfg.pvifl.log_std_min,
        -.5 * math.log(cfg.pvifl.precision_max)
    )
    hi = min(
        cfg.pvifl.log_std_max,
        -.5 * math.log(cfg.pvifl.precision_min)
    )

    precision_lo = math.exp(-2 * hi)
    precision_hi = math.exp(-2 * lo)

    std_lr = (
        cfg.pvifl.logstd_lr
        if cfg.pvifl.logstd_lr is not None
        else cfg.pvifl.lr
    )

    clip = (
        cfg.pvifl.grad_clip_norm
        if cfg.pvifl.grad_clip_norm is not None
        else cfg.training.grad_clip_norm
    )

    optimizer = None
    site_eta1 = site_tau = None

    if algorithm == "dgvi":
        groups = [
            {"params": [mu], "lr": cfg.pvifl.lr},
            {"params": [ls], "lr": std_lr},
        ]

        if cfg.pvifl.optimizer == "adam":
            optimizer = torch.optim.Adam(
                groups,
                eps=cfg.pvifl.optimizer_eps
            )
        else:
            optimizer = torch.optim.SGD(
                groups,
                momentum=0.0,
                weight_decay=0.0
            )

    else:
        # Natural-gradient PVI maintains explicit sites.
        #
        # Broad initialization: all sites initially zero.
        #
        # Tight initialization: explicit artificial initial
        # site guesses whose product with the prior
        # reconstructs the selected tight global posterior.
        # These are NOT claimed to be learned from data.
        site_precision = (
            1.0 / init_std**2 - prior_tau
        ) / K

        site_tau = torch.full(
            (K, d),
            site_precision,
            dtype=torch.float64,
            device=device
        )

        site_eta1 = (
            site_tau * mu0.double().unsqueeze(0)
        )

    prior_eta1 = prior_tau * mu0.double()

    old.atomic_json(
        run / "gradient_protocol.json",
        {
            "algorithm": algorithm,
            "partition_sha256": job["partition_sha256"],
            "prior_std": cfg.pvifl.prior_std,
            "initial_std": init_std,
            "initial_artificial_sites": (
                algorithm == "ngpvi"
                and job["initialization"] == "tight"
            ),
            "steps_per_evaluation_block": SYNC_PER_BLOCK,
            "total_sync_steps": BLOCKS * SYNC_PER_BLOCK,
            "client_minibatch_sampling": "uniform_without_replacement",
            "client_likelihood_scale": "N_k",
            "mc_train": GRAD_MC,
            "server_optimizer_persistent": algorithm == "dgvi",
            "server_gradient_clipping": (
                clip if algorithm == "dgvi" else None
            ),
            "natural_damping": (
                NG_RHO if algorithm == "ngpvi" else None
            ),
            "natural_kl_per_coordinate_limit": NG_KL_LIMIT,
            "actual_flower_transport": False,
            "communication_accounting": "not_applicable",
        }
    )

    evaluator = central.CentralEvaluator(
        cfg,
        central.load_test_loader(cfg),
        run,
        logger=logger,
        state=None
    )

    step_recorder = central.CsvRecorder(
        run / "metrics/gradient_steps.csv"
    )

    block_recorder = central.CsvRecorder(
        run / "metrics/round_train_metrics.csv"
    )

    def wire_arrays():
        with torch.no_grad():
            a = mu.detach().cpu().numpy()
            t = (-2 * ls.detach()).exp().cpu().numpy()

            result = []
            offset = 0

            for shape, size in zip(shapes, sizes):
                result.append(
                    a[offset:offset + size]
                    .reshape(shape).astype(np.float32)
                )
                offset += size

            offset = 0

            for shape, size in zip(shapes, sizes):
                result.append(
                    t[offset:offset + size]
                    .reshape(shape).astype(np.float32)
                )
                offset += size

            return result

    def client_gradient(cid, step):
        part = np.asarray(parts[cid])

        rng = np.random.default_rng(
            np.random.SeedSequence([
                cfg.runtime.seed, step, cid
            ])
        )

        batch = min(
            cfg.training.batch_size, len(part)
        )

        positions = rng.choice(
            len(part), size=batch, replace=False
        )

        samples = [
            dataset[int(part[i])]
            for i in positions
        ]

        x = torch.stack([
            a for a, _ in samples
        ]).to(device)

        y = torch.as_tensor(
            [int(b) for _, b in samples],
            dtype=torch.long,
            device=device
        )

        gen = torch.Generator(device=device)

        gen.manual_seed(
            cfg.runtime.seed
            + 100_003 * step
            + 1009 * cid
        )

        gm = torch.zeros_like(mu)
        gs = torch.zeros_like(ls)
        nll = 0.0

        for _ in range(GRAD_MC):
            epsilon = torch.randn(
                mu.shape,
                device=device,
                dtype=mu.dtype,
                generator=gen
            )

            w = mu + ls.exp() * epsilon

            parameter_map = {
                name: arr.reshape(shape)
                for name, arr, shape in zip(
                    names, w.split(sizes), shapes
                )
            }

            logits = functional_call(
                model, parameter_map, (x,)
            )

            # Estimate the full local summed likelihood.
            loss = (
                len(part)
                * F.cross_entropy(logits, y)
                / GRAD_MC
            )

            a, b = torch.autograd.grad(
                loss, (mu, ls)
            )

            gm += a.detach()
            gs += b.detach()

            nll += float(loss.detach())

        if not (
            torch.isfinite(gm).all()
            and torch.isfinite(gs).all()
            and math.isfinite(nll)
        ):
            raise FloatingPointError(
                "Nonfinite client likelihood gradient"
            )

        return gm, gs, nll, batch

    evaluator.evaluate(0, wire_arrays())

    total_examples = 0
    total_rejected = 0
    total_backtracks = 0

    for step in range(
        1, BLOCKS * SYNC_PER_BLOCK + 1
    ):
        central.seed_everything(
            cfg.runtime.seed + 10_007 * step
        )

        model.train()

        old_mu = mu.detach().clone()

        sum_mu = torch.zeros_like(mu)
        sum_ls = torch.zeros_like(ls)

        nll_sum = 0.0
        examples = 0

        if algorithm == "ngpvi":
            target_eta1 = torch.empty_like(site_eta1)
            target_tau = torch.empty_like(site_tau)

        for cid in range(K):
            gm, gs, nll, batch = client_gradient(
                cid, step
            )

            sum_mu += gm
            sum_ls += gs

            nll_sum += nll
            examples += batch

            if algorithm == "ngpvi":
                a, t = natural_target(
                    mu.detach(), ls.detach(),
                    gm, gs
                )

                target_eta1[cid] = a
                target_tau[cid] = t

        total_examples += examples

        accepted = None
        backtracks = 0
        step_kl = None

        if algorithm == "dgvi":
            # Add the global prior KL gradient exactly once.
            #
            # Each client has contributed only its
            # own summed likelihood gradient.
            with torch.no_grad():
                gmu = (
                    sum_mu
                    + prior_tau * (mu - mu0)
                )

                gls = (
                    sum_ls
                    + prior_tau * (2 * ls).exp()
                    - 1.0
                )

            optimizer.zero_grad(set_to_none=True)

            mu.grad = gmu.detach()
            ls.grad = gls.detach()

            if clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [mu, ls],
                    clip,
                    error_if_nonfinite=True
                )

            optimizer.step()

            with torch.no_grad():
                ls.clamp_(lo, hi)

        else:
            (
                site_eta1, site_tau,
                new_mu, new_tau,
                accepted, backtracks, step_kl
            ) = safe_factor_update(
                prior_eta1,
                prior_tau,
                site_eta1,
                site_tau,
                target_eta1,
                target_tau,
                NG_RHO,
                precision_lo,
                precision_hi,
            )

            with torch.no_grad():
                mu.copy_(new_mu.to(mu.dtype))
                ls.copy_(
                    (-.5 * new_tau.log()).to(ls.dtype)
                )

            total_rejected += int(accepted == 0.0)
            total_backtracks += backtracks

        with torch.no_grad():
            var = (2 * ls.double()).exp()
            tau = 1.0 / var

            if not (
                torch.isfinite(mu).all()
                and torch.isfinite(tau).all()
                and (tau > 0).all()
            ):
                raise FloatingPointError(
                    "Improper global variational posterior"
                )

            ratio = prior_tau * var

            kl_prior = .5 * (
                ratio - 1.0 - ratio.log()
                + prior_tau * (
                    mu.double() - mu0.double()
                ).square()
            ).sum()

            record = {
                "sync_step": step,
                "examples_this_step": examples,
                "cumulative_examples_seen": total_examples,
                "likelihood_nll_estimate": nll_sum,
                "kl_to_prior": float(kl_prior.item()),
                "global_objective_estimate":
                    nll_sum + float(kl_prior.item()),
                "likelihood_mu_grad_l2":
                    float(sum_mu.norm().item()),
                "likelihood_logstd_grad_l2":
                    float(sum_ls.norm().item()),
                "global_mean_step_rms":
                    float(
                        (mu - old_mu).square()
                        .mean().sqrt().item()
                    ),
                "global_mean_from_prior_rms":
                    float(
                        (mu - mu0).square()
                        .mean().sqrt().item()
                    ),
                "global_std_mean":
                    float(var.sqrt().mean().item()),
                "global_precision_min":
                    float(tau.min().item()),
                "global_precision_max":
                    float(tau.max().item()),
                "accepted_damping": accepted,
                "backtracks": backtracks,
                "step_kl_per_coordinate": step_kl,
                "cumulative_rejected_steps": total_rejected,
                "cumulative_backtracks": total_backtracks,
            }

            if algorithm == "ngpvi":
                cavities = (
                    prior_tau
                    + site_tau.sum(dim=0).unsqueeze(0)
                    - site_tau
                )

                record.update({
                    "cavity_precision_min":
                        float(cavities.min().item()),
                    "cavity_precision_max":
                        float(cavities.max().item()),
                    "negative_site_precision_fraction":
                        float(
                            (site_tau < 0)
                            .double().mean().item()
                        ),
                })

        step_recorder.append(record)

        if step % SYNC_PER_BLOCK == 0:
            block = step // SYNC_PER_BLOCK

            block_recorder.append({
                "round": block,
                **record
            })

            evaluator.evaluate(
                block, wire_arrays()
            )

            logger.info(
                "Block %d complete: sync=%d examples=%d "
                "rejected=%d",
                block, step, total_examples, total_rejected
            )

    arrays = wire_arrays()

    np.savez_compressed(
        run / "checkpoints" / "factor_diag_final.npz",
        **{
            f"array_{i:04d}": a
            for i, a in enumerate(arrays)
        }
    )

    if algorithm == "ngpvi":
        np.savez_compressed(
            run / "checkpoints" / "factor_diag_sites.npz",
            eta1=site_eta1.detach().cpu().numpy(),
            tau=site_tau.detach().cpu().numpy(),
        )

    logger.info(
        "Gradient diagnostic finished successfully: %s",
        run
    )


# ============================================================
# VALIDATION
# ============================================================

def inspect(job):
    if job["kind"] == "federated":
        return old.inspect(job)

    matches = old.candidates(job)

    if not matches:
        return "PENDING", None, None, ""

    if len(matches) != 1:
        return (
            "AMBIGUOUS", None, None,
            "Multiple matching output directories"
        )

    run = matches[0]

    try:
        raw = yaml.safe_load(
            (ROOT / job["config"]).read_text()
        )

        log = (
            ROOT / raw["output"]["logs_dir"] /
            f"{run.name}.log"
        )

        if "Gradient diagnostic finished successfully:" \
                not in log.read_text(errors="replace"):
            raise ValueError("Finish marker missing")

        if yaml.safe_load(
            (run / "source_config.yaml").read_text()
        ) != raw:
            raise ValueError("Source config mismatch")

        md = json.loads(
            (run / "partition_metadata.json").read_text()
        )

        if md["sha256"] != job["partition_sha256"]:
            raise ValueError("Partition mismatch")

        protocol = json.loads(
            (run / "gradient_protocol.json").read_text()
        )

        if protocol["algorithm"] != job["algorithm"]:
            raise ValueError("Wrong diagnostic algorithm")

        g = old.table(
            run / "metrics/global_metrics.csv"
        )

        t = old.table(
            run / "metrics/round_train_metrics.csv"
        )

        steps = old.table(
            run / "metrics/gradient_steps.csv"
        )

        if [
            old.integer(r["round"]) for r in g
        ] != list(range(BLOCKS + 1)):
            raise ValueError("Missing evaluation blocks")

        if [
            old.integer(r["round"]) for r in t
        ] != list(range(1, BLOCKS + 1)):
            raise ValueError("Missing training blocks")

        if [
            old.integer(r["sync_step"]) for r in steps
        ] != list(range(1, BLOCKS * SYNC_PER_BLOCK + 1)):
            raise ValueError("Missing synchronized steps")

        for r in g:
            for key in (
                "pvifl_mean_accuracy",
                "accuracy",
                "pvifl_mean_nll",
                "nll"
            ):
                old.number(r[key])

            assert 0 <= old.number(
                r["pvifl_mean_accuracy"]
            ) <= 1

            assert 0 <= old.number(r["accuracy"]) <= 1

        for r in steps:
            pmin = old.number(r["global_precision_min"])
            pmax = old.number(r["global_precision_max"])

            if not 0 < pmin <= pmax:
                raise ValueError("Improper global posterior")

            if job["algorithm"] == "ngpvi":
                if old.number(
                    r["cavity_precision_min"]
                ) <= 0:
                    raise ValueError("Improper cavity")

        return "COMPLETE", run, (g, t), ""

    except Exception as exc:
        return "INCOMPLETE", run, None, str(exc)


# ============================================================
# TWO-GPU QUEUE
# ============================================================

def gpu_worker(gpu, work, logdir):
    results = []

    while True:
        try:
            job = work.get_nowait()
        except queue.Empty:
            break

        env = os.environ.copy()

        env.pop("RAY_ADDRESS", None)

        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "PYTHONPATH": str(ROOT / "src"),
            "RAY_USAGE_STATS_ENABLED": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        })

        cmd = [sys.executable, "-u", "-B"]

        if job["kind"] == "federated":
            env["RAY_TMPDIR"] = tempfile.mkdtemp(
                prefix=f"pf{gpu}.", dir="/tmp"
            )

            cmd += [
                "-m", "bayesfl.main",
                "--config", job["config"],
            ]

        else:
            cmd += [
                "scripts/pvifl_factor_diag_v3.py",
                "gradient",
                "--job", job["run_name"],
            ]

        path = logdir / f"{job['run_name']}.log"

        print(
            "GPU", gpu, "START", job["run_name"],
            flush=True
        )

        rc = None
        error = ""

        try:
            with path.open("w") as f:
                rc = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode

            status, _, _, detail = inspect(job)

            if rc != 0 or status != "COMPLETE":
                error = f"rc={rc} {status}: {detail}"

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        results.append({
            "gpu": gpu,
            "job": job["run_name"],
            "returncode": rc,
            "error": error,
            "log": str(path),
        })

        print(
            "GPU", gpu, "END", job["run_name"],
            "PASS" if not error else "FAIL " + error,
            flush=True
        )

    return results


def run_queue(logdir):
    REPORT.mkdir(parents=True, exist_ok=True)
    logdir.mkdir(parents=True, exist_ok=True)

    with (REPORT / "controller.lock").open("a") as lock:
        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        plan = make_plan()

        # Cheap CPU diagnostic before launching GPU work.
        kl_only_control()

        work = queue.Queue()
        blocked = []

        for job in plan:
            status, path, _, detail = inspect(job)

            if status == "COMPLETE":
                print("SKIP COMPLETE:", job["run_name"])
            elif status == "PENDING":
                work.put(job)
            else:
                blocked.append({
                    "job": job["run_name"],
                    "path": str(path or ""),
                    "error": detail
                })
                print(
                    "BLOCKED:", job["run_name"], detail
                )

        print(
            "Pending:", work.qsize(),
            "Blocked:", len(blocked),
            flush=True
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(gpu_worker, 0, work, logdir)
            b = pool.submit(gpu_worker, 1, work, logdir)

            results = a.result() + b.result()

        rows = summary()

        success = (
            len(rows) == 12
            and all(
                r["status"] == "COMPLETE" for r in rows
            )
            and not any(r["error"] for r in results)
        )

        old.atomic_json(
            REPORT / "controller_status.json",
            {
                "success": success,
                "jobs": results,
                "blocked": blocked,
            }
        )

        export()

        return 0 if success else 1


# ============================================================
# SUMMARY AND EXPORT
# ============================================================

def summary():
    rows = []
    trajectory = []

    for job in load_plan():
        status, run, data, error = inspect(job)

        row = {
            **job,
            "status": status,
            "run_dir": str(run or ""),
            "error": error,
        }

        if data is not None:
            g, t = data

            acc = [
                100 * old.number(
                    r["pvifl_mean_accuracy"]
                )
                for r in g
            ]

            row.update({
                "mean_accuracy_pct": acc[-1],
                "last5_mean_accuracy_pct":
                    sum(acc[-5:]) / 5,
                "peak_mean_accuracy_pct": max(acc),
                "peak_round_or_block": acc.index(max(acc)),
                "mc_accuracy_pct":
                    100 * old.number(g[-1]["accuracy"]),
                "mean_nll":
                    old.number(g[-1]["pvifl_mean_nll"]),
                "mc_nll":
                    old.number(g[-1]["nll"]),
                "mc_ece":
                    old.number(g[-1]["ece"]),
            })

            for k, v in t[-1].items():
                if (
                    k.startswith("pvi_")
                    or k.startswith("global_")
                    or k.startswith("cumulative_")
                    or k.startswith("cavity_")
                    or k in {
                        "accepted_damping",
                        "negative_site_precision_fraction",
                        "likelihood_nll_estimate",
                        "kl_to_prior",
                        "sync_step"
                    }
                ):
                    row[k] = v

            for i, r in enumerate(g):
                item = {
                    "dataset": job["dataset"],
                    "arm": job["arm"],
                    "algorithm": job["algorithm"],
                    "round_or_block": i,
                    "mean_accuracy_pct": acc[i],
                    "mc_accuracy_pct":
                        100 * old.number(r["accuracy"]),
                    "mean_nll":
                        old.number(r["pvifl_mean_nll"]),
                    "mc_nll": old.number(r["nll"]),
                }

                if i:
                    item.update({
                        k: v
                        for k, v in t[i-1].items()
                        if k != "round"
                    })

                trajectory.append(item)

        rows.append(row)

        print(
            job["dataset"], job["arm"],
            status,
            "Mean =", row.get("mean_accuracy_pct", "-"),
            "MC =", row.get("mc_accuracy_pct", "-"),
            error
        )

    old.write_table(REPORT / "summary.csv", rows)

    if trajectory:
        old.write_table(
            REPORT / "trajectory.csv",
            trajectory
        )

    return rows


def export():
    rows = summary()

    dest = REPORT / (
        "PVIFL_factor_diag_v3_" +
        datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
        ".zip"
    )

    with zipfile.ZipFile(
        dest, "w", zipfile.ZIP_DEFLATED
    ) as z:

        for name in (
            "summary.csv",
            "trajectory.csv",
            "kl_only_control.csv",
            "controller_status.json",
        ):
            p = REPORT / name
            if p.exists():
                z.write(p, name)

        for name in ("manifest.csv", "manifest.json"):
            z.write(CONFIG / name, name)

        # Preserve earlier comparison summaries.
        for name in ("summary.csv", "trajectory.csv"):
            p = ROOT / "reports/pvifl_diag_v2" / name
            if p.exists():
                z.write(p, f"previous_v2/{name}")

        for row in rows:
            prefix = (
                f"{row['dataset']}/{row['arm']}"
            )

            z.write(
                ROOT / row["config"],
                f"{prefix}/config.yaml"
            )

            if not row["run_dir"]:
                continue

            run = Path(row["run_dir"])

            for rel in (
                "metrics/global_metrics.csv",
                "metrics/round_train_metrics.csv",
                "metrics/client_metrics.csv",
                "metrics/gradient_steps.csv",
                "partition_metadata.json",
                "source_config.yaml",
                "resolved_config.yaml",
                "gradient_protocol.json",
                "communication/protocol.json",
                "environment.json",
            ):
                p = run / rel

                if p.exists():
                    z.write(p, f"{prefix}/{rel}")

            raw = yaml.safe_load(
                (ROOT / row["config"]).read_text()
            )

            p = (
                ROOT / raw["output"]["logs_dir"] /
                f"{run.name}.log"
            )

            if p.exists():
                z.write(p, f"{prefix}/simulation.log")

        for p in LOGS.glob("*/*.log"):
            z.write(
                p, "queue_logs/" + str(p.relative_to(LOGS))
            )

    print("UPLOAD THIS FILE:", dest)
    return dest


# ============================================================
# ANALYTIC UNIT TESTS
# ============================================================

def selftest():
    import torch

    # For a Gaussian likelihood:
    #
    # NLL = .5*lambda*E[(theta-y)^2]
    #
    # The exact site target must be
    # precision=lambda, eta1=lambda*y.

    mu = torch.tensor([.2, -.3], dtype=torch.float64)
    ls = torch.tensor([-.8, -.4], dtype=torch.float64)
    y = torch.tensor([1.2, .7], dtype=torch.float64)

    lam = torch.tensor([3., 5.], dtype=torch.float64)

    gm = lam * (mu - y)
    gs = lam * (2 * ls).exp()

    a, t = natural_target(mu, ls, gm, gs)

    assert torch.allclose(t, lam)
    assert torch.allclose(a, lam * y)

    prior_tau = 1.0

    prior_eta1 = torch.zeros(
        2, dtype=torch.float64
    )

    site_a = torch.zeros(
        (2, 2), dtype=torch.float64
    )

    site_t = torch.zeros_like(site_a)

    # Valid conjugate-style target.
    result = safe_factor_update(
        prior_eta1,
        prior_tau,
        site_a,
        site_t,
        torch.stack([a, a]),
        torch.stack([t, t]),
        .01,
        1e-8,
        1e8,
    )

    assert result[4] > 0
    assert (result[3] > 0).all()

    # A signed target that would make the
    # undamped global precision improper.
    bad_target = torch.full_like(
        site_t, -1000.0
    )

    result = safe_factor_update(
        prior_eta1,
        prior_tau,
        site_a,
        site_t,
        site_a,
        bad_target,
        .05,
        1e-8,
        1e8,
    )

    assert (result[3] > 0).all()
    assert result[4] < .05

    cavities = (
        result[3].unsqueeze(0) - result[1]
    )

    assert (cavities > 0).all()

    print("PASS: Gaussian natural-gradient target")
    print("PASS: proper posterior/cavity backtracking")

    plan = make_plan()

    assert len(plan) == 12

    print("PASS: all 12 configurations")


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "command",
        choices=[
            "check",
            "prepare",
            "run",
            "summary",
            "export",
            "gradient"
        ]
    )

    p.add_argument("--log-dir", type=Path)
    p.add_argument("--job")

    args = p.parse_args()

    verify_import()

    if args.command == "check":
        selftest()

    elif args.command == "prepare":
        plan = make_plan()

        for job in plan:
            print(
                "PREPARED",
                job["dataset"],
                job["arm"]
            )

        print("PASS: 12 GPU experiments")

    elif args.command == "run":
        logdir = args.log_dir or (
            LOGS /
            datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        raise SystemExit(
            run_queue(logdir.resolve())
        )

    elif args.command == "summary":
        summary()

    elif args.command == "export":
        export()

    else:
        job = next(
            j for j in load_plan()
            if j["run_name"] == args.job
        )

        gradient_experiment(job)


if __name__ == "__main__":
    main()
