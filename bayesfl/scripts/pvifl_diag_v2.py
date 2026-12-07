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

CONFIG = ROOT / "scripts/configs/pvifl_diag_v2"
REPORT = ROOT / "reports/pvifl_diag_v2"
LOGS = ROOT / "logs/pvifl_diag_v2"

DATASETS = ("cifar10", "mnist")
CENTRAL_BLOCKS = 20
FED_ROUNDS = 50
EPOCHS = 5


# ==========================================================
# 1. SOURCE INSTALLER
# ==========================================================

def replace_once(source, before, after, label):
    if after in source:
        return source
    if source.count(before) != 1:
        raise RuntimeError(
            f"Source mismatch: {label}. "
            "No source modifications applied."
        )
    return source.replace(before, after, 1)


def install():
    changes = {}

    def edit(rel, before, after):
        path = ROOT / rel
        source = changes.get(path, path.read_text())
        changes[path] = replace_once(
            source, before, after, rel
        )

    config = "src/bayesfl/config.py"
    trainer = "src/bayesfl/training/pvifl.py"
    client = "src/bayesfl/client.py"
    central = "scripts/pvifl_central_vi_diag.py"

    # New optional PVIFL settings.
    edit(
        config,
        '    diagnostics: bool = False  # paired first-batch probes and server factor statistics\n',
        '    diagnostics: bool = False  # paired first-batch probes and server factor statistics\n'
        '    first_init_std: Optional[float] = None\n'
        '    logstd_lr: Optional[float] = None\n'
        '    probe_mc: int = 1\n'
    )

    # Validate the new settings.
    edit(
        config,
        '''            if not isinstance(pvi.diagnostics, bool):
                raise ValueError("pvifl.diagnostics must be a boolean")''',
        '''            if not isinstance(pvi.diagnostics, bool):
                raise ValueError("pvifl.diagnostics must be a boolean")
            if pvi.first_init_std is not None:
                s = pvi.first_init_std
                if not math.isfinite(s) or s <= 0:
                    raise ValueError("Invalid pvifl.first_init_std")
                if not pvi.log_std_min <= math.log(s) <= pvi.log_std_max:
                    raise ValueError("first_init_std outside log_std bounds")
                if not pvi.precision_min <= 1.0 / s**2 <= pvi.precision_max:
                    raise ValueError("first_init_std outside precision bounds")
            if pvi.logstd_lr is not None:
                if not math.isfinite(pvi.logstd_lr) or pvi.logstd_lr <= 0:
                    raise ValueError("Invalid pvifl.logstd_lr")
            if type(pvi.probe_mc) is not int or pvi.probe_mc < 1:
                raise ValueError("pvifl.probe_mc must be a positive integer")'''
    )

    # Preserve old configuration fingerprints.
    edit(
        config,
        '''            if not self.pvifl.diagnostics:
                data["pvifl"].pop("diagnostics", None)''',
        '''            if not self.pvifl.diagnostics:
                data["pvifl"].pop("diagnostics", None)
            if self.pvifl.first_init_std is None:
                data["pvifl"].pop("first_init_std", None)
            if self.pvifl.logstd_lr is None:
                data["pvifl"].pop("logstd_lr", None)
            if self.pvifl.probe_mc == 1:
                data["pvifl"].pop("probe_mc", None)'''
    )

    # Tell the trainer whether this is the first fit.
    edit(
        trainer,
        '''    initial_precision_arrays: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], Dict[str, float]]:''',
        '''    initial_precision_arrays: Sequence[np.ndarray] | None = None,
    first_block: bool = False,
) -> tuple[list[np.ndarray], Dict[str, float]]:'''
    )

    # Independent initial std; cavity KL reference is unchanged.
    edit(
        trainer,
        '''    q_means = [nn.Parameter(mu.detach().clone()) for mu in init_means]''',
        '''    if first_block and cfg.pvifl.first_init_std is not None:
        init_precisions = [
            torch.full_like(p, 1.0 / float(cfg.pvifl.first_init_std)**2)
            for p in init_precisions
        ]
    q_means = [nn.Parameter(mu.detach().clone()) for mu in init_means]'''
    )

    # Separate optimizer parameter groups when requested.
    edit(
        trainer,
        '''    if cfg.pvifl.optimizer == "adam":
        optimizer = torch.optim.Adam(
            q_means + q_log_stds,''',
        '''    optim_params = q_means + q_log_stds
    if cfg.pvifl.logstd_lr is not None:
        optim_params = [
            {"params": q_means, "lr": float(cfg.pvifl.lr)},
            {"params": q_log_stds, "lr": float(cfg.pvifl.logstd_lr)},
        ]
    if cfg.pvifl.optimizer == "adam":
        optimizer = torch.optim.Adam(
            optim_params,'''
    )

    edit(
        trainer,
        '''        optimizer = torch.optim.SGD(
            q_means + q_log_stds,''',
        '''        optimizer = torch.optim.SGD(
            optim_params,'''
    )

    # Multi-sample paired diagnostics.
    edit(
        trainer,
        '''                  batch, client_size, suffix):''',
        '''                  batch, client_size, suffix, mc_samples=1):'''
    )

    edit(
        trainer,
        '''        sampled = [mu + torch.exp(ls) * torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        ) for mu, ls in zip(means, log_stds)]
        nll = float(client_size) * F.cross_entropy(
            _functional_forward(model, sampled, x), y, reduction="mean"
        )
        kl = _kl_diag_gaussian(means, log_stds, cavity_means, cavity_precisions)
        params = means + log_stds
        g_nll = torch.autograd.grad(nll, params, allow_unused=True)''',
        '''        params = means + log_stds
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
        kl = _kl_diag_gaussian(means, log_stds, cavity_means, cavity_precisions)'''
    )

    edit(
        trainer,
        '''                    probe_batch, client_size, "before",
''',
        '''                    probe_batch, client_size, "before",
                    mc_samples=cfg.pvifl.probe_mc,
'''
    )

    edit(
        trainer,
        '''            probe_batch, client_size, "after",
''',
        '''            probe_batch, client_size, "after",
            mc_samples=cfg.pvifl.probe_mc,
'''
    )

    edit(
        client,
        '''                    initial_precision_arrays=init_precisions,
''',
        '''                    initial_precision_arrays=init_precisions,
                    first_block=(server_round == 1),
'''
    )

    edit(
        central,
        '''            initial_mean_arrays=means, initial_precision_arrays=precisions, client_size=len(data))''',
        '''            initial_mean_arrays=means, initial_precision_arrays=precisions,
            client_size=len(data), first_block=(block == 1))'''
    )

    # Validate syntax of all changes before writing anything.
    for path, source in changes.items():
        compile(source, str(path), "exec")

    backup = (
        ROOT / "backups" /
        ("pvifl_diag_v2_" +
         datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )

    changed = 0

    for path, source in changes.items():
        if path.read_text() == source:
            print("ALREADY INSTALLED:", path.relative_to(ROOT))
            continue

        dst = backup / path.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)

        tmp = path.with_suffix(".py.install_tmp")
        tmp.write_text(source)
        tmp.replace(path)

        changed += 1
        print("MODIFIED:", path.relative_to(ROOT))

    print("PASS: source files modified:", changed)
    print("Backup:", backup)


# ==========================================================
# 2. CENTRALIZED ML / MAP CONTROL
# ==========================================================

def train_point_control(config_path, expected_sha, kind):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from torch.utils.data import DataLoader, Subset

    from bayesfl.config import load_config
    import pvifl_central_vi_diag as central

    cfg = load_config(config_path)

    if kind not in {"central_ml", "central_map"}:
        raise ValueError("Invalid point control")

    old.check_partition(cfg, cfg.data.dataset)

    if cfg.pvifl.prior_mean_mode != "model_init":
        raise ValueError("Expected matched model-init prior")

    torch.set_num_threads(
        max(1, int(cfg.runtime.torch_num_threads))
    )

    central.seed_everything(cfg.runtime.seed)

    path, metadata = central.prepare_partition(cfg)
    parts = central.load_partition(path)

    sha = central._hash_partitions(parts)

    if sha != expected_sha or sha != metadata["sha256"]:
        raise ValueError("Incorrect pooled partition")

    indices = np.concatenate(parts).astype(np.int64).tolist()

    data = Subset(
        central._cached_transformed_dataset(
            *central._dataset_args(cfg, train=True)
        ),
        indices,
    )

    if len(data) != int(metadata["total_samples_used"]):
        raise ValueError("Incorrect pooled sample count")

    run, log_path = central.create_run_paths(cfg)
    logger = central.setup_logging(log_path)

    logger.info("Run directory: %s", run)

    central.save_resolved_config(cfg, run)
    central.save_environment(run)
    shutil.copy2(config_path, run / "source_config.yaml")

    old.atomic_json(
        run / "partition_metadata.json", metadata
    )

    old.atomic_json(
        run / "central_point_protocol.json",
        {
            "kind": kind,
            "partition_sha256": sha,
            "communication_rounds": False,
            "training_multiset_size": len(data),
            "prior_std": (
                cfg.pvifl.prior_std
                if kind == "central_map" else None
            ),
            "optimizer_reset_per_block": True,
            "optimizer": cfg.pvifl.optimizer,
            "lr": cfg.pvifl.lr,
        }
    )

    device = central.resolve_device("auto")
    model = central.initialize_model(cfg).to(device)

    params = list(model.parameters())

    prior_means = [
        p.detach().clone() for p in params
    ]

    precision = (
        1.0 / cfg.pvifl.prior_std**2
        if kind == "central_map" else 0.0
    )

    # Use the existing deterministic evaluation branch.
    # MAP/ML do not have a Bayesian MC predictive accuracy.
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg.method = "fedavg"
    eval_cfg.training.optimizer = "sgd"

    evaluator = central.CentralEvaluator(
        eval_cfg,
        central.load_test_loader(cfg),
        run,
        logger=logger,
        state=None,
    )

    recorder = central.CsvRecorder(
        run / "metrics/round_train_metrics.csv"
    )

    evaluator.evaluate(
        0, central.model_to_ndarrays(model)
    )

    total_steps = 0

    for block in range(1, cfg.training.rounds + 1):
        seed = cfg.runtime.seed + 10_007 * block
        central.seed_everything(seed)

        loader = DataLoader(
            data,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            generator=torch.Generator().manual_seed(seed),
        )

        if cfg.pvifl.optimizer == "adam":
            optimizer = torch.optim.Adam(
                params,
                lr=cfg.pvifl.lr,
                eps=cfg.pvifl.optimizer_eps,
            )
        else:
            optimizer = torch.optim.SGD(
                params,
                lr=cfg.pvifl.lr,
                momentum=0,
                weight_decay=0,
            )

        clip = (
            cfg.pvifl.grad_clip_norm
            if cfg.pvifl.grad_clip_norm is not None
            else cfg.training.grad_clip_norm
        )

        model.train()

        nll_sum = penalty_sum = objective_sum = 0.0
        correct = seen = steps = 0

        for _ in range(cfg.training.local_epochs):
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad(set_to_none=True)

                logits = model(x)
                ce = F.cross_entropy(logits, y)
                nll = len(data) * ce

                penalty = torch.zeros((), device=device)

                if precision > 0:
                    penalty = 0.5 * precision * sum(
                        (p - m).square().sum()
                        for p, m in zip(params, prior_means)
                    )

                objective = nll + penalty

                if not torch.isfinite(objective):
                    raise FloatingPointError(
                        "Nonfinite centralized point objective"
                    )

                objective.backward()

                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        params, clip, error_if_nonfinite=True
                    )

                optimizer.step()

                steps += 1
                seen += y.numel()
                correct += int(
                    (logits.argmax(1) == y).sum().item()
                )

                nll_sum += float(nll.detach())
                penalty_sum += float(penalty.detach())
                objective_sum += float(objective.detach())

        total_steps += steps

        recorder.append({
            "round": block,
            "evaluation_block": block,
            "train_accuracy": correct / seen,
            "point_nll": nll_sum / steps,
            "point_prior_penalty": penalty_sum / steps,
            "point_objective": objective_sum / steps,
            "local_steps": steps,
            "cumulative_data_passes":
                block * cfg.training.local_epochs,
            "cumulative_local_training_steps": total_steps,
        })

        evaluator.evaluate(
            block, central.model_to_ndarrays(model)
        )

        logger.info(
            "Central %s block %d complete", kind, block
        )

    logger.info("Central point finished successfully: %s", run)


# ==========================================================
# 3. CONFIGURATION GENERATION
# ==========================================================

def verify_import():
    import bayesfl.config as module

    expected = ROOT / "src/bayesfl/config.py"

    if Path(module.__file__).resolve() != expected.resolve():
        raise RuntimeError(
            f"Wrong bayesfl source imported: {module.__file__}"
        )


def make_job(dataset, arm, stage, kind, raw, parent=""):
    from bayesfl.config import load_config

    raw = copy.deepcopy(raw)

    rounds = (
        FED_ROUNDS if kind == "federated"
        else CENTRAL_BLOCKS
    )

    raw["run_name"] = (
        f"pvifl_diag_v2_{dataset}_{arm}_r{rounds}_seed0"
    )

    raw["training"]["rounds"] = rounds
    raw["training"]["local_epochs"] = EPOCHS

    p = raw["pvifl"]

    p["local_init"] = (
        "cavity" if kind == "federated" else "global"
    )

    p["diagnostics"] = True
    p["probe_mc"] = 4

    path = CONFIG / f"{dataset}_{arm}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        if yaml.safe_load(path.read_text()) != raw:
            raise RuntimeError(
                f"Conflicting configuration: {path}"
            )
    else:
        path.write_text(
            yaml.safe_dump(raw, sort_keys=False)
        )

    cfg = load_config(path)

    assert cfg.runtime.seed == 0
    assert cfg.training.local_epochs == 5
    assert cfg.federation.num_clients == 20
    assert cfg.federation.clients_per_round == 20

    sha, d, n = old.EXPECTED[dataset]

    return {
        "dataset": dataset,
        "arm": arm,
        "stage": stage,
        "kind": kind,
        "parent": parent,
        "run_name": raw["run_name"],
        "config": str(path.relative_to(ROOT)),
        "output_root": str(
            (ROOT / cfg.output.outputs_dir).resolve()
        ),
        "rounds": rounds,
        "epochs": EPOCHS,
        "seed": 0,
        "local_init": p["local_init"],
        "optimizer": p["optimizer"],
        "lr": p["lr"],
        "logstd_lr": p.get("logstd_lr"),
        "mc_train": p["mc_train"],
        "probe_mc": p["probe_mc"],
        "prior_std": p["prior_std"],
        "first_init_std": p.get("first_init_std"),
        "damping": p["damping"],
        "batch_size": cfg.training.batch_size,
        "partition_sha256": sha,
        "dimension": d,
        "num_examples": n,
        "expected_payload_per_round": (
            16 * d * 20
            if kind == "federated" else None
        ),
    }


def get_raw(job):
    return yaml.safe_load(
        (ROOT / job["config"]).read_text()
    )


def stage_a():
    from bayesfl.config import load_config

    jobs = []

    for dataset in DATASETS:
        base = old.locked_base(dataset)

        ref = old.CONFIG_ROOT / "reference" / f"{dataset}.yaml"
        old.check_partition(load_config(ref), dataset)

        # ML and MAP controls.
        point_arms = [
            ("a01_ml", "central_ml", .03),
            ("a02_map_p003", "central_map", .03),
            ("a03_map_p010", "central_map", .10),
            ("a04_map_p030", "central_map", .30),
        ]

        for arm, kind, prior in point_arms:
            raw = copy.deepcopy(base)
            raw["pvifl"]["prior_std"] = prior

            jobs.append(
                make_job(dataset, arm, "A", kind, raw)
            )

        # Standard VI and independent tight-start variants.
        vi_arms = [
            ("a05_vi_ref", .03, None),
            ("a06_vi_p010_native", .10, None),
            ("a07_vi_p010_tight", .10, .03),
            ("a08_vi_p030_native", .30, None),
            ("a09_vi_p030_tight", .30, .03),
        ]

        for arm, prior, init_std in vi_arms:
            raw = copy.deepcopy(base)

            raw["pvifl"].update(
                prior_std=prior,
                first_init_std=init_std,
                logstd_lr=None,
                mc_train=1,
            )

            jobs.append(
                make_job(
                    dataset, arm, "A", "central_vi", raw
                )
            )

    return jobs


# ==========================================================
# 4. RESULT VALIDATION
# ==========================================================

def inspect(job):
    # Reuse the complete validation of the previous queue.
    if job["kind"] in {"central_vi", "federated"}:
        return old.inspect(job)

    matches = old.candidates(job)

    if not matches:
        return "PENDING", None, None, ""

    if len(matches) != 1:
        return (
            "AMBIGUOUS", None, None,
            "Multiple matching run directories"
        )

    run = matches[0]

    try:
        raw = get_raw(job)

        log = (
            ROOT / raw["output"]["logs_dir"] /
            f"{run.name}.log"
        )

        if "Central point finished successfully:" not in \
                log.read_text(errors="replace"):
            raise ValueError("Successful finish marker missing")

        if yaml.safe_load(
            (run / "source_config.yaml").read_text()
        ) != raw:
            raise ValueError("Source configuration mismatch")

        md = json.loads(
            (run / "partition_metadata.json").read_text()
        )

        if md["sha256"] != job["partition_sha256"]:
            raise ValueError("Partition mismatch")

        if int(md["total_samples_used"]) != job["num_examples"]:
            raise ValueError("Sample count mismatch")

        protocol = json.loads(
            (run / "central_point_protocol.json").read_text()
        )

        if protocol["kind"] != job["kind"]:
            raise ValueError("Wrong point-control method")

        if protocol["partition_sha256"] != job["partition_sha256"]:
            raise ValueError("Point-control partition mismatch")

        g = old.table(run / "metrics/global_metrics.csv")
        t = old.table(run / "metrics/round_train_metrics.csv")

        if [old.integer(r["round"]) for r in g] != \
                list(range(job["rounds"] + 1)):
            raise ValueError("Incomplete evaluation blocks")

        if [old.integer(r["round"]) for r in t] != \
                list(range(1, job["rounds"] + 1)):
            raise ValueError("Incomplete training blocks")

        for row in g:
            for key in ("accuracy", "nll", "ece"):
                old.number(row[key])

            if not 0 <= old.number(row["accuracy"]) <= 1:
                raise ValueError("Invalid accuracy")

        for row in t:
            for key in (
                "point_objective",
                "point_nll",
                "point_prior_penalty",
            ):
                old.number(row[key])

        if old.integer(t[-1]["cumulative_data_passes"]) != \
                job["rounds"] * EPOCHS:
            raise ValueError("Incorrect training-pass count")

        return "COMPLETE", run, (g, t), ""

    except Exception as exc:
        return "INCOMPLETE", run, None, str(exc)


def avg(values):
    return sum(values) / len(values)


def rank(job):
    status, _, data, _ = inspect(job)

    if status != "COMPLETE":
        return None

    g, _ = data
    tail = g[-5:]

    # Primary criterion: late posterior-mean accuracy.
    # MC accuracy and MC NLL are tie breakers.
    return (
        avg([old.number(r["pvifl_mean_accuracy"]) for r in tail]),
        avg([old.number(r["accuracy"]) for r in tail]),
        -avg([old.number(r["nll"]) for r in tail]),
    )


def select(dataset, candidates, stage):
    path = REPORT / f"selection_{stage}_{dataset}.json"

    candidates = [
        j for j in candidates
        if j["dataset"] == dataset
        and j["kind"] == "central_vi"
    ]

    # Once a selection is made, preserve it across restarts.
    if path.exists():
        saved = json.loads(path.read_text())

        selected = next(
            (j for j in candidates
             if j["run_name"] == saved["run_name"]),
            None
        )

        if selected is None or rank(selected) is None:
            raise RuntimeError(
                f"Locked selection is unavailable: {path}"
            )

        return selected

    eligible = []

    for job in candidates:
        score = rank(job)

        if score is not None:
            eligible.append((score, job))

    if not eligible:
        print("NO VALID VI CANDIDATE:", dataset, stage)
        return None

    score, winner = max(
        eligible, key=lambda x: x[0]
    )

    old.atomic_json(
        path,
        {
            "dataset": dataset,
            "stage": stage,
            "run_name": winner["run_name"],
            "candidate": winner["arm"],
            "score": list(score),
            "selection_metric":
                "last5 mean accuracy, MC accuracy, negative MC NLL",
            "exploratory_test_set_selection": True,
        }
    )

    print(
        "SELECTED", dataset, stage,
        winner["arm"], "score=", score,
        flush=True
    )

    return winner


# ==========================================================
# 5. ADAPTIVE STAGES B AND C
# ==========================================================

def stage_b(a_jobs):
    jobs = []

    for dataset in DATASETS:
        winner = select(dataset, a_jobs, "A")

        if winner is None:
            continue

        base = get_raw(winner)
        lr = float(base["pvifl"]["lr"])

        variants = [
            ("b01_mc4", {"mc_train": 4}),
            ("b02_mean_lr_low", {
                "lr": lr * .2,
                "logstd_lr": lr,
            }),
            ("b03_std_lr_low", {
                "logstd_lr": lr * .1,
            }),
            ("b04_std_lr_high", {
                "logstd_lr": lr * 10,
            }),
        ]

        for arm, changes in variants:
            raw = copy.deepcopy(base)
            raw["pvifl"].update(changes)

            jobs.append(
                make_job(
                    dataset, arm, "B", "central_vi",
                    raw, parent=winner["arm"]
                )
            )

    return jobs


def stage_c(central_jobs):
    jobs = []

    for dataset in DATASETS:
        base = old.locked_base(dataset)

        # Original optimizer with independently reduced damping.
        for name, rho in (
            ("c01_ref_rho001", .01),
            ("c02_ref_rho0025", .025),
        ):
            raw = copy.deepcopy(base)
            raw["pvifl"]["damping"] = rho

            jobs.append(
                make_job(
                    dataset, name, "C", "federated",
                    raw, parent="original_reference"
                )
            )

        # Select the best alternative even if the original
        # reference is still the strongest centralized run.
        alternatives = [
            j for j in central_jobs
            if j["arm"] != "a05_vi_ref"
        ]

        winner = select(
            dataset, alternatives, "B"
        )

        if winner is None:
            continue

        for name, rho in (
            ("c03_new_rho001", .01),
            ("c04_new_rho0025", .025),
            ("c05_new_rho005", .05),
        ):
            raw = get_raw(winner)
            raw["pvifl"]["damping"] = rho

            jobs.append(
                make_job(
                    dataset, name, "C", "federated",
                    raw, parent=winner["arm"]
                )
            )

    return jobs


# ==========================================================
# 6. SHARED TWO-GPU RUNNER
# ==========================================================

def gpu_worker(gpu, work, logdir):
    outcomes = []

    while True:
        try:
            job = work.get_nowait()
        except queue.Empty:
            break

        env = os.environ.copy()

        env.pop("RAY_ADDRESS", None)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = str(ROOT / "src")
        env["RAY_USAGE_STATS_ENABLED"] = "0"

        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            env[key] = "1"

        # Short, unique Ray paths prevent AF_UNIX failures.
        if job["kind"] == "federated":
            env["RAY_TMPDIR"] = tempfile.mkdtemp(
                prefix=f"pd{gpu}.", dir="/tmp"
            )

        cmd = [sys.executable, "-u", "-B"]

        if job["kind"] == "federated":
            cmd += [
                "-m", "bayesfl.main",
                "--config", job["config"]
            ]

        elif job["kind"] == "central_vi":
            cmd += [
                "scripts/pvifl_central_vi_diag.py",
                "--config", job["config"],
                "--partition-sha256",
                job["partition_sha256"],
            ]

        else:
            cmd += [
                "scripts/pvifl_diag_v2.py", "point",
                "--config", job["config"],
                "--partition-sha256",
                job["partition_sha256"],
                "--kind", job["kind"],
            ]

        log = logdir / f"{job['run_name']}.log"

        print(
            "GPU", gpu, "START", job["run_name"],
            flush=True
        )

        rc = None
        error = ""

        try:
            with log.open("w") as handle:
                rc = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode

            status, _, _, detail = inspect(job)

            if rc != 0 or status != "COMPLETE":
                error = f"rc={rc}, {status}, {detail}"

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        outcomes.append({
            "job": job["run_name"],
            "stage": job["stage"],
            "gpu": gpu,
            "returncode": rc,
            "error": error,
            "log": str(log),
        })

        print(
            "GPU", gpu, "END", job["run_name"],
            "PASS" if not error else "FAIL " + error,
            flush=True
        )

    return outcomes


def run_stage(jobs, logdir):
    work = queue.Queue()
    blocked = []

    for job in jobs:
        status, path, _, error = inspect(job)

        if status == "COMPLETE":
            print("SKIP COMPLETE:", job["run_name"])
        elif status == "PENDING":
            work.put(job)
        else:
            blocked.append({
                "job": job["run_name"],
                "error": error,
                "run_dir": str(path or ""),
            })

            print("BLOCKED:", job["run_name"], error)

    print(
        f"Stage {jobs[0]['stage'] if jobs else '-'}: "
        f"{work.qsize()} pending, {len(blocked)} blocked",
        flush=True
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(gpu_worker, 0, work, logdir)
        b = pool.submit(gpu_worker, 1, work, logdir)

        results = a.result() + b.result()

    return results, blocked


# ==========================================================
# 7. SUMMARY AND EXPORT
# ==========================================================

def write_manifest(jobs):
    old.atomic_json(CONFIG / "manifest.json", jobs)
    old.write_table(CONFIG / "manifest.csv", jobs)


def summary():
    jobs = json.loads(
        (CONFIG / "manifest.json").read_text()
    )

    rows = []
    trajectory = []

    for job in jobs:
        status, run, data, error = inspect(job)

        row = {
            **job,
            "status": status,
            "run_dir": str(run or ""),
            "error": error,
        }

        if data is not None:
            g, t = data

            is_vi = job["kind"] in {
                "central_vi", "federated"
            }

            key = (
                "pvifl_mean_accuracy" if is_vi
                else "accuracy"
            )

            acc = [
                100 * old.number(r[key]) for r in g
            ]

            row.update({
                "mean_accuracy_pct": acc[-1],
                "last5_mean_accuracy_pct": avg(acc[-5:]),
                "peak_mean_accuracy_pct": max(acc),
                "peak_round_or_block": acc.index(max(acc)),
                "mean_nll": old.number(
                    g[-1]["pvifl_mean_nll"]
                    if is_vi else g[-1]["nll"]
                ),
                "mean_ece": old.number(
                    g[-1]["pvifl_mean_ece"]
                    if is_vi else g[-1]["ece"]
                ),
                "data_passes": job["rounds"] * EPOCHS,
            })

            if is_vi:
                row.update({
                    "mc_accuracy_pct":
                        100 * old.number(g[-1]["accuracy"]),
                    "mc_nll": old.number(g[-1]["nll"]),
                    "mc_ece": old.number(g[-1]["ece"]),
                })

            for k, v in t[-1].items():
                if (
                    k.startswith("pvi_")
                    or k.startswith("point_")
                    or k in {"train_accuracy", "task_loss"}
                ):
                    row[k] = v

            for i, gr in enumerate(g):
                item = {
                    "dataset": job["dataset"],
                    "stage": job["stage"],
                    "arm": job["arm"],
                    "kind": job["kind"],
                    "round_or_block": i,
                    "data_passes": i * EPOCHS,
                    "mean_accuracy_pct": acc[i],
                    "mc_accuracy_pct": (
                        100 * old.number(gr["accuracy"])
                        if is_vi else ""
                    ),
                    "mean_nll": old.number(
                        gr["pvifl_mean_nll"]
                        if is_vi else gr["nll"]
                    ),
                    "mc_nll": (
                        old.number(gr["nll"]) if is_vi else ""
                    ),
                }

                if i:
                    item.update({
                        k: v for k, v in t[i - 1].items()
                        if k.startswith("pvi_")
                        or k.startswith("point_")
                    })

                trajectory.append(item)

        rows.append(row)

        print(
            job["dataset"],
            job["arm"],
            status,
            "accuracy=", row.get("mean_accuracy_pct", "-"),
            error
        )

    old.write_table(REPORT / "summary.csv", rows)

    if trajectory:
        old.write_table(
            REPORT / "trajectory.csv", trajectory
        )

    return rows


def export():
    rows = summary()

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    dest = REPORT / f"PVIFL_diag_v2_results_{stamp}.zip"

    with zipfile.ZipFile(
        dest, "w", zipfile.ZIP_DEFLATED
    ) as archive:

        for path in REPORT.glob("*.json"):
            archive.write(path, path.name)

        for name in ("summary.csv", "trajectory.csv"):
            path = REPORT / name
            if path.exists():
                archive.write(path, name)

        for name in ("manifest.csv", "manifest.json"):
            path = CONFIG / name
            archive.write(path, name)

        # Previous diagnostic reference, including rho=.05.
        for name in ("summary.csv", "trajectory.csv"):
            path = old.REPORT_ROOT / "r50" / name
            if path.exists():
                archive.write(
                    path, f"previous_reference/{name}"
                )

        for row in rows:
            prefix = (
                f"{row['dataset']}/{row['arm']}"
            )

            archive.write(
                ROOT / row["config"],
                prefix + "/config.yaml"
            )

            if not row["run_dir"]:
                continue

            run = Path(row["run_dir"])

            for rel in (
                "metrics/global_metrics.csv",
                "metrics/round_train_metrics.csv",
                "metrics/client_metrics.csv",
                "partition_metadata.json",
                "source_config.yaml",
                "resolved_config.yaml",
                "central_point_protocol.json",
                "central_vi_protocol.json",
                "environment.json",
                "communication/protocol.json",
            ):
                path = run / rel
                if path.exists():
                    archive.write(
                        path, f"{prefix}/{rel}"
                    )

            raw = get_raw(row)
            log = (
                ROOT / raw["output"]["logs_dir"] /
                f"{run.name}.log"
            )

            if log.exists():
                archive.write(
                    log, f"{prefix}/simulation.log"
                )

        for path in LOGS.glob("*/*.log"):
            archive.write(
                path,
                "queue_logs/" +
                str(path.relative_to(LOGS))
            )

    print("UPLOAD THIS FILE:", dest)
    return dest


# ==========================================================
# 8. CONTROLLER
# ==========================================================

def run_all(logdir):
    REPORT.mkdir(parents=True, exist_ok=True)
    logdir.mkdir(parents=True, exist_ok=True)

    with (REPORT / "controller.lock").open("a") as lock:

        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        outcomes = []
        blocked = []

        a_jobs = stage_a()
        write_manifest(a_jobs)

        a, errors = run_stage(a_jobs, logdir)
        outcomes.extend(a)
        blocked.extend(errors)

        b_jobs = stage_b(a_jobs)
        write_manifest(a_jobs + b_jobs)

        b, errors = run_stage(b_jobs, logdir)
        outcomes.extend(b)
        blocked.extend(errors)

        c_jobs = stage_c(a_jobs + b_jobs)
        write_manifest(a_jobs + b_jobs + c_jobs)

        c, errors = run_stage(c_jobs, logdir)
        outcomes.extend(c)
        blocked.extend(errors)

        rows = summary()

        success = (
            len(rows) == 36
            and all(r["status"] == "COMPLETE" for r in rows)
            and not any(r["error"] for r in outcomes)
        )

        old.atomic_json(
            REPORT / "controller_status.json",
            {
                "success": success,
                "planned_jobs": 36,
                "actual_jobs": len(rows),
                "outcomes": outcomes,
                "blocked": blocked,
            }
        )

        export()

        return 0 if success else 1


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=[
            "install", "prepare", "run",
            "summary", "export", "point"
        ]
    )

    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--partition-sha256")
    parser.add_argument("--kind")

    args = parser.parse_args()

    if args.command == "install":
        install()
        return

    verify_import()

    if args.command == "prepare":
        jobs = stage_a()
        write_manifest(jobs)

        for j in jobs:
            print(
                "PREPARED", j["dataset"], j["arm"],
                j["kind"]
            )

        print(
            "PASS:", len(jobs), "Stage A configs."
            " Stages B/C are generated automatically."
        )

    elif args.command == "run":
        logdir = args.log_dir or (
            LOGS /
            datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        raise SystemExit(run_all(logdir.resolve()))

    elif args.command == "summary":
        summary()

    elif args.command == "export":
        export()

    else:
        train_point_control(
            args.config,
            args.partition_sha256,
            args.kind
        )


if __name__ == "__main__":
    main()
