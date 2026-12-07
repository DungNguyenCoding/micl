#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import queue
import subprocess
import sys
import traceback
import zipfile

from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import numpy as np
import yaml
import pvifl_learning_diag_queue as old
import pvifl_central_vi_diag as central

from bayesfl.config import load_config
from bayesfl.posterior.packing import (
    ParameterLayout,
    model_to_ndarrays,
)
from bayesfl.posterior.pvifl import (
    SynchronousPVIState,
    initial_pvifl_state,
    pack_pvifl,
    unpack_pvifl,
)
from bayesfl.data.partition import (
    load_partition,
    _hash_partitions,
)
from bayesfl.data.datasets import partition_stem

BASE = ROOT / "reports/pvifl_paper_repro_v1"

REF = (
    ROOT / "scripts/configs/pvifl_diag_v1/"
    "reference/mnist.yaml"
)

TRAINER = ROOT / "src/bayesfl/training/pvifl.py"

SEED = 0
BATCH = 512
TRAIN_MC = 1
PROBE_MC = 4
EVAL_MC = 20
EVAL_EVERY = 5

CHECK_EVERY = 10
MIN_EPOCHS = 20
PATIENCE = 3
REL_TOL = 0.005


def folder(rounds, cap):
    return BASE / f"r{rounds}_cap{cap}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    exists = path.exists()

    if exists:
        with path.open(newline="") as f:
            existing = next(csv.reader(f))
        if existing != fields:
            raise ValueError(f"CSV schema mismatch: {path}")

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    if not path.exists():
        return []
    return old.table(path)


def finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite metric: {value}")
    return x


def verify_import():
    import bayesfl.config as config

    expected = ROOT / "src/bayesfl/config.py"

    if Path(config.__file__).resolve() != expected.resolve():
        raise RuntimeError(
            f"Wrong bayesfl imported: {config.__file__}"
        )


# =========================================================
# 1. REPRODUCTION-ONLY COPY OF THE INSTALLED LOCAL TRAINER
# =========================================================

def make_trainer_copy(workdir):
    source = TRAINER.read_text()

    def replace(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise RuntimeError(
                "Installed trainer differs from the expected "
                f"v2 source. Missing/ambiguous anchor: {before}"
            )
        source = source.replace(before, after, 1)

    # All existing local objective, sampling, Adam/SGD,
    # clipping and posterior packing code stays unchanged.
    replace(
        "    first_block: bool = False,\n",
        "    first_block: bool = False,\n"
        "    paper_epoch_limit: int | None = None,\n"
        "    paper_stop=None,\n"
    )

    replace(
        "    probe_batch = None\n    model.train()\n",
        """    probe_batch = None
    epoch_limit = (
        cfg.training.local_epochs
        if paper_epoch_limit is None
        else int(paper_epoch_limit)
    )
    if epoch_limit < 1:
        raise ValueError("Invalid reproduction epoch limit")

    if paper_stop is not None:
        paper_stop(
            0, q_means, q_log_stds,
            cavity_means, cavity_precisions
        )

    model.train()
"""
    )

    replace(
        "    for _epoch in range(cfg.training.local_epochs):",
        "    for _epoch in range(epoch_limit):"
    )

    # Insert a callback at the end of each local epoch.
    replace(
        "    if probe_batch is not None:\n",
        """        if paper_stop is not None:
            if paper_stop(
                _epoch + 1,
                q_means, q_log_stds,
                cavity_means, cavity_precisions
            ):
                break

    if probe_batch is not None:
"""
    )

    replace(
        '"local_epochs": float(cfg.training.local_epochs),',
        '"local_epochs": float(_epoch + 1),'
    )

    path = workdir / "paper_local_trainer.py"

    compile(source, str(path), "exec")

    if path.exists() and path.read_text() != source:
        raise RuntimeError(
            "Trainer snapshot conflicts with current source. "
            "Do not mix code versions in the same experiment."
        )

    path.write_text(source)

    source_files = [
        TRAINER,
        ROOT / "src/bayesfl/posterior/pvifl.py",
        ROOT / "src/bayesfl/config.py",
        ROOT / "src/bayesfl/client.py",
        ROOT / "src/bayesfl/strategies/research_strategy.py",
        ROOT / "scripts/pvifl_paper_repro.py",
    ]

    hashes = {
        str(p.relative_to(ROOT)): digest(p)
        for p in source_files
    }
    hashes["paper_local_trainer.py"] = digest(path)

    manifest = workdir / "source_hashes.json"

    if manifest.exists():
        if json.loads(manifest.read_text()) != hashes:
            raise RuntimeError("Source version changed")

    old.atomic_json(manifest, hashes)

    return path


def load_trainer(workdir):
    hashes = json.loads(
        (workdir / "source_hashes.json").read_text()
    )

    for name, expected in hashes.items():
        path = (
            workdir / name
            if name == "paper_local_trainer.py"
            else ROOT / name
        )

        if digest(path) != expected:
            raise RuntimeError(
                f"Source hash mismatch: {path}"
            )

    path = workdir / "paper_local_trainer.py"

    spec = importlib.util.spec_from_file_location(
        "paper_local_trainer", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# =========================================================
# 2. MATCHED MNIST PARTITIONS
# =========================================================

def base_config():
    cfg = load_config(REF)

    old.check_partition(cfg, "mnist")

    assert cfg.data.dataset == "mnist"
    assert cfg.runtime.seed == SEED
    assert not cfg.data.augment

    return cfg


def training_dataset(cfg):
    return central._cached_transformed_dataset(
        *central._dataset_args(cfg, train=True)
    )


def save_partition(workdir, name, parts, labels):
    parts = [
        np.asarray(p, dtype=np.int64)
        for p in parts
    ]

    joined = np.concatenate(parts)

    if len(np.unique(joined)) != len(joined):
        raise ValueError(
            f"Duplicate training examples in {name}"
        )

    path = workdir / "partitions" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)

    sha = _hash_partitions(parts)

    if path.exists():
        existing = read_partition(path)
        if _hash_partitions(existing) != sha:
            raise RuntimeError(
                f"Conflicting partition: {path}"
            )
    else:
        np.savez_compressed(
            path,
            **{
                f"c{k:03d}": part
                for k, part in enumerate(parts)
            }
        )

    metadata = {
        "name": name,
        "sha256": sha,
        "num_clients": len(parts),
        "num_samples": int(len(joined)),
        "sizes": [int(len(p)) for p in parts],
        "class_counts": [
            np.bincount(
                labels[p], minlength=10
            ).astype(int).tolist()
            for p in parts
        ],
        "classes_per_client": [
            int(len(np.unique(labels[p])))
            for p in parts
        ],
    }

    old.atomic_json(
        path.with_suffix(".json"), metadata
    )

    return metadata


def read_partition(path):
    with np.load(path, allow_pickle=False) as data:
        return [
            data[key].astype(np.int64)
            for key in sorted(data.files)
        ]


def prepare_partitions(workdir):
    cfg = base_config()
    data = training_dataset(cfg)

    if not hasattr(data, "targets"):
        raise RuntimeError(
            "MNIST dataset does not expose targets"
        )

    labels = np.asarray(data.targets, dtype=np.int64)

    assert len(data) == len(labels) == 60000

    rng = np.random.default_rng(SEED)

    # Preserve the EXACT historical extreme partition.
    cache = (
        ROOT / cfg.output.outputs_dir / "partitions" /
        f"{partition_stem(cfg)}.npz"
    )

    small_one = [
        np.asarray(p, dtype=np.int64)
        for p in load_partition(cache)
    ]

    assert len(small_one) == 20
    assert all(len(p) == 10 for p in small_one)

    expected_sha = old.EXPECTED["mnist"][0]

    assert _hash_partitions(small_one) == expected_sha

    # Extend each original client to 600 examples
    # of the same digit, with no duplicated samples.
    used = set(
        np.concatenate(small_one).tolist()
    )

    big_one = []
    digits = []

    for part in small_one:
        classes = np.unique(labels[part])

        assert len(classes) == 1

        digit = int(classes[0])
        digits.append(digit)

        pool = np.asarray([
            i for i in np.flatnonzero(labels == digit)
            if int(i) not in used
        ], dtype=np.int64)

        extra = rng.choice(
            pool, size=590, replace=False
        )

        used.update(extra.tolist())

        # Each 300-example half contains five of the
        # original locked ten examples.
        expanded = np.concatenate([
            part[:5], extra[:295],
            part[5:], extra[295:],
        ])

        big_one.append(expanded)

    # Exchange half-partitions between different digits.
    # At each sample count, the pooled multiset remains
    # identical between the one-label and two-label cases.
    order = sorted(
        range(20),
        key=lambda k: (digits[k], k)
    )

    small_two = [None] * 20
    big_two = [None] * 20

    for a, b in zip(order[:10], order[10:]):
        assert digits[a] != digits[b]

        small_two[a] = np.concatenate([
            small_one[a][:5],
            small_one[b][:5]
        ])
        small_two[b] = np.concatenate([
            small_one[a][5:],
            small_one[b][5:]
        ])

        big_two[a] = np.concatenate([
            big_one[a][:300],
            big_one[b][:300]
        ])
        big_two[b] = np.concatenate([
            big_one[a][300:],
            big_one[b][300:]
        ])

    for a, b in zip(small_two, big_two):
        assert set(a.tolist()).issubset(set(b.tolist()))
        assert len(np.unique(labels[a])) == 2
        assert len(np.unique(labels[b])) == 2

    assert set(np.concatenate(small_one)) == \
           set(np.concatenate(small_two))

    assert set(np.concatenate(big_one)) == \
           set(np.concatenate(big_two))

    # Paper-style McMahan partition:
    # 200 label-sorted shards, 300 examples per shard.
    # Shard boundaries may cross classes.
    # Record actual class counts instead of claiming
    # every client necessarily has exactly two labels.
    ordered = np.argsort(labels, kind="stable")
    shards = ordered.reshape(200, 300)
    permutation = rng.permutation(200)

    paper_hetero = [
        np.concatenate([
            shards[permutation[2*k]],
            shards[permutation[2*k+1]],
        ])
        for k in range(100)
    ]

    # Paper homogeneous condition.
    paper_homo = list(
        rng.permutation(60000).reshape(10, 6000)
    )

    partitions = {
        "paper_hetero": paper_hetero,
        "paper_homo": paper_homo,
        "k20_s600_c2": big_two,
        "k20_s600_c1": big_one,
        "k20_s10_c2": small_two,
        "k20_s10_c1": small_one,
    }

    metadata = {
        name: save_partition(
            workdir, name, parts, labels
        )
        for name, parts in partitions.items()
    }

    assert (
        metadata["k20_s10_c1"]["sha256"]
        == expected_sha
    )

    for name, md in metadata.items():
        print(
            "PARTITION", name,
            "K=", md["num_clients"],
            "N=", md["num_samples"],
            "SHA=", md["sha256"],
            flush=True
        )

    return metadata


# =========================================================
# 3. EXPERIMENT MANIFEST
# =========================================================

def prepare(rounds, cap):
    if rounds < 10:
        raise ValueError("Use at least 10 rounds")

    if cap < 50:
        raise ValueError(
            "Convergence-based cap must be at least 50 epochs"
        )

    workdir = folder(rounds, cap)
    workdir.mkdir(parents=True, exist_ok=True)

    make_trainer_copy(workdir)
    partitions = prepare_partitions(workdir)

    plan = []

    def add(
        arm, partition,
        mode="converge",
        epochs=10,
        architecture="mlp",
        prior_mean="zero",
        prior_std=1.0,
        lr=.002,
        rho=.025,
        kind="pvi",
    ):
        md = partitions[partition]

        plan.append({
            "arm": arm,
            "partition": partition,
            "partition_sha256": md["sha256"],
            "num_clients": md["num_clients"],
            "num_samples": md["num_samples"],
            "kind": kind,
            "mode": mode,
            "epochs": epochs,
            "max_local_epochs": (
                cap if mode == "converge" else epochs
            ),
            "architecture": architecture,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "lr": lr,
            "optimizer": "adam",
            "damping": rho,
            "batch_size": BATCH,
            "mc_train": TRAIN_MC,
            "mc_eval": EVAL_MC,
            "rounds": rounds,
            "seed": SEED,
        })

    # Essential 2x2.
    add("a01_paper_conv", "paper_hetero")
    add("a02_paper_e10", "paper_hetero", "fixed")

    add("a03_extreme_conv", "k20_s10_c1")
    add("a04_extreme_e10", "k20_s10_c1", "fixed")

    # K=20 data ablations.
    add("b01_s600_c2_conv", "k20_s600_c2")
    add("b02_s600_c2_e10", "k20_s600_c2", "fixed")

    add("b03_s10_c2_conv", "k20_s10_c2")
    add("b04_s10_c2_e10", "k20_s10_c2", "fixed")

    add("b05_s600_c1_conv", "k20_s600_c1")
    add("b06_s600_c1_e10", "k20_s600_c1", "fixed")

    # Homogeneous PVI positive control.
    add("c01_homo_conv", "paper_homo", rho=.2)

    # Pooled VI controls: 10 pooled-data epochs/block.
    # These evaluation blocks are NOT communication rounds.
    add(
        "c02_central_full", "paper_hetero",
        "fixed", kind="central"
    )
    add(
        "c03_central_extreme", "k20_s10_c1",
        "fixed", kind="central"
    )

    # One-variable-at-a-time transition from A04.
    add(
        "d01_cnn", "k20_s10_c1",
        "fixed", architecture="cnn"
    )
    add(
        "d02_model_init", "k20_s10_c1",
        "fixed", architecture="cnn",
        prior_mean="model_init"
    )
    add(
        "d03_tight_prior", "k20_s10_c1",
        "fixed", architecture="cnn",
        prior_mean="model_init",
        prior_std=.03
    )
    add(
        "d04_smaller_lr", "k20_s10_c1",
        "fixed", architecture="cnn",
        prior_mean="model_init",
        prior_std=.03, lr=.0005
    )
    add(
        "d05_e5", "k20_s10_c1",
        "fixed", epochs=5,
        architecture="cnn",
        prior_mean="model_init",
        prior_std=.03, lr=.0005
    )

    assert len(plan) == 18

    path = workdir / "manifest.json"

    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise RuntimeError("Conflicting experiment manifest")

    old.atomic_json(path, plan)
    old.write_table(workdir / "manifest.csv", plan)

    for job in plan:
        print(
            "PREPARED", job["arm"],
            job["partition"], job["mode"],
            flush=True
        )

    print("PASS: 18 experiments prepared")

    return plan


def load_plan(workdir):
    return json.loads(
        (workdir / "manifest.json").read_text()
    )


def config_for(job):
    cfg = load_config(REF)

    cfg.training.rounds = job["rounds"]
    cfg.training.local_epochs = job["epochs"]
    cfg.training.batch_size = BATCH
    cfg.training.grad_clip_norm = None

    cfg.pvifl.optimizer = "adam"
    cfg.pvifl.lr = job["lr"]
    cfg.pvifl.logstd_lr = None
    cfg.pvifl.prior_mean_mode = job["prior_mean"]
    cfg.pvifl.prior_std = job["prior_std"]
    cfg.pvifl.damping = job["damping"]

    cfg.pvifl.first_init_std = None
    cfg.pvifl.mc_train = TRAIN_MC
    cfg.pvifl.mc_eval = EVAL_MC
    cfg.pvifl.grad_clip_norm = None
    cfg.pvifl.diagnostics = False

    cfg.pvifl.local_init = (
        "global" if job["kind"] == "central"
        else "cavity"
    )

    # The trainer's normal configuration remains E<=10.
    # Only the reproduction copy accepts a longer limit.
    cfg.validate()

    return cfg


def build_model(cfg, architecture):
    import torch.nn as nn

    if architecture == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 200),
            nn.ReLU(),
            nn.Linear(200, 10),
        )

    if architecture == "cnn":
        return central.initialize_model(cfg)

    raise ValueError(architecture)


# =========================================================
# 4. ANALYTICAL AND TRAINER-PARITY TESTS
# =========================================================

def correctness_tests(workdir):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    import bayesfl.training.pvifl as original

    reproduction = load_trainer(workdir)

    # 4.1 Check exact Gaussian KL gradients.
    mu = torch.tensor(
        [.2, -.3],
        dtype=torch.float64,
        requires_grad=True
    )
    s = torch.tensor(
        [-.8, -.4],
        dtype=torch.float64,
        requires_grad=True
    )
    cm = torch.tensor(
        [.1, .5], dtype=torch.float64
    )
    ct = torch.tensor(
        [2., 5.], dtype=torch.float64
    )

    kl = original._kl_diag_gaussian(
        [mu], [s], [cm], [ct]
    )
    gm, gs = torch.autograd.grad(kl, [mu, s])

    assert torch.allclose(gm, ct * (mu - cm))
    assert torch.allclose(
        gs, ct * torch.exp(2*s) - 1
    )

    print("PASS: analytic Gaussian KL gradients")

    # 4.2 Exact conjugate Gaussian PVI.
    model = nn.Linear(1, 1, bias=False)
    layout = ParameterLayout.from_model(model)

    prior_mean = .2
    prior_tau = 2.
    prior_std = 1 / math.sqrt(prior_tau)

    like_tau = np.array([3., 1.5, 7.])
    observations = np.array([1.2, -.7, .4])
    like_eta1 = like_tau * observations

    rho = .2

    state = SynchronousPVIState(
        layout=layout,
        num_clients=3,
        prior_mean_arrays=[
            np.array([[prior_mean]], dtype=np.float32)
        ],
        prior_std=prior_std,
        damping=rho,
    )

    for rnd in range(1, 81):
        proposals = {}

        old_global = state.global_arrays()
        gm0, gt0 = unpack_pvifl(
            old_global, layout
        )

        for k in range(3):
            cm, ct = unpack_pvifl(
                state.cavity_arrays(k), layout
            )

            # Independently verify cavity construction.
            expected_cavity_tau = (
                float(gt0[0].item())
                + 2 * float(
                    state.eta2_factors[k, 0]
                )
            )
            expected_cavity_eta1 = (
                float(gm0[0].item())
                * float(gt0[0].item())
                - float(state.eta1_factors[k, 0])
            )

            assert np.isclose(
                ct[0].item(), expected_cavity_tau,
                rtol=1e-5, atol=1e-5
            )

            assert np.isclose(
                cm[0].item(),
                expected_cavity_eta1 / expected_cavity_tau,
                rtol=1e-5, atol=1e-5
            )

            # Exact local posterior for Gaussian likelihood.
            local_tau = (
                float(ct[0].item()) + like_tau[k]
            )

            local_eta1 = (
                float(cm[0].item())
                * float(ct[0].item())
                + like_eta1[k]
            )

            proposals[k] = pack_pvifl(
                [np.array(
                    [[local_eta1/local_tau]],
                    dtype=np.float32
                )],
                [np.array(
                    [[local_tau]],
                    dtype=np.float32
                )],
            )

        proposal = state.propose_updates(proposals)
        state.commit(proposal)

        gm, gt = unpack_pvifl(
            state.global_arrays(), layout
        )

        # Exact damped factor trajectory.
        a = 1 - (1-rho)**rnd

        expected_tau = (
            prior_tau + a*like_tau.sum()
        )

        expected_mean = (
            prior_tau*prior_mean
            + a*like_eta1.sum()
        ) / expected_tau

        assert np.isclose(
            gt[0].item(), expected_tau,
            rtol=2e-5, atol=2e-5
        )

        assert np.isclose(
            gm[0].item(), expected_mean,
            rtol=2e-5, atol=2e-5
        )

    exact_tau = prior_tau + like_tau.sum()
    exact_mean = (
        prior_tau*prior_mean + like_eta1.sum()
    ) / exact_tau

    assert np.isclose(
        gt[0].item(), exact_tau, rtol=2e-5
    )
    assert np.isclose(
        gm[0].item(), exact_mean, rtol=2e-5
    )

    print(
        "PASS: exact Gaussian posterior; "
        "cavities, damping and no double-counting",
        "mean=", gm[0].item(),
        "precision=", gt[0].item()
    )

    # 4.3 Check parity with actual installed local trainer.
    cfg = load_config(REF)

    cfg.training.local_epochs = 2
    cfg.training.batch_size = 4

    cfg.pvifl.local_init = "cavity"
    cfg.pvifl.first_init_std = None
    cfg.pvifl.logstd_lr = None
    cfg.pvifl.diagnostics = False
    cfg.pvifl.mc_train = 1

    torch.manual_seed(123)

    model = nn.Linear(2, 2)

    means = model_to_ndarrays(model)
    prec = [
        np.full_like(a, 100, dtype=np.float32)
        for a in means
    ]

    loader = DataLoader(
        TensorDataset(
            torch.tensor([
                [1., 0.],
                [0., 1.],
                [-1., 0.],
                [0., -1.]
            ]),
            torch.tensor([0, 1, 1, 0]),
        ),
        batch_size=4,
        shuffle=False,
    )

    kwargs = dict(
        device=torch.device("cpu"),
        cavity_mean_arrays=means,
        cavity_precision_arrays=prec,
        client_size=4,
    )

    torch.manual_seed(765)
    a, ma = original.train_pvifl(
        model, loader, cfg, **kwargs
    )

    torch.manual_seed(765)
    b, mb = reproduction.train_pvifl(
        model, loader, cfg, **kwargs,
        paper_epoch_limit=2
    )

    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)

    assert ma == mb

    print("PASS: exact fixed-epoch trainer parity")

    # 4.4 Verify that the new stopping hook actually stops
    # at an epoch boundary without changing the objective.
    calls = []

    def stop(epoch, *args):
        calls.append(epoch)
        return epoch == 2

    torch.manual_seed(765)

    c, mc = reproduction.train_pvifl(
        model, loader, cfg, **kwargs,
        paper_epoch_limit=10,
        paper_stop=stop,
    )

    assert calls == [0, 1, 2]
    assert mc["local_epochs"] == 2

    for x, y in zip(a, c):
        np.testing.assert_array_equal(x, y)

    print("PASS: convergence hook stops at correct epoch")
    print("ALL REPRODUCTION CORRECTNESS TESTS PASSED")


# =========================================================
# 5. FIXED-NOISE LOCAL CONVERGENCE PROBE
# =========================================================

class ObjectiveProbe:
    def __init__(
        self, model, dataset, indices,
        device, client_size,
        mode, limit, seed,
        max_probe_examples=None
    ):
        import torch
        from torch.utils.data import DataLoader, Subset

        self.model = model
        self.device = device
        self.client_size = client_size
        self.mode = mode
        self.limit = limit
        self.seed = seed
        self.history = []
        self.stable = 0
        self.plateau = False

        indices = np.asarray(indices, dtype=np.int64)

        if (
            max_probe_examples is not None
            and len(indices) > max_probe_examples
        ):
            rng = np.random.default_rng(seed)
            indices = rng.choice(
                indices,
                size=max_probe_examples,
                replace=False
            )

        self.probe_size = len(indices)

        self.loader = DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=BATCH,
            shuffle=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        )

    def measure(self, epoch, means, logstds, cms, cts):
        import torch
        import torch.nn.functional as F
        from torch.func import functional_call

        names = [
            n for n, _ in self.model.named_parameters()
        ]

        # Fixed common random numbers at every check.
        generator = torch.Generator(
            device=self.device
        ).manual_seed(self.seed)

        was_training = self.model.training
        self.model.eval()

        try:
            with torch.no_grad():
                nll = 0.

                for _ in range(PROBE_MC):
                    sampled = [
                        mu + ls.exp() * torch.randn(
                            mu.shape,
                            dtype=mu.dtype,
                            device=mu.device,
                            generator=generator
                        )
                        for mu, ls in zip(means, logstds)
                    ]

                    mapping = dict(zip(names, sampled))

                    for x, y in self.loader:
                        x = x.to(self.device)
                        y = y.to(self.device)

                        logits = functional_call(
                            self.model, mapping, (x,)
                        )

                        nll += float(
                            F.cross_entropy(
                                logits, y,
                                reduction="sum"
                            ).item()
                        )

                # Full likelihood for client probes.
                # Scaled fixed subset estimate for the
                # large centralized controls.
                nll *= (
                    self.client_size /
                    (PROBE_MC*self.probe_size)
                )

                # Float64 diagnostic KL evaluation.
                kl = 0.

                for mu, ls, cm, ct in zip(
                    means, logstds, cms, cts
                ):
                    tau = ct.double()
                    ratio = tau * (
                        2*ls.double()
                    ).exp()

                    value = .5 * (
                        ratio - 1 - ratio.log()
                        + tau * (
                            mu.double()-cm.double()
                        ).square()
                    ).sum()

                    kl += float(value.item())

                objective = finite(nll + kl)

                return {
                    "epoch": epoch,
                    "probe_examples": self.probe_size,
                    "nll": finite(nll),
                    "kl": finite(kl),
                    "objective": objective,
                    "objective_per_example":
                        objective/self.client_size,
                }

        finally:
            self.model.train(was_training)

    def __call__(
        self, epoch, means, logstds, cms, cts
    ):
        check = (
            epoch == 0
            or epoch == self.limit
            or (
                self.mode == "converge"
                and epoch % CHECK_EVERY == 0
            )
        )

        if not check:
            return False

        result = self.measure(
            epoch, means, logstds, cms, cts
        )

        self.history.append(result)

        if self.mode != "converge" or epoch == 0:
            return False

        prev = self.history[-2]["objective_per_example"]
        now = result["objective_per_example"]

        relative = (
            abs(now-prev) /
            max(1., abs(prev))
        )

        if epoch >= MIN_EPOCHS:
            self.stable = (
                self.stable + 1
                if relative <= REL_TOL
                else 0
            )

            if self.stable >= PATIENCE:
                self.plateau = True
                return True

        return False


# =========================================================
# 6. PREDICTIVE EVALUATION
# =========================================================

def evaluate(model, test_loader, arrays, layout, device, rnd):
    import torch
    from torch.func import functional_call

    means, prec = unpack_pvifl(arrays, layout)

    names = [
        n for n, _ in model.named_parameters()
    ]

    mu = [
        torch.as_tensor(
            a, dtype=torch.float32, device=device
        )
        for a in means
    ]
    tau = [
        torch.as_tensor(
            a, dtype=torch.float32, device=device
        )
        for a in prec
    ]

    generator = torch.Generator(
        device=device
    ).manual_seed(SEED + 991)

    maps = []

    for _ in range(EVAL_MC):
        samples = [
            a + torch.rsqrt(b) * torch.randn(
                a.shape,
                device=device,
                dtype=a.dtype,
                generator=generator,
            )
            for a, b in zip(mu, tau)
        ]

        maps.append(dict(zip(names, samples)))

    mean_map = dict(zip(names, mu))

    model.eval()

    total = mean_correct = mc_correct = 0
    mean_nll = mc_nll = 0.

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            mp = torch.softmax(
                functional_call(
                    model, mean_map, (x,)
                ),
                dim=1,
            )

            pp = torch.zeros_like(mp)

            for mapping in maps:
                logits = functional_call(
                    model, mapping, (x,)
                )
                pp += torch.softmax(logits, dim=1)

            pp /= EVAL_MC

            mean_correct += int(
                (mp.argmax(1) == y).sum().item()
            )
            mc_correct += int(
                (pp.argmax(1) == y).sum().item()
            )

            mean_nll -= float(
                mp.gather(1, y[:, None])
                .clamp_min(1e-12).log().sum().item()
            )
            mc_nll -= float(
                pp.gather(1, y[:, None])
                .clamp_min(1e-12).log().sum().item()
            )

            total += int(y.numel())

    t = np.concatenate([
        a.astype(np.float64).reshape(-1)
        for a in prec
    ])

    return {
        "round": rnd,
        "mean_accuracy_pct":
            100*mean_correct/total,
        "mc_accuracy_pct":
            100*mc_correct/total,
        "mean_nll": finite(mean_nll/total),
        "mc_nll": finite(mc_nll/total),
        "precision_min": finite(t.min()),
        "precision_max": finite(t.max()),
        "global_std_mean": finite(
            np.mean(1/np.sqrt(t))
        ),
    }


# =========================================================
# 7. CHECK GLOBAL AND CAVITY PROPERNESS BEFORE COMMIT
# =========================================================

def verify_proposal(state, proposal):
    eta1 = (
        state.prior_eta1
        + np.sum(
            proposal.eta1_factors,
            axis=0, dtype=np.float64
        )
    )
    eta2 = (
        state.prior_eta2
        + np.sum(
            proposal.eta2_factors,
            axis=0, dtype=np.float64
        )
    )

    tau = -2*eta2

    if not np.isfinite(eta1/tau).all():
        raise FloatingPointError("Nonfinite global mean")

    if (
        np.any(tau < state.precision_min)
        or np.any(tau > state.precision_max)
    ):
        raise FloatingPointError("Improper global precision")

    minimum = float(tau.min())

    for k in range(state.num_clients):
        cavity_tau = (
            tau + 2*proposal.eta2_factors[k]
        )
        cavity_eta1 = (
            eta1 - proposal.eta1_factors[k]
        )

        if (
            not np.isfinite(cavity_tau).all()
            or np.any(
                cavity_tau < state.precision_min
            )
            or np.any(
                cavity_tau > state.precision_max
            )
            or not np.isfinite(
                cavity_eta1/cavity_tau
            ).all()
        ):
            raise FloatingPointError(
                f"Improper proposed cavity: client {k}"
            )

        minimum = min(
            minimum, float(cavity_tau.min())
        )

    return minimum


# =========================================================
# 8. MAIN TRAINING EXPERIMENT
# =========================================================

def execute_job(workdir, job):
    import torch
    from torch.utils.data import DataLoader, Subset

    reproduction = load_trainer(workdir)

    cfg = config_for(job)

    torch.set_num_threads(1)
    central.seed_everything(SEED)

    data = training_dataset(cfg)
    test_loader = central.load_test_loader(cfg)

    parts = read_partition(
        workdir / "partitions" /
        f"{job['partition']}.npz"
    )

    assert _hash_partitions(parts) == \
        job["partition_sha256"]

    assert sum(map(len, parts)) == job["num_samples"]

    run = workdir / "runs" / job["arm"]

    # Never overwrite a completed or incomplete run.
    run.mkdir(parents=True, exist_ok=False)

    old.atomic_json(run / "job.json", job)

    old.atomic_json(
        run / "trainer_settings.json",
        {
            "pvifl": cfg.to_dict()["pvifl"],
            "architecture": job["architecture"],
            "max_local_epochs":
                job["max_local_epochs"],
            "convergence_check_every":
                CHECK_EVERY,
            "convergence_patience": PATIENCE,
            "convergence_rel_tol": REL_TOL,
            "actual_flower_transport": False,
            "communication_accounting":
                "not_applicable",
        }
    )

    try:
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        if device.type != "cuda":
            raise RuntimeError(
                "GPU worker cannot access CUDA"
            )

        model = build_model(
            cfg, job["architecture"]
        ).to(device)

        for name, _ in model.named_buffers():
            if (
                "running_mean" in name
                or "running_var" in name
            ):
                raise RuntimeError(
                    "Mutable BatchNorm state unsupported"
                )

        layout = ParameterLayout.from_model(model)

        prior = initial_pvifl_state(
            model_to_ndarrays(model),
            prior_std=job["prior_std"],
            prior_mean_mode=job["prior_mean"],
        )

        current = [
            a.copy() for a in prior
        ]

        prior_mu, prior_tau = unpack_pvifl(
            prior, layout
        )

        state = None

        if job["kind"] == "pvi":
            state = SynchronousPVIState(
                layout=layout,
                num_clients=len(parts),
                prior_mean_arrays=prior_mu,
                prior_std=job["prior_std"],
                damping=job["damping"],
                precision_min=cfg.pvifl.precision_min,
                precision_max=cfg.pvifl.precision_max,
            )

            state.validate_global_matches(current)

            fit_parts = parts
        else:
            fit_parts = [
                np.concatenate(parts)
            ]

        evaluation_path = run / "global_metrics.csv"
        rounds_path = run / "round_metrics.csv"
        client_path = run / "client_metrics.csv"
        probes_path = run / "probe_history.csv"

        initial_eval = evaluate(
            model, test_loader, current,
            layout, device, 0
        )

        append_rows(
            evaluation_path, [initial_eval]
        )

        cumulative_examples = 0
        cumulative_steps = 0

        for rnd in range(1, job["rounds"] + 1):
            outputs = {}
            client_rows = []
            probe_rows = []

            for cid, indices in enumerate(fit_parts):
                seed = (
                    SEED + 100003*rnd + 1009*cid
                )

                central.seed_everything(seed)

                loader = DataLoader(
                    Subset(
                        data,
                        indices.astype(np.int64).tolist()
                    ),
                    batch_size=BATCH,
                    shuffle=True,
                    drop_last=False,
                    num_workers=0,
                    generator=torch.Generator()
                    .manual_seed(seed),
                )

                if state is not None:
                    context = state.cavity_arrays(cid)
                    init_kwargs = {}
                else:
                    context = prior

                    im, ip = unpack_pvifl(
                        current, layout
                    )

                    init_kwargs = dict(
                        initial_mean_arrays=im,
                        initial_precision_arrays=ip,
                    )

                cm, ct = unpack_pvifl(
                    context, layout
                )

                probe = ObjectiveProbe(
                    model=model,
                    dataset=data,
                    indices=indices,
                    device=device,
                    client_size=len(indices),
                    mode=job["mode"],
                    limit=job["max_local_epochs"],
                    seed=314159 + cid,
                    max_probe_examples=(
                        1024
                        if state is None else None
                    ),
                )

                updated, metrics = \
                    reproduction.train_pvifl(
                        model, loader, cfg,
                        device=device,
                        cavity_mean_arrays=cm,
                        cavity_precision_arrays=ct,
                        client_size=len(indices),
                        paper_epoch_limit=
                            job["max_local_epochs"],
                        paper_stop=probe,
                        **init_kwargs,
                    )

                outputs[cid] = updated

                epochs = int(metrics["local_epochs"])
                steps = int(metrics["local_steps"])

                cumulative_steps += steps
                cumulative_examples += (
                    epochs * len(indices)
                )

                start = probe.history[0]
                end = probe.history[-1]

                assert start["epoch"] == 0
                assert end["epoch"] == epochs

                row = {
                    "round": rnd,
                    "client_id": cid,
                    "samples": len(indices),
                    "epochs": epochs,
                    "steps": steps,
                    "plateau_reached":
                        int(probe.plateau),
                    "hit_convergence_cap": int(
                        job["mode"] == "converge"
                        and not probe.plateau
                        and epochs ==
                            job["max_local_epochs"]
                    ),
                    "probe_objective_before":
                        start["objective"],
                    "probe_objective_after":
                        end["objective"],
                    "probe_objective_change":
                        end["objective"]
                        - start["objective"],
                    "probe_nll_before":
                        start["nll"],
                    "probe_nll_after":
                        end["nll"],
                    "probe_kl_before":
                        start["kl"],
                    "probe_kl_after":
                        end["kl"],
                    "train_accuracy":
                        finite(metrics["train_accuracy"]),
                    "task_loss":
                        finite(metrics["task_loss"]),
                    "posterior_std_mean":
                        finite(
                            metrics["pvi_posterior_std_mean"]
                        ),
                }

                client_rows.append(row)

                for item in probe.history:
                    probe_rows.append({
                        "round": rnd,
                        "client_id": cid,
                        **item,
                    })

            # Preserve local diagnostics even if the
            # upcoming server proposal is improper.
            append_rows(client_path, client_rows)
            append_rows(probes_path, probe_rows)

            cavity_min = None

            if state is not None:
                proposal = state.propose_updates(outputs)

                # Do not silently lower damping or
                # clamp individual likelihood factors.
                cavity_min = verify_proposal(
                    state, proposal
                )

                state.commit(proposal)
                current = proposal.global_arrays

                state.validate_global_matches(current)
            else:
                current = outputs[0]

            means, precisions = unpack_pvifl(
                current, layout
            )

            K = len(client_rows)

            avg = lambda key: (
                sum(float(r[key]) for r in client_rows)/K
            )

            record = {
                "round": rnd,
                "num_fits": K,
                "mean_local_epochs": avg("epochs"),
                "max_local_epochs": max(
                    r["epochs"] for r in client_rows
                ),
                "sum_local_steps": sum(
                    r["steps"] for r in client_rows
                ),
                "plateau_fraction":
                    avg("plateau_reached"),
                "cap_fraction":
                    avg("hit_convergence_cap"),
                "objective_decrease_fraction": (
                    sum(
                        r["probe_objective_change"] < 0
                        for r in client_rows
                    )/K
                ),
                "mean_probe_objective_change":
                    avg("probe_objective_change"),
                "mean_local_train_accuracy":
                    avg("train_accuracy"),
                "global_precision_min": min(
                    float(a.min()) for a in precisions
                ),
                "global_precision_max": max(
                    float(a.max()) for a in precisions
                ),
                "cavity_precision_min": cavity_min,
                "cumulative_examples_seen":
                    cumulative_examples,
                "cumulative_local_steps":
                    cumulative_steps,
            }

            append_rows(rounds_path, [record])

            if (
                rnd % EVAL_EVERY == 0
                or rnd == job["rounds"]
            ):
                result = evaluate(
                    model, test_loader, current,
                    layout, device, rnd
                )

                append_rows(
                    evaluation_path, [result]
                )

                print(
                    job["arm"],
                    f"R{rnd}",
                    "Mean=", result["mean_accuracy_pct"],
                    "MC=", result["mc_accuracy_pct"],
                    "Plateau=", record["plateau_fraction"],
                    "Cap=", record["cap_fraction"],
                    "Objective decrease=",
                    record["objective_decrease_fraction"],
                    flush=True,
                )
            else:
                print(
                    job["arm"],
                    f"R{rnd} committed",
                    "Plateau=", record["plateau_fraction"],
                    "Cap=", record["cap_fraction"],
                    flush=True
                )

        payload = {
            f"array_{i:04d}": a
            for i, a in enumerate(current)
        }

        if state is not None:
            payload.update(
                state.checkpoint_arrays()
            )

        np.savez_compressed(
            run / "final_state.npz",
            **payload
        )

        old.atomic_json(
            run / "status.json",
            {
                "status": "COMPLETE",
                "completed_rounds": job["rounds"],
                "partition_sha256":
                    job["partition_sha256"],
            }
        )

        print(
            "SUCCESSFULLY COMPLETED", job["arm"],
            flush=True
        )

    except Exception as exc:
        old.atomic_json(
            run / "status.json",
            {
                "status": "FAILED",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        raise


# =========================================================
# 9. VALIDATE AND SUMMARIZE RESULTS
# =========================================================

def inspect(workdir, job):
    run = workdir / "runs" / job["arm"]

    if not run.exists():
        return "PENDING", ""

    try:
        status = json.loads(
            (run / "status.json").read_text()
        )

        if status["status"] != "COMPLETE":
            return "INCOMPLETE", status.get(
                "error", "Failed job"
            )

        if json.loads(
            (run / "job.json").read_text()
        ) != job:
            raise ValueError("Job configuration mismatch")

        if status["partition_sha256"] != \
                job["partition_sha256"]:
            raise ValueError("Partition mismatch")

        g = read_rows(run / "global_metrics.csv")
        t = read_rows(run / "round_metrics.csv")
        c = read_rows(run / "client_metrics.csv")

        expected_eval = sorted(set(
            [0, job["rounds"]] +
            list(range(
                EVAL_EVERY,
                job["rounds"]+1,
                EVAL_EVERY
            ))
        ))

        assert [int(r["round"]) for r in g] == \
            expected_eval

        assert [int(r["round"]) for r in t] == \
            list(range(1, job["rounds"]+1))

        fits = (
            job["num_clients"]
            if job["kind"] == "pvi" else 1
        )

        expected_roster = {
            (rnd, k)
            for rnd in range(1, job["rounds"]+1)
            for k in range(fits)
        }

        actual_roster = {
            (int(r["round"]), int(r["client_id"]))
            for r in c
        }

        assert len(c) == fits*job["rounds"]
        assert actual_roster == expected_roster

        for r in g:
            assert 0 <= finite(
                r["mean_accuracy_pct"]
            ) <= 100
            assert 0 <= finite(
                r["mc_accuracy_pct"]
            ) <= 100
            finite(r["mc_nll"])
            assert 0 < finite(
                r["precision_min"]
            ) <= finite(r["precision_max"])

        assert (run / "final_state.npz").is_file()

        return "COMPLETE", ""

    except Exception as exc:
        return "INCOMPLETE", str(exc)


def summarize(workdir):
    rows = []
    trajectory = []

    for job in load_plan(workdir):
        run = workdir / "runs" / job["arm"]
        status, error = inspect(workdir, job)

        row = {
            **job,
            "status": status,
            "error": error,
        }

        g = read_rows(run / "global_metrics.csv")
        t = read_rows(run / "round_metrics.csv")
        c = read_rows(run / "client_metrics.csv")

        row["completed_rounds"] = (
            int(t[-1]["round"]) if t else 0
        )

        if g:
            last = g[-1]

            row.update({
                "last_evaluated_round":
                    int(last["round"]),
                "mean_accuracy_pct":
                    float(last["mean_accuracy_pct"]),
                "mc_accuracy_pct":
                    float(last["mc_accuracy_pct"]),
                "mean_nll":
                    float(last["mean_nll"]),
                "mc_nll":
                    float(last["mc_nll"]),
                "peak_mean_accuracy_pct": max(
                    float(r["mean_accuracy_pct"])
                    for r in g
                ),
                "peak_mc_accuracy_pct": max(
                    float(r["mc_accuracy_pct"])
                    for r in g
                ),
                "global_std_mean":
                    float(last["global_std_mean"]),
            })

            for item in g:
                trajectory.append({
                    "arm": job["arm"],
                    "kind": job["kind"],
                    **item
                })

        if c:
            row.update({
                "mean_local_epochs": (
                    sum(float(r["epochs"]) for r in c)
                    / len(c)
                ),
                "objective_decrease_fraction": (
                    sum(
                        float(r["probe_objective_change"]) < 0
                        for r in c
                    )/len(c)
                ),
                "total_examples_seen": sum(
                    int(r["samples"])*int(r["epochs"])
                    for r in c
                ),
                "total_local_optimizer_steps": sum(
                    int(r["steps"]) for r in c
                ),
            })

            if job["mode"] == "converge":
                row.update({
                    "plateau_fraction": (
                        sum(
                            int(r["plateau_reached"])
                            for r in c
                        )/len(c)
                    ),
                    "cap_fraction": (
                        sum(
                            int(r["hit_convergence_cap"])
                            for r in c
                        )/len(c)
                    ),
                })

        rows.append(row)

        print(
            job["arm"], status,
            "rounds=", row["completed_rounds"],
            "mean=", row.get("mean_accuracy_pct", "-"),
            "MC=", row.get("mc_accuracy_pct", "-"),
            "cap=", row.get("cap_fraction", "-"),
            error,
            flush=True
        )

    old.write_table(workdir / "summary.csv", rows)

    if trajectory:
        old.write_table(
            workdir / "trajectory.csv", trajectory
        )

    return rows


# =========================================================
# 10. TWO-GPU SHARED QUEUE
# =========================================================

def gpu_worker(gpu, tasks, workdir, logdir, rounds, cap):
    outcomes = []

    while True:
        try:
            job = tasks.get_nowait()
        except queue.Empty:
            break

        env = os.environ.copy()

        env.pop("RAY_ADDRESS", None)

        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "PYTHONPATH": str(ROOT / "src"),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        })

        path = logdir / f"{job['arm']}.log"

        print(
            "GPU", gpu, "START", job["arm"],
            flush=True
        )

        cmd = [
            sys.executable, "-u", "-B",
            str(ROOT / "scripts/pvifl_paper_repro.py"),
            "worker",
            "--rounds", str(rounds),
            "--cap", str(cap),
            "--job", job["arm"],
        ]

        rc = None
        error = ""

        try:
            with path.open("w") as log:
                rc = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode

            status, detail = inspect(workdir, job)

            if rc != 0 or status != "COMPLETE":
                error = f"rc={rc}, {status}: {detail}"

        except Exception as exc:
            error = str(exc)

        outcomes.append({
            "arm": job["arm"],
            "gpu": gpu,
            "returncode": rc,
            "error": error,
            "log": str(path),
        })

        print(
            "GPU", gpu, "END", job["arm"],
            "PASS" if not error else "FAIL " + error,
            flush=True
        )

    return outcomes


def run_queue(workdir, rounds, cap):
    load_trainer(workdir)
    plan = load_plan(workdir)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    logdir = workdir / "logs" / stamp
    logdir.mkdir(parents=True, exist_ok=True)

    # Single controller across all reproduction horizons.
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        tasks = queue.Queue()
        blocked = []

        # Begin with the original heterogeneous setting,
        # fixed-epoch reference and homogeneous control.
        priority = {
            "a01_paper_conv": 0,
            "a02_paper_e10": 1,
            "c01_homo_conv": 2,
            "c02_central_full": 3,
        }

        plan = sorted(
            plan,
            key=lambda j: priority.get(j["arm"], 10)
        )

        for job in plan:
            status, error = inspect(workdir, job)

            if status == "COMPLETE":
                print("SKIP COMPLETE", job["arm"])
            elif status == "PENDING":
                tasks.put(job)
            else:
                blocked.append({
                    "arm": job["arm"],
                    "error": error
                })
                print("BLOCKED", job["arm"], error)

        print(
            "Queue:", tasks.qsize(), "pending;",
            len(blocked), "blocked",
            flush=True
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(
                gpu_worker, 0, tasks, workdir,
                logdir, rounds, cap
            )
            b = pool.submit(
                gpu_worker, 1, tasks, workdir,
                logdir, rounds, cap
            )

            outcomes = a.result() + b.result()

        rows = summarize(workdir)

        success = (
            len(rows) == 18
            and all(
                r["status"] == "COMPLETE"
                for r in rows
            )
            and not any(
                x["error"] for x in outcomes
            )
        )

        old.atomic_json(
            workdir / "controller_status.json",
            {
                "success": success,
                "jobs": outcomes,
                "blocked": blocked,
            }
        )

        export(workdir)

        return 0 if success else 1


# =========================================================
# 11. EXPORT
# =========================================================

def export(workdir):
    summarize(workdir)

    dest = workdir / (
        "PVIFL_paper_reproduction_" +
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        ) + ".zip"
    )

    with zipfile.ZipFile(
        dest, "w", zipfile.ZIP_DEFLATED
    ) as archive:

        for path in sorted(workdir.rglob("*")):
            if not path.is_file():
                continue

            # Exclude large final model/factor checkpoints.
            if (
                path.name == "final_state.npz"
                or path.suffix == ".zip"
                or path.name == "controller.pid"
                or path.name == "controller.lock"
            ):
                continue

            archive.write(
                path,
                str(path.relative_to(workdir))
            )

        archive.write(
            ROOT / "scripts/pvifl_paper_repro.py",
            "runner_source.py"
        )

    print("UPLOAD THIS FILE:", dest, flush=True)
    return dest


# =========================================================
# 12. COMMAND LINE
# =========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=[
            "prepare", "check", "run",
            "summary", "export", "worker"
        ]
    )

    parser.add_argument(
        "--rounds", type=int, default=50
    )
    parser.add_argument(
        "--cap", type=int, default=200
    )
    parser.add_argument("--job")

    args = parser.parse_args()

    verify_import()

    workdir = folder(args.rounds, args.cap)

    if args.command == "prepare":
        prepare(args.rounds, args.cap)

    elif args.command == "check":
        correctness_tests(workdir)

    elif args.command == "run":
        raise SystemExit(
            run_queue(workdir, args.rounds, args.cap)
        )

    elif args.command == "summary":
        summarize(workdir)

    elif args.command == "export":
        export(workdir)

    else:
        job = next(
            j for j in load_plan(workdir)
            if j["arm"] == args.job
        )

        execute_job(workdir, job)


if __name__ == "__main__":
    main()
