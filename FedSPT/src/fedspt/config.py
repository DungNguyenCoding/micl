"""Versioned strict YAML/JSON configuration with explicit profile differences."""
from __future__ import annotations
import copy
import math
import json
from pathlib import Path
import yaml
from .methods import get_method
from .utils.io import digest

DEFAULTS = {
    "schema": "fedspt_config_v1",
    "dataset": {"name": "cifar10", "train_size": 10000, "test_size": 10000, "clients": 100,
                "partition": "legacy_cifar10", "alpha": 0.1, "subset_seed": 0, "partition_seed": 0,
                "min_client_samples": 2, "synthetic": False},
    "model": {"name": "resnet20", "initialization_order": "legacy"},
    "learning": {"profile": "manuscript", "initialization": "prior", "prior_sigma": 0.05, "sigma0": 0.05,
                 "kl_beta": 1.0, "damping": 0.01, "epochs": 2, "batch_size": 32,
                 "mu_lr": 0.08, "rho_lr": 0.001, "momentum": 0.9, "lr_min_fraction": 0.01,
                 "schedule_rounds": 200, "fedavg_weight_decay": 0.0005,
                 "cavity_policy": "strict", "commit_policy": "strict", "precision_floor": 1e-8},
    "training": {"rounds": 200, "checkpoint_every": 10, "keep_rounds": [20, 50, 100, 150, 200],
                 "client_progress_every": 10, "keep_fraction": 0.25},
    "reporting": {"mode": "adaptive", "segments": 16, "relative_tolerance": 1e-7},
    "wireless": {"bandwidth_hz": 1000000.0, "upload_seconds": 5.0, "power_w": 0.01,
                 "noise_w_hz": 1e-17, "path_loss_exponent": 3.5, "distance_min_m": 50.0,
                 "distance_max_m": 200.0, "seed": 20261228, "fading": "rayleigh",
                 "payload_mode": "paper_core"},
    "allocation": {"solver": "greedy_lp", "exact_max_variables": 10000,
                   "exact_time_limit": 30.0, "mip_relative_gap": 1e-8},
    "evaluation": {"every": 10, "mc_samples": 8, "endpoint_mc_samples": 32,
                   "batch_size": 256, "nelbo": True, "nelbo_mc_samples": 4,
                   "progress_every_batches": 10},
}


def merge(base, override, path=""):
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key not in out:
            raise ValueError(f"Unknown configuration key {path + key}")
        if isinstance(out[key], dict):
            if not isinstance(val, dict):
                raise ValueError(f"Expected mapping at {path + key}")
            out[key] = merge(out[key], val, path + key + ".")
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path):
    path = Path(path)
    data = json.loads(path.read_text()) if path.suffix.lower()==".json" else yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return resolve_config(data)


def resolve_config(data):
    cfg = merge(DEFAULTS, data)
    validate(cfg)
    return cfg


def validate(c):
    if c["schema"] != "fedspt_config_v1":
        raise ValueError("Unsupported configuration schema")
    d, l, t, r, w, e = (c[k] for k in ("dataset", "learning", "training", "reporting", "wireless", "evaluation"))
    if not isinstance(d["synthetic"],bool) or not isinstance(e["nelbo"],bool):
        raise ValueError("synthetic and nelbo must be YAML booleans, not strings")
    if d["name"] not in ("cifar10", "mnist"):
        raise ValueError("Register the new dataset before using it")
    if d["partition"] not in ("legacy_cifar10", "dirichlet", "iid"):
        raise ValueError("Unknown partition")
    if d["partition"] == "legacy_cifar10" and (d["name"], d["train_size"], d["clients"], d["alpha"], d["subset_seed"], d["partition_seed"]) != ("cifar10", 10000, 100, 0.1, 0, 0):
        raise ValueError("legacy_cifar10 is the frozen P01 partition, not a general partition")
    if c["model"]["name"] not in ("resnet20", "lenet", "tiny"):
        raise ValueError("Unknown model")
    if c["model"]["initialization_order"] not in ("legacy", "direct"):
        raise ValueError("Unknown initialization order")
    for k in ("clients", "train_size", "test_size", "min_client_samples"):
        if not isinstance(d[k], int) or d[k] < 1:
            raise ValueError(f"Invalid dataset.{k}")
    if d["min_client_samples"] < 2 or d["train_size"] < d["clients"] * d["min_client_samples"]:
        raise ValueError("Every client requires at least two samples")
    if d["alpha"] <= 0:
        raise ValueError("alpha must be positive")
    if l["profile"] not in ("manuscript", "p01_reference", "custom"):
        raise ValueError("Unknown learning profile")
    if l["initialization"] not in ("prior", "centered_prior", "p01") or l["cavity_policy"] not in ("strict", "p01_floor") or l["commit_policy"] not in ("strict", "reject"):
        raise ValueError("Unknown learning policy")
    if not 0 < l["damping"] <= 1 or not 0 <= l["momentum"] < 1 or not 0 < l["lr_min_fraction"] <= 1:
        raise ValueError("Invalid optimizer scalar")
    for k in ("prior_sigma", "sigma0", "mu_lr", "rho_lr", "kl_beta", "precision_floor"):
        if not math.isfinite(l[k]) or l[k] <= 0:
            raise ValueError(f"Invalid learning.{k}")
    if l["profile"] == "manuscript" and (l["initialization"] not in ("prior", "centered_prior") or l["kl_beta"] != 1 or l["sigma0"] != l["prior_sigma"] or l["cavity_policy"] != "strict" or l["commit_policy"] != "strict"):
        raise ValueError("Manuscript profile requires zero sites, q0=prior, beta=1 and strict validity")
    if l["initialization"] == "centered_prior" and (l["sigma0"] != l["prior_sigma"] or l["cavity_policy"] != "strict" or l["commit_policy"] != "strict"):
        raise ValueError("Centered prior requires sigma0=prior_sigma and strict validity")
    if l["initialization"] == "p01" and l["sigma0"] >= l["prior_sigma"]:
        raise ValueError("P01 initialization requires sigma0 < prior_sigma")
    for section, keys in ((l, ("epochs", "batch_size", "schedule_rounds")), (t, ("rounds", "checkpoint_every", "client_progress_every")),
                           (e, ("every", "mc_samples", "endpoint_mc_samples", "batch_size", "nelbo_mc_samples", "progress_every_batches"))):
        if any(not isinstance(section[k], int) or section[k] < 1 for k in keys):
            raise ValueError("Positive integer configuration expected")
    if l["batch_size"] < 2 or t["rounds"] > l["schedule_rounds"]:
        raise ValueError("batch>=2 and rounds<=schedule_rounds required")
    if not 0 <= t["keep_fraction"] <= 1:
        raise ValueError("keep_fraction outside [0,1]")
    if r["mode"] not in ("adaptive", "common", "exact") or r["segments"] < 1 or not 0 < r["relative_tolerance"] < 1:
        raise ValueError("Invalid reporting settings")
    if w["fading"] not in ("rayleigh", "fixed") or w["payload_mode"] not in ("paper_core", "full"):
        raise ValueError("Invalid radio policy")
    for key in ("bandwidth_hz", "upload_seconds", "power_w", "noise_w_hz", "distance_min_m", "distance_max_m", "path_loss_exponent"):
        if not math.isfinite(w[key]) or w[key] <= 0:
            raise ValueError(f"Invalid wireless.{key}")
    if w["distance_min_m"] > w["distance_max_m"]:
        raise ValueError("Invalid distance range")
    if c["allocation"]["solver"] not in ("greedy_lp", "milp"):
        raise ValueError("Unknown allocation solver")
    if c["allocation"]["exact_time_limit"] <= 0 or c["allocation"]["exact_max_variables"] < 1:
        raise ValueError("Invalid exact-solver limit")
    if l["fedavg_weight_decay"] < 0:
        raise ValueError("Negative weight decay")
    # Reject NaN/Infinity anywhere, including YAML .nan.
    digest(c)


def numerical_identity(cfg, method, seed):
    get_method(method)
    c = copy.deepcopy(cfg)
    # End horizon is allowed to extend up to the already fixed LR horizon.
    for key in ("rounds", "checkpoint_every", "keep_rounds", "client_progress_every"):
        c["training"].pop(key)
    c["evaluation"].pop("progress_every_batches")
    return {"configuration": c, "method": method, "seed": seed}
