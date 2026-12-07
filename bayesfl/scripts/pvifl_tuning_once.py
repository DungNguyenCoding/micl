
#!/usr/bin/env python3
"""One-shot, two-GPU PVIFL hyperparameter screening."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayesfl.config import load_config


CONFIG_ROOT = ROOT / "scripts/configs/pvifl_tuning_v1"
REPORT_ROOT = ROOT / "reports/pvifl_tuning_v1"
OUTPUT_ROOT = ROOT / "outputs"

PROFILES = {
    "mnist": {
        "base": "scripts/configs/pvifl/pvifl_mnist_s10.yaml",
        "lr_low": 0.0005,
        "lr_high": 0.002,
        "lr_mid": 0.001,
        "base_epochs": 5,
        "base_batch": 10,
        "low_epochs": 1,
        "high_epochs": 5,
        "base_std": 1.0,
    },
    "cifar10_f0p5": {
        "base": "scripts/configs/pvifl/pvifl_cifar10_a0p01_f0p5.yaml",
        "lr_low": 0.0003,
        "lr_high": 0.001,
        "lr_mid": 0.0005,
        "base_epochs": 10,
        "base_batch": 32,
        "low_epochs": 1,
        "high_epochs": 5,
        "base_std": 1.0,
    },
}

EXPECTED_CANDIDATES = 12
DEFAULT_ROUNDS = 20
DEFAULT_SEED = 0


def make_candidates(profile_name, profile):
    candidates = []

    # Eight balanced screening combinations.
    for i, (a, b, c) in enumerate(
        itertools.product((-1, 1), repeat=3), start=1
    ):
        prior_std = 0.03 if a < 0 else 0.10
        damping = 0.005 if b < 0 else 0.05
        lr = profile["lr_low"] if c < 0 else profile["lr_high"]

        if profile_name == "mnist":
            epoch_sign = a * b * c
            batch_size = 10
        else:
            # Orthogonal screening columns for batch size and epochs.
            batch_sign = a * b
            epoch_sign = a * c
            batch_size = 32 if batch_sign < 0 else 512

        local_epochs = (
            profile["low_epochs"]
            if epoch_sign < 0
            else profile["high_epochs"]
        )

        candidates.append({
            "candidate": f"{i:02d}_oa{i:02d}",
            "prior_mean_mode": "model_init",
            "prior_std": prior_std,
            "damping": damping,
            "lr": lr,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
        })

    # Four additional reference configurations.
    if profile_name == "mnist":
        intermediate_batch = 10
        tight_batch = 10
    else:
        intermediate_batch = 128
        tight_batch = 128

    candidates.extend([
        {
            "candidate": "09_anchor_midstd03",
            "prior_mean_mode": "model_init",
            "prior_std": 0.30,
            "damping": 0.025,
            "lr": profile["lr_mid"],
            "local_epochs": 5,
            "batch_size": intermediate_batch,
        },
        {
            "candidate": "10_anchor_current_matched",
            "prior_mean_mode": "model_init",
            "prior_std": 1.0,
            "damping": 0.025,
            "lr": profile["lr_high"],
            "local_epochs": profile["base_epochs"],
            "batch_size": profile["base_batch"],
        },
        {
            "candidate": "11_anchor_paper_standard_normal",
            "prior_mean_mode": "zero",
            "prior_std": 1.0,
            "damping": 0.025,
            "lr": profile["lr_high"],
            "local_epochs": profile["base_epochs"],
            "batch_size": profile["base_batch"],
        },
        {
            "candidate": "12_anchor_tight_rho025",
            "prior_mean_mode": "model_init",
            "prior_std": 0.10,
            "damping": 0.025,
            "lr": profile["lr_high"],
            "local_epochs": 5,
            "batch_size": tight_batch,
        },
    ])

    return candidates


def prepare():
    existing = list(CONFIG_ROOT.rglob("*.yaml")) if CONFIG_ROOT.exists() else []
    if existing:
        raise RuntimeError(
            f"{CONFIG_ROOT} already contains configs. "
            "Refusing to overwrite previous tuning configurations."
        )

    manifest = []

    for profile_name, profile in PROFILES.items():
        base_path = ROOT / profile["base"]
        base_raw = yaml.safe_load(base_path.read_text())
        base_cfg = load_config(base_path)

        candidates = make_candidates(profile_name, profile)
        assert len(candidates) == EXPECTED_CANDIDATES

        for spec in candidates:
            raw = yaml.safe_load(yaml.safe_dump(base_raw))

            run_name = (
                f"pvifl_tune_{profile_name}_"
                f"{spec['candidate']}_seed0"
            )

            raw["run_name"] = run_name
            raw["training"]["rounds"] = DEFAULT_ROUNDS
            raw["training"]["local_epochs"] = spec["local_epochs"]
            raw["training"]["batch_size"] = spec["batch_size"]
            raw["runtime"]["seed"] = DEFAULT_SEED

            raw["pvifl"]["prior_mean_mode"] = spec["prior_mean_mode"]
            raw["pvifl"]["prior_std"] = spec["prior_std"]
            raw["pvifl"]["damping"] = spec["damping"]
            raw["pvifl"]["lr"] = spec["lr"]
            raw["pvifl"]["mc_train"] = 1
            raw["pvifl"]["mc_eval"] = 20

            out_dir = CONFIG_ROOT / profile_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{spec['candidate']}.yaml"

            out_path.write_text(
                yaml.safe_dump(
                    raw,
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

            # Validate through the actual project config loader.
            cfg = load_config(out_path)

            assert cfg.method == "pvifl"
            assert cfg.training.local_epochs <= 10
            assert cfg.data.partition == base_cfg.data.partition
            assert cfg.model.name == base_cfg.model.name
            assert cfg.federation.num_clients == 20
            assert cfg.federation.clients_per_round == 20
            assert cfg.pvifl.mc_train == 1
            assert cfg.pvifl.mc_eval == 20

            manifest.append({
                "profile": profile_name,
                "candidate": spec["candidate"],
                "run_name": run_name,
                "config": str(out_path.relative_to(ROOT)),
                "prior_mean_mode": spec["prior_mean_mode"],
                "prior_std": spec["prior_std"],
                "damping": spec["damping"],
                "lr": spec["lr"],
                "local_epochs": spec["local_epochs"],
                "batch_size": spec["batch_size"],
                "rounds": DEFAULT_ROUNDS,
                "seed": DEFAULT_SEED,
            })

    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = CONFIG_ROOT / "candidate_manifest.csv"

    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    print("PASS: PVIFL tuning configurations prepared.")
    print("MNIST candidates: 12")
    print("CIFAR-10 f0.5 candidates: 12")
    print("Total candidates: 24")
    print("Rounds per candidate:", DEFAULT_ROUNDS)
    print("Manifest:", manifest_path)


def candidate_configs(profile_name):
    directory = CONFIG_ROOT / profile_name
    return sorted(directory.glob("*.yaml"))


def run_lane(gpu, profile_name, log_dir, rounds, seed):
    configs = candidate_configs(profile_name)
    lane_name = f"gpu{gpu}_{profile_name}"

    log_path = log_dir / f"{lane_name}.log"
    status_path = log_dir / f"{lane_name}_status.json"

    failures = []

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["RAY_TMPDIR"] = f"/tmp/ray_pvifl_tuning_v1_gpu{gpu}"
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.pop("RAY_ADDRESS", None)

    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = (
        src_path
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )

    Path(env["RAY_TMPDIR"]).mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"GPU={gpu} PROFILE={profile_name}\n")
        log.write(f"VISIBLE CUDA DEVICE={gpu}\n")
        log.write(f"ROUNDS={rounds} SEED={seed}\n\n")
        log.flush()

        if len(configs) != EXPECTED_CANDIDATES:
            log.write(
                f"ERROR: Expected {EXPECTED_CANDIDATES} configs, "
                f"found {len(configs)}\n"
            )
            return 1

        for index, config_path in enumerate(configs, start=1):
            config = yaml.safe_load(config_path.read_text())
            run_name = config["run_name"]

            log.write(
                f"\n{'=' * 75}\n"
                f"BEGIN {index}/{len(configs)}: {run_name}\n"
                f"CONFIG: {config_path}\n"
            )
            log.flush()

            command = [
                sys.executable,
                "-B",
                "-m",
                "bayesfl.main",
                "--config",
                str(config_path.relative_to(ROOT)),
                "--rounds",
                str(rounds),
                "--seed",
                str(seed),
            ]

            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )

            if result.returncode == 0:
                log.write(f"PASS: {run_name}\n")
            else:
                failures.append({
                    "run_name": run_name,
                    "returncode": result.returncode,
                })
                log.write(
                    f"FAIL: {run_name} "
                    f"returncode={result.returncode}\n"
                )

            log.flush()
            time.sleep(2)

        status = {
            "gpu": gpu,
            "profile": profile_name,
            "candidates": len(configs),
            "failures": failures,
            "success": not failures,
        }

        status_path.write_text(json.dumps(status, indent=2))

    return 0 if not failures else 1


def run_queue(args):
    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite or silently mix previous experiment outputs.
    for profile_name in PROFILES:
        configs = candidate_configs(profile_name)
        if len(configs) != EXPECTED_CANDIDATES:
            raise RuntimeError(
                f"Run prepare first: {profile_name} has {len(configs)} configs"
            )

        for path in configs:
            raw = yaml.safe_load(path.read_text())
            out = Path(raw["output"]["outputs_dir"])
            if not out.is_absolute():
                out = ROOT / out

            existing = list(out.glob(raw["run_name"] + "_*"))
            if existing:
                raise RuntimeError(
                    f"Existing output found for {raw['run_name']}: "
                    f"{existing[0]}. Refusing to overwrite."
                )

    print("Starting two independent PVIFL tuning lanes.")
    print("GPU 0: MNIST")
    print("GPU 1: CIFAR-10 f0.5")
    print("No cross-GPU synchronization is used.")
    print("Log directory:", log_dir)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(
            run_lane, 0, "mnist", log_dir, args.rounds, args.seed
        )
        f1 = pool.submit(
            run_lane, 1, "cifar10_f0p5", log_dir, args.rounds, args.seed
        )

        rc0 = f0.result()
        rc1 = f1.result()

    result = {
        "gpu0_mnist_exit": rc0,
        "gpu1_cifar10_f0p5_exit": rc1,
        "success": rc0 == 0 and rc1 == 0,
    }

    (log_dir / "controller_status.json").write_text(
        json.dumps(result, indent=2)
    )

    print("QUEUE FINISHED:", result)
    return 0 if result["success"] else 1


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def round_number(row):
    value = row.get("round", row.get("server_round", 0))
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def number(row, *keys):
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return ""


def percentage(value):
    if value == "":
        return ""
    return value * 100.0 if abs(value) <= 1.5 else value


def summarize(args):
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    trajectory_rows = []

    for profile_name in PROFILES:
        for config_path in candidate_configs(profile_name):
            raw = yaml.safe_load(config_path.read_text())
            run_name = raw["run_name"]

            out = Path(raw["output"]["outputs_dir"])
            if not out.is_absolute():
                out = ROOT / out

            matches = sorted(
                p for p in out.glob(run_name + "_*") if p.is_dir()
            )

            base = {
                "dataset": profile_name,
                "candidate": config_path.stem,
                "prior_mean_mode": raw["pvifl"]["prior_mean_mode"],
                "prior_std": raw["pvifl"]["prior_std"],
                "damping": raw["pvifl"]["damping"],
                "lr": raw["pvifl"]["lr"],
                "local_epochs": raw["training"]["local_epochs"],
                "batch_size": raw["training"]["batch_size"],
                "expected_rounds": args.rounds,
                "run_dir": "",
            }

            if len(matches) == 0:
                summary_rows.append({
                    **base, "status": "NOT_STARTED",
                    "rounds_completed": 0,
                })
                continue

            if len(matches) > 1:
                summary_rows.append({
                    **base, "status": "MULTIPLE_RUNS",
                    "rounds_completed": "",
                })
                continue

            run_dir = matches[0]
            global_rows = read_csv(
                run_dir / "metrics" / "global_metrics.csv"
            )
            train_rows = read_csv(
                run_dir / "metrics" / "round_train_metrics.csv"
            )

            if not global_rows or not train_rows:
                summary_rows.append({
                    **base, "status": "MISSING_METRICS",
                    "rounds_completed": "",
                    "run_dir": str(run_dir),
                })
                continue

            global_rows.sort(key=round_number)
            train_rows.sort(key=round_number)

            g = global_rows[-1]
            t = train_rows[-1]
            completed = round_number(g)
            train_completed = round_number(t)

            status = (
                "COMPLETE"
                if completed >= args.rounds
                and train_completed >= args.rounds
                else "INCOMPLETE"
            )

            row = {
                **base,
                "status": status,
                "rounds_completed": completed,
                "mean_accuracy_pct": percentage(
                    number(g, "pvifl_mean_accuracy")
                ),
                "mc_accuracy_pct": percentage(
                    number(g, "accuracy")
                ),
                "mean_nll": number(g, "pvifl_mean_nll"),
                "mc_nll": number(g, "nll"),
                "mean_ece": number(g, "pvifl_mean_ece"),
                "mc_ece": number(g, "ece"),
                "mean_brier": number(g, "pvifl_mean_brier"),
                "mc_brier": number(g, "brier"),
                "mutual_information": number(g, "mutual_information"),
                "pvi_elbo": number(t, "pvi_elbo"),
                "task_loss": number(t, "task_loss"),
                "pvi_kl_to_cavity": number(t, "pvi_kl_to_cavity"),
                "posterior_std_mean": number(t, "pvi_posterior_std_mean"),
                "posterior_precision_min": number(
                    t, "pvi_posterior_precision_min"
                ),
                "posterior_precision_max": number(
                    t, "pvi_posterior_precision_max"
                ),
                "global_precision_min": number(
                    t, "pvi_global_precision_min"
                ),
                "global_precision_max": number(
                    t, "pvi_global_precision_max"
                ),
                "run_dir": str(run_dir),
            }

            summary_rows.append(row)

            for gr in global_rows:
                trajectory_rows.append({
                    "dataset": profile_name,
                    "candidate": config_path.stem,
                    "round": round_number(gr),
                    "mean_accuracy_pct": percentage(
                        number(gr, "pvifl_mean_accuracy")
                    ),
                    "mc_accuracy_pct": percentage(
                        number(gr, "accuracy")
                    ),
                    "mean_nll": number(gr, "pvifl_mean_nll"),
                    "mc_nll": number(gr, "nll"),
                    "mean_ece": number(gr, "pvifl_mean_ece"),
                    "mc_ece": number(gr, "ece"),
                })

    fields = list(dict.fromkeys(
        key for row in summary_rows for key in row
    ))

    summary_csv = REPORT_ROOT / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    trajectory_csv = REPORT_ROOT / "trajectory.csv"
    trajectory_fields = [
        "dataset", "candidate", "round",
        "mean_accuracy_pct", "mc_accuracy_pct",
        "mean_nll", "mc_nll", "mean_ece", "mc_ece",
    ]
    with trajectory_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=trajectory_fields)
        writer.writeheader()
        writer.writerows(trajectory_rows)

    md = [
        "# PVIFL one-shot tuning results",
        "",
        f"Screening rounds: {args.rounds}",
        f"Seed: {args.seed}",
        "",
        "Mean accuracy is the primary apples-to-apples metric against FOLA.",
        "MC predictive accuracy, NLL, ECE and precision diagnostics are reported separately.",
        "",
        "| Dataset | Candidate | Status | E | Prior std | Damping | LR | Mean acc % | MC acc % | MC NLL | KL-to-cavity |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in summary_rows:
        md.append(
            f"| {r.get('dataset','')} "
            f"| {r.get('candidate','')} "
            f"| {r.get('status','')} "
            f"| {r.get('local_epochs','')} "
            f"| {r.get('prior_std','')} "
            f"| {r.get('damping','')} "
            f"| {r.get('lr','')} "
            f"| {r.get('mean_accuracy_pct','')} "
            f"| {r.get('mc_accuracy_pct','')} "
            f"| {r.get('mc_nll','')} "
            f"| {r.get('pvi_kl_to_cavity','')} |"
        )

    md.extend([
        "",
        "## Interpretation notes",
        "",
        "- Do not select a candidate using accuracy alone.",
        "- Reject non-finite or incomplete runs.",
        "- Check that global precision remains positive and does not saturate its configured bounds.",
        "- Prefer candidates with improving posterior-mean and MC predictive performance.",
        "- This is a single-seed screening experiment, not a final statistical comparison.",
        "- Do not rank candidates by ELBO alone.",
    ])

    summary_md = REPORT_ROOT / "summary.md"
    summary_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    complete = sum(r.get("status") == "COMPLETE" for r in summary_rows)

    print("Summary:", summary_md)
    print("CSV:", summary_csv)
    print("Trajectory:", trajectory_csv)
    print(f"Complete runs: {complete}/{len(summary_rows)}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare")

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    run_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run_parser.add_argument("--log-dir", required=True)

    summary_parser = sub.add_parser("summary")
    summary_parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    summary_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    args = parser.parse_args()

    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        raise SystemExit(run_queue(args))
    elif args.command == "summary":
        summarize(args)


if __name__ == "__main__":
    main()
