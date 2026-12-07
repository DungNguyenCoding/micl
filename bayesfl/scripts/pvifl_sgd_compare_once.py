#!/usr/bin/env python3

import argparse
import copy
import csv
import fcntl
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import pvifl_tuning_once as original

ROOT = original.ROOT

ORIGINAL_CONFIG = (
    ROOT / "scripts/configs/pvifl_tuning_v1"
)

ORIGINAL_REPORT = (
    ROOT / "reports/pvifl_tuning_v1/summary.csv"
)

CONFIG_ROOT = (
    ROOT / "scripts/configs/pvifl_sgd_compare_v1"
)

REPORT_ROOT = (
    ROOT / "reports/pvifl_sgd_compare_v1"
)

ROUNDS = 20
SEED = 0

SGD_LRS = {
    "mnist": [0.0001, 0.0005, 0.001],
    "cifar10_f0p5": [0.001, 0.003, 0.01],
}

# Reuse the existing summary implementation.
original.CONFIG_ROOT = CONFIG_ROOT
original.REPORT_ROOT = REPORT_ROOT
original.EXPECTED_CANDIDATES = 3


def prepare():
    if CONFIG_ROOT.exists() and list(
        CONFIG_ROOT.rglob("*.yaml")
    ):
        raise RuntimeError(
            "SGD configurations already exist. "
            "Refusing to overwrite."
        )

    manifest = []

    for dataset, learning_rates in SGD_LRS.items():
        base_path = (
            ORIGINAL_CONFIG / dataset / "03_oa03.yaml"
        )

        base = yaml.safe_load(base_path.read_text())

        # Verify the selected Adam reference.
        assert base["method"] == "pvifl"
        assert base["pvifl"]["optimizer"] == "adam"
        assert base["pvifl"]["prior_std"] == 0.03
        assert base["pvifl"]["damping"] == 0.05
        assert base["pvifl"]["prior_mean_mode"] == "model_init"
        assert base["training"]["local_epochs"] == 5
        assert base["training"]["rounds"] == ROUNDS
        assert base["runtime"]["seed"] == SEED

        expected_batch = (
            10 if dataset == "mnist" else 32
        )
        assert base["training"]["batch_size"] == expected_batch

        out = CONFIG_ROOT / dataset
        out.mkdir(parents=True, exist_ok=True)

        for index, lr in enumerate(
            learning_rates, start=1
        ):
            raw = copy.deepcopy(base)
            candidate = f"sgd{index:02d}"

            raw["run_name"] = (
                f"pvifl_sgd_compare_v1_"
                f"{dataset}_{candidate}_seed0"
            )

            # Only change the actual PVI optimizer
            # and its learning rate.
            raw["pvifl"]["optimizer"] = "sgd"
            raw["pvifl"]["lr"] = lr

            path = out / f"{candidate}.yaml"

            path.write_text(
                yaml.safe_dump(
                    raw,
                    sort_keys=False,
                )
            )

            cfg = original.load_config(path)

            assert cfg.method == "pvifl"
            assert cfg.pvifl.optimizer == "sgd"
            assert cfg.training.local_epochs <= 10

            # Verify that nothing else was changed.
            restored = copy.deepcopy(raw)
            restored["run_name"] = base["run_name"]
            restored["pvifl"]["optimizer"] = (
                base["pvifl"]["optimizer"]
            )
            restored["pvifl"]["lr"] = (
                base["pvifl"]["lr"]
            )

            assert restored == base

            manifest.append({
                "dataset": dataset,
                "candidate": candidate,
                "optimizer": "sgd",
                "lr": lr,
                "config": str(path.relative_to(ROOT)),
            })

            print(
                f"PREPARED {dataset} {candidate} "
                f"SGD LR={lr}"
            )

    with (
        CONFIG_ROOT / "candidate_manifest.csv"
    ).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(manifest[0])
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("PASS: Prepared all six SGD experiments.")


def jobs():
    result = []

    # Longer CIFAR jobs first, to balance GPU use.
    for dataset in ("cifar10_f0p5", "mnist"):
        paths = sorted(
            (CONFIG_ROOT / dataset).glob("*.yaml")
        )

        if len(paths) != 3:
            raise RuntimeError(
                f"{dataset}: expected three configs. "
                "Run prepare first."
            )

        for path in paths:
            raw = yaml.safe_load(path.read_text())
            run_name = raw["run_name"]

            out = Path(
                raw["output"]["outputs_dir"]
            )

            if not out.is_absolute():
                out = ROOT / out

            if list(out.glob(run_name + "_*")):
                raise RuntimeError(
                    f"Existing output for {run_name}. "
                    "Refusing to overwrite."
                )

            result.append(
                (dataset, path, run_name)
            )

    return result


def gpu_worker(gpu, work, log_dir):
    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["RAY_TMPDIR"] = (
        f"/tmp/ray_pvifl_sgd_{os.getpid()}_g{gpu}"
    )
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    env.pop("RAY_ADDRESS", None)

    env["PYTHONPATH"] = (
        str(ROOT / "src")
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )

    Path(env["RAY_TMPDIR"]).mkdir(
        parents=True, exist_ok=True
    )

    outcomes = []

    while True:
        try:
            dataset, path, run_name = (
                work.get_nowait()
            )
        except queue.Empty:
            break

        log_path = log_dir / f"{run_name}.log"

        print(
            f"GPU {gpu} START {run_name}",
            flush=True,
        )

        with log_path.open("w") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "bayesfl.main",
                    "--config",
                    str(path),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )

        outcome = {
            "gpu": gpu,
            "dataset": dataset,
            "run_name": run_name,
            "returncode": proc.returncode,
            "log": str(log_path),
        }

        outcomes.append(outcome)

        print(
            f"GPU {gpu} END {run_name} "
            f"RC={proc.returncode}",
            flush=True,
        )

    return outcomes


def summarize():
    original.summarize(
        argparse.Namespace(
            rounds=ROUNDS,
            seed=SEED,
        )
    )

    with ORIGINAL_REPORT.open(newline="") as f:
        adam = [
            {**r, "optimizer": "adam"}
            for r in csv.DictReader(f)
            if r["candidate"] == "03_oa03"
        ]

    with (
        REPORT_ROOT / "summary.csv"
    ).open(newline="") as f:
        sgd = [
            {**r, "optimizer": "sgd"}
            for r in csv.DictReader(f)
        ]

    rows = adam + sgd

    fields = list(dict.fromkeys(
        k for row in rows for k in row
    ))

    path = REPORT_ROOT / "adam_vs_sgd.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nADAM VS SGD COMPARISON")

    for dataset in SGD_LRS:
        print("\n", dataset)

        for row in rows:
            if row["dataset"] != dataset:
                continue

            print(
                row["optimizer"],
                row["lr"],
                row.get("status"),
                "Mean accuracy:",
                row.get("mean_accuracy_pct"),
                "MC accuracy:",
                row.get("mc_accuracy_pct"),
            )

    print("\nComparison report:", path)


def run(log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    lock_path = REPORT_ROOT / "controller.lock"

    with lock_path.open("a") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        work = queue.Queue()

        for job in jobs():
            work.put(job)

        with ThreadPoolExecutor(
            max_workers=2
        ) as pool:
            f0 = pool.submit(
                gpu_worker, 0, work, log_dir
            )

            f1 = pool.submit(
                gpu_worker, 1, work, log_dir
            )

            outcomes = f0.result() + f1.result()

        success = (
            len(outcomes) == 6
            and all(
                x["returncode"] == 0
                for x in outcomes
            )
        )

        (log_dir / "controller_status.json").write_text(
            json.dumps(
                {
                    "success": success,
                    "jobs": outcomes,
                },
                indent=2,
            )
        )

        # Automatically generate results at queue end,
        # even when individual candidates fail.
        summarize()

        return 0 if success else 1


def main():
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="command", required=True
    )

    sub.add_parser("prepare")
    sub.add_parser("summary")

    p = sub.add_parser("run")

    p.add_argument(
        "--log-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.command == "prepare":
        prepare()
    elif args.command == "summary":
        summarize()
    else:
        raise SystemExit(
            run(args.log_dir.resolve())
        )


if __name__ == "__main__":
    main()
