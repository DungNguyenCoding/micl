#!/usr/bin/env python3
"""Plot the four Wireless PVI FedKLS learning curves from a queue manifest.

Run from the bayesfl repository root. Reads saved MC-8 evaluation CSVs only;
never imports the learner, uses CUDA, or modifies simulation outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

METHODS = ("EQ-KL", "JOINT-KL", "EQ-DN2", "JOINT-DN2")
DEFAULT_STUDY = "pviwireless_main_20261221_v1"


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_accuracy(path: Path, column: str, mc: int) -> dict[int, float]:
    # The runner publishes each CSV via atomic replacement, so readers see a
    # complete saved snapshot even while the training queue is running.
    points = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        require({"round", column, "mc_samples"} <= set(reader.fieldnames or []),
                f"Unexpected evaluation CSV schema: {path}")
        for row in reader:
            r = int(row["round"])
            acc = float(row[column])
            require(int(row["mc_samples"]) == mc,
                    f"Unexpected MC sample count at round {r}: {path}")
            require(r >= 0 and math.isfinite(acc) and 0 <= acc <= 100,
                    f"Invalid round/accuracy at round {r}: {path}")
            require(r not in points, f"Duplicate evaluation at round {r}: {path}")
            points[r] = acc
    require(points, f"No saved evaluations in {path}")
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd(),
                   help="bayesfl repository root (default: current directory)")
    p.add_argument("--study", default=DEFAULT_STUDY, help="Queue study ID")
    p.add_argument("--seeds", "--seed", nargs="+", type=int, default=[0],
                   help="One or more seeds, e.g. --seeds 0 1 2 3 (default: 0)")
    p.add_argument("--metric", choices=("predictive", "mean"), default="predictive",
                   help="Predictive MC accuracy or posterior-mean network accuracy")
    p.add_argument("--max-round", type=int, default=None,
                   help="Limit the x-axis to this round (default: queue target)")
    p.add_argument("--allow-partial", action="store_true",
                   help="Plot only the common saved evaluation prefix of all selected runs")
    p.add_argument("--no-std", action="store_true", help="Hide the multi-seed SD band")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output directory (default: plots/stage41/<study> under --root)")
    args = p.parse_args()

    root = args.root.resolve()
    seeds = sorted(args.seeds)
    require(len(seeds) == len(set(seeds)) and min(seeds) >= 0,
            "Seeds must be unique nonnegative integers.")
    require(Path(args.study).name == args.study and args.study not in (".", "..", ""),
            "Use a single-component study ID.")
    manifest_path = root / "outputs" / "stage41" / args.study / "study_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("study") == args.study and manifest.get("stage") in ("pilot", "main"),
            f"Not a wireless pilot/main study manifest: {manifest_path}")
    require(manifest.get("synthetic") is False, "Synthetic studies are not real accuracy results.")
    jobs = {job["name"]: job for job in manifest["jobs"] if job["kind"] == "training"}
    selected = [(m, s, f"{m}_s{s}") for m in METHODS for s in seeds]
    missing = [name for _, _, name in selected if name not in jobs]
    require(not missing, f"Runs not in this queue: {', '.join(missing)}")
    targets = {int(jobs[name]["rounds"]) for _, _, name in selected}
    require(len(targets) == 1, "Selected jobs do not share a target round.")
    target = targets.pop()
    limit = target if args.max_round is None else args.max_round
    require(1 <= limit <= target, f"--max-round must be between 1 and {target}.")
    ev = manifest["config"]["evaluation"]
    mc, every = int(ev["mc_eval"]), int(ev["eval_every"])
    column = f"{args.metric}_accuracy_pct"
    expected = sorted({0, 1, *range(every, limit + 1, every)})

    # Resolve job['output'] instead of looking in the main directory blindly:
    # main seed 0 resumes the four original pilot directories in place.
    curves = {}
    ref = None
    for method, seed, name in selected:
        run = (root / jobs[name]["output"]).resolve()
        st = read_json(run / "status.json")
        cfg = read_json(run / "run_config.json")
        require(st.get("synthetic") is False and cfg.get("data_kind") == "cifar10",
                f"{name}: not a real CIFAR-10 result.")
        require(cfg.get("method") == method and cfg["settings"]["seed"] == seed,
                f"{name}: method or seed mismatch in run_config.json.")
        require(cfg["config_sha256"] == manifest["config_sha256"] and
                cfg["source_sha256"] == manifest["source_sha256"],
                f"{name}: source/config differs from study manifest.")
        identity = tuple(cfg.get(k) for k in ("partition_sha256", "data_sha256",
                                             "test_sha256", "radio_sha256", "menu_sha256"))
        if ref is None:
            ref = identity
        require(identity == ref, f"{name}: data/radio/menu mismatch between selected runs.")
        if not args.allow_partial:
            require(st.get("status") == "COMPLETE" and int(st.get("completed_rounds", -1)) >= limit,
                    f"{name}: not complete through R{limit}; use completed seeds or --allow-partial.")
        vals = read_accuracy(run / "metrics" / "global_metrics.csv", column, mc)
        curves[(method, seed)] = vals
        print(f"{name:16s} {st['status']:9s} latest saved evaluation R{max(vals):3d}  {run}")

    # Keep the same seed set and evaluation rounds for every method. Never
    # interpolate unmeasured rounds or silently average a subset of seeds.
    rounds = []
    for r in expected:
        absent = [f"{m}_s{s}" for m, s, _ in selected if r not in curves[(m, s)]]
        if absent:
            if args.allow_partial:
                print(f"Stopping common prefix before R{r}; missing: {', '.join(absent)}")
                break
            raise ValueError(f"Missing R{r} evaluation: {', '.join(absent)}")
        rounds.append(r)
    require(len(rounds) >= 2, "Not enough common saved evaluation points to plot.")
    plotted_end = rounds[-1]

    import matplotlib
    matplotlib.use("Agg")  # works over SSH without X11 or a display
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.8, 5.1), constrained_layout=True)
    styles = {"EQ-KL": ("--", "o"), "JOINT-KL": ("-", "o"),
              "EQ-DN2": ("--", "s"), "JOINT-DN2": ("-", "s")}
    rows = []
    for method in METHODS:
        means, sds = [], []
        for r in rounds:
            values = [curves[(method, s)][r] for s in seeds]
            avg = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else None
            means.append(avg)
            sds.append(sd if sd is not None else 0.0)
            rows.append(dict(method=method, round=r, n_seeds=len(seeds),
                             seeds=",".join(map(str, seeds)), mc_samples=mc,
                             metric=column, mean_accuracy_pct=avg,
                             sample_sd_pct="" if sd is None else sd))
        ls, marker = styles[method]
        line, = ax.plot(rounds, means, linestyle=ls, marker=marker, markersize=4,
                        linewidth=2.2, label=method)
        if len(seeds) > 1 and not args.no_std:
            ax.fill_between(rounds, [a - s for a, s in zip(means, sds)],
                            [a + s for a, s in zip(means, sds)],
                            color=line.get_color(), alpha=0.13, linewidth=0)
        suffix = f" ± {sds[-1]:.2f}" if len(seeds) > 1 else ""
        print(f"{method:10s} R{plotted_end}: {means[-1]:.2f}{suffix}%")

    metric_label = "Predictive test accuracy" if args.metric == "predictive" else "Posterior-mean test accuracy"
    ax.set_xlabel("Communication round")
    ax.set_ylabel(metric_label + " (%)")
    seed_label = "Seed " + str(seeds[0]) if len(seeds) == 1 else f"{len(seeds)} seeds: " + ", ".join(map(str, seeds))
    band = " | mean ± 1 SD" if len(seeds) > 1 and not args.no_std else (" | mean" if len(seeds) > 1 else "")
    eval_label = f"MC-{mc}" if args.metric == "predictive" else f"MC-{mc} evaluation schedule"
    ax.set_title(f"Wireless PVI FedKLS — CIFAR-10\n{seed_label} | {eval_label}{band}", fontsize=12)
    ax.set_xlim(0, plotted_end)
    ax.set_ylim(bottom=0, top=100)
    if plotted_end >= 20:
        tick_step = 20 if plotted_end >= 100 else 10
        ax.set_xticks(sorted({*range(0, plotted_end + 1, tick_step), plotted_end}))
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    out = args.out_dir or root / "plots" / "stage41" / args.study
    out.mkdir(parents=True, exist_ok=True)
    base = out / (f"accuracy_{args.metric}_mc{mc}_seeds-{'-'.join(map(str, seeds))}"
                  f"_r{plotted_end:03d}" + ("_no-std" if args.no_std else ""))
    for ext in ("png", "svg"):
        path = base.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300)
        print(f"Saved {path.resolve()}")
    plt.close(fig)
    path = base.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path.resolve()}")
    print("Trajectory uses scheduled global evaluations only; MC-32 endpoint results are separate.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"ERROR: {exc}")
    except ImportError as exc:
        sys.exit(f"ERROR: {exc}. Install matplotlib in a separate analysis environment if needed.")
