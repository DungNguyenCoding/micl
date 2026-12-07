#!/usr/bin/env python3
"""MNIST Stage-22 supplement: only missing r=0.50 and r=0.10, seeds 1..9.

Run separately AFTER the original selected-three-ratio two-GPU multiseed queue.
This program NEVER alters its configs, manifest, runs, or controller.

GPU 0: KL r=0.50 -> KL r=0.10, then the next seed.
GPU 1: Random r=0.50 -> Random r=0.10, then the next seed.
The GPU lanes are independent (no inter-GPU seed barrier).  Summaries of all
five ratios include only complete 12-method paired seeds, including seed 0.

Commands: prepare | status | run | summary | self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUNNER = ROOT / "scripts" / "mnist_stage22_s10_multiseed.py"
STUDY = "mnist_stage22_s10_missing_ratios_v1"
CONFIG_DIR = ROOT / "scripts" / "configs" / STUDY
MANIFEST = CONFIG_DIR / "study_manifest.json"
LOG_DIR = ROOT / "logs" / STUDY
OUTPUTS = ROOT / "outputs"
REPORT_DIR = ROOT / "reports" / "mnist_stage22_s10_all5_v1"
MISSING_RATIOS = (0.50, 0.10)
EXPECTED_ROUNDS = {0.50: 278, 0.10: 950}
SEEDS = tuple(range(1, 10))


def log(*parts):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), "|", *parts, flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    temp.replace(path)


def source_module():
    if not SOURCE_RUNNER.is_file():
        raise RuntimeError(f"Missing original v2 runner: {SOURCE_RUNNER}")
    spec = importlib.util.spec_from_file_location("mnist_stage22_selected3_source", SOURCE_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import selected-three-ratio runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.ROOT.resolve() != ROOT.resolve():
        raise RuntimeError("Source runner points to another repository")
    return module


def source_state(source):
    original = source.read_manifest()
    if (original.get("ratios") != [0.75, 0.25, 0.05]
            or len(original.get("jobs", [])) != 8
            or original.get("seed0_reused") is not True
            or original.get("budget_bytes") != source.BUDGET):
        raise RuntimeError("Source study is not the expected selected-three-ratio experiment")
    assert {job["key"] for job in original["jobs"]} == {
        "fola_dense", "fedavg_dense",
        *(source.short_key(rule, r)
          for r in (0.75, 0.25, 0.05)
          for rule in ("kl_global_local", "random")),
    }
    return original


def supplement_jobs(source):
    jobs = []
    for ratio in MISSING_RATIOS:
        for gpu, rule in ((0, "kl_global_local"), (1, "random")):
            job = dict(key=source.short_key(rule, ratio), gpu=gpu,
                       method="fola", rule=rule, ratio=ratio)
            job["round_bytes"] = source.byte_cost(job)
            job["rounds"] = source.BUDGET // job["round_bytes"]
            if (job["rounds"] != EXPECTED_ROUNDS[ratio] or
                    job["rounds"] * job["round_bytes"] > source.BUDGET or
                    (job["rounds"] + 1) * job["round_bytes"] <= source.BUDGET):
                raise RuntimeError(f"MNIST budget/round mismatch for {job['key']}: {job}")
            jobs.append(job)
    return jobs


def name_for(seed: int, job: dict) -> str:
    return f"run_{STUDY}_seed{seed}_{job['key']}_r{job['rounds']}"


def source_seed_config(source, seed: int, job: dict) -> Path:
    # Use SAME-SEED and SAME-SELECTOR prepared source config, not a seed-0
    # configuration; all seeds retain their existing RNG/partition identities.
    key = source.short_key(job["rule"], 0.25)
    src_job = next((j for j in source.read_manifest()["jobs"] if j["key"] == key), None)
    if src_job is None:
        raise RuntimeError(f"Missing source job {key}")
    return source.STUDY_DIR / f"{source.new_name(seed, src_job)}.yaml"


def prepared_config(source, seed: int, job: dict):
    import yaml
    from bayesfl.config import load_config
    from bayesfl.data.datasets import partition_stem

    original_path = source_seed_config(source, seed, job)
    original = load_config(original_path)
    if (original.runtime.seed != seed or original.method != "fola"
            or original.compression.selection_rule != job["rule"]
            or original.compression.keep_ratio != 0.25
            or original.communication.max_communication_bytes != source.BUDGET):
        raise RuntimeError(f"Source config identity mismatch: {original_path}")
    source.verified_template(ROOT / source.DENSE_FOLA_TEMPLATE, "fola")
    if original.training.grad_clip_norm is not None:
        raise RuntimeError("Unexpected gradient clipping in source FOLA configuration")
    raw = copy.deepcopy(original.to_dict())
    raw["run_name"] = name_for(seed, job)
    raw["training"]["rounds"] = job["rounds"]
    raw["compression"]["keep_ratio"] = job["ratio"]
    # Explicitly compare ALL other fields, rather than reconstructing defaults.
    reverted = copy.deepcopy(raw)
    reverted["run_name"] = original.run_name
    reverted["training"]["rounds"] = original.training.rounds
    reverted["compression"]["keep_ratio"] = 0.25
    if reverted != original.to_dict():
        raise RuntimeError("The supplementary config alters unrelated scientific settings")
    target = CONFIG_DIR / f"{name_for(seed, job)}.yaml"
    if target.is_file():
        if yaml.safe_load(target.read_text(encoding="utf-8")) != raw:
            raise RuntimeError(f"Config exists with different content: {target}")
        cfg = load_config(target)
    else:
        with tempfile.TemporaryDirectory(prefix="mnist_supp_config_verify_") as d:
            tmp = Path(d) / target.name
            tmp.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
            cfg = load_config(tmp)
    if (cfg.to_dict() != raw or cfg.runtime.seed != seed or
            cfg.training.rounds != job["rounds"] or
            cfg.compression.selection_rule != job["rule"] or
            partition_stem(cfg) != partition_stem(original)):
        raise RuntimeError(f"Config/schema/partition mismatch: {target}")
    return target, raw, original_path


def expected_manifest(source, jobs):
    return dict(schema_version=1, study=STUDY, source_study=source.STUDY,
                source_manifest_sha256=sha256(source.MANIFEST),
                budget_bytes=source.BUDGET, seeds=list(SEEDS),
                ratios=list(MISSING_RATIOS), jobs=jobs,
                note="Only r=.50/.10 KL and random. Uses source seed partitions and scientific defaults.")


def load_manifest(source):
    if not MANIFEST.is_file():
        raise RuntimeError(f"Missing {MANIFEST}; execute prepare first")
    actual = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = expected_manifest(source, supplement_jobs(source))
    if actual != expected:
        raise RuntimeError(f"Supplemental manifest mismatch: {MANIFEST}; do not overwrite it")
    return actual


def old_seed_zero(source, job):
    result, reason = source.extract_completed(0, job, existing_seed0=True)
    return result, reason


def prepare(_args):
    import yaml
    from bayesfl.config import load_config
    from bayesfl.data.datasets import partition_stem

    source = source_module()
    source_state(source)
    jobs = supplement_jobs(source)
    expected = expected_manifest(source, jobs)
    if MANIFEST.is_file() and json.loads(MANIFEST.read_text(encoding="utf-8")) != expected:
        raise RuntimeError(f"Existing supplemental manifest conflict: {MANIFEST}")

    to_create = {}
    for job in jobs:
        old_result, reason = old_seed_zero(source, job)
        if old_result is None:
            raise RuntimeError(f"Missing historical seed-0 result {job['key']}: {reason}")
    for seed in SEEDS:
        for job in jobs:
            target, raw, source_path = prepared_config(source, seed, job)
            if not target.exists():
                to_create[target] = yaml.safe_dump(raw, sort_keys=False)
            # Must be SAME exact partition cache used in the initial study.
            cfg = load_config(source_path)
            stem = partition_stem(cfg)
            for suffix in ("npz", "json"):
                cached = OUTPUTS / "partitions" / f"{stem}.{suffix}"
                if not cached.is_file():
                    raise RuntimeError(f"Source partition cache absent: {cached}")
    # Only write after validating all 36 configs, seed-0 references and caches.
    for path, text in to_create.items():
        atomic_text(path, text)
    if not MANIFEST.exists():
        atomic_text(MANIFEST, json.dumps(expected, indent=2) + "\n")
    log("PREPARED", len(SEEDS) * len(jobs), "supplemental jobs; 2/GPU/seed")
    log("GPU 0: KL r=.50 (R278), KL r=.10 (R950) — independent queue")
    log("GPU 1: random r=.50 (R278), random r=.10 (R950) — independent queue")
    log("NO current study YAML, manifest, partition cache, output, or running job was changed")
    log("IMPORTANT: run waits until all 72 original seed1–9 jobs are complete")
    log("MANIFEST", MANIFEST)


def run_candidates(name: str):
    hits = [OUTPUTS / name, *OUTPUTS.glob(name + "_*")]
    return sorted({p.resolve() for p in hits if p.is_dir()})


def extract_complete(source, seed: int, job: dict):
    from bayesfl.config import load_config
    name = name_for(seed, job)
    candidates = run_candidates(name)
    if not candidates:
        return None, "NOT_STARTED"
    if len(candidates) != 1:
        return None, f"MULTIPLE_RUNS: {candidates}"
    path = candidates[0]
    summary = path / "run_summary.json"
    metrics = path / "metrics" / "global_metrics.csv"
    if not (summary.is_file() and metrics.is_file()):
        return None, f"INCOMPLETE: {path}"
    try:
        info = json.loads(summary.read_text(encoding="utf-8"))
        if (int(info["round_id"]) < job["rounds"] or
                info.get("stop_reason") not in ("max_rounds", "communication_budget") or
                info.get("failure")):
            raise ValueError("Run did not reach valid final round")
        with metrics.open(newline="", encoding="utf-8") as f:
            rows = {int(float(r["round"])): r
                    for r in csv.DictReader(f) if r.get("round")}
        if not all(i in rows for i in range(job["rounds"] + 1)):
            raise ValueError("Missing completed/evaluated rounds")
        final = rows[job["rounds"]]
        if (int(float(final["cumulative_all_array_bytes"])) !=
                job["rounds"] * job["round_bytes"] or
                int(float(final["seed"])) != seed or
                final.get("selection_rule") != job["rule"] or
                final.get("downlink_mode") != "multicast" or
                int(float(final["d"])) != source.D):
            raise ValueError("Final seed/selection/communication identity mismatch")
        requested = load_config(CONFIG_DIR / f"{name}.yaml")
        actual = load_config(path / "resolved_config.yaml")
        if requested.to_dict() != actual.to_dict():
            raise ValueError("Saved resolved config differs from plan")
        acc = float(final["fola_mean_accuracy"])
        if not math.isfinite(acc) or not 0 <= acc <= 1:
            raise ValueError(f"Invalid accuracy: {acc}")
        return (acc * 100.0, path), None
    except Exception as ex:
        return None, f"INVALID: {path}: {ex}"


def ensure_original_done(source):
    original = source_state(source)
    for seed in SEEDS:
        for job in original["jobs"]:
            result, reason = source.extract_completed(seed, job)
            if result is None:
                raise RuntimeError(
                    f"Original 72-job queue is not fully done; cannot share GPUs: "
                    f"seed{seed} {job['key']}: {reason}")
    log("VERIFIED: all 72 original jobs complete; supplemental training may start")


def run_job(source, seed: int, job: dict, stop: threading.Event):
    result, reason = extract_complete(source, seed, job)
    if result is not None:
        log("SKIP VERIFIED", "seed", seed, job["key"])
        return
    if reason != "NOT_STARTED":
        raise RuntimeError(f"Existing partial/invalid output; refusing overwrite: {reason}")
    if stop.is_set():
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / (name_for(seed, job) + ".log")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    cfg = CONFIG_DIR / (name_for(seed, job) + ".yaml")
    command = [sys.executable, "-B", "-m", "bayesfl.main", "--config", str(cfg)]
    log("START", f"GPU{job['gpu']}", f"seed{seed}", job["key"], f"R{job['rounds']}")
    with path.open("x", encoding="utf-8") as f:
        f.write("COMMAND " + " ".join(command) + "\n")
        f.write(f"GPU={job['gpu']} SEED={seed} START={datetime.now(timezone.utc).isoformat()}\n")
        f.flush()
        rc = subprocess.run(command, cwd=ROOT, env=env, stdout=f,
                            stderr=subprocess.STDOUT, check=False).returncode
        f.write(f"\nEXIT_CODE={rc} END={datetime.now(timezone.utc).isoformat()}\n")
    if rc:
        stop.set()
        raise RuntimeError(f"GPU{job['gpu']} seed{seed} {job['key']} failed rc={rc}: {path}")
    result, reason = extract_complete(source, seed, job)
    if result is None:
        stop.set()
        raise RuntimeError(f"Job exited 0 but output validation failed: {reason}")
    log("PASS", f"GPU{job['gpu']}", f"seed{seed}", job["key"], f"{result[0]:.3f}%")


def gpu_queue(source, gpu: int, jobs: list[dict], start: int, end: int,
              stop: threading.Event):
    try:
        for seed in range(start, end + 1):
            if stop.is_set():
                return
            log("GPU", gpu, "SEED", seed, "START")
            for job in jobs:
                if stop.is_set():
                    return
                run_job(source, seed, job, stop)
            log("GPU", gpu, "SEED", seed, "LANE COMPLETE -> NEXT SEED (NO PEER WAIT)")
    except Exception:
        stop.set()
        raise


def run(args):
    if not 1 <= args.start_seed <= args.end_seed <= 9:
        raise RuntimeError("Seed range must be within 1..9")
    source = source_module()
    source_state(source)
    manifest = load_manifest(source)
    # Acquire both the original and supplemental lock to protect both GPU lanes.
    source.LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (source.LOG_DIR / "controller.lock").open("a+") as original_lock, (
            LOG_DIR / "controller.lock").open("a+") as supplement_lock:
        for file in (original_lock, supplement_lock):
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as ex:
                raise RuntimeError("A seed queue is still active; wait until it finishes") from ex
        ensure_original_done(source)
        jobs = manifest["jobs"]
        for seed in range(args.start_seed, args.end_seed + 1):
            for job in jobs:
                cfg = CONFIG_DIR / (name_for(seed, job) + ".yaml")
                if not cfg.is_file():
                    raise RuntimeError(f"Supplement config missing: {cfg}")
                target, _, _ = prepared_config(source, seed, job)
                assert target == cfg
                result, reason = extract_complete(source, seed, job)
                if result is None and reason != "NOT_STARTED":
                    raise RuntimeError(f"Refusing to run with invalid/partial result: {reason}")
        stop = threading.Event()
        groups = {gpu: [j for j in jobs if j["gpu"] == gpu] for gpu in (0, 1)}
        if any(len(g) != 2 for g in groups.values()):
            raise RuntimeError("Unexpected supplementary GPU assignment")
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                pool.submit(gpu_queue, source, gpu, groups[gpu],
                            args.start_seed, args.end_seed, stop): gpu
                for gpu in (0, 1)
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as ex:
                    stop.set()
                    errors.append((futures[future], str(ex)))
        if errors:
            for gpu, msg in errors:
                log("FAILED GPU", gpu, msg)
            raise RuntimeError("Supplementary queues failed; no automatic restart/overwrite")
        for seed in range(args.start_seed, args.end_seed + 1):
            for job in jobs:
                result, reason = extract_complete(source, seed, job)
                if result is None:
                    raise RuntimeError(f"Missing completed job after queues: {reason}")
        log("SUCCESS: all requested supplemental seeds completed")


def gather(source, seed: int, original_jobs, supplemental_jobs):
    gathered = {}
    pending = []
    for job in original_jobs:
        result, reason = source.extract_completed(seed, job, existing_seed0=(seed == 0))
        if result is None:
            pending.append(f"{job['key']} ({reason})")
        else:
            gathered[job["key"]] = dict(acc_pct=result[0], rounds=job["rounds"],
                                        gpu=job["gpu"], run_dir=str(result[1]))
    for job in supplemental_jobs:
        if seed == 0:
            result, reason = old_seed_zero(source, job)
        else:
            result, reason = extract_complete(source, seed, job)
        if result is None:
            pending.append(f"{job['key']} ({reason})")
        else:
            gathered[job["key"]] = dict(acc_pct=result[0], rounds=job["rounds"],
                                        gpu=job["gpu"], run_dir=str(result[1]))
    return gathered, pending


def status(_args):
    source = source_module()
    original = source_state(source)
    supplemental = supplement_jobs(source)
    for seed in range(10):
        found, pending = gather(source, seed, original["jobs"], supplemental)
        log(f"SEED {seed}: {len(found)}/12 complete")
        for job in [*original["jobs"], *supplemental]:
            key = job["key"]
            if key in found:
                print(f"  {key:36} {found[key]['acc_pct']:.3f}%")
            else:
                print(f"  {key:36} {next(x for x in pending if x.startswith(key + ' ('))}")


def summary(args):
    source = source_module()
    original = source_state(source)
    jobs = [*original["jobs"], *supplement_jobs(source)]
    if not 0 <= args.through <= 9:
        raise RuntimeError("--through must be in 0..9")
    requested = list(range(args.through + 1))
    completed, waiting, per_seed = [], {}, []
    for seed in requested:
        values, pending = gather(source, seed, original["jobs"], jobs[8:])
        if pending:
            waiting[str(seed)] = pending
        else:
            completed.append(seed)
            for job in jobs:
                per_seed.append(dict(seed=seed, method=job["key"],
                                     **values[job["key"]]))
    prefix = []
    for seed in requested:
        if seed not in completed:
            break
        prefix.append(seed)
    paired = [item for item in per_seed if item["seed"] in prefix]
    stats = []
    for job in jobs:
        values = [x["acc_pct"] for x in paired if x["method"] == job["key"]]
        if values:
            stats.append(dict(method=job["key"], n=len(values),
                              mean_pct=statistics.mean(values),
                              sd_pp=statistics.stdev(values) if len(values) > 1 else None,
                              min_pct=min(values), max_pct=max(values),
                              rounds=job["rounds"]))
    result = dict(study=STUDY, source_study=source.STUDY,
                  requested_through_seed=args.through,
                  contiguous_complete_seeds=prefix,
                  other_complete_seeds=sorted(set(completed) - set(prefix)),
                  pending=waiting, per_seed=paired, summary=stats,
                  note="Only complete 12-method seed sets. Same Stage-22 array-byte budget; no simulated wireless channels.")
    log("Complete contiguous seed pairs:", prefix)
    print("Method                              N  Mean (%)  SD(pp)  Min–Max (%)")
    for row in stats:
        sd = "N/A" if row["sd_pp"] is None else f"{row['sd_pp']:.3f}"
        print(f"{row['method']:35} {row['n']:2d} {row['mean_pct']:8.3f} {sd:>7} "
              f"{row['min_pct']:6.2f}–{row['max_pct']:6.2f}")
    if waiting:
        log("Incomplete seeds:", ", ".join(waiting))
    if args.no_write:
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"summary_through_seed{args.through}"
    atomic_text(REPORT_DIR / (stem + ".json"), json.dumps(result, indent=2) + "\n")
    import io
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["method", "n", "mean_accuracy_pct", "sd_pp", "min_pct", "max_pct", "rounds"])
    for row in stats:
        writer.writerow([row["method"], row["n"], row["mean_pct"], row["sd_pp"],
                         row["min_pct"], row["max_pct"], row["rounds"]])
    atomic_text(REPORT_DIR / (stem + ".csv"), buffer.getvalue())
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["seed", "method", "accuracy_pct", "rounds", "gpu", "run_dir"])
    for row in paired:
        writer.writerow([row["seed"], row["method"], row["acc_pct"],
                         row["rounds"], row["gpu"], row["run_dir"]])
    atomic_text(REPORT_DIR / (stem + "_per_seed.csv"), buffer.getvalue())
    md = [f"# MNIST Stage-22 s10 five-ratio multiseed through seed {args.through}", "",
          f"**Fully paired, contiguous seeds:** {prefix}", "",
          "Each included seed has dense FOLA, FedAvg, KL and random selectors "
          "at all five ratios. Incomplete seeds are excluded from aggregates.", "",
          "| Method | N | Mean accuracy (%) | SD (pp) | Range (%) | Rounds |",
          "|---|---:|---:|---:|---:|---:|"]
    for row in stats:
        md.append(f"| {row['method']} | {row['n']} | {row['mean_pct']:.3f} | "
                  f"{('—' if row['sd_pp'] is None else format(row['sd_pp'], '.3f'))} | "
                  f"{row['min_pct']:.2f}–{row['max_pct']:.2f} | {row['rounds']} |")
    if waiting:
        md.extend(["", "## Waiting or invalid", ""])
        md.extend(f"- Seed {seed}: {'; '.join(issues)}" for seed, issues in waiting.items())
    md.extend(["", "Common budget: 2,021,090,400 modeled model-array bytes. "
               "No physical wireless/channel simulation.", "",
               "Seed 0 uses completed historical Stage-18 FOLA, Stage-23 clipped FedAvg "
               "and Stage-22 five-ratio KL/random studies.", ""])
    atomic_text(REPORT_DIR / (stem + ".md"), "\n".join(md))
    log("WROTE", REPORT_DIR / (stem + ".md"))


def selftest(_args):
    """Test no cross-GPU seed barrier without initializing Flower or CUDA."""
    from unittest.mock import patch
    started_next_on_zero = threading.Event()
    released_gpu_one = threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def fake_job(_source, seed, job, _stop):
        with calls_lock:
            calls.append((job["gpu"], seed, job["key"]))
        if job["gpu"] == 0 and seed == 2:
            started_next_on_zero.set()
        if job["gpu"] == 1 and seed == 1 and job["key"] == "rand_b":
            if not started_next_on_zero.wait(timeout=5):
                raise RuntimeError("GPU0 was incorrectly blocked by GPU1's seed1")
            released_gpu_one.set()

    jobs_zero = [dict(gpu=0, key="kl_a"), dict(gpu=0, key="kl_b")]
    jobs_one = [dict(gpu=1, key="rand_a"), dict(gpu=1, key="rand_b")]
    stop = threading.Event()
    with patch.object(sys.modules[__name__], "run_job", fake_job):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(gpu_queue, None, 0, jobs_zero, 1, 3, stop)
            f1 = pool.submit(gpu_queue, None, 1, jobs_one, 1, 3, stop)
            f0.result(timeout=15)
            f1.result(timeout=15)
    if not (started_next_on_zero.is_set() and released_gpu_one.is_set()):
        raise RuntimeError("Independent GPU scheduling self-test failed")
    for gpu in (0, 1):
        observed = [(seed, key) for g, seed, key in calls if g == gpu]
        expected = [(seed, key) for seed in (1, 2, 3)
                    for key in (["kl_a", "kl_b"] if gpu == 0 else ["rand_a", "rand_b"])]
        if observed != expected:
            raise RuntimeError(f"GPU {gpu} executed wrong order: {observed}")
    log("PASS: no cross-GPU barrier; serial within each GPU; no training launched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("prepare", help="Generate only missing .50/.10 job configs; no training")
    run_parser = subs.add_parser("run", help="Run independent GPU queues after source queue completes")
    run_parser.add_argument("--start-seed", type=int, default=1)
    run_parser.add_argument("--end-seed", type=int, default=9)
    subs.add_parser("status", help="Read-only progress for all 12 jobs/seed")
    sm = subs.add_parser("summary", help="Summarize completed seeds across all five ratios")
    sm.add_argument("--through", type=int, default=9)
    sm.add_argument("--no-write", action="store_true")
    subs.add_parser("self-test", help="Check independent GPU queue scheduling without training")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.action == "prepare":
        prepare(args)
    elif args.action == "run":
        run(args)
    elif args.action == "status":
        status(args)
    elif args.action == "summary":
        summary(args)
    else:
        selftest(args)


if __name__ == "__main__":
    main()
