#!/usr/bin/env python3
"""Complete MNIST Stage-22 s10 all-five-ratio study without wasting completed jobs.

Sources (must already be installed and prepared):
- scripts/mnist_stage22_s10_multiseed.py (original selected-three, v2)
- scripts/mnist_stage22_s10_supplement_missing.py (additional .50/.10)

The queues are independently serial per GPU. Seed 1 reuses its eight completed
source jobs and trains only four missing-ratio jobs. Seeds 2..9 do all twelve
methods, skipping verified complete jobs. No cross-GPU seed barrier exists.

This controller does not edit the FOLA/FedKLS/FedAvg implementations, study
manifests, seed partitions, or validated outputs. Incomplete old runs must be
explicitly archived (not deleted) before new training starts.

Subcommands: plan | archive-partials | run | status | summary | self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
SRC_SCRIPT = SCRIPTS / 'mnist_stage22_s10_multiseed.py'
SUP_SCRIPT = SCRIPTS / 'mnist_stage22_s10_supplement_missing.py'
LOG_DIR = ROOT / 'logs' / 'mnist_stage22_s10_all5_continue_v1'
OUTPUTS = ROOT / 'outputs'
REPORT_DIR = ROOT / 'reports' / 'mnist_stage22_s10_all5_v1'
SEEDS = range(1, 10)


def log(*args):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), '|', *args, flush=True)


def load_module(name, file):
    if not file.is_file():
        raise RuntimeError(f'Missing required original script: {file}')
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {file}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    if mod.ROOT.resolve() != ROOT.resolve():
        raise RuntimeError(f'{file} points to a different working tree')
    return mod


def setup():
    source = load_module('fedkls_stage22_source_v2', SRC_SCRIPT)
    sup = load_module('fedkls_stage22_supplement_v1', SUP_SCRIPT)
    source_state = sup.source_state(source)
    supplementary_manifest = sup.load_manifest(source)
    original = source_state['jobs']
    extra = supplementary_manifest['jobs']
    if len(original) != 8 or len(extra) != 4:
        raise RuntimeError('Expected eight original and four supplemental jobs per seed')
    a = {(j['key'], j['gpu']): ('original', j) for j in original}
    b = {(j['key'], j['gpu']): ('supplement', j) for j in extra}
    if set(a) & set(b):
        raise RuntimeError('Original and supplemental methods overlap')
    for gpu in (0, 1):
        if sum(j['gpu'] == gpu for j in [*original, *extra]) != 6:
            raise RuntimeError(f'Expected six jobs per seed for GPU{gpu}')
    all_jobs = []
    for gpu in (0, 1):
        dense_key = 'fola_dense' if gpu == 0 else 'fedavg_dense'
        selector = 'kl_global_local' if gpu == 0 else 'random'
        ordered = [dense_key] + [source.short_key(selector, r)
                                 for r in (0.75, 0.50, 0.25, 0.10, 0.05)]
        for key in ordered:
            origin, job = (a.get((key, gpu)) or b.get((key, gpu)) or (None, None))
            if job is None:
                raise RuntimeError(f'Cannot find {key} on GPU{gpu}')
            all_jobs.append((origin, job))
    return source, sup, all_jobs, original


def status_of(source, sup, seed, origin, job):
    if origin == 'original':
        return source.extract_completed(seed, job, existing_seed0=(seed == 0))
    if seed == 0:
        return sup.old_seed_zero(source, job)
    return sup.extract_complete(source, seed, job)


def paths_for(source, sup, seed, origin, job):
    if origin == 'original':
        return source.run_candidates(source.new_name(seed, job))
    return sup.run_candidates(sup.name_for(seed, job))


def config_for(source, sup, seed, origin, job):
    if origin == 'original':
        return source.STUDY_DIR / f'{source.new_name(seed, job)}.yaml'
    return sup.CONFIG_DIR / f'{sup.name_for(seed, job)}.yaml'


def name_for(source, sup, seed, origin, job):
    return source.new_name(seed, job) if origin == 'original' else sup.name_for(seed, job)


def verify_setup(source, sup, jobs, first, last):
    if not 1 <= first <= last <= 9:
        raise RuntimeError('Seed range must be within 1..9')
    from bayesfl.config import load_config
    from bayesfl.data.datasets import partition_stem
    # No assumptions that a missing configuration can be safely synthesized.
    for seed in range(first, last + 1):
        stems = set()
        for origin, job in jobs:
            path = config_for(source, sup, seed, origin, job)
            if not path.is_file():
                raise RuntimeError(f'Missing prepared YAML {path}; run supplementary prepare')
            cfg = load_config(path)
            if (cfg.runtime.seed != seed or cfg.training.rounds != job['rounds'] or
                    cfg.compression.selection_rule != job['rule'] or
                    cfg.communication.max_communication_bytes != source.BUDGET):
                raise RuntimeError(f'Scientific identity mismatch: {path}')
            stems.add(partition_stem(cfg))
        if len(stems) != 1:
            raise RuntimeError(f'Seed{seed} jobs do not share the same partition')
        stem = next(iter(stems))
        for ext in ('npz', 'json'):
            if not (OUTPUTS / 'partitions' / f'{stem}.{ext}').is_file():
                raise RuntimeError(f'Missing cached seed partition {stem}.{ext}')
    for origin, job in jobs:
        result, why = status_of(source, sup, 0, origin, job)
        if result is None:
            raise RuntimeError(f'Historical seed-0 reference missing: {job["key"]}: {why}')


def locks(source, sup, stack):
    """Guard against either old queue running simultaneously with this one."""
    targets = [source.LOG_DIR / 'controller.lock', sup.LOG_DIR / 'controller.lock',
               LOG_DIR / 'controller.lock']
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = stack.enter_context(path.open('a+'))
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as ex:
            raise RuntimeError(f'Active original/supplement/controller lock: {path}; stop old queue first') from ex


def plan(args):
    source, sup, jobs, original = setup()
    verify_setup(source, sup, jobs, args.start_seed, args.end_seed)
    for seed in range(args.start_seed, args.end_seed + 1):
        states = []
        print(f'SEED {seed}:')
        for gpu in (0, 1):
            print(f'  GPU{gpu}:')
            for origin, job in jobs:
                if job['gpu'] != gpu:
                    continue
                result, reason = status_of(source, sup, seed, origin, job)
                state = 'SKIP: VERIFIED' if result is not None else ('RUN' if reason == 'NOT_STARTED' else 'BLOCKED: ' + reason)
                states.append(state)
                print(f'    {job["key"]:34} {state}')
        print(f'  -> {sum(s.startswith("SKIP") for s in states)}/12 verified, '
              f'{sum(s == "RUN" for s in states)} to run, '
              f'{sum(s.startswith("BLOCKED") for s in states)} requiring archive/investigation')


def active_training_pids():
    """Conservative detection: no archive while old experiment may be writing."""
    current = os.getpid()
    try:
        data = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)
    except Exception:
        return ['Cannot inspect running processes']
    # The nohup shell wrapper for THIS command also contains the script name.
    # Exclude this process and every parent; only unrelated live jobs block us.
    ancestors = {current}
    parent = os.getppid()
    while parent > 1 and parent not in ancestors:
        ancestors.add(parent)
        try:
            stat = (Path('/proc') / str(parent) / 'stat').read_text()
            parent = int(stat.rsplit(')', 1)[1].strip().split()[1])
        except (OSError, ValueError, IndexError):
            break
    hits = []
    for line in data.splitlines():
        match = re.match(r'^\s*(\d+)\s+(.*)', line)
        if not match:
            continue
        pid, cmd = int(match.group(1)), match.group(2)
        if pid in ancestors:
            continue
        if (('mnist_stage22_s10_multiseed.py run' in cmd or
             'mnist_stage22_s10_supplement_missing.py run' in cmd or
             'mnist_stage22_s10_all5_continue.py run' in cmd or
             ('bayesfl.main' in cmd and '--config' in cmd))
                and 'ps -eo' not in cmd):
            hits.append(f'{pid}: {cmd[:240]}')
    return hits


def archive_partials(args):
    source, sup, jobs, original = setup()
    verify_setup(source, sup, jobs, args.start_seed, args.end_seed)
    with ExitStack() as stack:
        locks(source, sup, stack)
        live = active_training_pids()
        if live:
            raise RuntimeError('Training processes still detected, refusing to move outputs:\n' + '\n'.join(live))
        pending = []
        for seed in range(args.start_seed, args.end_seed + 1):
            for origin, job in jobs:
                result, reason = status_of(source, sup, seed, origin, job)
                if result is not None or reason == 'NOT_STARTED':
                    continue
                if reason.startswith('INVALID:') and not args.include_invalid:
                    raise RuntimeError(f'Invalid, not merely interrupted: seed{seed} {job["key"]}: {reason}; '
                                       'investigate before --include-invalid')
                if not reason.startswith(('INCOMPLETE:', 'INVALID:')):
                    raise RuntimeError(f'Ambiguous run identity: {reason}; refusing automatic archival')
                paths = paths_for(source, sup, seed, origin, job)
                if len(paths) != 1:
                    raise RuntimeError(f'Expected exactly one interrupted run for {reason}, got {paths}')
                pending.append(dict(seed=seed, method=job['key'], origin=origin,
                                    reason=reason, path=str(paths[0])))
        if not pending:
            log('Nothing to archive; all existing run outputs are either verified or absent')
            return
        log('INTERRUPTED OUTPUTS', len(pending))
        for p in pending:
            log('  seed', p['seed'], p['method'], p['path'])
        if not args.confirm:
            log('DRY RUN. Re-run with --confirm to MOVE these directories into an outputs/ quarantine folder.')
            return
        tag = datetime.now().strftime('%Y%m%d_%H%M%S')
        destination = OUTPUTS / f'_interrupted_stage22_all5_{tag}'
        if destination.exists():
            raise RuntimeError(f'Quarantine folder already exists: {destination}')
        destination.mkdir(parents=True)
        moved = []
        for p in pending:
            src = Path(p['path'])
            dest = destination / src.name
            if dest.exists() or not src.is_dir() or src.parent.resolve() != OUTPUTS.resolve():
                raise RuntimeError(f'Unsafe archive move: {src} -> {dest}')
            src.rename(dest)   # same filesystem; never delete checkpoint bytes
            moved.append({**p, 'archived_as': str(dest)})
            log('ARCHIVED', src.name, '->', dest)
        report = destination / 'ARCHIVED_RUNS.json'
        report.write_text(json.dumps(moved, indent=2) + '\n', encoding='utf-8')
        log('ARCHIVE COMPLETE', report)


def run_job(source, sup, seed, origin, job, stop):
    result, reason = status_of(source, sup, seed, origin, job)
    if result is not None:
        log('SKIP VERIFIED', f'GPU{job["gpu"]}', f'seed{seed}', job['key'])
        return
    if reason != 'NOT_STARTED':
        raise RuntimeError(f'Partial or invalid job: seed{seed} {job["key"]}: {reason}; archive explicitly')
    if stop.is_set():
        return
    config = config_for(source, sup, seed, origin, job)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f'{name_for(source, sup, seed, origin, job)}.log'
    if log_file.exists():
        raise RuntimeError(f'Existing continuation log without verified result: {log_file}')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(job['gpu'])
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    cmd = [sys.executable, '-B', '-m', 'bayesfl.main', '--config', str(config)]
    log('START', f'GPU{job["gpu"]}', f'seed{seed}', job['key'], f'R{job["rounds"]}', origin)
    with log_file.open('x', encoding='utf-8') as f:
        f.write('COMMAND ' + ' '.join(cmd) + '\n')
        f.write(f'GPU={job["gpu"]} SEED={seed} START={datetime.now(timezone.utc).isoformat()}\n')
        f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        f.write(f'\nEXIT_CODE={rc} END={datetime.now(timezone.utc).isoformat()}\n')
    if rc:
        stop.set()
        raise RuntimeError(f'Job failed rc={rc}, GPU{job["gpu"]} seed{seed} {job["key"]}: {log_file}')
    result, reason = status_of(source, sup, seed, origin, job)
    if result is None:
        stop.set()
        raise RuntimeError(f'Job exited 0 but validation failed: {reason}')
    log('PASS', f'GPU{job["gpu"]}', f'seed{seed}', job['key'], f'{result[0]:.3f}%')


def lane(source, sup, gpu, jobs, first, last, stop):
    try:
        for seed in range(first, last + 1):
            if stop.is_set():
                return
            log('GPU', gpu, 'SEED', seed, 'START')
            for origin, job in jobs:
                if stop.is_set():
                    return
                run_job(source, sup, seed, origin, job, stop)
            log('GPU', gpu, 'SEED', seed, 'LANE COMPLETE -> NEXT SEED INDEPENDENTLY')
    except Exception:
        stop.set()
        raise


def run(args):
    source, sup, jobs, original = setup()
    verify_setup(source, sup, jobs, args.start_seed, args.end_seed)
    # Protect the already completed seed-1 work: this is supplement-only there.
    for job in original:
        result, reason = source.extract_completed(1, job)
        if result is None:
            raise RuntimeError(f'Seed1 original result not verified: {job["key"]}: {reason}')
    with ExitStack() as stack:
        locks(source, sup, stack)
        live = active_training_pids()
        if live:
            raise RuntimeError('Another training controller/job appears active:\n' + '\n'.join(live))
        blocked = []
        for seed in range(args.start_seed, args.end_seed + 1):
            for origin, job in jobs:
                result, reason = status_of(source, sup, seed, origin, job)
                if result is None and reason != 'NOT_STARTED':
                    blocked.append((seed, job['key'], reason))
        if blocked:
            raise RuntimeError('Interrupted/invalid outputs must be archived first:\n' +
                               '\n'.join(f'seed{s} {k}: {why}' for s, k, why in blocked))
        stop = threading.Event()
        groups = {gpu: [(origin, job) for origin, job in jobs if job['gpu'] == gpu]
                  for gpu in (0, 1)}
        for gpu in groups:
            if len(groups[gpu]) != 6:
                raise RuntimeError(f'Expected six jobs per seed on GPU{gpu}')
        failures = []
        log('CONTINUE ALL FIVE RATIOS; GPU0/GPU1 independent; never overwrite complete results')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs = {pool.submit(lane, source, sup, gpu, groups[gpu], args.start_seed,
                              args.end_seed, stop): gpu for gpu in (0, 1)}
            for f in concurrent.futures.as_completed(fs):
                try:
                    f.result()
                except Exception as ex:
                    stop.set()
                    failures.append(f'GPU{fs[f]}: {ex}')
        if failures:
            raise RuntimeError('Queue failed: ' + '; '.join(failures))
        for seed in range(args.start_seed, args.end_seed + 1):
            for origin, job in jobs:
                result, reason = status_of(source, sup, seed, origin, job)
                if result is None:
                    raise RuntimeError(f'Missing completed job after lanes: seed{seed} {job["key"]}: {reason}')
        log('SUCCESS: all 12 methods complete for every requested seed')


def self_test(args):
    """Synthetic no-training test proving independent ordering and seed-1 reuse."""
    from unittest.mock import patch
    finished_seed1_gpu0 = threading.Event()
    gpu0_started_seed2 = threading.Event()
    calls = []
    mutex = threading.Lock()
    stop = threading.Event()
    def fake_job(_s, _u, seed, _origin, job, _stop):
        with mutex:
            calls.append((job['gpu'], seed, job['key']))
        if job['gpu'] == 0 and seed == 2:
            gpu0_started_seed2.set()
        if job['gpu'] == 1 and seed == 1 and job['key'] == 'last':
            if not gpu0_started_seed2.wait(timeout=5):
                raise RuntimeError('GPU0 waited for GPU1 seed1; barrier regression')
    jobs0 = [('original', dict(gpu=0,key='a')), ('supplement', dict(gpu=0,key='b'))]
    jobs1 = [('original', dict(gpu=1,key='x')), ('supplement', dict(gpu=1,key='last'))]
    with patch.object(sys.modules[__name__], 'run_job', fake_job):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lane, None, None, 0, jobs0, 1, 3, stop)
            f1 = pool.submit(lane, None, None, 1, jobs1, 1, 3, stop)
            f0.result(timeout=15)
            f1.result(timeout=15)
    if not gpu0_started_seed2.is_set():
        raise RuntimeError('GPU0 never advanced')
    for gpu, keys in ((0, ['a','b']), (1, ['x','last'])):
        seq = [(seed,k) for g,seed,k in calls if g==gpu]
        expected = [(seed,k) for seed in range(1,4) for k in keys]
        if seq != expected:
            raise RuntimeError(f'GPU{gpu} serial ordering changed: {seq}')
    # A verified original job must be reused without spawning any subprocess.
    with patch.object(sys.modules[__name__], 'status_of', return_value=((89.4, Path('/verified')), None)):
        with patch.object(subprocess, 'run', side_effect=AssertionError('Unexpected training launch')):
            run_job(None, None, 1, 'original', dict(gpu=0, key='fola_dense'), threading.Event())
    # Incomplete jobs must refuse automatic overwrite/restart.
    with patch.object(sys.modules[__name__], 'status_of', return_value=(None, 'INCOMPLETE:/interrupted')):
        with patch.object(subprocess, 'run', side_effect=AssertionError('Unexpected training launch')):
            try:
                run_job(None, None, 2, 'original', dict(gpu=1, key='fedavg_dense'), threading.Event())
            except RuntimeError as e:
                if 'Partial or invalid' not in str(e):
                    raise
            else:
                raise RuntimeError('An incomplete output was unexpectedly accepted')
    log('PASS: independent GPU lanes, verified-run reuse, interrupted-run refusal; no training launched')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='cmd', required=True)
    plan_parser = subs.add_parser('plan', help='Read-only list of verified, missing and blocked jobs')
    arch = subs.add_parser('archive-partials', help='Quarantine incomplete outputs after stopping old queue')
    run_parser = subs.add_parser('run', help='Run two independent complete-five-ratio queues')
    subs.add_parser('status', help='Read all 12 methods per seed, without training')
    summ = subs.add_parser('summary', help='Generate only completed 12-method paired-seed summary')
    subs.add_parser('self-test', help='Check scheduling without Flower or GPUs')
    for p in (plan_parser, arch, run_parser):
        p.add_argument('--start-seed', type=int, default=1)
        p.add_argument('--end-seed', type=int, default=9)
    arch.add_argument('--confirm', action='store_true', help='Move incomplete outputs to a timestamped quarantine')
    arch.add_argument('--include-invalid', action='store_true', help='Also quarantine INVALID (not only INCOMPLETE)')
    summ.add_argument('--through', type=int, default=9)
    summ.add_argument('--no-write', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.cmd == 'self-test':
        self_test(args)
        return
    if args.cmd in ('status', 'summary'):
        src, sup, _jobs, _original = setup()
        if args.cmd == 'status':
            sup.status(args)
        else:
            sup.summary(args)
        return
    if args.cmd == 'plan':
        plan(args)
    elif args.cmd == 'archive-partials':
        archive_partials(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
