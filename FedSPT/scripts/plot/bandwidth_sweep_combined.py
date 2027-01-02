#!/usr/bin/env python3
"""Combine complete, compatible bandwidth studies without modifying any manifest.

The original convergence study provides the 8 MHz reference. The new Item 6(a)
study supplies 1, 4, and 32 MHz. Use only recorded trajectory evaluations for
first target crossing; unreached targets are blank (right-censored at R200).
The usual final MC32 endpoints are used only for the supplementary accuracy plot.
The helper is analysis-only; it does not import Torch or load checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root
from fedspt.analysis.results import records, sample_stats
from fedspt.analysis.plotting import draw
from fedspt.methods import get_method
from fedspt.utils.io import read_json, read_csv, atomic_json, atomic_csv

METHODS = (
    'pvi_unconstrained', 'fedspt', 'eq_fisher', 'sparse_fedavg',
    'full_equal', 'matched_euclidean', 'matched_random',
)


def collect(root, studies, seeds, bandwidths_mhz, target):
    if not studies or len(studies) != len(set(studies)):
        raise ValueError('Supply unique study names')
    if not seeds or len(seeds) != len(set(seeds)) or any(s < 0 for s in seeds):
        raise ValueError('Supply unique nonnegative seeds')
    if not math.isfinite(target) or not 0 < target <= 100:
        raise ValueError('Target must be a finite percentage in (0, 100]')
    bandwidths = [float(x) for x in bandwidths_mhz]
    if len(bandwidths) != len(set(bandwidths)) or any(not math.isfinite(b) or b <= 0 for b in bandwidths):
        raise ValueError('Expected bandwidths must be unique and positive')
    grid = {(b, m, s) for b in bandwidths for m in METHODS for s in seeds}
    if not grid:
        raise ValueError('Empty expected grid')
    baseline = None
    source_ids = set()
    data_ids = {}
    prior_ids = {}
    rows = {}
    for study in studies:
        selected = 0
        for job, run, status in records(root, study, False):
            seed = job['seed']
            if seed not in seeds:
                continue
            method = job['method']
            cfg = job['config']
            b = cfg['wireless']['bandwidth_hz'] / 1e6
            key = (b, method, seed)
            if key not in grid:
                raise ValueError(f'Unexpected bandwidth/method/seed in {study}: {key}')
            if key in rows:
                raise ValueError(f'Duplicate numerical cell {key}; never silently average repeated runs')
            selected += 1
            horizon = cfg['training']['rounds']
            if status.get('status') != 'COMPLETE' or status.get('completed_rounds') != horizon or status.get('synthetic') is not False:
                raise ValueError(f'Incomplete or non-real run: {run}')
            rc = read_json(run / 'run_config.json')
            if rc['config'] != cfg or rc['method'] != method or rc['seed'] != seed:
                raise ValueError(f'Run/manifest configuration mismatch: {run}')
            if cfg['dataset']['synthetic']:
                raise ValueError(f'Synthetic data not allowed: {run}')
            v = read_json(run / 'verification.json')
            if v.get('status') != 'PASS' or v.get('rounds') != horizon or v.get('client_records') != horizon * cfg['dataset']['clients']:
                raise ValueError(f'Recorded numerical verification missing or mismatched: {run}')
            # The exact same full configuration must be used except bandwidth.
            fixed = copy.deepcopy(cfg)
            del fixed['wireless']['bandwidth_hz']
            if baseline is None:
                baseline = fixed
            elif fixed != baseline:
                raise ValueError(f'Non-bandwidth configuration difference: {run}')
            src = rc['source_sha256']
            if src != read_json(run / 'source_manifest.json')['sha256']:
                raise ValueError(f'Numerical source identity mismatch: {run}')
            source_ids.add(src)
            data_ids.setdefault(seed, set()).add(rc['data_sha256'])
            learner = get_method(method).learner
            if learner == 'pvi':
                prior = rc['prior_mean_sha256']
                if not prior:
                    raise ValueError(f'Missing prior identity: {run}')
                prior_ids.setdefault(seed, set()).add(prior)
            mc = cfg['evaluation']['mc_samples'] if learner == 'pvi' else 0
            evaluations = read_csv(run / 'metrics/global_metrics.csv')
            points = [(int(r['round']), float(r['predictive_accuracy_pct'])) for r in evaluations
                      if int(r['mc_samples']) == mc and str(r['endpoint']).lower() == 'false']
            rounds = [r for r, _ in points]
            expected_rounds = sorted({0, 1, horizon, *range(cfg['evaluation']['every'], horizon + 1, cfg['evaluation']['every'])})
            if rounds != expected_rounds or any(not math.isfinite(y) or not 0 <= y <= 100 for _, y in points):
                raise ValueError(f'Invalid or incomplete trajectory evaluations: {run}')
            hit = next((r for r, y in points if y >= target), None)
            end = read_json(run / 'final_metrics.json')
            end_mc = cfg['evaluation']['endpoint_mc_samples'] if learner == 'pvi' else 0
            if end['round'] != horizon or end['mc_samples'] != end_mc or end['endpoint'] is not True:
                raise ValueError(f'Invalid endpoint: {run}')
            end_acc = float(end['predictive_accuracy_pct'])
            if not math.isfinite(end_acc) or not 0 <= end_acc <= 100:
                raise ValueError(f'Invalid endpoint accuracy: {run}')
            rows[key] = {
                'study': study, 'case': job['case'], 'method': method, 'seed': seed,
                'bandwidth_mhz': b, 'target_accuracy_pct': target,
                'first_recorded_round': '' if hit is None else hit,
                'target_reached': hit is not None, 'censoring_round': horizon,
                'endpoint_accuracy_pct': end_acc, 'trajectory_mc_samples': mc,
                'endpoint_mc_samples': end_mc, 'source_sha256': src,
                'data_sha256': rc['data_sha256'], 'output': job['output'],
            }
        if selected == 0:
            raise ValueError(f'No selected runs in study {study}')
    if set(rows) != grid:
        raise ValueError(f'Missing requested cells: {sorted(grid - set(rows))}')
    if len(source_ids) != 1 or any(len(ids) != 1 for ids in data_ids.values()) or any(len(ids) != 1 for ids in prior_ids.values()):
        raise ValueError('Numerical source, data or centered-prior identity differs across compared runs')
    return rows, source_ids.pop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--studies', nargs='+', required=True, help='New sweep first, then compatible reference study/studies')
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--bandwidths-mhz', nargs='+', type=float, default=[1,4,8,32])
    p.add_argument('--target-accuracy', type=float, default=30.)
    p.add_argument('--out-dir', type=Path)
    a = p.parse_args(argv)
    root = a.root.resolve()
    seeds = sorted(a.seeds)
    bw = sorted(a.bandwidths_mhz)
    rows, source = collect(root, a.studies, seeds, bw, a.target_accuracy)
    target_tag = f'{a.target_accuracy:g}'.replace('.', 'p')
    out = a.out_dir or root / 'plots' / 'system_parameters' / a.studies[0] / f'target_{target_tag}pct_combined'
    out.mkdir(parents=True, exist_ok=True)
    aggregate, acc = [], []
    for method in METHODS:
        for b in bw:
            items = [rows[b, method, s] for s in seeds]
            hits = [r['first_recorded_round'] for r in items]
            nr = sum(h != '' for h in hits)
            mean, sd = sample_stats(hits) if nr == len(seeds) else ('', '')
            common = {'method': method, 'x': b, 'n_seeds': len(seeds)}
            aggregate.append({**common, 'n_reached': nr,
                              **{f'seed_{s}': h for s, h in zip(seeds, hits)}, 'mean': mean, 'sd': sd})
            values = [r['endpoint_accuracy_pct'] for r in items]
            am, ast = sample_stats(values)
            acc.append({**common, **{f'seed_{s}': v for s, v in zip(seeds, values)}, 'mean': am, 'sd': ast})
    tag = 'seeds-' + '-'.join(map(str, seeds))
    draw(aggregate, 'rounds_to_target', f'First measured round reaching {a.target_accuracy:g}% accuracy',
         out, tag, 'Total bandwidth (MHz)', width=4.4, height=3.2)
    draw(acc, 'endpoint_accuracy', 'Endpoint predictive accuracy (%)',
         out, tag, 'Total bandwidth (MHz)', width=4.4, height=3.2)
    atomic_csv(out / 'runs_by_bandwidth_and_seed.csv', [rows[b,m,s] for b in bw for m in METHODS for s in seeds])
    atomic_json(out / 'combined_plot_manifest.json', {
        'studies': a.studies, 'seeds': seeds, 'bandwidths_mhz': bw,
        'target_accuracy_pct': a.target_accuracy, 'source_sha256': source,
        'first_crossing': 'recorded trajectory evaluations only, no interpolation',
        'unreached': 'blank; mean/SD blank unless all selected seeds reach target',
        'endpoint': 'separate final MC32 (Bayesian) or deterministic evaluation',
        'reference': 'original compatible convergence results, no copies or manifest modifications',
    })
    print(f'PLOTS {out} ({len(rows)} verified recorded run identities; no new training)')
    return 0


if __name__ == '__main__':
    sys.exit(main(argv_with_root()))
