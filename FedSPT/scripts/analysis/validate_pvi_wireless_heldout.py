#!/usr/bin/env python3
"""Evaluate completed Bayesian runs on the previously recorded held-out split.

Reuses the dense validation utility's dataset and checkpoint evaluation routines;
no training or changes to recorded numerical results.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root
import argparse
import importlib.util
from datetime import datetime, timezone
import json
import numpy as np
import torch
from fedspt.analysis.results import records
from fedspt.datasets.registry import raw_dataset
from fedspt.methods import get_method
from fedspt.utils.io import read_json, atomic_json, atomic_csv, digest, validate_name
from fedspt.utils.provenance import source_manifest

# Share the tested dense evaluator's functions without changing its CLI.
_spec = importlib.util.spec_from_file_location(
    'fedspt_dense_heldout_helpers', Path(__file__).with_name('validate_pvi_heldout.py'))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--study', required=True)
    p.add_argument('--methods', nargs='+', default=['fedspt', 'eq_fisher'])
    p.add_argument('--split-manifest', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--completed-only', action='store_true')
    p.add_argument('--preview', action='store_true', help='Check metadata and list runs without loading data or tensors')
    a = p.parse_args(argv)
    root = a.root.resolve()
    validate_name(a.study, True)
    if not a.study.startswith('debug_'):
        raise ValueError('Use a debug_ study for diagnostic validation reports')
    if len(set(a.methods)) != len(a.methods) or any(get_method(m).learner != 'pvi' for m in a.methods):
        raise ValueError('Specify unique Bayesian PVI methods')
    source = source_manifest()['sha256']
    manifest = read_json(root / a.split_manifest)
    split = manifest['split']
    if manifest['source_sha256'] != source or split['seed'] != _helpers.VALIDATION_SEED or split['size'] != _helpers.VALIDATION_SIZE:
        raise ValueError('Incompatible validation manifest')
    ids = np.asarray(split['original_indices'], dtype=np.int64)
    if len(ids) != 5000 or len(np.unique(ids)) != 5000 or np.any(ids < 0) or np.any(ids >= 50000):
        raise ValueError('Invalid reference split indices')
    selected, skipped, found = [], [], set()
    common_metadata = common_model = None
    for job, run, status in records(root, a.study, False):
        if job['method'] not in a.methods:
            continue
        found.add(job['method'])
        if status.get('status') != 'COMPLETE' or status.get('completed_rounds', 0) < job['config']['training']['rounds']:
            if not a.completed_only:
                raise ValueError(f'Incomplete candidate: {run}')
            skipped.append({'case': job['case'], 'method': job['method'], 'status': status.get('status')})
            continue
        rc, dm = read_json(run/'run_config.json'), read_json(run/'data_manifest.json')
        cfg = rc['config']
        if (rc['method'] != job['method'] or rc['seed'] != job['seed'] or rc['seed'] != 0 or
                cfg != job['config'] or cfg['dataset']['name'] != 'cifar10' or cfg['dataset']['synthetic'] or
                cfg['training']['rounds'] != 200 or rc['source_sha256'] != source or digest(dm) != rc['data_sha256']):
            raise ValueError(f'Incompatible candidate: {run}')
        train_ids = np.asarray(dm['subset_orig_index'], dtype=np.int64)
        if _helpers.sha(train_ids) != split['training_indices_sha256'] or np.intersect1d(ids, train_ids).size:
            raise ValueError(f'Training subset differs from validation reference: {run}')
        if common_metadata is None:
            common_metadata, common_model = dm, cfg['model']
        if dm != common_metadata or cfg['model'] != common_model:
            raise ValueError('Validation requires the same training partition and model')
        selected.append((job, run, rc, dm))
    if found != set(a.methods) or not selected:
        raise ValueError('Missing requested methods or no completed runs')
    if a.preview:
        print(json.dumps({'study': a.study, 'runs': [j['id'] for j, *_ in selected], 'skipped': skipped,
                          'validation_size': len(ids), 'source_sha256': source}, indent=2))
        return 0
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    raw = raw_dataset('cifar10', root / a.data_root, True, False)
    data, rebuilt = _helpers.build_validation(raw, common_metadata)
    del raw
    if rebuilt != split:
        raise ValueError('Rebuilt held-out split differs from recorded split')
    rows = []
    for job, run, rc, dm in selected:
        print(f'VALIDATE {job["id"]}', flush=True)
        result, pointer = _helpers.evaluate_run(run, rc, dm, data, a.device)
        l = rc['config']['learning']
        row = dict(study=a.study, case=job['case'], method=job['method'], seed=rc['seed'], round=result['round'],
                   bandwidth_hz=rc['config']['wireless']['bandwidth_hz'], profile=l['profile'], initialization=l['initialization'],
                   prior_sigma=l['prior_sigma'], sigma0=l['sigma0'], kl_beta=l['kl_beta'], damping=l['damping'],
                   mc_samples=result['mc_samples'], validation_accuracy_pct=result['predictive_accuracy_pct'],
                   validation_nll=result['predictive_nll'], validation_ece_pct=result['predictive_ece_pct'],
                   validation_brier=result['predictive_brier'], checkpoint_sha256=pointer['sha256'])
        rows.append(row)
        print(row, flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = root/'reports'/a.study/'heldout_validation'/stamp
    out.mkdir(parents=True, exist_ok=False)
    atomic_csv(out/'validation_metrics.csv', rows)
    atomic_json(out/'validation_manifest.json', dict(split=rebuilt, source_sha256=source,
                study=a.study, methods=a.methods, skipped=skipped, device=a.device,
                reference_split_manifest=str(a.split_manifest), evaluation='R200 MC32 held-out predictive evaluation',
                selection_policy='Diagnostic wireless confirmation of preselected learning profile; do not tune against test metrics'))
    print('READY:', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main(argv_with_root()))
