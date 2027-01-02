#!/usr/bin/env python3
"""Endpoint validation on CIFAR-10 training images excluded from all fitted clients.

Uses existing final checkpoints, not retraining. Does not change the training
or test-result files. The split is fixed (500/class, seed 20261231).
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root
import argparse
import copy
import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace
import numpy as np
import torch
from fedspt.analysis.results import records
from fedspt.datasets.registry import raw_dataset, DATASETS
from fedspt.datasets.loader import normalize
from fedspt.datasets.partition import subset_indices
from fedspt.evaluation.metrics import evaluate
from fedspt.models.registry import build_model
from fedspt.simulation.runner import verify_run
from fedspt.simulation.protocol import prior_center_sha256
from fedspt.utils.checkpoint import load_checkpoint
from fedspt.utils.io import read_json, atomic_json, atomic_csv, digest, exclusive_lock, validate_name
from fedspt.utils.provenance import source_manifest
from fedspt.utils.randomness import configure_runtime

VALIDATION_SEED = 20261231
VALIDATION_SIZE = 5000


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_validation(raw, metadata, size=VALIDATION_SIZE):
    labels=np.asarray(raw.targets,dtype=np.int64)
    images=np.asarray(raw.data)
    ids=np.asarray(metadata['subset_orig_index'],dtype=np.int64)
    if len(ids)!=metadata['train_size'] or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=len(labels)):
        raise ValueError('Invalid recorded training indices')
    if sha(images[ids])!=metadata['train_data_sha256'] or sha(labels[ids])!=metadata['train_labels_sha256']:
        raise ValueError('Local CIFAR-10 training data differs from the recorded run')
    available=np.setdiff1d(np.arange(len(labels)),ids)
    chosen=available[subset_indices(labels[available],size,VALIDATION_SEED,10)]
    if np.intersect1d(ids,chosen).size or len(np.unique(chosen))!=size:
        raise ValueError('Validation split overlaps training or has duplicates')
    y=torch.tensor(labels[chosen],dtype=torch.long)
    x=normalize(images[chosen],DATASETS['cifar10'])
    split={'split':'unused_cifar10_train_images','seed':VALIDATION_SEED,'size':size,
           'original_indices':chosen.tolist(),'class_counts':np.bincount(labels[chosen],minlength=10).tolist(),
           'training_indices_sha256':sha(ids),'validation_images_sha256':sha(images[chosen]),
           'validation_labels_sha256':sha(labels[chosen]),'overlap_with_fitted_training':0}
    return SimpleNamespace(test_x=x,test_y=y),split


def evaluate_run(run, rc, metadata, data, device):
    cfg=copy.deepcopy(rc['config'])
    cfg['evaluation']['nelbo']=False
    cfg['evaluation']['batch_size']=256
    configure_runtime(rc['seed'],1)
    with exclusive_lock(run/'run.lock'):
        verify_run(run,expected_rounds=cfg['training']['rounds'],require_real=True)
        saved,pointer=load_checkpoint(run)
        if (saved['identity']!=rc['numerical_identity_sha256'] or saved['source']!=rc['source_sha256'] or
                pointer['round']!=cfg['training']['rounds']):
            raise ValueError(f'Final checkpoint provenance mismatch: {run}')
        if rc.get('prior_mean_sha256') and prior_center_sha256(saved['state'])!=rc['prior_mean_sha256']:
            raise ValueError(f'Fixed prior center mismatch: {run}')
        model=build_model(cfg,metadata,rc['seed'],bayesian=True,device=device)
        result=evaluate(model,saved['state'],data,cfg,rc['seed'],32,endpoint=True)
    return result,pointer


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--studies',nargs='+',required=True)
    p.add_argument('--out-study',required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--completed-only',action='store_true',help='Explicitly omit incomplete candidate runs, recording their status')
    a=p.parse_args(argv)
    root=a.root.resolve(); validate_name(a.out_study,True)
    if not a.out_study.startswith('debug_'):
        raise ValueError('Validation reports must use a debug_ study')
    if len(set(a.studies))!=len(a.studies):
        raise ValueError('Duplicate studies')
    current_source=source_manifest()['sha256']
    selected=[]; skipped=[]; common_metadata=None; common_model=None
    for study in a.studies:
        count=0
        for job,run,status in records(root,study,False):
            if job['method']!='pvi_unconstrained': continue
            count+=1
            if status.get('status')!='COMPLETE':
                if not a.completed_only: raise ValueError(f'Incomplete candidate: {run}')
                skipped.append({'study':study,'case':job['case'],'status':status.get('status')}); continue
            rc=read_json(run/'run_config.json'); dm=read_json(run/'data_manifest.json')
            if (rc['method']!='pvi_unconstrained' or rc['seed']!=0 or rc['config']!=job['config'] or
                rc['config']['dataset']['name']!='cifar10' or rc['config']['dataset']['synthetic'] or
                rc['config']['training']['rounds']!=200 or rc['source_sha256']!=current_source or
                digest(dm)!=rc['data_sha256']):
                raise ValueError(f'Incompatible candidate: {run}')
            if common_metadata is None:
                common_metadata=dm; common_model=rc['config']['model']
            if dm!=common_metadata or rc['config']['model']!=common_model:
                raise ValueError('Validation requires identical training subset, partition, and model architecture')
            selected.append((study,job,run,rc,dm))
        if count==0: raise ValueError(f'No dense PVI candidates in {study}')
    if not selected: raise ValueError('No completed candidates')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    data_root=a.data_root if a.data_root.is_absolute() else root/a.data_root
    raw=raw_dataset('cifar10',data_root,True,False)
    data,split=build_validation(raw,common_metadata)
    del raw
    rows=[]
    for study,job,run,rc,dm in selected:
        print(f'VALIDATE {study}/{job["case"]}',flush=True)
        result,pointer=evaluate_run(run,rc,dm,data,a.device)
        l=rc['config']['learning']
        row={'study':study,'case':job['case'],'seed':rc['seed'],'round':result['round'],
             'profile':l['profile'],'initialization':l['initialization'],'prior_sigma':l['prior_sigma'],
             'sigma0':l['sigma0'],'kl_beta':l['kl_beta'],'damping':l['damping'],
             'mc_samples':result['mc_samples'],'validation_accuracy_pct':result['predictive_accuracy_pct'],
             'validation_nll':result['predictive_nll'],'validation_ece_pct':result['predictive_ece_pct'],
             'validation_brier':result['predictive_brier'],'checkpoint_sha256':pointer['sha256']}
        rows.append(row); print(row,flush=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=root/'reports'/a.out_study/'heldout_validation'/stamp
    out.mkdir(parents=True,exist_ok=False)
    atomic_csv(out/'validation_metrics.csv',rows)
    atomic_json(out/'validation_manifest.json',{'split':split,'source_sha256':current_source,
                 'studies':a.studies,'skipped':skipped,'device':a.device,'evaluation':'R200 MC32 predictive probabilities; no test-set or training-NELBO evaluation',
                 'selection_policy':'Compare compatible candidates by held-out accuracy, NLL as secondary; custom profiles are diagnostic only.'})
    print('READY:',out)
    return 0

if __name__=='__main__':
    raise SystemExit(main(argv_with_root()))
