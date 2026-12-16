"""Stage 41 isolated runner. See docs/stage41/IMPLEMENTATION_V1.md."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
import zipfile
from datetime import datetime
import numpy as np
import torch
from . import __version__
from .model import initialize, D, BN_FLOATS, flatten
from .data import load_cifar, synthetic, optimizer_steps
from .train import Settings, Engine
from .protocol import finite


def atomic_json(path, data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def atomic_save(path,data):
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(data,temp)
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    temp.replace(path)


def source_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


def device_for(a):
    d=torch.device(a.device)
    if d.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA but it is not available')
    if d.type=='cpu' and not a.synthetic:
        raise ValueError('Real CIFAR-10 training/evaluation requires --device cuda; CPU is intended for synthetic tests')
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cudnn.benchmark=(d.type=='cuda' and not a.deterministic)
    if a.deterministic:
        # Explicit test-only reproducibility mode; not reference GPU behavior.
        torch.use_deterministic_algorithms(True)
    return d


@torch.no_grad()
def evaluate(model,data,mean,precision,bn,*,samples,chunk_size,seed):
    """Mean network and MC predictive using identical eval-mode BN.

    MC passes average probabilities. Evaluation uses an isolated torch RNG
    stream so extra reports/checkpoints cannot change the training trajectory.
    """
    dev=mean.device
    model.load_global(mean,precision,bn)
    model.eval()
    all_p=[]; all_mean=[]
    devices=[dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for x in data.test_x.split(chunk_size):
            pmean=torch.softmax(model(x,sample=False),dim=1)
            if model.bayesian:
                p=torch.zeros_like(pmean)
                for _ in range(samples):
                    p+=torch.softmax(model(x,sample=True),dim=1)
                p/=samples
            else:
                p=pmean
            all_p.append(p); all_mean.append(pmean)
    def metrics(p):
        finite(p)
        y=data.test_y
        conf,pred=p.max(dim=1); good=pred.eq(y).float()
        # Reference bins (lo,hi], weighted by frequency, reported in percent.
        ece=0.
        for k in range(15):
            mask=(conf>k/15)&(conf<=(k+1)/15)
            if mask.any():
                ece+=float(mask.float().mean()*(conf[mask].mean()-good[mask].mean()).abs())
        return dict(accuracy_pct=100*float(good.mean()), nll=float(-p.gather(1,y[:,None]).clamp_min(1e-12).log().mean()),ece_pct=100*ece)
    m=metrics(torch.cat(all_mean)); p=metrics(torch.cat(all_p))
    return dict(mean_accuracy_pct=m['accuracy_pct'],mean_nll=m['nll'],mean_ece_pct=m['ece_pct'],
                predictive_accuracy_pct=p['accuracy_pct'],predictive_nll=p['nll'],predictive_ece_pct=p['ece_pct'],
                mc_samples=samples if model.bayesian else 0)


def evaluate_engine(engine, samples, chunk_size):
    s=engine.state
    return {'round':s.version,**evaluate(engine.model,engine.data,s.mean,s.precision,s.bn,
                samples=samples,chunk_size=chunk_size,seed=engine.settings.seed+99_991*s.version+4242)}


def settings_from(a):
    return Settings(method=a.method,transport=a.transport,seed=a.seed,epochs=a.epochs,batch_size=a.batch_size,
                    mu_lr=a.mu_lr,rho_lr=a.rho_lr,beta=a.beta,prior_sigma=a.prior_sigma,sigma0=a.sigma0,
                    damping=a.damping,sched_rounds=a.sched_rounds,lr_min_frac=a.lr_min_frac,
                    fedavg_weight_decay=a.fedavg_weight_decay)


def rng_save(device):
    return {'cpu':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}


def rng_restore(saved,device):
    torch.set_rng_state(saved['cpu'].cpu())
    if device.type=='cuda':
        torch.cuda.set_rng_state(saved['cuda'].cpu(),device=device)


def persist_csv(run,history):
    for name,rows in history.items():
        write_csv(run/'metrics'/f'{name}.csv',rows)


def save(run,engine,provenance,history,device):
    atomic_save(run/'checkpoints/latest.pt',dict(format_version=1,provenance=provenance,
                engine=engine.state_dict(),history=history,rng=rng_save(device)))
    persist_csv(run,history)


def model_export(engine,path):
    engine.model.load_global(engine.state.mean,engine.state.precision,engine.state.bn)
    s=engine.state
    atomic_save(path,dict(mu=s.mean.float().cpu(),lam=None if s.precision is None else s.precision.float().cpu(),bn=engine.model.bn_dict()))


def run_training(a):
    if a.rounds<1 or a.eval_every<1 or a.checkpoint_every<1 or a.eval_chunk<1 or a.mc_eval<1 or a.mc_final<1:
        raise ValueError('Round/evaluation/checkpoint settings must be positive')
    s=settings_from(a); s.validate()
    device=device_for(a)
    if a.synthetic and a.rounds>10:
        raise ValueError('Synthetic runs are limited to 10 rounds; they are tests, not CIFAR results')
    if a.core_budget is not None and (a.core_budget<1 or s.transport!='multicast'):
        raise ValueError('Core budget requires logical multicast and positive bytes')
    data=synthetic(device) if a.synthetic else load_cifar(a.data_root,device,a.reference_json)
    run=Path(a.run_dir).resolve()
    run.mkdir(parents=True,exist_ok=True)
    with (run/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in ('metrics','checkpoints'):
            (run/p).mkdir(exist_ok=True)
        provenance=dict(version=__version__,settings=asdict(s),source_sha256=source_hashes(),
                        data_kind=data.metadata['kind'],partition_sha256=data.metadata['partition_sha256'],
                        data_sha256=data.metadata.get('subset_sha256'),test_sha256=data.metadata.get('test_sha256'),
                        companion_verified=data.metadata['companion_verified'],
                        device_type=device.type,torch_version=str(torch.__version__),
                        eval_rng_isolated=True,deterministic=a.deterministic,eval_every=a.eval_every,
                        eval_chunk=a.eval_chunk,mc_eval=a.mc_eval,mc_final=a.mc_final)
        model=initialize(s.seed,s.pvi,s.sigma0,device)
        engine=Engine(model,data,s)
        ckpt=run/'checkpoints/latest.pt'
        if a.resume:
            if not ckpt.is_file():
                raise FileNotFoundError('No committed checkpoint to resume')
            saved=torch.load(ckpt,map_location=device,weights_only=True)
            if saved.get('format_version')!=1 or saved['provenance']!=provenance:
                raise ValueError('Resume settings/data/source/runtime changed; use a new run directory')
            engine.restore(saved['engine']); history=saved['history']
            if [r['round'] for r in history['round_metrics']]!=list(range(1,engine.state.version+1)):
                raise ValueError('Committed history is inconsistent')
            rng_restore(saved['rng'],device)
            persist_csv(run,history)
            print('RESUMED committed round',engine.state.version,flush=True)
        else:
            if any(p.name not in ('run.lock','metrics','checkpoints') for p in run.iterdir()) or ckpt.exists() or any((run/'metrics').iterdir()) or any((run/'checkpoints').iterdir()):
                raise FileExistsError('Existing output: use --resume or a new run directory')
            atomic_json(run/'run_config.json',provenance)
            atomic_json(run/'partition.json',data.metadata)
            atomic_json(run/'layout.json',dict(gaussian_dimension=D,bn_floats=BN_FLOATS,parameters=model.layout(),
                        client_sizes=data.sizes,expected_steps_per_round=optimizer_steps(data.sizes,s.epochs,s.batch_size)))
            history={'round_metrics':[],'client_metrics':[],'global_metrics':[],'endpoint_metrics':[]}
            history['global_metrics'].append(evaluate_engine(engine,a.mc_eval,a.eval_chunk))
            save(run,engine,provenance,history,device)
            print('INITIAL',history['global_metrics'][-1],flush=True)
        if engine.state.version>a.rounds:
            raise ValueError('Requested target below already committed round')
        cum={k:sum(int(r[k]) for r in history['round_metrics']) for k in ('core_bytes','array_bytes','modeled_total_bytes')}
        per_core=(len(data.parts)+1)*4*D*(2 if s.pvi else 1) if s.transport=='multicast' else 0
        if a.core_budget is not None and cum['core_bytes']>a.core_budget:
            raise ValueError('Already exceeds requested budget')
        # Do not leave a previous smoke-run COMPLETE marker during resume.
        atomic_json(run/'status.json',dict(status='RUNNING',completed_rounds=engine.state.version,requested_rounds=a.rounds,synthetic=a.synthetic))
        stop='max_rounds'
        while engine.state.version<a.rounds:
            if a.core_budget is not None and cum['core_bytes']+per_core>a.core_budget:
                stop='core_budget';break
            row,clients=engine.step()
            if row['core_bytes']!=per_core:
                raise RuntimeError('Actual core message ledger mismatch')
            for k in cum:
                cum[k]+=int(row[k]);row['cumulative_'+k]=cum[k]
            history['round_metrics'].append(row);history['client_metrics'].extend(clients)
            r=engine.state.version
            if r==1 or r%a.eval_every==0:
                ev=evaluate_engine(engine,a.mc_eval,a.eval_chunk)
                history['global_metrics'].append(ev)
                print('EVAL',json.dumps(ev),flush=True)
            if r in (150,200,300,400,600):
                ep=evaluate_engine(engine,a.mc_final,a.eval_chunk)
                history['endpoint_metrics'].append(ep)
                model_export(engine,run/'checkpoints'/f'model_r{r:04d}.pt')
            print('ROUND',json.dumps(row),flush=True)
            if r%a.checkpoint_every==0 or r==a.rounds:
                save(run,engine,provenance,history,device)
        # Final MC-32 evaluation is stored separately, so a two-round smoke
        # followed by resume doesn't change the scheduled evaluation history.
        final=evaluate_engine(engine,a.mc_final,a.eval_chunk)
        save(run,engine,provenance,history,device)
        model_export(engine,run/'model.pt')
        atomic_json(run/'final_metrics.json',final)
        atomic_json(run/'status.json',dict(status='COMPLETE',completed_rounds=engine.state.version,requested_rounds=a.rounds,
                    stop_reason=stop,synthetic=a.synthetic,cumulative=cum))
        print('FINISHED',json.dumps(final),flush=True)


def evaluate_reference(a):
    device=device_for(a)
    if a.synthetic:
        raise ValueError('Reference checkpoint must be evaluated on actual CIFAR-10')
    data=load_cifar(a.data_root,device,a.reference_json)
    # Safe tensor-only checkpoint loading. No arbitrary pickle execution.
    saved=torch.load(a.model, map_location=device, weights_only=True)
    model=initialize(a.seed,True,.01,device)
    if not isinstance(saved,dict) or not {'mu','lam','bn'}<=set(saved):
        raise ValueError('Expected reference model.pt with mu, lam, bn')
    m,t=saved['mu'],saved['lam']
    if not isinstance(m,torch.Tensor) or not isinstance(t,torch.Tensor) or m.shape!=(D,) or t.shape!=(D,):
        raise ValueError('Reference flattened layout mismatch')
    bn=[]
    expected=set(model.bn_dict())
    actual=set(saved['bn'])
    # Ignore missing num_batches_tracked only (fixed momentum, unused).
    optional={n for n in expected if n.endswith('num_batches_tracked')}
    if actual-expected or (expected-actual)-optional:
        raise ValueError(f'BN key mismatch; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}. Inspect original common.py; no guessing of tensor order.')
    for n,module in model.bn_layers():
        for key in ('weight','bias','running_mean','running_var'):
            tensor=saved['bn'][n+'.'+key]
            if tensor.shape!=getattr(module,key).shape:
                raise ValueError('Reference BN shape mismatch')
            bn.append(tensor.float())
    metrics=evaluate(model,data,m.float(),t.float(),flatten(bn),samples=a.mc_final,chunk_size=a.eval_chunk,seed=a.seed+4242)
    print(json.dumps(metrics,indent=2))
    print('Check against report seed-specific final mean-network and MC-32 metrics; MC draws need not match exactly.')


def export(run):
    run=Path(run).resolve()
    if not (run/'run_config.json').is_file():
        raise FileNotFoundError('Not a Stage 41 run directory')
    dest=run.parent/(run.name+'_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.csv','.log') and 'checkpoints' not in p.parts:
                z.write(p,str(p.relative_to(run)))
        for p in sorted(Path(__file__).parent.glob('*.py')):
            z.write(p,'source/'+p.name)
    print('UPLOAD:',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    def data_args(q):
        q.add_argument('--data-root',type=Path,default=Path('./data'))
        q.add_argument('--reference-json',type=Path)
        q.add_argument('--device',default='cuda')
        q.add_argument('--synthetic',action='store_true')
        q.add_argument('--deterministic',action='store_true')
        q.add_argument('--cpu-threads',type=int,default=1)
        q.add_argument('--eval-chunk',type=int,default=2000)
        q.add_argument('--mc-final',type=int,default=32)
        q.add_argument('--seed',type=int,default=0)
    q=sub.add_parser('train'); data_args(q)
    q.add_argument('--run-dir',type=Path,required=True)
    q.add_argument('--method',choices=['pvi_vi','fedavg'],default='pvi_vi')
    q.add_argument('--transport',choices=['multicast','reference'],default='multicast')
    q.add_argument('--rounds',type=int,default=2)
    q.add_argument('--resume',action='store_true')
    q.add_argument('--epochs',type=int,default=2)
    q.add_argument('--batch-size',type=int,default=32)
    q.add_argument('--mu-lr',type=float,default=.08)
    q.add_argument('--rho-lr',type=float,default=.001)
    q.add_argument('--beta',type=float,default=.1)
    q.add_argument('--prior-sigma',type=float,default=.05)
    q.add_argument('--sigma0',type=float,default=.01)
    q.add_argument('--damping',type=float,default=.03)
    q.add_argument('--sched-rounds',type=int,default=500)
    q.add_argument('--lr-min-frac',type=float,default=.01)
    q.add_argument('--fedavg-weight-decay',type=float,default=0.)
    q.add_argument('--eval-every',type=int,default=10)
    q.add_argument('--mc-eval',type=int,default=8)
    q.add_argument('--checkpoint-every',type=int,default=10)
    q.add_argument('--core-budget',type=int)
    q=sub.add_parser('eval-reference');data_args(q);q.add_argument('--model',type=Path,required=True)
    q=sub.add_parser('export');q.add_argument('--run-dir',type=Path,required=True)
    a=p.parse_args()
    if a.command=='train':run_training(a)
    elif a.command=='eval-reference':evaluate_reference(a)
    else:export(a.run_dir)


if __name__=='__main__':main()
