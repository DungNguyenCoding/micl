"""Three predeclared Stage41 R200/H200 inspection arms; seed 0 only."""
import argparse
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import zipfile
import torch
from bayesfl.stage41.model import D, BN_FLOATS, initialize
from bayesfl.stage41.data import synthetic, optimizer_steps
from bayesfl.stage41.train import Settings, Engine
from bayesfl.stage41.runner import atomic_json, atomic_save, persist_csv, rng_save, rng_restore, evaluate, device_for
from .data import load, partition, FROZEN, ROOT
from .fola import FolaEngine, LAMBDA, OMEGA0, EPS
from . import VERSION

CASES={'FOLA_a01':('fola',.1),'PVI_a001':('pvi_vi',.01),'FOLA_a001':('fola',.01)}
BUDGET=43_475_894_400
KEYS=('core_bytes','array_bytes','modeled_total_bytes')


def sources():
    return {p.relative_to(ROOT).as_posix():p for d in ('stage41','stage41_inspection') for p in sorted((ROOT/'src/bayesfl'/d).glob('*.py'))}


def hashes(): return {k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources().items()}


def verify_base():
    for p in (FROZEN/'source').glob('*.py'):
        live=ROOT/'src/bayesfl/stage41'/p.name
        if live.read_bytes().replace(b'\r\n',b'\n')!=p.read_bytes().replace(b'\r\n',b'\n'):
            raise RuntimeError('Frozen Stage41 source differs: '+p.name)


def state(engine,pvi):
    if pvi:
        s=engine.state
        return s.version,s.mean,s.precision,s.bn
    return engine.version,engine.mean,None,engine.bn


def ev(engine,pvi,samples,chunk):
    r,mu,prec,bn=state(engine,pvi)
    return dict(round=r,**evaluate(engine.model,engine.data,mu,prec,bn,samples=samples,chunk_size=chunk,seed=99_991*r+4242))


def save(run,engine,prov,hist,device):
    atomic_save(run/'checkpoints/latest.pt',dict(provenance=prov,engine=engine.state_dict(),history=hist,rng=rng_save(device)))
    persist_csv(run,hist)


def train(a):
    if not 1<=a.rounds<=200 or (a.synthetic and a.rounds>2): raise ValueError('Invalid round limit')
    verify_base(); method,alpha=CASES[a.case];pvi=method=='pvi_vi'
    settings=Settings(method='pvi_vi' if pvi else 'fedavg',sched_rounds=200)
    device=device_for(a)
    data=synthetic(device) if a.synthetic else load(a.data_root,device,alpha)
    run=a.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    with (run/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('metrics','checkpoints'): (run/name).mkdir(exist_ok=True)
        prov=dict(version=VERSION,case=a.case,method=method,alpha=alpha,seed=0,settings={**asdict(settings),'method':method},
                  fola=None if pvi else {'mode':'paper_reference','prior_lambda':LAMBDA,'initial_precision':OMEGA0,'aggregation_epsilon':EPS,
                                         'paper_mean_only_eval':True,'grad_clip_norm':None},
                  data_kind=data.metadata['kind'],partition_sha256=data.metadata['partition_sha256'],data_sha256=data.metadata.get('subset_sha256'),
                  test_sha256=data.metadata.get('test_sha256'),device_type=device.type,torch_version=str(torch.__version__),
                  eval_rng_isolated=True,deterministic=a.deterministic,eval_every=10,eval_chunk=2000,mc_eval=8,mc_final=32,
                  source_sha256=hashes(),shared_profile='P01_R200_H200',core_budget=4*2*D*(len(data.parts)+1)*200)
        model=initialize(0,pvi,.01,device)
        engine=Engine(model,data,settings) if pvi else FolaEngine(model,data,settings)
        ck=run/'checkpoints/latest.pt'
        if a.resume:
            saved=torch.load(ck,map_location=device,weights_only=True)
            if saved['provenance']!=prov: raise RuntimeError('Resume provenance differs')
            engine.restore(saved['engine']); hist=saved['history'];rng_restore(saved['rng'],device)
            if [r['round'] for r in hist['round_metrics']]!=list(range(1,state(engine,pvi)[0]+1)): raise RuntimeError('Invalid history')
            persist_csv(run,hist);print('RESUMED',state(engine,pvi)[0],flush=True)
        else:
            if ck.exists() or any(p.name not in ('run.lock','metrics','checkpoints') for p in run.iterdir()) or any((run/'metrics').iterdir()) or any((run/'checkpoints').iterdir()): raise FileExistsError('Use new run directory or compatible --resume')
            atomic_json(run/'run_config.json',prov);atomic_json(run/'partition.json',data.metadata)
            atomic_json(run/'layout.json',dict(gaussian_dimension=D,bn_floats=BN_FLOATS,parameters=model.layout(),client_sizes=data.sizes,
                expected_steps_per_round=optimizer_steps(data.sizes,2,32)))
            hist={'round_metrics':[],'client_metrics':[],'global_metrics':[ev(engine,pvi,8,2000)],'endpoint_metrics':[]}
            save(run,engine,prov,hist,device)
        r=state(engine,pvi)[0]
        if r>a.rounds: raise ValueError('Target below saved round')
        cum={k:sum(int(x[k]) for x in hist['round_metrics']) for k in KEYS}
        atomic_json(run/'status.json',dict(status='RUNNING',completed_rounds=r,requested_rounds=a.rounds,synthetic=a.synthetic))
        per_core=8*D*(len(data.parts)+1)
        while r<a.rounds:
            row,clients=engine.step();r=state(engine,pvi)[0]
            if row['core_bytes']!=per_core or row['local_steps']!=optimizer_steps(data.sizes,2,32): raise RuntimeError('Ledger mismatch')
            for k in KEYS: cum[k]+=int(row[k]);row['cumulative_'+k]=cum[k]
            hist['round_metrics'].append(row);hist['client_metrics'].extend(clients)
            if r==1 or r%10==0:
                v=ev(engine,pvi,8,2000);hist['global_metrics'].append(v);print('EVAL',json.dumps(v),flush=True)
            if r==200: hist['endpoint_metrics'].append(ev(engine,pvi,32,2000))
            print('ROUND',json.dumps(row,allow_nan=False),flush=True)
            if r==1 or r%10==0 or r==a.rounds: save(run,engine,prov,hist,device)
        final=ev(engine,pvi,32,2000);save(run,engine,prov,hist,device)
        _,mu,prec,bn=state(engine,pvi);model.load_global(mu,prec,bn)
        payload=dict(mu=mu.float().cpu(),bn=model.bn_dict())
        if pvi:payload['lam']=prec.float().cpu()
        else:payload['omega']=engine.omega.cpu()
        atomic_save(run/'model.pt',payload)
        atomic_json(run/'final_metrics.json',final)
        atomic_json(run/'status.json',dict(status='COMPLETE',completed_rounds=r,requested_rounds=a.rounds,synthetic=a.synthetic,cumulative=cum))
        print('FINISHED',json.dumps(final),flush=True)


def export(run):
    run=run.resolve();prov=json.loads((run/'run_config.json').read_text())
    if prov['source_sha256']!=hashes(): raise RuntimeError('Sources changed since training; do not mislabel export')
    dest=run.parent/(run.name+'_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.csv','.log') and 'checkpoints' not in p.relative_to(run).parts:z.write(p,str(p.relative_to(run)))
        for k,p in sources().items():z.write(p,k)
    print('UPLOAD:',dest)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('train');q.add_argument('--case',choices=CASES,required=True);q.add_argument('--data-root',type=Path,default=ROOT/'data');q.add_argument('--run-dir',type=Path,required=True)
    q.add_argument('--rounds',type=int,default=200);q.add_argument('--resume',action='store_true');q.add_argument('--device',default='cuda');q.add_argument('--synthetic',action='store_true');q.add_argument('--deterministic',action='store_true');q.add_argument('--cpu-threads',type=int,default=1)
    q=sub.add_parser('export');q.add_argument('--run-dir',type=Path,required=True)
    sub.add_parser('preflight')
    a=p.parse_args()
    if a.command=='train':train(a)
    elif a.command=='export':export(a.run_dir)
    else:
        verify_base()
        for alpha in (.1,.01):
            _,d=partition(alpha);print(json.dumps({k:v for k,v in d.items() if k not in ('repair_moves','raw_sizes','client_sizes')},indent=2));print('Repair moves:',len(d['repair_moves']))
if __name__=='__main__':main()
