"""R200/H200 sparse Stage 41 PVI runner; no changes to dense runtime.

Real runs use the exact P01 subset, partition, training and evaluation
settings. Short runs are smoke tests of the same H200 schedule. Synthetic
CPU mode is test-only. Selector and keep ratio are checkpoint identity.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from datetime import datetime
import zipfile
import numpy as np
import torch
from ..stage41.model import initialize,D,BN_FLOATS
from ..stage41.data import load_cifar,synthetic,optimizer_steps,PARTITION_SHA
from ..stage41.train import Settings
from ..stage41.runner import (atomic_json,atomic_save,device_for,evaluate_engine,
    rng_save,rng_restore,persist_csv,model_export)
from . import __version__
from .train import SparseEngine
from .protocol import keep_count,budget

ROOT=Path(__file__).resolve().parents[3]
FROZEN=ROOT/'reports/benchmarks/stage41_dense_v1'
LEDGERS=('core_bytes','array_bytes','modeled_total_bytes')


def require(ok,message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text())
def sha(b): return hashlib.sha256(b).hexdigest()
def normalized(b): return b.replace(b'\r\n',b'\n')


def sources():
    base=Path(__file__).resolve().parents[1]
    return {f'{module}/{p.name}':p for module in ('stage41','stage41_sparse')
            for p in sorted((base/module).glob('*.py'))}


def source_hashes(): return {key:sha(p.read_bytes()) for key,p in sources().items()}


def verify_base():
    cfg=read(FROZEN/'runs/P01_s0/run_config.json')
    require(cfg['settings']==asdict(Settings(sched_rounds=200)), 'Frozen P01 settings differ')
    require(cfg['partition_sha256']==PARTITION_SHA,'Frozen partition differs')
    for name,digest in cfg['source_sha256'].items():
        original=(FROZEN/'source'/name).read_bytes()
        require(sha(original)==digest,'Frozen source hash mismatch: '+name)
        require(normalized(original)==normalized(sources()['stage41/'+name].read_bytes()),'Active dense source differs: '+name)
    return cfg


def snapshot_sources(run,hashes):
    for name,p in sources().items():
        b=p.read_bytes(); require(sha(b)==hashes[name],'Source changed during startup')
        dst=run/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)


def check_snapshot(run,hashes):
    root=run/'source'
    require(root.is_dir(),'Missing run source snapshot')
    actual={p.relative_to(root).as_posix():sha(p.read_bytes()) for p in root.rglob('*.py')}
    require(actual==hashes,'Run source snapshot differs from recorded hashes')


def save(run,engine,provenance,history,device):
    atomic_save(run/'checkpoints/latest.pt',dict(format_version=1,provenance=provenance,
        engine=engine.state_dict(),history=history,rng=rng_save(device)))
    persist_csv(run,history)


def train(a):
    require(1<=a.rounds<=200 and (not a.synthetic or a.rounds<=10),'Invalid target rounds')
    require(a.seed>=0 and min(a.eval_every,a.eval_chunk,a.mc_eval,a.mc_final,a.checkpoint_every,a.cpu_threads)>0,'Invalid evaluation settings')
    if not a.synthetic:
        require((a.eval_every,a.eval_chunk,a.mc_eval,a.mc_final,a.checkpoint_every)==(10,2000,8,32,10),'Real runs must retain P01 evaluation settings')
        require(not a.deterministic,'Real runs retain reference GPU behavior')
    s=Settings(sched_rounds=200,seed=a.seed)
    reference=verify_base()
    device=device_for(a)
    data=synthetic(device) if a.synthetic else load_cifar(a.data_root,device,a.reference_json)
    if not a.synthetic:
        require(data.metadata['partition_sha256']==reference['partition_sha256'] and
                data.metadata['subset_sha256']==reference['data_sha256'] and
                data.metadata['test_sha256']==reference['test_sha256'] and
                data.metadata['manifest']==read(FROZEN/'partition.json')['manifest'],'Dataset differs from frozen P01')
    m=keep_count(D,a.keep_ratio);per=budget(D,len(data.parts),m,BN_FLOATS)
    require(a.selector!='all' or m==D,'all requires full retention')
    if a.core_budget is not None:
        require(a.core_budget==a.rounds*per['core_bytes'],'Core budget must equal requested fixed-round payload')
    hashes=source_hashes()
    provenance=dict(version=__version__,method='pvi_fedkls',settings=asdict(s),selector=a.selector,
        keep_ratio=a.keep_ratio,selected_coordinates=m,packet_schema='site_abs_eta_lambda_f32_le_bitmap_v1',
        score='KL_global_to_single_damped_site_replacement',invalid_candidate_policy='fail_round',
        selector_rng='PCG64_SeedSequence_seed_version_client_0x53504931',source_sha256=hashes,
        data_kind=data.metadata['kind'],partition_sha256=data.metadata['partition_sha256'],
        data_sha256=data.metadata.get('subset_sha256'),test_sha256=data.metadata.get('test_sha256'),
        companion_verified=data.metadata['companion_verified'],device_type=device.type,
        torch_version=str(torch.__version__),numpy_version=np.__version__,python_version=sys.version,
        eval_rng_isolated=True,deterministic=a.deterministic,cpu_threads=a.cpu_threads,
        eval_every=a.eval_every,eval_chunk=a.eval_chunk,mc_eval=a.mc_eval,mc_final=a.mc_final,
        checkpoint_every=a.checkpoint_every)
    run=Path(a.run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    with (run/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in ('metrics','checkpoints'): (run/p).mkdir(exist_ok=True)
        ckpt=run/'checkpoints/latest.pt'
        model=initialize(s.seed,True,s.sigma0,device)
        engine=SparseEngine(model,data,s,a.keep_ratio,a.selector)
        if a.resume:
            require(ckpt.is_file(),'No committed checkpoint to resume')
            saved=torch.load(ckpt,map_location=device,weights_only=True)
            require(saved.get('format_version')==1 and saved['provenance']==provenance and read(run/'run_config.json')==provenance,'Resume settings/data/source/runtime changed; use a new run directory')
            check_snapshot(run,hashes)
            engine.restore(saved['engine']);history=saved['history']
            require([r['round'] for r in history['round_metrics']]==list(range(1,engine.state.version+1)),'Committed history is inconsistent')
            rng_restore(saved['rng'],device);persist_csv(run,history)
            print('RESUMED committed round',engine.state.version,flush=True)
        else:
            require(not any(p.name not in ('run.lock','metrics','checkpoints') for p in run.iterdir()) and not any((run/'metrics').iterdir()) and not any((run/'checkpoints').iterdir()),'Existing output: use --resume or a new run directory')
            snapshot_sources(run,hashes)
            atomic_json(run/'run_config.json',provenance)
            atomic_json(run/'partition.json',data.metadata)
            atomic_json(run/'layout.json',dict(gaussian_dimension=D,bn_floats=BN_FLOATS,parameters=model.layout(),
                client_sizes=data.sizes,expected_steps_per_round=optimizer_steps(data.sizes,s.epochs,s.batch_size)))
            atomic_json(run/'communication.json',dict(schema=provenance['packet_schema'],selection_bitmap_per_client=0 if m==D else (D+7)//8,
                version_header_bytes=8,reply_header_bytes=12,commit_header_bytes=9,**per))
            history={'round_metrics':[],'client_metrics':[],'global_metrics':[],'endpoint_metrics':[]}
            history['global_metrics'].append(evaluate_engine(engine,a.mc_eval,a.eval_chunk))
            save(run,engine,provenance,history,device)
            print('INITIAL',history['global_metrics'][-1],flush=True)
        require(engine.state.version<=a.rounds,'Target below committed round')
        cum={k:sum(int(r[k]) for r in history['round_metrics']) for k in LEDGERS}
        require(cum['core_bytes']==engine.state.version*per['core_bytes'],'Checkpoint core ledger mismatch')
        atomic_json(run/'status.json',dict(status='RUNNING',completed_rounds=engine.state.version,requested_rounds=a.rounds,synthetic=a.synthetic))
        try:
            while engine.state.version<a.rounds:
                row,clients=engine.step()
                require(all(row[k]==v for k,v in per.items()),'Actual message ledger mismatch')
                for key in LEDGERS:
                    cum[key]+=int(row[key]);row['cumulative_'+key]=cum[key]
                history['round_metrics'].append(row);history['client_metrics'].extend(clients)
                r=engine.state.version
                if r==1 or r%a.eval_every==0:
                    ev=evaluate_engine(engine,a.mc_eval,a.eval_chunk);history['global_metrics'].append(ev)
                    print('EVAL',json.dumps(ev,allow_nan=False),flush=True)
                if r in (150,200):
                    ep=evaluate_engine(engine,a.mc_final,a.eval_chunk);history['endpoint_metrics'].append(ep)
                    model_export(engine,run/'checkpoints'/f'model_r{r:04d}.pt')
                print('ROUND',json.dumps(row,allow_nan=False),flush=True)
                if r%a.checkpoint_every==0 or r==a.rounds:
                    save(run,engine,provenance,history,device)
            # Same endpoint and isolated evaluation seed; reuse that MC result
            # rather than requiring a second GPU inference to be bit-exact.
            final=(history['endpoint_metrics'][-1] if history['endpoint_metrics'] and
                   history['endpoint_metrics'][-1]['round']==engine.state.version else
                   evaluate_engine(engine,a.mc_final,a.eval_chunk))
            save(run,engine,provenance,history,device);model_export(engine,run/'model.pt')
            atomic_json(run/'final_metrics.json',final)
            atomic_json(run/'status.json',dict(status='COMPLETE',completed_rounds=engine.state.version,requested_rounds=a.rounds,
                stop_reason='max_rounds',synthetic=a.synthetic,cumulative=cum))
            print('FINISHED',json.dumps(final,allow_nan=False),flush=True)
        except Exception as exc:
            # Do not save a partially trained round or overwrite latest.pt.
            atomic_json(run/'status.json',dict(status='FAILED',requested_rounds=a.rounds,synthetic=a.synthetic,error=str(exc)))
            raise


def rows(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))


def finite_metrics(row,keys):
    for key in keys: require(math.isfinite(float(row[key])),'Nonfinite '+key)


def verify(run, *, rounds=None, selector=None, ratio=None, seed=None, require_real=False):
    """Validate completion and work/byte ledgers independently of checkpoints."""
    run=Path(run);cfg=read(run/'run_config.json');st=read(run/'status.json');layout=read(run/'layout.json');part=read(run/'partition.json');end=read(run/'final_metrics.json')
    require(cfg['method']=='pvi_fedkls' and cfg['version']==__version__,'Wrong method/version')
    require(cfg['packet_schema']=='site_abs_eta_lambda_f32_le_bitmap_v1' and cfg['score']=='KL_global_to_single_damped_site_replacement' and cfg['invalid_candidate_policy']=='fail_round','Wrong sparse protocol')
    require(cfg['settings']==asdict(Settings(sched_rounds=200,seed=cfg['settings']['seed'])),'P01 settings differ')
    if seed is not None: require(cfg['settings']['seed']==seed,'Wrong training seed')
    if selector is not None: require(cfg['selector']==selector,'Wrong selector')
    if ratio is not None: require(cfg['keep_ratio']==str(ratio),'Wrong keep ratio')
    r=int(st['completed_rounds']);require(st['status']=='COMPLETE' and r==st['requested_rounds'] and st['stop_reason']=='max_rounds' and (rounds is None or r==rounds),'Incomplete run')
    require(st['synthetic']==(cfg['data_kind']=='synthetic_test_only'),'Data-kind mismatch')
    require(not require_real or not st['synthetic'],'Synthetic result cannot enter real benchmark')
    d=layout['gaussian_dimension'];sizes=layout['client_sizes'];k=len(sizes);m=keep_count(d,cfg['keep_ratio'])
    require(d==D and layout['bn_floats']==BN_FLOATS and m==cfg['selected_coordinates'],'Invalid sparse layout')
    require(sum(p['size'] for p in layout['parameters'])==D,'Wrong parameter layout')
    check_snapshot(run,cfg['source_sha256'])
    base=verify_base()
    require(set(cfg['source_sha256'])==set(sources()),'Source snapshot file set differs')
    # Run archive provenance must correspond to this installed method, not merely self-consistent.
    for name,p in sources().items():
        require(normalized((run/'source'/name).read_bytes())==normalized(p.read_bytes()),'Installed source differs from run: '+name)
    if not st['synthetic']:
        require(cfg['data_kind']=='cifar10' and cfg['device_type']=='cuda' and k==100 and sum(sizes)==10000,'Wrong real data/roster')
        require(cfg['eval_every']==10 and cfg['eval_chunk']==2000 and cfg['mc_eval']==8 and cfg['mc_final']==32,'Wrong real evaluation protocol')
        require(cfg['partition_sha256']==base['partition_sha256']==part['partition_sha256'] and cfg['data_sha256']==base['data_sha256']==part['subset_sha256'] and cfg['test_sha256']==base['test_sha256']==part['test_sha256'],'Data identity differs')
        frozen_part=read(FROZEN/'partition.json')
        require(part['manifest']==frozen_part['manifest'],'Actual client/image manifest differs')
        require(sizes==part['manifest']['client_sizes'],'Client sizes differ')
        require(layout['parameters']==read(FROZEN/'runs/P01_s0/layout.json')['parameters'],'Parameter order differs')
    keys=('mean_accuracy_pct','mean_nll','mean_ece_pct','predictive_accuracy_pct','predictive_nll','predictive_ece_pct')
    require(end['round']==r and end['mc_samples']==cfg['mc_final'],'Wrong final evaluation')
    finite_metrics(end,keys)
    glob=rows(run/'metrics/global_metrics.csv')
    require([int(x['round']) for x in glob]==[0]+[i for i in range(1,r+1) if i==1 or i%cfg['eval_every']==0],'Wrong evaluation history')
    for row in glob:
        finite_metrics(row,keys);require(int(row['mc_samples'])==cfg['mc_eval'],'Wrong MC evaluation count')
    if r in (150,200):
        eps=rows(run/'metrics/endpoint_metrics.csv');require([int(e['round']) for e in eps]==[i for i in (150,200) if i<=r],'Missing endpoints')
        for e in eps: finite_metrics(e,keys);require(int(e['mc_samples'])==cfg['mc_final'],'Wrong endpoint MC count')
        require(all(float(eps[-1][key])==float(end[key]) for key in keys),'Final/endpoint discrepancy')
    rr=rows(run/'metrics/round_metrics.csv');cc=rows(run/'metrics/client_metrics.csv')
    require([int(x['round']) for x in rr]==list(range(1,r+1)) and len(cc)==r*k,'Wrong round/client history')
    per=budget(d,k,m,BN_FLOATS);steps=optimizer_steps(sizes,2,32);seen=2*sum(n-int(n%32==1) for n in sizes)
    require(layout['expected_steps_per_round']==steps,'Work ledger layout mismatch')
    unique=set();selection={i:[] for i in range(1,r+1)}
    for row in cc:
        j,cid=int(row['round']),int(row['client_id']);key=(j,cid)
        require(1<=j<=r and 0<=cid<k and key not in unique,'Invalid client roster');unique.add(key)
        n=sizes[cid];ns=optimizer_steps([n],2,32)
        require((int(row['n']),int(row['steps']),int(row['seen']))==(n,ns,2*(n-int(n%32==1))),'Client work differs')
        require(int(row['adam_step_before'])==(j-1)*ns and int(row['adam_step_after'])==j*ns and int(row['mean_sgd_initial_momentum_entries'])==0,'Optimizer persistence differs')
        require(int(row['selected_coordinates'])==m and int(row['selection_core_bytes'])==per['core_up_bytes']//k,'Wrong client message size')
        finite_metrics(row,('mean_ce','mean_kl','train_accuracy'))
        if m<d:
            total,kept=float(row['candidate_kl_sum']),float(row['retained_kl_sum'])
            require(math.isfinite(total) and math.isfinite(kept) and 0<=kept<=total+1e-9,'Invalid KL diagnostics')
            selection[j].append((total,kept))
    cum={key:0 for key in LEDGERS}
    for row in rr:
        j=int(row['round']);reject=int(row['rejected_coordinates'])
        require(all(int(row[key])==v for key,v in per.items()),'Wrong actual array ledger')
        require(0<=reject<=d and int(row['control_bytes'])==8+12*k+9+(0 if reject==0 else (d+7)//8),'Wrong control bytes')
        require(int(row['modeled_total_bytes'])==per['array_bytes']+int(row['control_bytes']),'Wrong total bytes')
        require(int(row['local_steps'])==steps and int(row['examples_seen'])==seen and int(row['uplink_messages'])==k and int(row['downlink_messages'])==1,'Wrong round work')
        require(m<=int(row['selection_union_coordinates'])<=min(d,k*m),'Wrong mask union')
        finite_metrics(row,('mu_lr','rho_lr','mean_ce','local_train_accuracy','sigma_median','global_precision_min','global_precision_max','cavity_floor_fraction'))
        lrs=Settings(sched_rounds=200).lrs(j-1)
        require(float(row['mu_lr'])==lrs[0] and float(row['rho_lr'])==lrs[1],'LR schedule mismatch')
        if m<d:
            a,b=zip(*selection[j]);total=sum(a);kept=sum(b)
            require(math.isclose(float(row['candidate_kl_sum']),total,rel_tol=1e-10,abs_tol=1e-10) and math.isclose(float(row['retained_kl_sum']),kept,rel_tol=1e-10,abs_tol=1e-10),'KL aggregation mismatch')
        for key in LEDGERS:
            cum[key]+=int(row[key]);require(cum[key]==int(row['cumulative_'+key]),'Wrong cumulative '+key)
    require(cum==st['cumulative'],'Final payload mismatch')
    return {**end,**cum,'selector':cfg['selector'],'keep_ratio':cfg['keep_ratio'],'seed':cfg['settings']['seed'],
            'selected_coordinates':m,'steps_per_round':steps,'partition_sha256':cfg['partition_sha256'],
            'rejected_coordinates_total':sum(int(x['rejected_coordinates']) for x in rr),
            'sigma_median':float(rr[-1]['sigma_median']),'status':'COMPLETE'}


def export(run):
    run=Path(run).resolve();verify(run)
    dest=run.parent/(run.name+'_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    # Explicit allowlist: no model/checkpoint/optimizer payload.
    names=['run_config.json','partition.json','layout.json','communication.json','status.json','final_metrics.json','training.log']
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for name in names:
            p=run/name
            if p.is_file():z.write(p,name)
        for p in sorted((run/'metrics').glob('*.csv')):z.write(p,p.relative_to(run).as_posix())
        for p in sorted((run/'source').rglob('*.py')):z.write(p,p.relative_to(run).as_posix())
    print('UPLOAD:',dest,flush=True)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('train');q.add_argument('--run-dir',type=Path,required=True);q.add_argument('--selector',choices=('kl','random','all'),required=True);q.add_argument('--keep-ratio',choices=('1','0.75','0.5','0.25','0.1','0.05'),required=True)
    q.add_argument('--rounds',type=int,default=200);q.add_argument('--seed',type=int,default=0);q.add_argument('--data-root',type=Path,default=ROOT/'data');q.add_argument('--reference-json',type=Path)
    q.add_argument('--device',default='cuda');q.add_argument('--synthetic',action='store_true');q.add_argument('--deterministic',action='store_true');q.add_argument('--cpu-threads',type=int,default=1);q.add_argument('--resume',action='store_true')
    q.add_argument('--eval-every',type=int,default=10);q.add_argument('--eval-chunk',type=int,default=2000);q.add_argument('--mc-eval',type=int,default=8);q.add_argument('--mc-final',type=int,default=32);q.add_argument('--checkpoint-every',type=int,default=10);q.add_argument('--core-budget',type=int)
    q=sub.add_parser('verify');q.add_argument('--run-dir',type=Path,required=True);q.add_argument('--rounds',type=int);q.add_argument('--require-real',action='store_true')
    q=sub.add_parser('export');q.add_argument('--run-dir',type=Path,required=True)
    sub.add_parser('preflight')
    a=p.parse_args()
    if a.command=='train':train(a)
    elif a.command=='verify':print('PASS:',json.dumps(verify(a.run_dir,rounds=a.rounds,require_real=a.require_real),sort_keys=True))
    elif a.command=='export':export(a.run_dir)
    else:
        verify_base()
        for ratio in ('1','0.75','0.5','0.25','0.1','0.05'):
            m=keep_count(D,ratio);b=budget(D,100,m,BN_FLOATS)
            print(ratio,m,b['core_bytes'],200*b['core_bytes'])
        print('PASS: frozen P01 source/config and theoretical packet budgets')

if __name__=='__main__':main()
