#!/usr/bin/env python3
"""Run a locked 2x2 PVI warm-start x local-epoch study and two pooled VI controls."""
from __future__ import annotations
import argparse
import copy
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / 'scripts/configs/pvifl_diag_v1'
REPORT_ROOT = ROOT / 'reports/pvifl_diag_v1'
LOG_ROOT = ROOT / 'logs/pvifl_diag_v1'
# Exact data partitions from the completed seed-0 R150 experiments.
EXPECTED = {
    'mnist': ('f083a94a732554c495b304d604222b3c68efc46237b56970f1c00f61f64f015a', 80202, 200),
    'cifar10': ('7d8ef83e1377142dbcd35dcfdc44c1be64820a514116f645802565bbcf52437f', 878538, 24990),
}
# Prioritize expensive jobs, while both GPUs can accept every job.
ARMS = (
    ('cavity_e10', 'cavity', 10, 'federated'),
    ('global_e10', 'global', 10, 'federated'),
    ('cavity_e5', 'cavity', 5, 'federated'),
    ('global_e5', 'global', 5, 'federated'),
    ('central_e5', 'global', 5, 'central_vi'),
)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temp.replace(path)


def table(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def number(value):
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f'Nonfinite metric: {value}')
    return val


def integer(value):
    val = number(value)
    if val != int(val):
        raise ValueError(f'Expected integer metric: {value}')
    return int(val)


def locked_base(dataset):
    raw = yaml.safe_load((CONFIG_ROOT/'reference'/f'{dataset}.yaml').read_text())
    original = ROOT/'scripts/configs/pvifl_full_v1'/f'{raw["run_name"]}.yaml'
    if original.exists() and yaml.safe_load(original.read_text()) != raw:
        raise ValueError(f'{original} differs from the actual R150 config; no silent changes allowed')
    return raw


def check_partition(cfg, dataset):
    from bayesfl.data.datasets import partition_stem
    from bayesfl.data.partition import _hash_partitions, load_partition
    folder = ROOT / cfg.output.outputs_dir / 'partitions'
    stem = partition_stem(cfg)
    npz, meta = folder/f'{stem}.npz', folder/f'{stem}.json'
    if not npz.is_file() or not meta.is_file():
        raise FileNotFoundError(f'Reference partition cache not found: {npz}; no new partition created')
    parts = load_partition(npz)
    md = json.loads(meta.read_text())
    sha, _, n = EXPECTED[dataset]
    if (_hash_partitions(parts) != sha or md['sha256'] != sha
            or len(parts) != 20 or sum(map(len, parts)) != n
            or int(md['total_samples_used']) != n or any(len(p)==0 for p in parts)):
        raise ValueError(f'Partition does not match completed R150 reference: {npz}')
    return sha


def build_plan(rounds, *, create=False, verify_partitions=True):
    from bayesfl.config import load_config
    if rounds < 2:
        raise ValueError('Use at least two rounds/blocks')
    directory = CONFIG_ROOT/f'r{rounds}'
    plan = []
    for dataset in ('cifar10','mnist'):
        base = locked_base(dataset)
        if verify_partitions:
            check_partition(load_config(CONFIG_ROOT/'reference'/f'{dataset}.yaml'),dataset)
        for arm, init, epochs, kind in ARMS:
            raw = copy.deepcopy(base)
            raw['run_name'] = f'pvifl_diag_v1_{dataset}_{arm}_r{rounds}_seed0'
            raw['training']['rounds'] = rounds
            raw['training']['local_epochs'] = epochs
            raw['pvifl']['local_init'] = init
            raw['pvifl']['diagnostics'] = True
            path = directory/f'{dataset}_{arm}.yaml'
            if path.exists():
                if yaml.safe_load(path.read_text()) != raw:
                    raise RuntimeError(f'Conflicting configuration: {path}')
            elif create:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(yaml.safe_dump(raw,sort_keys=False))
            else:
                raise FileNotFoundError(f'Run prepare first: {path}')
            cfg = load_config(path)
            if cfg.pvifl.local_init != init or not cfg.pvifl.diagnostics or cfg.training.local_epochs != epochs:
                raise ValueError(f'Unexpected resolved configuration: {path}')
            sha,d,n=EXPECTED[dataset]
            plan.append(dict(dataset=dataset,arm=arm,kind=kind,local_init=init,epochs=epochs,
                optimizer=cfg.pvifl.optimizer,lr=cfg.pvifl.lr,batch_size=cfg.training.batch_size,
                prior_std=cfg.pvifl.prior_std,damping=cfg.pvifl.damping,rounds=rounds,
                seed=cfg.runtime.seed,partition_sha256=sha,dimension=d,num_examples=n,
                run_name=raw['run_name'],config=str(path.relative_to(ROOT)),
                output_root=str((ROOT/cfg.output.outputs_dir).resolve()),
                expected_payload_per_round=(None if kind=='central_vi' else 8*d*20*(3 if init=='global' else 2))))
    return plan


def prepare(rounds):
    plan=build_plan(rounds,create=True)
    atomic_json(CONFIG_ROOT/f'r{rounds}'/'manifest.json',plan)
    write_table(CONFIG_ROOT/f'r{rounds}'/'manifest.csv',plan)
    for job in plan:
        print(f"PREPARED {job['dataset']:8s} {job['arm']:12s} {job['kind']:10s} E={job['epochs']} LR={job['lr']}")
    print(f'PASS: {len(plan)} validated configs, locked partition hashes, {rounds} rounds/blocks.')


def candidates(job):
    return sorted(Path(job['output_root']).glob(job['run_name']+'_*'))


def complete_log(job, run):
    # Use the actual per-run logger output. The queue stdout log also contains
    # Ray logs, but should never be required to identify a committed run.
    raw = yaml.safe_load((ROOT/job['config']).read_text())
    log = ROOT/raw['output']['logs_dir']/f'{run.name}.log'
    if not log.exists():
        raise FileNotFoundError(log)
    txt = log.read_text(errors='replace')
    marker = ('Central VI finished successfully:' if job['kind']=='central_vi'
              else 'Simulation finished successfully:')
    if marker not in txt:
        raise ValueError('Successful finish marker missing')
    if job['kind']=='federated' and not re.search(r'Stopped: reason=max_rounds completed_rounds='+str(job['rounds'])+r'\b',txt):
        raise ValueError('Completed-round marker missing')
    return log


def validate_run(job, run):
    complete_log(job,run)
    cfg = yaml.safe_load((run/'source_config.yaml').read_text())
    if cfg != yaml.safe_load((ROOT/job['config']).read_text()):
        raise ValueError('Run source_config does not match the locked candidate')
    md=json.loads((run/'partition_metadata.json').read_text())
    if md['sha256'] != job['partition_sha256'] or int(md['total_samples_used']) != job['num_examples']:
        raise ValueError('Run partition metadata mismatch')
    g=table(run/'metrics/global_metrics.csv')
    t=table(run/'metrics/round_train_metrics.csv')
    rounds=job['rounds']
    if [integer(r['round']) for r in g]!=list(range(rounds+1)):
        raise ValueError('Missing, duplicate, or out-of-order global rounds/blocks')
    if [integer(r['round']) for r in t]!=list(range(1,rounds+1)):
        raise ValueError('Missing, duplicate, or out-of-order train rounds/blocks')
    for r in g:
        for key in ('pvifl_mean_accuracy','accuracy','pvifl_mean_nll','nll','ece','pvifl_mean_ece'):
            number(r[key])
        for key in ('accuracy','pvifl_mean_accuracy'):
            if not 0 <= number(r[key]) <= 1:
                raise ValueError('Accuracy outside [0,1]')
    for r in t:
        for key in ('pvi_diag_probe_objective_before','pvi_diag_probe_objective_after',
                    'pvi_diag_probe_nll_mu_grad_l2_after','pvi_diag_probe_kl_mu_grad_l2_after'):
            number(r[key])
    if job['kind']=='federated':
        clients=table(run/'metrics/client_metrics.csv')
        roster={(integer(r['round']),integer(r['client_id'])) for r in clients}
        if len(clients)!=20*rounds or roster!={(rnd,k) for rnd in range(1,rounds+1) for k in range(20)}:
            raise ValueError('Client fit roster incomplete')
        for r in g[1:]:
            if integer(r['num_aggregated_clients'])!=20:
                raise ValueError('Expected 20 committed client updates')
            if integer(r['round_train_total_array_bytes'])!=job['expected_payload_per_round']:
                raise ValueError('Round array payload does not match actual protocol')
            if integer(r['cumulative_all_array_bytes'])!=integer(r['round'])*job['expected_payload_per_round']:
                raise ValueError('Cumulative array payload mismatch')
        for r in t:
            lo,hi=number(r['pvi_global_precision_min']),number(r['pvi_global_precision_max'])
            if not 0 < lo <= hi:
                raise ValueError('Improper global posterior')
            if not 0 <= number(r['pvi_diag_mean_update_alignment']) <= 1:
                raise ValueError('Invalid update-alignment ratio')
            number(r['pvi_diag_global_mean_step_rms'])
        pointer=json.loads((run/'resume/latest.json').read_text())
        state=json.loads((run/'resume'/pointer['state_file']).read_text())
        if integer(state['round_id'])!=rounds or not state.get('auxiliary_array_keys'):
            raise ValueError('Final factor checkpoint missing or stale')
    else:
        protocol=json.loads((run/'central_vi_protocol.json').read_text())
        if (protocol['communication_rounds'] or not protocol['prior_fixed']
                or protocol['partition_sha256']!=job['partition_sha256']):
            raise ValueError('Pooled VI protocol mismatch')
        if integer(t[-1]['cumulative_data_passes']) != rounds*5:
            raise ValueError('Pooled VI training-pass mismatch')
    return g,t


def inspect(job):
    matches=candidates(job)
    if not matches:
        return 'PENDING',None,None,''
    if len(matches)!=1:
        return 'AMBIGUOUS',None,None,'Multiple matching run directories; inspect and archive duplicates explicitly'
    try:
        g,t=validate_run(job,matches[0])
        return 'COMPLETE',matches[0],(g,t),''
    except Exception as exc:
        return 'INCOMPLETE',matches[0],None,f'{type(exc).__name__}: {exc}'


def summary(rounds,*,quiet=False):
    plan=build_plan(rounds,verify_partitions=False)
    rows=[]
    trajectory=[]
    for job in plan:
        status,path,data,error=inspect(job)
        row={**job,'status':status,'run_dir':str(path or ''),'error':error}
        if data is not None:
            g,t=data
            last=g[-1]; train=t[-1]
            acc=[100*number(r['pvifl_mean_accuracy']) for r in g]
            row.update({
                'mean_accuracy_pct':acc[-1], 'mc_accuracy_pct':100*number(last['accuracy']),
                'peak_mean_accuracy_pct':max(acc), 'peak_round_or_block':acc.index(max(acc)),
                'mean_last5_accuracy_pct':sum(acc[-5:])/len(acc[-5:]),
                'mean_nll':number(last['pvifl_mean_nll']),'mc_nll':number(last['nll']),
                'mean_ece':number(last['pvifl_mean_ece']),'mc_ece':number(last['ece']),
                'data_passes':rounds*job['epochs'],
            })
            for rnd in (0,2,10,20,30,50,78,100,150):
                if rnd<=rounds:
                    row[f'mean_accuracy_r{rnd}_pct']=acc[rnd]
            for k,v in train.items():
                if k.startswith('pvi_diag_') or k in ('pvi_global_precision_min','pvi_global_precision_max','pvi_posterior_std_mean','task_loss','train_accuracy'):
                    row[k]=number(v)
            if job['kind']=='federated':
                row['cumulative_array_bytes']=integer(last['cumulative_all_array_bytes'])
            for i,gr in enumerate(g):
                item={**{k:job[k] for k in ('dataset','arm','kind','local_init','epochs','optimizer','lr')},
                      'round_or_block':i,'data_passes':i*job['epochs'],
                      'mean_accuracy_pct':100*number(gr['pvifl_mean_accuracy']),
                      'mc_accuracy_pct':100*number(gr['accuracy']),
                      'mean_nll':number(gr['pvifl_mean_nll']),'mc_nll':number(gr['nll'])}
                if i:
                    item.update({k:v for k,v in t[i-1].items() if k.startswith('pvi_diag_')})
                trajectory.append(item)
        rows.append(row)
        if not quiet:
            print(f"{job['dataset']:8s} {job['arm']:12s} {status:11s} mean={row.get('mean_accuracy_pct','-')} MC={row.get('mc_accuracy_pct','-')} {error}")
    folder=REPORT_ROOT/f'r{rounds}'
    write_table(folder/'summary.csv',rows)
    if trajectory:
        write_table(folder/'trajectory.csv',trajectory)
    return rows


def export(rounds):
    rows=summary(rounds,quiet=True)
    folder=REPORT_ROOT/f'r{rounds}'
    dest=folder/f'PVIFL_learning_diagnostics_r{rounds}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for filename in ('summary.csv','trajectory.csv','controller_status.json'):
            p=folder/filename
            if p.exists():z.write(p,filename)
        for row in rows:
            prefix=f'{row["dataset"]}/{row["arm"]}'
            z.write(ROOT/row['config'],f'{prefix}/config.yaml')
            if not row['run_dir']:continue
            run=Path(row['run_dir'])
            for rel in ('metrics/global_metrics.csv','metrics/round_train_metrics.csv',
                'metrics/client_metrics.csv','partition_metadata.json','source_config.yaml',
                'resolved_config.yaml','environment.json','communication/protocol.json',
                'communication/layout_manifest.json','central_vi_protocol.json'):
                p=run/rel
                if p.exists():z.write(p,f'{prefix}/{rel}')
            raw=yaml.safe_load((ROOT/row['config']).read_text())
            p=ROOT/raw['output']['logs_dir']/f'{run.name}.log'
            if p.exists():z.write(p,f'{prefix}/simulation.log')
        for path in sorted((LOG_ROOT/f'r{rounds}').glob('*/*.log')):
            z.write(path,'queue_logs/'+str(path.relative_to(LOG_ROOT/f'r{rounds}')))
    print(f'UPLOAD THIS FILE: {dest}')
    return dest


def gpu_worker(gpu, work, logdir):
    results=[]
    while True:
        try:job=work.get_nowait()
        except queue.Empty:break
        env=os.environ.copy()
        env.pop('RAY_ADDRESS',None)
        env['CUDA_VISIBLE_DEVICES']=str(gpu)
        env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
        env['RAY_USAGE_STATS_ENABLED']='0'
        for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[name]='1'
        # The previous R150 launch failed due to Linux's 107-byte socket limit.
        # Use a short, unique directory per job, never a timestamp-heavy path.
        env['RAY_TMPDIR']=tempfile.mkdtemp(prefix=f'pv{gpu}.',dir='/tmp')
        logfile=logdir/f'{job["run_name"]}.log'
        cmd=[sys.executable,'-u','-B']
        if job['kind']=='central_vi':
            cmd+=['scripts/pvifl_central_vi_diag.py','--config',job['config'],'--partition-sha256',job['partition_sha256']]
        else:cmd+=['-m','bayesfl.main','--config',job['config']]
        print(f'GPU {gpu} START {job["run_name"]}',flush=True)
        rc=None;error=''
        try:
            with logfile.open('w') as f:
                rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
            status,run,_,validation_error=inspect(job)
            if rc!=0 or status!='COMPLETE':error=f'rc={rc}; {status}; {validation_error}'
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
        results.append({'job':job['run_name'],'gpu':gpu,'returncode':rc,'error':error,
                        'log':str(logfile),'ray_tmpdir':env['RAY_TMPDIR']})
        print(f'GPU {gpu} END {job["run_name"]} {"PASS" if not error else "FAIL " + error}',flush=True)
        # Keep Ray temp files for investigation; do not touch another job's files.
    return results


def run(rounds, logdir):
    plan=build_plan(rounds)
    folder=REPORT_ROOT/f'r{rounds}'
    folder.mkdir(parents=True,exist_ok=True)
    logdir.mkdir(parents=True,exist_ok=True)
    # One controller across all horizons in this repository. Do not run
    # unrelated simulations on the same physical GPUs simultaneously.
    with (REPORT_ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        work=queue.Queue();skipped=[];blocked=[]
        for job in plan:
            status,path,_,error=inspect(job)
            if status=='COMPLETE':skipped.append(job['run_name'])
            elif status=='PENDING':work.put(job)
            else:blocked.append({'job':job['run_name'],'run':str(path or ''),'error':error})
        if blocked:
            for x in blocked:print('BLOCKED',x,flush=True)
            print('Existing incomplete/ambiguous runs were preserved; archive them explicitly before retrying.',flush=True)
        print(f'Queue: {work.qsize()} pending, {len(skipped)} complete, {len(blocked)} blocked',flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(gpu_worker,0,work,logdir)
            b=pool.submit(gpu_worker,1,work,logdir)
            jobs=a.result()+b.result()
        rows=summary(rounds)
        success=all(r['status']=='COMPLETE' for r in rows) and not any(j['error'] for j in jobs)
        atomic_json(folder/'controller_status.json',{'success':success,'jobs':jobs,'skipped_complete':skipped,'blocked':blocked})
        export(rounds)
        return 0 if success else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','summary','export'])
    p.add_argument('--rounds',type=int,default=50)
    p.add_argument('--log-dir',type=Path)
    a=p.parse_args()
    os.chdir(ROOT)
    if a.command=='prepare':prepare(a.rounds)
    elif a.command=='summary':summary(a.rounds)
    elif a.command=='export':export(a.rounds)
    else:
        logdir=(a.log_dir or LOG_ROOT/f'r{a.rounds}'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
        raise SystemExit(run(a.rounds,logdir))

if __name__=='__main__':main()
