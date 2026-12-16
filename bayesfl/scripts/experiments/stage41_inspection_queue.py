#!/usr/bin/env python3
"""Fixed three-run R200 inspection. Preview is default; --launch is explicit."""
import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import traceback
import zipfile
from datetime import datetime
from bayesfl.stage41_inspection.runner import CASES,BUDGET,KEYS,hashes,verify_base
from bayesfl.stage41_inspection.data import partition,FROZEN
from bayesfl.stage41.runner import atomic_json,write_csv
from bayesfl.stage41.model import D
ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'scripts/configs/stage41/inspection_r200.json'


def read(p):return json.loads(p.read_text())
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def check(condition,message):
    if not condition:raise RuntimeError(message)


def verify_run(run,case):
    method,alpha=CASES[case];pvi=method=='pvi_vi'
    c=read(run/'run_config.json');s=read(run/'status.json');f=read(run/'final_metrics.json');p=read(run/'partition.json');l=read(run/'layout.json')
    parts,d=partition(alpha);expected=d['expected_steps_per_round']
    ref=read(FROZEN/'partition.json'); orig=ref['manifest']['subset_orig_index']
    check(c['case']==case and c['method']==method and c['alpha']==alpha and c['seed']==0,'Wrong case')
    check(c['data_kind']=='cifar10' and c['device_type']=='cuda' and not c['deterministic'],'Not reference real-data CUDA run')
    check(c['data_sha256']==ref['subset_sha256'] and c['test_sha256']==ref['test_sha256'],'Data hash mismatch')
    check(c['partition_sha256']==p['partition_sha256']==d['partition_sha256'],'Partition hash mismatch')
    check(p['manifest']['clients']==parts and p['manifest']['clients_orig']==[[orig[i] for i in ids] for ids in parts] and p['manifest']['subset_orig_index']==orig,'Partition assignments mismatch')
    check(l['client_sizes']==d['client_sizes'] and l['expected_steps_per_round']==expected and l['parameters']==read(FROZEN/'runs/P01_s0/layout.json')['parameters'],'Layout mismatch')
    check(c['source_sha256']==hashes(),'Sources changed since run')
    shared=read(FROZEN/'runs/P01_s0/run_config.json')['settings'];shared['method']=method
    check(c['settings']==shared,'Shared P01 settings mismatch')
    check(c['fola'] is None if pvi else c['fola']=={'mode':'paper_reference','prior_lambda':.01,'initial_precision':0.,'aggregation_epsilon':1e-5,'paper_mean_only_eval':True,'grad_clip_norm':None},'FOLA profile mismatch')
    check(s['status']=='COMPLETE' and s['completed_rounds']==s['requested_rounds']==f['round']==200 and not s['synthetic'],'Incomplete R200 run')
    check(s['cumulative']['core_bytes']==BUDGET,'Core budget mismatch')
    for k in ('mean_accuracy_pct','predictive_accuracy_pct','mean_nll','predictive_nll','mean_ece_pct','predictive_ece_pct'):
        check(math.isfinite(float(f[k])),'Nonfinite endpoint: '+k)
    check(f['mc_samples']==(32 if pvi else 0),'Wrong evaluation mode')
    rr=csvrows(run/'metrics/round_metrics.csv');cc=csvrows(run/'metrics/client_metrics.csv')
    check([int(x['round']) for x in rr]==list(range(1,201)),'Wrong round history')
    check(len(cc)==20000,'Wrong client fit count')
    keys=set()
    for row in cc:
        r,k=int(row['round']),int(row['client_id']);key=(r,k)
        check(1<=r<=200 and 0<=k<100 and key not in keys,'Invalid client record');keys.add(key)
        n=len(parts[k]);steps=2*(n//32+int(n%32>1));seen=2*(n-int(n%32==1))
        check((int(row['n']),int(row['steps']),int(row['seen']))==(n,steps,seen),'Client work mismatch')
        if pvi:check(int(row['adam_step_before'])==(r-1)*steps and int(row['adam_step_after'])==r*steps,'Adam persistence mismatch')
    totals={k:0 for k in KEYS}
    for row in rr:
        check(int(row['local_steps'])==expected and int(row['examples_seen'])==d['expected_seen_per_round'] and int(row['uplink_messages'])==100 and int(row['downlink_messages'])==1,'Round work mismatch')
        check(int(row['core_bytes'])==217379472 and int(row['array_bytes'])==218491280,'Payload mismatch')
        for k in KEYS:
            totals[k]+=int(row[k]);check(totals[k]==int(row['cumulative_'+k]),'Cumulative history mismatch')
    check(totals==s['cumulative'],'Final ledger mismatch')
    return {**f,**totals,'method':method,'alpha':alpha,'seed':0,'partition_sha256':d['partition_sha256'],'steps_per_round':expected,'run':case,'status':'COMPLETE','origin':'new_inspection'}


def summarize(output,report):
    # Reuse exact frozen result, never retrain it.
    base=FROZEN/'runs/P01_s0';f=read(base/'final_metrics.json');s=read(base/'status.json')
    rows=[{**f,**s['cumulative'],'method':'pvi_vi','alpha':.1,'seed':0,'partition_sha256':read(base/'run_config.json')['partition_sha256'],'steps_per_round':704,'run':'PVI_a01','status':'COMPLETE','origin':'frozen_P01_s0'}]
    trajectories=[dict(run='PVI_a01',**r) for r in csvrows(base/'metrics/global_metrics.csv')]
    for name,(method,alpha) in CASES.items():
        run=output/name
        try:
            result=verify_run(run,name);rows.append(result)
            trajectories.extend(dict(run=name,**r) for r in csvrows(run/'metrics/global_metrics.csv'))
        except Exception as e:
            rows.append(dict(run=name,method=method,alpha=alpha,seed=0,status='NOT_VERIFIED',error=str(e)))
    report.mkdir(parents=True,exist_ok=True)
    write_csv(report/'summary.csv',rows);write_csv(report/'trajectory.csv',trajectories)
    complete={r['run']:r for r in rows if r['status']=='COMPLETE'}
    comparisons=[]
    for a,b,label in [('PVI_a01','FOLA_a01','PVI-FOLA at alpha=.1'),('PVI_a001','FOLA_a001','PVI-FOLA at repaired alpha=.01'),('PVI_a001','PVI_a01','PVI alpha=.01 minus .1'),('FOLA_a001','FOLA_a01','FOLA alpha=.01 minus .1')]:
        if a in complete and b in complete:
            x,y=complete[a],complete[b];comparisons.append(dict(comparison=label,mean_network_delta_pp=x['mean_accuracy_pct']-y['mean_accuracy_pct'],predictive_delta_pp=x['predictive_accuracy_pct']-y['predictive_accuracy_pct']))
    if comparisons:write_csv(report/'comparison.csv',comparisons)
    print('SUMMARY:',report/'summary.csv',flush=True)
    for r in rows:print(r['run'],r['status'],r.get('mean_accuracy_pct','-'),r.get('predictive_accuracy_pct','-'),flush=True)
    return len(complete)==4


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--gpus',default='0,1');p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--launch',action='store_true');p.add_argument('--summarize',action='store_true');p.add_argument('--recover',action='store_true',help='Reuse verified complete jobs or resume exact checkpoint; failed export does not retrain');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}',a.study):raise ValueError('Unsafe study ID')
    if a.launch and a.summarize:raise ValueError('Choose launch or summarize')
    verify_base()
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/analysis/stage41_benchmark.py'),'verify'],cwd=ROOT,check=True)
    out=ROOT/'outputs/stage41'/a.study;logs=ROOT/'logs/stage41'/a.study;report=ROOT/'reports/stage41'/a.study
    if a.summarize:
        summarize(out,report);return
    jobs=read(PLAN)['jobs'];check(set(jobs)==set(CASES) and len(jobs)==3,'Plan modified')
    gpus=a.gpus.split(',');check(len(gpus)==len(set(gpus)) and all(g.isdigit() for g in gpus),'Invalid GPU IDs')
    def cmd(name):return [sys.executable,'-u','-B','-m','bayesfl.stage41_inspection.runner','train','--case',name,'--rounds','200','--data-root',str(a.data_root.resolve()),'--run-dir',str(out/name)]
    for name in jobs:print(shlex.join(cmd(name)))
    if not a.launch:print('PREVIEW ONLY. PVI_a01 reused from frozen P01_s0.');return
    check(a.data_root.is_dir(),'Data root absent');check(not out.exists() or a.recover,'Existing study; use --recover or a new ID')
    for d in (out,logs,report):d.mkdir(parents=True,exist_ok=True)
    with (logs/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=dict(study=a.study,plan=read(PLAN),source_sha256=hashes(),data_root=str(a.data_root.resolve()),interpreter=sys.executable,gpus=gpus,commands={name:cmd(name) for name in jobs},failure_policy='continue independent jobs')
        mp=report/'queue_manifest.json'
        if mp.exists():check(read(mp)==meta,'Queue identity changed')
        else:atomic_json(mp,meta)
        (logs/'controller.pid').write_text(str(os.getpid())+'\n')
        work=queue.Queue();[work.put(n) for n in jobs]
        def worker(gpu):
            env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            while True:
                try:name=work.get_nowait()
                except queue.Empty:return
                run=out/name;log=logs/(name+'.log');status=logs/(name+'.status.json')
                result=dict(name=name,gpu=gpu,status='RUNNING',stage='train',exit_code=None);atomic_json(status,result)
                try:
                    command=cmd(name);complete=False
                    if run.exists():
                        check(a.recover,'Existing run')
                        try:verify_run(run,name);complete=True
                        except Exception:
                            check((run/'checkpoints/latest.pt').is_file(),'No resumable checkpoint; preserve failed run and use new study')
                            command.append('--resume')
                    (logs/(name+'.command.txt')).write_text(shlex.join(command)+'\n')
                    if not complete:
                        print('GPU',gpu,'START',name,flush=True)
                        with log.open('a' if a.recover else 'x') as f:
                            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                            (logs/(name+'.pid')).write_text(str(process.pid)+'\n');result['exit_code']=process.wait()
                        (logs/(name+'.exit')).write_text(str(result['exit_code'])+'\n');check(result['exit_code']==0,'Training failed')
                    else:result['exit_code']=0
                    result['stage']='verify';result['metrics']=verify_run(run,name)
                    result['stage']='export'
                    if log.is_file():shutil.copy2(log,run/'training.log')
                    cp=subprocess.run([sys.executable,'-B','-m','bayesfl.stage41_inspection.runner','export','--run-dir',str(run)],cwd=ROOT,env=env,capture_output=True,text=True)
                    (logs/(name+'.export.log')).write_text(cp.stdout+'\n'+cp.stderr);check(cp.returncode==0,'Export failed; use --recover')
                    matches=[Path(l.split('UPLOAD:',1)[1].strip()) for l in cp.stdout.splitlines() if l.startswith('UPLOAD:')];check(len(matches)==1 and matches[0].parent==out,'Invalid export path')
                    dest=report/matches[0].name;check(not dest.exists(),'Export already exists');shutil.move(str(matches[0]),dest)
                    result.update(status='COMPLETE',stage='done',export=str(dest));print('GPU',gpu,'PASS',name,flush=True)
                except Exception as e:
                    result.update(status='FAILED',error=str(e),traceback=traceback.format_exc());print('GPU',gpu,'FAIL',name,result['stage'],str(e),flush=True)
                finally:atomic_json(status,result)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            for f in [pool.submit(worker,g) for g in gpus]:f.result()
        results=[read(logs/(n+'.status.json')) for n in jobs]
        all_verified=summarize(out,report);ok=all_verified and all(r['status']=='COMPLETE' for r in results)
        atomic_json(report/'controller_status.json',dict(status='COMPLETE' if ok else 'FAILED_OR_BLOCKED',expected_jobs=3,outcomes=results))
        (logs/'controller.exit').write_text('0\n' if ok else '1\n')
        # Portable study metadata and result archives in a single upload.
        bundle=report/('R200_inspection_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
        with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
            for n in ('summary.csv','comparison.csv','trajectory.csv','queue_manifest.json','controller_status.json'):
                if (report/n).is_file():z.write(report/n,n)
            for r in results:
                if r['status']=='COMPLETE':z.write(r['export'],Path(r['export']).name)
            for p in logs.glob('*'):
                if p.is_file() and p.suffix in ('.log','.json','.txt','.exit'):z.write(p,'logs/'+p.name)
        print('UPLOAD:',bundle,flush=True);raise SystemExit(0 if ok else 1)
if __name__=='__main__':main()
