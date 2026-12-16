#!/usr/bin/env python3
"""Two-GPU dynamic queue for frozen P01 sparse inspection; preview by default.

Two-round smoke mode tests both selectors, process restart and real wire-byte
accounting. Full mode runs four independent seed-0 R200/H200 jobs, reusing the
frozen dense result. A failed job does not block other independent jobs.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
import zipfile

ROOT=Path(__file__).resolve().parents[2]
# Force this repository, not an older installed bayesfl.
sys.path.insert(0,str(ROOT/'src'))
from bayesfl.stage41_sparse import runner as sparse
from bayesfl.stage41_sparse.protocol import budget,keep_count
from bayesfl.stage41.model import D,BN_FLOATS
from bayesfl.stage41.runner import atomic_json,write_csv

PLAN=ROOT/'scripts/configs/stage41/sparse_r200_v1.json'
EXPECTED=[('S01_random_keep50','random','0.5'),('S02_kl_keep50','kl','0.5'),('S03_random_keep10','random','0.1'),('S04_kl_keep10','kl','0.1')]
LEDGERS=sparse.LEDGERS
require=sparse.require
read=sparse.read


def plan(smoke):
    p=read(PLAN)
    require(p['schema']==1 and p['dense_reference']=='P01_s0' and p['seed']==0 and p['rounds']==p['sched_rounds']==200,'Plan settings changed')
    require([(j['name'],j['selector'],j['keep_ratio']) for j in p['jobs']]==EXPECTED,'Job list changed')
    jobs=p['jobs'] if not smoke else [p['jobs'][1],p['jobs'][2]]
    return p,jobs,2 if smoke else 200


def paths(study):
    return tuple(ROOT/p/'stage41'/study for p in ('outputs','logs','reports'))


def command(job,run,rounds,data_root):
    per=budget(D,100,keep_count(D,job['keep_ratio']),BN_FLOATS)['core_bytes']
    return [sys.executable,'-u','-B','-m','bayesfl.stage41_sparse.runner','train',
        '--selector',job['selector'],'--keep-ratio',job['keep_ratio'],'--seed','0','--rounds',str(rounds),
        '--data-root',str(data_root),'--run-dir',str(run),'--core-budget',str(rounds*per)]


def checked(run,job,rounds):
    return sparse.verify(run,rounds=rounds,selector=job['selector'],ratio=job['keep_ratio'],seed=0,require_real=True)


def trajectory_rows(run,name):
    ledger={int(row['round']):{k:int(row['cumulative_'+k]) for k in LEDGERS}
            for row in sparse.rows(run/'metrics/round_metrics.csv')}
    for row in sparse.rows(run/'metrics/global_metrics.csv'):
        rd=int(row['round'])
        yield dict(run=name,**row,**(ledger[rd] if rd else {k:0 for k in LEDGERS}))


def summarize(out,logs,report,jobs,rounds,smoke):
    rows=[];trajectory=[];comparisons=[]
    base=sparse.FROZEN/'runs/P01_s0'
    if not smoke:
        f=read(base/'final_metrics.json');status=read(base/'status.json')
        rows.append(dict(run='Dense_P01_s0',selector='all',keep_ratio='1',seed=0,status='COMPLETE',origin='frozen_P01_s0',**f,**status['cumulative']))
        trajectory.extend(trajectory_rows(base,'Dense_P01_s0'))
    for job in jobs:
        name=job['name'];run=out/name;marker=logs/(name+'.status.json')
        marker_data=read(marker) if marker.exists() else {'status':'PENDING'}
        try:
            if marker_data['status']=='RUNNING':raise RuntimeError('Job currently running; not reading incomplete CSVs')
            result=checked(run,job,rounds)
            rows.append(dict(run=name,origin='new_sparse',**result))
            trajectory.extend(trajectory_rows(run,name))
        except Exception as e:
            rows.append(dict(run=name,selector=job['selector'],keep_ratio=job['keep_ratio'],seed=0,status=marker_data['status'] if marker_data['status'] in ('PENDING','RUNNING','FAILED') else 'NOT_VERIFIED',error=str(e)))
    complete={r['run']:r for r in rows if r['status']=='COMPLETE'}
    if not smoke:
        for random_name,kl_name in [('S01_random_keep50','S02_kl_keep50'),('S03_random_keep10','S04_kl_keep10')]:
            if random_name in complete and kl_name in complete:
                x,y=complete[kl_name],complete[random_name]
                require(x['core_bytes']==y['core_bytes'],'Selector budgets differ')
                comparisons.append(dict(comparison=kl_name+' minus '+random_name,keep_ratio=x['keep_ratio'],
                    predictive_delta_pp=x['predictive_accuracy_pct']-y['predictive_accuracy_pct'],mean_delta_pp=x['mean_accuracy_pct']-y['mean_accuracy_pct'],core_bytes=x['core_bytes']))
        for name,x in complete.items():
            if name=='Dense_P01_s0':continue
            b=complete['Dense_P01_s0'];comparisons.append(dict(comparison=name+' minus dense',keep_ratio=x['keep_ratio'],
                predictive_delta_pp=x['predictive_accuracy_pct']-b['predictive_accuracy_pct'],mean_delta_pp=x['mean_accuracy_pct']-b['mean_accuracy_pct'],core_bytes=x['core_bytes'],core_saving_fraction=1-x['core_bytes']/b['core_bytes']))
    report.mkdir(parents=True,exist_ok=True)
    write_csv(report/'summary.csv',rows)
    for name,records in [('trajectory.csv',trajectory),('comparison.csv',comparisons)]:
        if records:write_csv(report/name,records)
        else:(report/name).unlink(missing_ok=True)  # derived, avoid stale partial summaries
    print('SUMMARY:',report/'summary.csv',flush=True)
    for row in rows:print(row['run'],row['status'],row.get('predictive_accuracy_pct','-'),flush=True)
    return len(complete)==len(jobs)+(0 if smoke else 1)


def launch(a,p,jobs,rounds,out,logs,report,gpus):
    require(a.data_root.is_dir(),'CIFAR-10 data root is absent')
    require(not out.exists() or a.recover,'Existing study; choose new study or --recover')
    for d in (out,logs,report):d.mkdir(parents=True,exist_ok=True)
    with (logs/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=dict(study=a.study,smoke=a.smoke,plan=p,rounds=rounds,source_sha256=sparse.source_hashes(),
                  interpreter=sys.executable,data_root=str(a.data_root),gpus=gpus,job_names=[j['name'] for j in jobs],
                  queue_sha256=sparse.sha(Path(__file__).read_bytes()),plan_sha256=sparse.sha(PLAN.read_bytes()),
                  commands={j['name']:command(j,out/j['name'],rounds,a.data_root) for j in jobs},
                  failure_policy='continue independent jobs; no automatic changed-config retry')
        mp=report/'queue_manifest.json'
        if mp.exists():require(a.recover and read(mp)==meta,'Queue identity changed or missing --recover')
        else:atomic_json(mp,meta)
        (logs/'controller.pid').write_text(str(os.getpid())+'\n')
        atomic_json(report/'controller_status.json',dict(status='RUNNING',expected_jobs=len(jobs),outcomes=[]))
        (logs/'controller.exit').unlink(missing_ok=True)
        work=queue.Queue()
        for job in jobs:work.put(job)
        def worker(gpu):
            env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            while True:
                try:job=work.get_nowait()
                except queue.Empty:return
                name=job['name'];run=out/name;log=logs/(name+'.log');marker=logs/(name+'.status.json')
                old=read(marker) if marker.exists() else {}
                result=dict(name=name,gpu=gpu,status='RUNNING',stage='train',exit_code=None)
                atomic_json(marker,result)
                def execute(cmd):
                    with (logs/(name+'.command.txt')).open('a') as f:f.write(shlex.join(cmd)+'\n')
                    print('GPU',gpu,'START',name,shlex.join(cmd),flush=True)
                    with log.open('a') as f:
                        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                        (logs/(name+'.pid')).write_text(str(proc.pid)+'\n');rc=proc.wait()
                    result['exit_code']=rc;(logs/(name+'.exit')).write_text(str(rc)+'\n');require(rc==0,'Training failed')
                try:
                    completed=False
                    if run.exists():
                        require(a.recover,'Run directory already exists')
                        status=read(run/'status.json') if (run/'status.json').is_file() else {}
                        if status.get('status')=='COMPLETE':
                            done=status['completed_rounds']
                            require(done==rounds or (a.smoke and done==1),'Unexpected completed endpoint; preserve run')
                            checked(run,job,done)  # fail closed if a completed result is inconsistent
                            completed=done==rounds
                        if not completed:
                            require((run/'checkpoints/latest.pt').is_file(),'No resumable checkpoint; preserve failed run and choose new study')
                    if not completed:
                        if a.smoke and not run.exists():
                            execute(command(job,run,1,a.data_root));checked(run,job,1)
                        cmd=command(job,run,rounds,a.data_root)
                        if run.exists():cmd.append('--resume')
                        execute(cmd)
                    else:result['exit_code']=0
                    result['stage']='verify';result['metrics']=checked(run,job,rounds)
                    result['stage']='export'
                    # Existing verified completed export can be reused; failure in export never triggers retraining.
                    previous=Path(old['export']) if old.get('export') else None
                    if previous is not None and previous.is_file() and previous.parent==report and old.get('status')=='COMPLETE' and old.get('export_sha256')==sparse.sha(previous.read_bytes()):
                        dest=previous
                    else:
                        if log.is_file():shutil.copy2(log,run/'training.log')
                        cp=subprocess.run([sys.executable,'-B','-m','bayesfl.stage41_sparse.runner','export','--run-dir',str(run)],cwd=ROOT,env=env,capture_output=True,text=True)
                        (logs/(name+'.export.log')).write_text(cp.stdout+'\n'+cp.stderr);require(cp.returncode==0,'Export failed; use --recover')
                        matches=[Path(l.split('UPLOAD:',1)[1].strip()) for l in cp.stdout.splitlines() if l.startswith('UPLOAD:')]
                        require(len(matches)==1 and matches[0].parent==out,'Invalid export path')
                        dest=report/matches[0].name;require(not dest.exists(),'Export collision');shutil.move(str(matches[0]),dest)
                    result.update(status='COMPLETE',stage='done',export=str(dest),export_sha256=sparse.sha(dest.read_bytes()));print('GPU',gpu,'PASS',name,flush=True)
                except Exception as e:
                    result.update(status='FAILED',error=str(e),traceback=traceback.format_exc());print('GPU',gpu,'FAIL',name,result['stage'],str(e),flush=True)
                finally:
                    atomic_json(marker,result);work.task_done()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            for future in [pool.submit(worker,g) for g in gpus]:future.result()
        results=[read(logs/(j['name']+'.status.json')) for j in jobs]
        all_verified=summarize(out,logs,report,jobs,rounds,a.smoke)
        ok=all_verified and all(r['status']=='COMPLETE' for r in results)
        atomic_json(report/'controller_status.json',dict(status='COMPLETE' if ok else 'FAILED_OR_BLOCKED',expected_jobs=len(jobs),outcomes=results))
        bundle=report/(('PVI_FedKLS_smoke_' if a.smoke else 'PVI_FedKLS_R200_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
        try:
            with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
                for n in ('summary.csv','comparison.csv','trajectory.csv','queue_manifest.json','controller_status.json'):
                    if (report/n).is_file():z.write(report/n,n)
                for r in results:
                    if r['status']=='COMPLETE':z.write(r['export'],Path(r['export']).name)
                for path in logs.glob('*'):
                    if path.is_file() and path.suffix in ('.log','.json','.txt','.exit'):z.write(path,'logs/'+path.name)
        except Exception as exc:
            atomic_json(report/'controller_status.json',dict(status='FAILED_OR_BLOCKED',stage='bundle',error=str(exc),expected_jobs=len(jobs),outcomes=results))
            (logs/'controller.exit').write_text('1\n');raise
        (logs/'controller.exit').write_text('0\n' if ok else '1\n')
        print('UPLOAD:',bundle,flush=True);return 0 if ok else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--gpus',default='0,1');p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--smoke',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--summarize',action='store_true');p.add_argument('--recover',action='store_true');a=p.parse_args()
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}',a.study) is not None,'Unsafe study ID')
    require(not (a.launch and a.summarize) and (not a.recover or a.launch),'Choose launch/summarize; recover requires launch')
    a.data_root=a.data_root.resolve()
    sparse.verify_base()
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/analysis/stage41_benchmark.py'),'verify'],cwd=ROOT,check=True)
    p,jobs,rounds=plan(a.smoke);out,logs,report=paths(a.study)
    if a.summarize:
        mp=report/'queue_manifest.json';require(mp.is_file(),'No launched study')
        meta=read(mp);require(meta['smoke']==a.smoke and meta['plan']==p,'Use original study mode and plan')
        summarize(out,logs,report,jobs,rounds,a.smoke);return
    gpus=a.gpus.split(',');require(gpus and len(gpus)==len(set(gpus)) and all(g.isdigit() for g in gpus),'Invalid GPU list')
    for j in jobs:print(shlex.join(command(j,out/j['name'],rounds,a.data_root)))
    if not a.launch:
        if a.smoke:print('Smoke jobs first run R1, verify, then resume to R2. H200 is unchanged.')
        print('PREVIEW ONLY. Dense P01_s0 is reused for full-run comparison.');return
    raise SystemExit(launch(a,p,jobs,rounds,out,logs,report,gpus))

if __name__=='__main__':main()
