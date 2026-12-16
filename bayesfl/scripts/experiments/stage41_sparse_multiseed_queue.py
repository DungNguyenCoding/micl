#!/usr/bin/env python3
"""Four-seed sparse PVI verification; 12 new R200 jobs and eight frozen references.
Derived from the validated Stage41 sparse v1 dispatcher. No smoke mode.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import json
import io
import math
import statistics
import tempfile
import os
from pathlib import Path, PurePosixPath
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

PLAN=ROOT/'scripts/configs/stage41/sparse_r200_multiseed_v1.json'
EXPECTED=[('S07_random_keep25_seed1', 'random', '0.25', 1), ('S08_kl_keep25_seed1', 'kl', '0.25', 1), ('S03_random_keep10_seed1', 'random', '0.1', 1), ('S04_kl_keep10_seed1', 'kl', '0.1', 1), ('S07_random_keep25_seed2', 'random', '0.25', 2), ('S08_kl_keep25_seed2', 'kl', '0.25', 2), ('S03_random_keep10_seed2', 'random', '0.1', 2), ('S04_kl_keep10_seed2', 'kl', '0.1', 2), ('S07_random_keep25_seed3', 'random', '0.25', 3), ('S08_kl_keep25_seed3', 'kl', '0.25', 3), ('S03_random_keep10_seed3', 'random', '0.1', 3), ('S04_kl_keep10_seed3', 'kl', '0.1', 3)]
LEDGERS=sparse.LEDGERS
require=sparse.require
read=sparse.read


def plan(smoke):
    p=read(PLAN)
    require(not smoke,'Multiseed verification has no smoke mode')
    require(p['schema']==1 and p['rounds']==p['sched_rounds']==200 and p['alpha']==0.1 and p['partition_seed']==0 and p['training_seeds']==[0,1,2,3], 'Plan settings changed')
    require(p['dense_references']==[f'P01_s{i}' for i in range(4)], 'Dense references changed')
    require([(j['name'],j['selector'],j['keep_ratio'],j['seed']) for j in p['jobs']]==EXPECTED,'Job list changed')
    refs=p['seed0_references']
    require(len(refs)==4 and {(j['selector'],j['keep_ratio'],j['seed']) for j in refs}=={(sel,ratio,0) for sel in ('random','kl') for ratio in ('0.25','0.1')}, 'Seed-0 reference roster changed')
    return p,p['jobs'],200


def paths(study):
    return tuple(ROOT/p/'stage41'/study for p in ('outputs','logs','reports'))


def command(job,run,rounds,data_root):
    per=budget(D,100,keep_count(D,job['keep_ratio']),BN_FLOATS)['core_bytes']
    return [sys.executable,'-u','-B','-m','bayesfl.stage41_sparse.runner','train',
        '--selector',job['selector'],'--keep-ratio',job['keep_ratio'],'--seed',str(job['seed']),'--rounds',str(rounds),
        '--data-root',str(data_root),'--run-dir',str(run),'--core-budget',str(rounds*per)]


def checked(run,job,rounds):
    return sparse.verify(run,rounds=rounds,selector=job['selector'],ratio=job['keep_ratio'],seed=job['seed'],require_real=True)


def trajectory_rows(run,name,selector,ratio,seed):
    ledger={int(row['round']):{k:int(row['cumulative_'+k]) for k in LEDGERS}
            for row in sparse.rows(run/'metrics/round_metrics.csv')}
    for row in sparse.rows(run/'metrics/global_metrics.csv'):
        rd=int(row['round'])
        yield dict(run=name,selector=selector,keep_ratio=ratio,seed=seed,**row,**(ledger[rd] if rd else {k:0 for k in LEDGERS}))


def diagnostics(run):
    rr=sparse.rows(run/'metrics/round_metrics.csv')
    ans={'mean_union_fraction':statistics.mean(float(r['selection_union_coordinates'])/D for r in rr)}
    if 'retained_kl_fraction' in rr[0]:
        ans['mean_retained_kl_fraction']=statistics.mean(float(r['retained_kl_fraction']) for r in rr)
    return ans


def reference_bytes(ref):
    path=(ROOT/ref['archive']).resolve()
    require(path.is_relative_to(ROOT.resolve()),'Reference archive is outside project')
    require(path.is_file(),'Missing seed-0 result archive; restore exact file: '+str(path))
    b=path.read_bytes()
    require(sparse.sha(b)==ref['sha256'],'Seed-0 archive hash mismatch: '+str(path))
    return b


def extract_reference(raw, dest):
    # Export contains only plain files. Explicit allowlist and size bound; no extractall.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist()
        require(sum(i.file_size for i in infos)<=64*1024*1024,'Unexpected reference export size')
        require(len({i.filename for i in infos})==len(infos),'Duplicate reference member')
        root_names={'run_config.json','partition.json','layout.json','communication.json','status.json','final_metrics.json','training.log'}
        for i in infos:
            n=PurePosixPath(i.filename)
            require(not n.is_absolute() and '..' not in n.parts and '\\' not in i.filename and not i.is_dir(),'Unsafe reference member')
            require(i.filename in root_names or (n.parts[0]=='metrics' and len(n.parts)==2 and n.suffix=='.csv') or (n.parts[0]=='source' and len(n.parts)==3 and n.parts[1] in ('stage41','stage41_sparse') and n.suffix=='.py'), 'Unexpected reference member: '+i.filename)
            p=dest.joinpath(*n.parts);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(i))


def load_references(p):
    results=[]; trajectories=[]
    for seed,name in enumerate(p['dense_references']):
        run=sparse.FROZEN/'runs'/name;cfg=read(run/'run_config.json');st=read(run/'status.json');f=read(run/'final_metrics.json')
        require(cfg['settings']['seed']==seed and st['status']=='COMPLETE' and st['completed_rounds']==200 and f['round']==200 and f['mc_samples']==32 and st['cumulative']['core_bytes']==43475894400,'Wrong frozen dense reference: '+name)
        rr=sparse.rows(run/'metrics/round_metrics.csv')
        results.append(dict(run='Dense_'+name,selector='all',keep_ratio='1',seed=seed,status='COMPLETE',origin='frozen_dense',**f,**st['cumulative'],sigma_median=float(rr[-1]['sigma_median'])))
        trajectories.extend(trajectory_rows(run,'Dense_'+name,'all','1',seed))
    for ref in p['seed0_references']:
        with tempfile.TemporaryDirectory(prefix='st41_seed0_') as d:
            run=Path(d);extract_reference(reference_bytes(ref),run)
            result=checked(run,ref,200);name=ref['name']
            results.append(dict(run=name,origin='verified_seed0_export',archive_sha256=ref['sha256'],**result,**diagnostics(run)))
            trajectories.extend(trajectory_rows(run,name,ref['selector'],ref['keep_ratio'],0))
    return results,trajectories


METRICS=('predictive_accuracy_pct','mean_accuracy_pct','predictive_nll','predictive_ece_pct','mean_nll','mean_ece_pct','sigma_median','mean_retained_kl_fraction','mean_union_fraction')


def grouped_statistics(complete):
    # Never invent missing runs or report a partial mean as a four-seed mean.
    by_key={}
    for row in complete:
        key=(row['selector'],row['keep_ratio'],int(row['seed']))
        require(key not in by_key,'Duplicate method/ratio/seed endpoint')
        by_key[key]=row
    groups=[]; comparisons=[];paired=[]
    for selector,ratio in [('all','1'),('random','0.25'),('kl','0.25'),('random','0.1'),('kl','0.1')]:
        vals=[by_key[(selector,ratio,i)] for i in range(4) if (selector,ratio,i) in by_key]
        if not vals:continue
        g=dict(selector=selector,keep_ratio=ratio,n_seeds=len(vals),seeds=';'.join(str(x['seed']) for x in vals),complete_four_seeds=len(vals)==4,core_bytes=vals[0]['core_bytes'])
        require(all(x['core_bytes']==g['core_bytes'] for x in vals),'Group core bytes differ')
        for metric in METRICS:
            if all(metric in x for x in vals):
                data=[float(x[metric]) for x in vals];require(all(math.isfinite(x) for x in data),'Nonfinite group metric')
                g[metric+'_mean']=statistics.mean(data)
                g[metric+'_sd']=statistics.stdev(data) if len(data)>1 else ''
        groups.append(g)
    for ratio in ('0.25','0.1'):
        for sel,base_sel,base_ratio in [('kl','random',ratio),('kl','all','1'),('random','all','1')]:
            kind=f'{sel}_keep{ratio}_minus_{base_sel}_keep{base_ratio}'
            local=[]
            for seed in range(4):
                a=by_key.get((sel,ratio,seed));b=by_key.get((base_sel,base_ratio,seed))
                if a is None or b is None:continue
                if base_sel=='random':require(a['core_bytes']==b['core_bytes'],'Pair budgets differ')
                x=dict(comparison=kind,keep_ratio=ratio,seed=seed,method_run=a['run'],reference_run=b['run'],method_core_bytes=a['core_bytes'],reference_core_bytes=b['core_bytes'],predictive_delta_pp=a['predictive_accuracy_pct']-b['predictive_accuracy_pct'],mean_delta_pp=a['mean_accuracy_pct']-b['mean_accuracy_pct'])
                local.append(x);paired.append(x)
            if local:
                g=dict(comparison=kind,keep_ratio=ratio,n_pairs=len(local),seeds=';'.join(str(x['seed']) for x in local),complete_four_seeds=len(local)==4)
                for metric in ('predictive_delta_pp','mean_delta_pp'):
                    values=[x[metric] for x in local];g[metric+'_mean']=statistics.mean(values);g[metric+'_sd']=statistics.stdev(values) if len(values)>1 else '';g[metric+'_positive_pairs']=sum(v>0 for v in values)
                comparisons.append(g)
    return groups,comparisons,paired


def summarize(out,logs,report,jobs,rounds,smoke):
    report.mkdir(parents=True,exist_ok=True)
    with (report/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p,_,_=plan(smoke)
        result_rows,trajectory=load_references(p)
        for job in jobs:
            name=job['name'];run=out/name;marker=logs/(name+'.status.json')
            marker_data=read(marker) if marker.exists() else {'status':'PENDING'}
            try:
                require(marker_data['status']=='COMPLETE','Job not yet verified and exported')
                export=Path(marker_data['export']);require(export.parent==report and export.is_file() and sparse.sha(export.read_bytes())==marker_data['export_sha256'],'Missing or changed export')
                result=checked(run,job,rounds)
                result_rows.append(dict(run=name,origin='new_sparse',archive_sha256=marker_data['export_sha256'],**result,**diagnostics(run)))
                trajectory.extend(trajectory_rows(run,name,job['selector'],job['keep_ratio'],job['seed']))
            except Exception as e:
                result_rows.append(dict(run=name,selector=job['selector'],keep_ratio=job['keep_ratio'],seed=job['seed'],status=marker_data['status'] if marker_data['status'] in ('PENDING','RUNNING','FAILED') else 'NOT_VERIFIED',error=str(e)))
        complete=[r for r in result_rows if r['status']=='COMPLETE']
        groups,comparisons,paired=grouped_statistics(complete)
        for name,records in [('summary.csv',result_rows),('trajectory.csv',trajectory),('group_summary.csv',groups),('comparison.csv',comparisons),('paired_results.csv',paired)]:
            if records:write_csv(report/name,records)
            else:(report/name).unlink(missing_ok=True)
        print('SUMMARY:',report/'summary.csv',flush=True)
        print('VERIFIED ENDPOINTS:',len(complete),'/20 (including 4 dense and 4 seed-0 sparse)',flush=True)
        for row in groups:print(row['selector'],row['keep_ratio'],'n=',row['n_seeds'],'MC32 mean=',row.get('predictive_accuracy_pct_mean'),flush=True)
        return len(complete)==len(jobs)+8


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
        try:
            all_verified=summarize(out,logs,report,jobs,rounds,a.smoke)
        except Exception as exc:
            atomic_json(report/'controller_status.json',dict(status='FAILED_OR_BLOCKED',stage='summary',error=str(exc),expected_jobs=len(jobs),outcomes=results))
            (logs/'controller.exit').write_text('1\n');raise
        ok=all_verified and all(r['status']=='COMPLETE' for r in results)
        atomic_json(report/'controller_status.json',dict(status='COMPLETE' if ok else 'FAILED_OR_BLOCKED',expected_jobs=len(jobs),outcomes=results))
        bundle=report/('PVI_FedKLS_R200_multiseed_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
        try:
            with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
                for n in ('summary.csv','group_summary.csv','comparison.csv','paired_results.csv','trajectory.csv','queue_manifest.json','controller_status.json'):
                    if (report/n).is_file():z.write(report/n,n)
                for r in results:
                    if r['status']=='COMPLETE':z.write(r['export'],Path(r['export']).name)
                # Preserve the exact old exports; no reruns or checkpoint data.
                for ref in p['seed0_references']:
                    z.writestr('references/seed0/'+Path(ref['archive']).name,reference_bytes(ref))
                for name in p['dense_references']:
                    run=sparse.FROZEN/'runs'/name
                    for leaf in ('run_config.json','status.json','final_metrics.json','layout.json','metrics/global_metrics.csv','metrics/round_metrics.csv','metrics/endpoint_metrics.csv'):
                        z.write(run/leaf,'references/dense/'+name+'/'+leaf)
                for leaf in ('manifest.json','partition.json'):
                    z.write(sparse.FROZEN/leaf,'references/dense/'+leaf)
                for path in sorted((sparse.FROZEN/'source').glob('*.py')):
                    z.write(path,'references/dense/source/'+path.name)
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
    refs,_=load_references(p)
    print('PASS: verified four dense and four exact seed-0 sparse references',flush=True)
    if a.summarize:
        mp=report/'queue_manifest.json';require(mp.is_file(),'No launched study')
        meta=read(mp);require(meta['smoke']==a.smoke and meta['plan']==p,'Use original study mode and plan')
        summarize(out,logs,report,jobs,rounds,a.smoke);return
    gpus=a.gpus.split(',');require(gpus and len(gpus)==len(set(gpus)) and all(g.isdigit() for g in gpus),'Invalid GPU list')
    for j in jobs:print(shlex.join(command(j,out/j['name'],rounds,a.data_root)))
    if not a.launch:
        if a.smoke:print('Smoke jobs first run R1, verify, then resume to R2. H200 is unchanged.')
        print('PREVIEW ONLY. 12 new runs; four dense and four sparse seed-0 references reused.');return
    raise SystemExit(launch(a,p,jobs,rounds,out,logs,report,gpus))

if __name__=='__main__':main()
