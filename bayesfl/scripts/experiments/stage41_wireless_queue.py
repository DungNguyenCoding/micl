#!/usr/bin/env python3
"""Read-only preview by default. Explicit launch uses one dynamic lane/GPU.

Smoke = initialization same-state probe + separate-process R1 -> R2 resume.
Pilot = four R20/H200 methods, seed 0, after smoke/probe pass.
Main support is guarded by reviewed readiness evidence; not auto-launched.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from bayesfl.stage41_wireless.runner import DEFAULT,load_config,read,verify,source_hashes,sha_file,check_main_readiness,preflight
from bayesfl.stage41_wireless.reports import digest
from bayesfl.stage41_wireless.train import METHODS
from bayesfl.stage41.runner import atomic_json


def name_ok(s):
    if not s or Path(s).name!=s or s in ('.','..'): raise ValueError('Use a single-component explicit study ID')
    return s


def make_jobs(a):
    base=[sys.executable,'-B','-u','-m','bayesfl.stage41_wireless.runner']
    common=['--config',str(a.config.resolve()),'--data-root',str(a.data_root.resolve()),'--cpu-threads','1']
    common += ['--device','cpu','--synthetic','--deterministic'] if a.synthetic else ['--device','cuda']
    jobs=[]
    if a.stage=='smoke':
        probe=Path('outputs/stage41')/a.study/'probe_init'
        jobs.append(dict(name='probe_init',kind='probe',output=probe.as_posix(),commands=[base+['probe','--output-dir',str(ROOT/probe)]+common]))
        run=Path('outputs/stage41')/a.study/'restart_smoke'
        cmd=base+['train','--run-dir',str(ROOT/run),'--method','JOINT-KL','--seed','0']+common
        jobs.append(dict(name='restart_smoke',kind='training',output=run.as_posix(),rounds=2,
                         commands=[cmd+['--rounds','1'],cmd+['--rounds','2','--resume']]))
    else:
        seeds=[0] if a.stage=='pilot' else [0,1,2,3]
        rounds=20 if a.stage=='pilot' else 200
        if a.synthetic: rounds=min(rounds,2)  # operational tests only, never main evidence
        for seed in seeds:
            for method in METHODS:
                label=f'{method}_s{seed}'
                reuse=a.stage=='main' and seed==0
                study=a.pilot_study if reuse else a.study
                if study is None: raise ValueError('Main seed-0 continuation requires --pilot-study')
                run=Path('outputs/stage41')/study/label
                cmd=base+['train','--run-dir',str(ROOT/run),'--method',method,'--seed',str(seed),'--rounds',str(rounds)]+common
                if reuse: cmd+=['--resume']
                if a.readiness_file: cmd+=['--readiness-file',str(a.readiness_file.resolve())]
                jobs.append(dict(name=label,kind='training',output=run.as_posix(),rounds=rounds,commands=[cmd],reuses_pilot=reuse))
    return jobs


def validate_dependencies(a,cfg):
    if a.stage=='pilot':
        if not a.smoke_study: raise RuntimeError('Pilot launch requires --smoke-study with completed probe/restart evidence')
        sm=read(ROOT/'outputs/stage41'/name_ok(a.smoke_study)/'study_manifest.json')
        if sm['config_sha256']!=digest(cfg) or sm['source_sha256']!=source_hashes(): raise RuntimeError('Smoke used different config/source')
        for job in sm['jobs']:
            run=ROOT/job['output']
            if job['kind']=='probe':
                st=read(run/'status.json');pc=read(run/'probe_config.json')
                if st.get('status')!='COMPLETE' or st.get('synthetic')!=a.synthetic or st.get('branches')!=6 or pc['provenance']['source_sha256']!=source_hashes(): raise RuntimeError('Same-state probe gate failed')
            else: verify(run,rounds=2,require_real=not a.synthetic)
        restart=read(ROOT/'logs/stage41'/a.smoke_study/'restart_smoke.restart.json')
        if restart.get('status')!='PASS' or restart.get('separate_process_resume') is not True: raise RuntimeError('Restart gate missing')
    if a.stage=='main':
        if a.synthetic: raise RuntimeError('Synthetic main studies are not supported')
        check_main_readiness(a.readiness_file,dict(source_sha256=source_hashes(),config_sha256=digest(cfg)))


def check_gpus(gpus,synthetic,allow_shared_gpu=False):
    if synthetic:
        if gpus!=['cpu']: raise ValueError('Synthetic queue uses --gpus cpu')
        return
    if any(not x.isdigit() for x in gpus) or len(set(gpus))!=len(gpus): raise ValueError('Use unique numeric GPU IDs')
    for gpu in gpus:
        r=subprocess.run(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        if r.stdout.strip():
            message=f'GPU {gpu} already has compute processes:\n{r.stdout}'
            if not allow_shared_gpu: raise RuntimeError(message)
            print('WARNING: shared GPU explicitly allowed. '+message,flush=True)


def launch(a,jobs,cfg):
    gpus=a.gpus.split(',');check_gpus(gpus,a.synthetic,a.allow_shared_gpu);validate_dependencies(a,cfg)
    root=ROOT/'outputs/stage41'/a.study;logs=ROOT/'logs/stage41'/a.study
    root.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    manifest=dict(schema='stage41_wireless_queue_v1',study=a.study,stage=a.stage,synthetic=a.synthetic,
                  config_sha256=digest(cfg),config=cfg,source_sha256=source_hashes(),jobs=jobs,
                  interpreter=sys.executable,smoke_study=a.smoke_study,pilot_study=a.pilot_study,
                  failure_policy='stop new dispatch after first failure; running jobs finish; export failures separate')
    with (logs/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=root/'study_manifest.json'
        if dest.exists():
            if not a.resume or read(dest)!=manifest: raise RuntimeError('Study exists: exact --resume required, never overwrite')
        elif a.resume:
            raise RuntimeError('No study manifest to resume')
        else: atomic_json(dest,manifest)
        (logs/'controller.pid').write_text(str(os.getpid())+'\n')
        atomic_json(logs/'controller_status.json',dict(status='RUNNING',stage=a.stage))
        q=queue.Queue()
        for j in jobs: q.put(j)
        stop=threading.Event();outcomes={};guard=threading.Lock()
        def worker(gpu):
            while not stop.is_set():
                try: job=q.get_nowait()
                except queue.Empty: break
                name=job['name'];out=ROOT/job['output'];log=logs/(name+'.log')
                try:
                    if source_hashes()!=manifest['source_sha256']: raise RuntimeError('Source changed during queue')
                    if a.resume and (out/'status.json').exists() and read(out/'status.json').get('status')=='COMPLETE':
                        if job['kind']=='probe':
                            if read(out/'probe_config.json')['provenance']['source_sha256']!=source_hashes(): raise RuntimeError('Probe source changed')
                            commands=[]
                        else:
                            done=int(read(out/'status.json').get('completed_rounds',-1))
                            commands=[] if done==job['rounds'] else [list(c) for c in job['commands']]
                            if not commands: verify(out,rounds=job['rounds'],require_real=not a.synthetic)
                    else: commands=[list(c) for c in job['commands']]
                    if a.resume and job['kind']=='probe' and commands and out.exists():
                        raise RuntimeError('Failed probe output exists. Preserve it and use a fresh smoke study; probe is not a resumable trajectory')
                    if a.resume and job['kind']=='training' and (out/'checkpoints/latest.pt').exists() and commands:
                        # For interrupted smoke, continue straight to R2 using the authoritative checkpoint.
                        commands=[commands[-1]]
                        if '--resume' not in commands[0]: commands[0].append('--resume')
                    environment=os.environ.copy();environment['PYTHONPATH']=str(ROOT/'src')
                    environment['PYTHONUNBUFFERED']='1';environment['OMP_NUM_THREADS']='1'
                    if gpu!='cpu': environment['CUDA_VISIBLE_DEVICES']=gpu
                    for index,cmd in enumerate(commands):
                        print('START',name,'GPU',gpu,shlex.join(cmd),flush=True)
                        with log.open('ab') as f:
                            f.write(('\nCOMMAND '+shlex.join(cmd)+'\n').encode());f.flush()
                            proc=subprocess.Popen(cmd,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                            (logs/(name+'.pid')).write_text(str(proc.pid)+'\n')
                            code=proc.wait()
                        (logs/(name+'.exitcode')).write_text(str(code)+'\n')
                        if code: raise RuntimeError(f'Training/probe process exited {code}; see {log}')
                        if name=='restart_smoke' and '--resume' not in cmd:
                            atomic_json(logs/(name+'.r1.json'),dict(checkpoint_sha256=sha_file(out/'checkpoints/latest.pt'),separate_process_id=proc.pid))
                    if job['kind']=='training':
                        verified=verify(out,rounds=job['rounds'],require_real=not a.synthetic)
                        atomic_json(logs/(name+'.verification.json'),verified)
                        if name=='restart_smoke':
                            # Require actual R1 record even when recovering queue dispatch.
                            prior=read(logs/(name+'.r1.json'))
                            atomic_json(logs/(name+'.restart.json'),dict(status='PASS',separate_process_resume=True,
                                        initial_checkpoint=prior,final_checkpoint_sha256=sha_file(out/'checkpoints/latest.pt'),verified=verified))
                    else:
                        st=read(out/'status.json')
                        if st.get('status')!='COMPLETE' or st.get('branches')!=6: raise RuntimeError('Probe not complete')
                    with guard: outcomes[name]='PASS'
                    print('PASS',name,flush=True)
                except BaseException as exc:
                    with guard: outcomes[name]='FAILED: '+str(exc)
                    atomic_json(logs/(name+'.failure.json'),dict(error=str(exc),kind=job['kind']))
                    print('FAILED',name,str(exc),flush=True);stop.set()
                finally: q.task_done()
        threads=[threading.Thread(target=worker,args=(gpu,)) for gpu in gpus]
        for t in threads: t.start()
        for t in threads: t.join()
        passed=len(outcomes)==len(jobs) and all(v=='PASS' for v in outcomes.values())
        atomic_json(logs/'controller_status.json',dict(status='COMPLETE' if passed else 'FAILED_OR_STOPPED',outcomes=outcomes,
                         undispatched=[j['name'] for j in jobs if j['name'] not in outcomes]))
        # Export a completed subset on failure; export failure never retrains jobs.
        cmd=[sys.executable,'-B',str(ROOT/'scripts/analysis/stage41_wireless_study.py'),'summarize','--study',a.study,'--export']
        export_code=subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL).returncode
        atomic_json(logs/'export_status.json',dict(exit_code=export_code,status='COMPLETE' if export_code==0 else 'FAILED'))
        if not passed: return 1
        return 0 if export_code==0 else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',required=True);p.add_argument('--stage',choices=('smoke','pilot','main'),default='smoke')
    p.add_argument('--config',type=Path,default=DEFAULT);p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--gpus',default='0');p.add_argument('--synthetic',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-shared-gpu',action='store_true',help='Allow existing GPU compute processes; warn instead of refusing')
    p.add_argument('--smoke-study');p.add_argument('--pilot-study');p.add_argument('--readiness-file',type=Path)
    a=p.parse_args();name_ok(a.study);cfg=load_config(a.config)
    if a.smoke_study: name_ok(a.smoke_study)
    if a.pilot_study: name_ok(a.pilot_study)
    jobs=make_jobs(a)
    if not a.launch:
        print('READ-ONLY PREVIEW. No output folders, GPU allocation or training created.')
        print('Study',a.study,'stage',a.stage,'jobs',len(jobs),'H200; learner P01 unchanged; config',digest(cfg))
        for job in jobs:
            for cmd in job['commands']: print(job['name'],shlex.join(cmd))
        print('Launch gates: smoke -> verified probe and R1/R2 restart -> pilot -> explicit reviewed main readiness.')
        return 0
    preflight(a.config)
    return launch(a,jobs,cfg)

if __name__=='__main__': sys.exit(main())
