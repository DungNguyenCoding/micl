"""Actual subprocess scheduling with fake GPUs/OOM workers; not a CUDA test."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from fedspt.orchestration import queue
from fedspt.utils.io import read_json


def test_failure_isolation_dual_lane_retry_and_skip(tmp_path,tiny_config,monkeypatch):
    root=tmp_path
    fake=root/'fake_worker.py'
    fake.write_text('''import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);p.mkdir(parents=True,exist_ok=True)
name=sys.argv[2];attempt=int(sys.argv[3])
(p/'run_config.json').write_text('{}')
if name=='a' and attempt==1:
 (p/'status.json').write_text(json.dumps({'status':'FAILED','error_kind':'CUDA_OOM','last_durable_round':1}))
 sys.exit(42)
marker=p.parents[2]/'retry_started'
if name=='a' and attempt==2:marker.write_text('retried')
if name=='b':
 deadline=time.monotonic()+15
 while not marker.exists() and time.monotonic()<deadline:time.sleep(.01)
 time.sleep(.2)
(p/'status.json').write_text(json.dumps({'status':'COMPLETE','completed_rounds':2}))
''')
    jobs=[]
    for name in ('a','b','c'):
        jobs.append(dict(id=name,case=name,method='fedspt',seed=0,config=tiny_config,output=f'outputs/debug_faults/{name}/fedspt/seed_000',reference=None,dependencies=[]))
    manifest={'schema':'fedspt_study_manifest_v1','study':'debug_faults','jobs':jobs}
    observed=[dict(id='0',uuid='FAKE-0',free_mib=9000),dict(id='1',uuid='FAKE-1',free_mib=8000)]
    monkeypatch.setattr(queue,'query_gpus',lambda:observed)
    real_popen=subprocess.Popen;calls=[];attempts={}
    def spawn(cmd,**kwargs):
        name=cmd[cmd.index('--case')+1];attempts[name]=attempts.get(name,0)+1
        calls.append((name,kwargs['env']['CUDA_VISIBLE_DEVICES'],'--resume' in cmd))
        output=root/f'outputs/debug_faults/{name}/fedspt/seed_000'
        return real_popen([sys.executable,str(fake),str(output),name,str(attempts[name])],**kwargs)
    monkeypatch.setattr(queue.subprocess,'Popen',spawn)
    args=argparse.Namespace(root=root,resume=False,reset_retries=False,gpus='0,1',min_free_mib=4096,oom_retries=2,
                           retry_cooldown=.01,poll_seconds=.01,max_idle_seconds=3,cpu_threads=1,data_root='data')
    assert queue.launch(args,manifest)==0
    state=read_json(root/'logs/debug_faults/queue_state.json')
    assert all(x['status']=='COMPLETE' for x in state['jobs'].values())
    assert state['jobs']['a']['attempts']==2
    assert state['jobs']['a']['oom_failures']==1
    assert calls[0][1]!=calls[1][1]
    assert any(name=='a' and resume for name,gpu,resume in calls)
    log=(root/'logs/debug_faults/controller.log').read_text()
    assert log.index('START job=a', log.index('RETRY job=a')) < log.index('PASS job=b')
    # Missing fake numerical outputs cause export failure, not retraining.
    assert read_json(root/'logs/debug_faults/export_status.json')['status']=='FAILED'

    before=len(calls)
    args.resume=True
    real_run=subprocess.run
    def verify(cmd,**kwargs):
        if any(str(x).endswith('scripts/tools/verify.py') for x in cmd):
            return subprocess.CompletedProcess(cmd,0,stdout='PASS fake verifier')
        return real_run(cmd,**kwargs)
    monkeypatch.setattr(queue.subprocess,'run',verify)
    assert queue.launch(args,manifest)==0
    assert len(calls)==before  # completed jobs are skipped, not started again
