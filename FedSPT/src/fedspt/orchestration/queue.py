"""Dynamic VRAM-aware queue. Sharing allowed; failures isolated; OOM retries bounded.

No numerical source file is changed by launching/resuming. GPU availability is
rechecked before every dispatch; a previously busy second GPU joins automatically.
"""
from __future__ import annotations
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from .study import load_study
from .resources import query_gpus,parse_gpu_ids,eligible_gpus,retry_decision
from ..utils.io import atomic_json,read_json,exclusive_lock,utc_now,within,validate_name


def launch(args,manifest):
    root=args.root.resolve();study=manifest["study"]
    logroot=root/"logs"/study;output=root/"outputs"/study
    logroot.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    # Acquire this BEFORE rewriting controller status/PID. A rejected duplicate
    # cannot corrupt the live controller's files.
    with exclusive_lock(logroot/"controller.lock") as controller_lock:
        existing=output/"study_manifest.json"
        if existing.exists():
            if not args.resume: raise ValueError("Study exists; use --resume")
            if read_json(existing)!=manifest: raise ValueError("Frozen study manifest changed")
        atomic_json(existing,manifest)
        (logroot/"controller.pid").write_text(str(os.getpid())+"\n")
        statepath=logroot/"queue_state.json"
        saved=read_json(statepath) if statepath.exists() else {}
        states=saved.get("jobs",{})
        jobs=manifest["jobs"];byid={j["id"]:j for j in jobs}
        for job in jobs:
            info=states.setdefault(job["id"],{"status":"PENDING","attempts":0,"oom_failures":0})
            statusfile=within(root,job["output"])/"status.json"
            status=read_json(statusfile) if statusfile.exists() else {}
            if status.get("status")=="COMPLETE" and status.get("completed_rounds",0)>=job["config"]["training"]["rounds"]:
                # Full verifier runs in a child process, never loads CUDA here.
                cmd=[sys.executable,"-B",str(root/"scripts/tools/verify.py"),"--root",str(root),"--run",job["output"]]
                result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                if result.returncode==0: info["status"]="COMPLETE"
                else:
                    info.update(status="FAILED_VERIFICATION",error=result.stdout[-4000:])
            else:
                if args.reset_retries: info["oom_failures"]=0
                info["status"]="PENDING" if info.get("oom_failures",0)<=args.oom_retries else "OOM_RETRIES_EXHAUSTED"
            configpath=output/"configs"/(job["id"]+".json")
            if not configpath.exists(): atomic_json(configpath,job["config"])
        cpu=args.gpus=="cpu"
        observed=[] if cpu else query_gpus()
        assigned=["cpu"] if cpu else parse_gpu_ids(args.gpus,observed)
        stop=[False];old_handlers={};active={};cooldown={};last_wait=0.;idle_since=None
        with (logroot/"controller.log").open("a",buffering=1) as controller_log:
            def log(msg):
                line=f"{utc_now()} {msg}"
                controller_log.write(line+"\n");print(line,flush=True)
            def persist(status="RUNNING"):
                body={"status":status,"pid":os.getpid(),"updated_at":utc_now(),"assigned_gpus":assigned,"jobs":states,
                      "active":{gpu:{"job":item["job"]["id"],"pid":item["process"].pid} for gpu,item in active.items()}}
                atomic_json(statepath,body)
                atomic_json(logroot/"controller_status.json",{"status":status,"completed":sum(x["status"]=="COMPLETE" for x in states.values()),
                            "total":len(jobs),"active":body["active"],"updated_at":body["updated_at"]})
            def handle_stop(sig,frame):
                stop[0]=True;log("STOP_REQUESTED: no new dispatch; asking owned workers to checkpoint")
                for item in active.values():
                    if item["process"].poll() is None: item["process"].send_signal(signal.SIGTERM)
            for sig in (signal.SIGINT,signal.SIGTERM): old_handlers[sig]=signal.signal(sig,handle_stop)
            log(f"QUEUE_START study={study} jobs={len(jobs)} gpus={','.join(assigned)} shared=True min_free_mib={args.min_free_mib}")
            try:
                while True:
                    now=time.monotonic()
                    for gpu,item in list(active.items()):
                        code=item["process"].poll()
                        if code is None: continue
                        item["stdout"].close();item["gpu_lock"].close()
                        job=item["job"];info=states[job["id"]]
                        statusfile=within(root,job["output"])/"status.json"
                        status=read_json(statusfile) if statusfile.exists() else {}
                        info["last_exit_code"]=code
                        if code==0 and status.get("status")=="COMPLETE":
                            info["status"]="COMPLETE";log(f"PASS job={job['id']} gpu={gpu}")
                        else:
                            if code==42 or status.get("error_kind")=="CUDA_OOM": info["oom_failures"]+=1
                            decision=retry_decision(code,status,info["oom_failures"],args.oom_retries)
                            info["status"]="PENDING" if decision=="RETRY" else decision
                            info["retry_after"]=time.time()+args.retry_cooldown
                            cooldown[gpu]=now+args.retry_cooldown if decision=="RETRY" else now
                            log(f"{decision} job={job['id']} gpu={gpu} exit={code} durable_round={status.get('last_durable_round',0)}")
                        exitpath=logroot/"attempts"/f"{job['id']}__attempt_{info['attempts']:03d}.exitcode"
                        exitpath.write_text(str(code)+"\n")
                        del active[gpu]
                    for job in jobs:
                        info=states[job["id"]]
                        if info["status"]=="PENDING" and any(states[d]["status"] in ("FAILED","FAILED_VERIFICATION","OOM_RETRIES_EXHAUSTED","BLOCKED") for d in job["dependencies"]):
                            info["status"]="BLOCKED";log(f"BLOCKED job={job['id']} prerequisite failed")
                    if not stop[0]:
                        try:
                            observed=[{"id":"cpu","uuid":"cpu","free_mib":10**12}] if cpu else query_gpus()
                        except (OSError,subprocess.SubprocessError,ValueError) as exc:
                            observed=[]
                            if now-last_wait>=30:
                                log(f"GPU_QUERY_RETRY {exc!r}");last_wait=now
                        available=eligible_gpus(observed,assigned,active,cooldown,now,args.min_free_mib)
                        ready=[j for j in jobs if states[j["id"]]["status"]=="PENDING"
                               and states[j["id"]].get("retry_after",0)<=time.time()
                               and all(states[d]["status"]=="COMPLETE" for d in j["dependencies"])]
                        # New work is independent of recoverable failures. Retried
                        # jobs remain eligible and can migrate to another GPU.
                        for gpu in available:
                            if not ready: break
                            import fcntl
                            lockpath=root/".runtime"/("gpu_"+gpu["id"]+".lock")
                            lockpath.parent.mkdir(exist_ok=True)
                            lane=lockpath.open("a+")
                            try: fcntl.flock(lane,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError:
                                lane.close();continue
                            job=ready.pop(0);info=states[job["id"]];info["attempts"]+=1
                            configpath=output/"configs"/(job["id"]+".json")
                            cmd=[sys.executable,"-B","-u",str(root/"scripts/experiments/run.py"),"--root",str(root),
                                 "--config",str(configpath),"--study",study,"--case",job["case"],"--method",job["method"],
                                 "--seed",str(job["seed"]),"--device","cpu" if cpu else "cuda", "--cpu-threads",str(args.cpu_threads),"--data-root",args.data_root]
                            if (within(root,job["output"])/"run_config.json").exists(): cmd.append("--resume")
                            if job["reference"]:cmd.extend(["--reference-run",job["reference"]])
                            env=os.environ.copy();env["PYTHONPATH"]=str(root/"src")
                            env["OMP_NUM_THREADS"]=str(args.cpu_threads);env["MKL_NUM_THREADS"]=str(args.cpu_threads)
                            env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
                            if not cpu:env["CUDA_VISIBLE_DEVICES"]=gpu["uuid"]
                            attempt=logroot/"attempts"/f"{job['id']}__attempt_{info['attempts']:03d}.log"
                            attempt.parent.mkdir(parents=True,exist_ok=True);stdout=attempt.open("a",buffering=1)
                            stdout.write("COMMAND "+json.dumps(cmd)+"\n");stdout.flush()
                            process=subprocess.Popen(cmd,cwd=root,env=env,stdout=stdout,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                                     pass_fds=(lane.fileno(),controller_lock.fileno()))
                            active[gpu["id"]]={"job":job,"process":process,"stdout":stdout,"gpu_lock":lane}
                            info.update(status="RUNNING",pid=process.pid,gpu=gpu["id"],attempt_log=str(attempt.relative_to(root)))
                            log(f"START job={job['id']} gpu={gpu['id']} pid={process.pid} attempt={info['attempts']}")
                    persist()
                    if stop[0] and not active:break
                    pending=any(s["status"]=="PENDING" for s in states.values())
                    if not active and not pending:break
                    if not active and pending:
                        if idle_since is None: idle_since=now
                        if now-last_wait>=30:
                            log("WAITING_RESOURCE: pending jobs; checking assigned GPUs again without stopping the queue")
                            last_wait=now
                        if args.max_idle_seconds and now-idle_since>args.max_idle_seconds:
                            log("IDLE_LIMIT reached; resume later to continue pending jobs");stop[0]=True
                    else:idle_since=None
                    time.sleep(args.poll_seconds)
                final="COMPLETE" if all(s["status"]=="COMPLETE" for s in states.values()) else ("PAUSED" if stop[0] else "COMPLETED_WITH_FAILURES")
                persist(final);log(f"QUEUE_FINISHED status={final}")
                try:
                    from ..analysis.results import summarize_study,export_study
                    summarize_study(root,study)
                    archive=export_study(root,study)
                    atomic_json(logroot/"export_status.json",{"status":"COMPLETE","archive":str(archive.relative_to(root))})
                    log(f"EXPORT {archive}")
                except Exception as exc:
                    atomic_json(logroot/"export_status.json",{"status":"FAILED","error":repr(exc)})
                    log(f"EXPORT_FAILED {exc!r}; completed training will NOT be rerun")
                return 0 if final=="COMPLETE" else (75 if final=="PAUSED" else 1)
            finally:
                for sig,h in old_handlers.items():signal.signal(sig,h)
                for item in active.values():
                    item["stdout"].close();item["gpu_lock"].close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--study","--name",dest="study",required=True)
    p.add_argument("--config",type=Path);p.add_argument("--gpus",default="auto",help="auto, 0,1, 0 or cpu")
    p.add_argument("--launch",action="store_true",help="Default is a read-only preview")
    p.add_argument("--resume",action="store_true");p.add_argument("--reset-retries",action="store_true")
    p.add_argument("--min-free-mib",type=int,default=4096);p.add_argument("--oom-retries",type=int,default=2)
    p.add_argument("--retry-cooldown",type=float,default=60);p.add_argument("--poll-seconds",type=float,default=5)
    p.add_argument("--max-idle-seconds",type=float,default=0,help="0 means keep polling until resources are available")
    p.add_argument("--cpu-threads",type=int,default=1)
    p.add_argument("--data-root",default="data",help="Dataset location; relative to --root or an explicit absolute path")
    a=p.parse_args(argv);validate_name(a.study,True)
    if min(a.min_free_mib,a.oom_retries,a.retry_cooldown,a.max_idle_seconds)<0 or a.poll_seconds<=0 or a.cpu_threads<1:
        p.error("Invalid resource settings")
    existing=a.root/"outputs"/a.study/"study_manifest.json"
    if a.resume and existing.exists():
        manifest=read_json(existing)
        if a.config is not None and load_study(a.config,a.study)!=manifest:raise ValueError("Resume config differs from frozen study")
    elif a.config is not None:
        manifest=load_study(a.config,a.study)
    else:p.error("--config is required for a new study")
    if not a.launch:
        print(json.dumps({"preview":True,"study":a.study,"gpus":a.gpus,"shared_gpu":True,
              "runs":[{k:j[k] for k in ("id","output","log","dependencies")} for j in manifest["jobs"]]},indent=2))
        return 0
    return launch(a,manifest)
