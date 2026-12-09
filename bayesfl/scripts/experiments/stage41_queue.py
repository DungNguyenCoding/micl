#!/usr/bin/env python3
"""Explicit, opt-in Stage 41 queue. Default is a read-only command preview."""
from __future__ import annotations
import argparse, concurrent.futures, csv, fcntl, hashlib, json, math, os
from pathlib import Path
import queue, re, shlex, shutil, subprocess, sys, threading, traceback
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2]
PRINT_LOCK=threading.Lock()
def out(*x):
    with PRINT_LOCK: print(*x,flush=True)
def atomic_json(path,value):
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)
def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}",value):
        raise ValueError("Unsafe study/job ID")
    return value
def command(profile,seed,data,run):
    cmd=[sys.executable,"-u","-B","-m","bayesfl.stage41.runner","train",
         "--data-root",str(data),"--run-dir",str(run),"--seed",str(seed)]
    for key,value in profile.items():
        cmd.extend(["--"+key.replace("_","-"),str(value)])
    return cmd
def verify_job(run,profile,seed):
    c=json.loads((run/"run_config.json").read_text())
    s=json.loads((run/"status.json").read_text())
    f=json.loads((run/"final_metrics.json").read_text())
    if s["status"]!="COMPLETE" or s.get("synthetic") or s["completed_rounds"]!=profile["rounds"]:
        raise RuntimeError("Not a completed real-data run at requested horizon")
    if f["round"]!=profile["rounds"] or s["cumulative"]["core_bytes"]!=profile["core_budget"]:
        raise RuntimeError("Endpoint/budget mismatch")
    for k in ("method","transport","epochs","batch_size","mu_lr","rho_lr","beta","prior_sigma",
              "sigma0","damping","sched_rounds","lr_min_frac","fedavg_weight_decay"):
        if c["settings"][k]!=profile[k]: raise RuntimeError("Setting mismatch: "+k)
    if c["settings"]["seed"]!=seed: raise RuntimeError("Seed mismatch")
    with (run/"metrics/round_metrics.csv").open(newline="") as fh: rounds=list(csv.DictReader(fh))
    with (run/"metrics/client_metrics.csv").open(newline="") as fh: clients=list(csv.DictReader(fh))
    R=profile["rounds"]
    if [int(x["round"]) for x in rounds]!=list(range(1,R+1)): raise RuntimeError("Missing training rounds")
    if any(int(float(x["local_steps"]))!=704 for x in rounds): raise RuntimeError("Unexpected local work")
    roster={(int(x["round"]),int(x["client_id"])) for x in clients}
    if len(clients)!=100*R or roster!={(r,k) for r in range(1,R+1) for k in range(100)}:
        raise RuntimeError("Client roster mismatch")
    for key in ("mean_accuracy_pct","predictive_accuracy_pct","mean_nll","predictive_nll",
                "mean_ece_pct","predictive_ece_pct"):
        if not math.isfinite(float(f[key])): raise RuntimeError("Nonfinite final metric: "+key)
    for key in ("mean_accuracy_pct","predictive_accuracy_pct","mean_ece_pct","predictive_ece_pct"):
        if not 0<=float(f[key])<=100: raise RuntimeError("Metric out of percentage range")
    for key in ("core_bytes","array_bytes","modeled_total_bytes"):
        total=sum(int(float(row[key])) for row in rounds)
        if total!=int(s["cumulative"][key]): raise RuntimeError("Cumulative accounting mismatch")
    for name,expected in c["source_sha256"].items():
        path=ROOT/"src/bayesfl/stage41"/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError("Source changed since completed training: "+name)
    return {**f,**s["cumulative"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--profiles",type=Path,default=ROOT/"scripts/configs/stage41/frozen_profiles.json")
    p.add_argument("--study",required=True)
    p.add_argument("--data-root",type=Path,default=ROOT/"data")
    p.add_argument("--gpus",default="0,1")
    p.add_argument("--launch",action="store_true",help="Actually execute; omitted means preview only")
    p.add_argument("--resume-queue",action="store_true",help="Skip validated complete runs; do not auto-resume partial training")
    p.add_argument("--keep-going",action="store_true",help="Continue independent jobs after failures")
    a=p.parse_args()
    study=safe_id(a.study)
    ps=json.loads(a.profiles.read_text())["profiles"]
    jobs=json.loads(a.plan.read_text())["jobs"]
    seen=set()
    for j in jobs:
        safe_id(j["name"])
        if j["name"] in seen: raise ValueError("Duplicate job name")
        seen.add(j["name"])
        if type(j["seed"]) is not int or j["seed"]<0: raise ValueError("Invalid seed")
        if j["profile"] not in ps: raise ValueError("Unknown frozen profile")
    gpus=a.gpus.split(",")
    if len(gpus)!=len(set(gpus)) or any(not g.isdigit() for g in gpus): raise ValueError("Invalid GPU list")
    output=ROOT/"outputs/stage41"/study
    logs=ROOT/"logs/stage41"/study
    report=ROOT/"reports/stage41"/study
    for j in jobs:
        out(shlex.join(command(ps[j["profile"]],j["seed"],a.data_root.resolve(),output/j["name"])))
    if not a.launch:
        out("PREVIEW ONLY. No directories, processes or training state created.")
        return
    if not (ROOT/"src/bayesfl/stage41/runner.py").is_file(): raise FileNotFoundError("Stage41 not installed")
    if not a.data_root.is_dir(): raise FileNotFoundError(a.data_root)
    # Safe/unique output contract. Logs may already exist due to shell redirection.
    if output.exists() and not a.resume_queue: raise FileExistsError("Existing study outputs; choose new ID or --resume-queue")
    logs.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    with (logs/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan={"study":study,"jobs":jobs,"profiles":ps,"data_root":str(a.data_root.resolve()),
              "python":sys.executable,"gpus":gpus,
              "failure_policy":"continue_independent" if a.keep_going else "stop_new_dispatch",
              "source_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in sorted((ROOT/"src/bayesfl/stage41").glob("*.py"))}}
        meta=report/"queue_manifest.json"
        if meta.exists() and json.loads(meta.read_text())!=plan: raise RuntimeError("Queue config changed")
        atomic_json(meta,plan)
        (logs/"controller.pid").write_text(str(os.getpid())+"\n")
        work=queue.Queue()
        for j in jobs: work.put(j)
        stop=threading.Event()
        outcomes=[];results_lock=threading.Lock()

        def worker(gpu):
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       PYTHONPATH=str(ROOT/"src"),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            env.pop("RAY_ADDRESS",None)
            while not stop.is_set():
                try: j=work.get_nowait()
                except queue.Empty: return
                name=j["name"];run=output/name;prof=ps[j["profile"]]
                commandline=command(prof,j["seed"],a.data_root.resolve(),run)
                (logs/(name+".command.txt")).write_text(shlex.join(commandline)+"\n")
                outcome={"name":name,"gpu":gpu,"status":"RUNNING","exit_code":None,"stage":"train"}
                atomic_json(logs/(name+".status.json"),outcome)
                try:
                    if run.exists():
                        if not a.resume_queue: raise FileExistsError(run)
                        verify_job(run,prof,j["seed"])  # Partial runs are deliberately blocked.
                        out("SKIP validated training:",name)
                        outcome["exit_code"]=0
                    else:
                        out("GPU",gpu,"START",name)
                        with (logs/(name+".log")).open("x") as f:
                            process=subprocess.Popen(commandline,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                            (logs/(name+".pid")).write_text(str(process.pid)+"\n")
                            outcome["exit_code"]=process.wait()
                        (logs/(name+".exit")).write_text(str(outcome["exit_code"])+"\n")
                        if outcome["exit_code"]!=0: raise RuntimeError("Training process failed")
                    outcome["stage"]="verify"
                    final=verify_job(run,prof,j["seed"])
                    outcome["final_metrics"]=final
                    outcome["stage"]="export"
                    if (logs/(name+".log")).is_file():
                        shutil.copy2(logs/(name+".log"),run/"training.log")
                    exportlog=logs/(name+".export.log")
                    cp=subprocess.run([sys.executable,"-B","-m","bayesfl.stage41.runner","export",
                                       "--run-dir",str(run)],cwd=ROOT,env=env,capture_output=True,text=True)
                    exportlog.write_text(cp.stdout+"\n"+cp.stderr)
                    if cp.returncode: raise RuntimeError("Export failed; completed training is reusable")
                    paths=[line.split("UPLOAD:",1)[1].strip() for line in cp.stdout.splitlines() if line.startswith("UPLOAD:")]
                    if len(paths)!=1: raise RuntimeError("No unique export path reported")
                    source=Path(paths[0])
                    if not source.is_file() or source.parent!=run.parent: raise RuntimeError("Unexpected export path")
                    dest=report/source.name
                    if dest.exists(): raise FileExistsError(dest)
                    shutil.move(str(source),str(dest))
                    outcome.update(status="COMPLETE",stage="done",export=str(dest))
                    out("GPU",gpu,"PASS",name)
                except Exception as e:
                    outcome.update(status="FAILED",error=str(e),traceback=traceback.format_exc())
                    out("GPU",gpu,"FAIL",name,outcome["stage"],str(e))
                    if not a.keep_going: stop.set()
                finally:
                    atomic_json(logs/(name+".status.json"),outcome)
                    with results_lock: outcomes.append(outcome)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures=[pool.submit(worker,g) for g in gpus]
            for f in futures: f.result()
        complete=all(x["status"]=="COMPLETE" for x in outcomes) and len(outcomes)==len(jobs)
        final={"status":"COMPLETE" if complete else "FAILED_OR_BLOCKED","expected_jobs":len(jobs),
               "attempted":len(outcomes),"outcomes":outcomes,"pending":work.qsize()}
        atomic_json(report/"controller_status.json",final)
        rows=[]
        for o in outcomes:
            rows.append({"run":o["name"],"status":o["status"],"stage":o["stage"],
                         "exit_code":o["exit_code"],"error":o.get("error",""),
                         **o.get("final_metrics",{}),"export":o.get("export","")})
        if rows:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            with (report/"summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        (logs/"controller.exit").write_text("0\n" if complete else "1\n")
        out(final["status"],"reports:",report)
        raise SystemExit(0 if complete else 1)
if __name__=="__main__": main()
