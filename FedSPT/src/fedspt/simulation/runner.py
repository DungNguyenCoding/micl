"""Single-run execution; numerical identity is independent of scheduler policy."""
from __future__ import annotations
import argparse
import copy
import gzip
import io
import json
import os
import signal
import sys
import time
from pathlib import Path
import numpy as np
import torch
from ..config import load_config, numerical_identity
from ..methods import get_method
from ..datasets.loader import load_data
from ..models.registry import build_model
from ..evaluation.metrics import evaluate
from ..utils.io import (atomic_json,atomic_csv,atomic_bytes,read_json,read_csv,digest,validate_name,within,exclusive_lock,utc_now,file_sha)
from ..utils.provenance import source_manifest,environment,save_source_snapshot
from ..utils.randomness import configure_runtime
from ..utils.checkpoint import save_checkpoint,load_checkpoint
from .engine import Engine
from .protocol import prior_center_sha256


def run_relative(study,case,method,seed):
    validate_name(study,True);validate_name(case);get_method(method)
    if seed<0: raise ValueError("Seed must be nonnegative")
    return f"outputs/{study}/{case}/{method}/seed_{seed:03d}"


def write_client_csv(path,rows):
    import csv
    s=io.StringIO(newline="")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(s,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
    atomic_bytes(path,gzip.compress(s.getvalue().encode(),mtime=0))


def read_client_csv(path):
    import csv
    with gzip.open(path,"rt",newline="") as f:
        return list(csv.DictReader(f))


def sync_metrics(run,history):
    for key in ("round_metrics","global_metrics","endpoint_metrics"):
        if history[key]: atomic_csv(run/"metrics"/(key+".csv"),history[key])
    if history.get("reference_hashes"):
        atomic_json(run/"reference_counts_manifest.json",history["reference_hashes"])


def verify_run(run,expected_rounds=None,checkpoint=False,require_real=False):
    run=Path(run)
    status=read_json(run/"status.json")
    if status.get("status")!="COMPLETE":
        raise ValueError(f"Run is not COMPLETE: {run}")
    r=int(status["completed_rounds"])
    if expected_rounds is not None and r<int(expected_rounds):
        raise ValueError(f"Expected >= {expected_rounds} rounds; got {r}")
    config=read_json(run/"run_config.json")
    if require_real and config["config"]["dataset"]["synthetic"]:
        raise ValueError("Synthetic result cannot validate a real benchmark")
    rows=read_csv(run/"metrics/round_metrics.csv")
    if [int(x["round"]) for x in rows]!=list(range(1,r+1)):
        raise ValueError("Missing/duplicate communication rounds")
    from ..datasets.partition import optimizer_steps
    data=read_json(run/"data_manifest.json")
    cfg=config["config"];k=len(data["client_sizes"])
    expected=optimizer_steps(data["client_sizes"],cfg["learning"]["epochs"],cfg["learning"]["batch_size"])
    total_bytes=0
    for row in rows:
        if int(row["local_steps"])!=expected:
            raise ValueError("Unexpected local work")
        for name in ("mean_ce","local_train_accuracy","mean_retention"):
            if not np.isfinite(float(row[name])):
                raise ValueError("Nonfinite round metric")
        total_bytes+=int(row["total_logical_bytes"])
        if int(row["cumulative_total_logical_bytes"])!=total_bytes:
            raise ValueError("Cumulative communication mismatch")
        clients=read_client_csv(run/"metrics/clients"/f"round_{int(row['round']):06d}.csv.gz")
        if len(clients)!=k or {int(c["client_id"]) for c in clients}!=set(range(k)):
            raise ValueError("Missing/duplicate client records")
        if sum(int(c["serialized_packet_bytes"]) for c in clients)!=int(row["serialized_uplink_bytes"]):
            raise ValueError("Packet ledger mismatch")
        if row["radio_constrained"]=="True":
            if sum(float(c["bandwidth_hz"]) for c in clients)>cfg["wireless"]["bandwidth_hz"]*(1+1e-10):
                raise ValueError("Bandwidth violation")
            if max(float(c["modeled_upload_seconds"]) for c in clients)>cfg["wireless"]["upload_seconds"]*(1+1e-10):
                raise ValueError("Deadline violation")
    final=read_json(run/"final_metrics.json")
    if final["round"]!=r or not final["endpoint"] or not np.isfinite(final["predictive_nll"]):
        raise ValueError("Invalid final endpoint")
    if checkpoint:
        saved,pointer=load_checkpoint(run)
        if pointer["round"]!=r:
            raise ValueError("Final checkpoint missing")
        if cfg["learning"]["initialization"]=="centered_prior" and get_method(config["method"]).learner=="pvi":
            if config.get("prior_mean_sha256")!=prior_center_sha256(saved["state"]):
                raise ValueError("Fixed prior center provenance mismatch")
    return {"status":"PASS","rounds":r,"client_records":r*k,"synthetic":data["synthetic"],"total_logical_bytes":total_bytes}


def reference_manifest(root,reference,cfg,seed,source_hash,data_hash):
    if reference is None: return None
    ref=within(root,reference)
    status=read_json(ref/"status.json");rc=read_json(ref/"run_config.json")
    if status.get("status")!="COMPLETE" or status.get("completed_rounds",0)<cfg["training"]["rounds"]:
        raise ValueError("Matched-count reference must be completed through the requested horizon")
    if rc["method"]!="fedspt" or rc["seed"]!=seed:
        raise ValueError("Matched-count reference must be FedSPT with the same seed")
    if numerical_identity(rc["config"],"fedspt",seed)!=numerical_identity(cfg,"fedspt",seed):
        raise ValueError("Reference numerical configuration differs")
    if rc["source_sha256"]!=source_hash or digest(read_json(ref/"data_manifest.json"))!=data_hash:
        raise ValueError("Reference source/data provenance differs")
    return {"path":reference,"numerical_identity_sha256":rc["numerical_identity_sha256"],
            "source_sha256":source_hash,"data_sha256":data_hash}



def train(root,study,case,method,seed,cfg,device="cpu",data_root="data",resume=False,reference=None,stop_after=None,threads=1):
    root=Path(root).resolve();rel=run_relative(study,case,method,seed);run=root/rel
    if cfg["dataset"]["synthetic"] and not study.startswith("debug_"):
        raise ValueError("Synthetic training must use debug_ study names")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    target=cfg["training"]["rounds"]
    if stop_after is not None and not 0<=stop_after<=target:
        raise ValueError("stop_after must lie in [0, requested rounds]")
    log_path=root/"logs"/study/case/method/f"seed_{seed:03d}.log"
    log_path.parent.mkdir(parents=True,exist_ok=True)
    run.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(run/"run.lock"):
        if (run/"run_config.json").exists() and not resume:
            raise ValueError(f"Existing run: use --resume, never overwrite {rel}")
        with log_path.open("a",buffering=1) as lf:
            def log(text):
                lf.write(text+"\n");lf.flush();print(text,flush=True)
            started=time.perf_counter();last_durable=0;requested_stop=[False]
            if (run/"latest_checkpoint.json").exists():
                last_durable=int(read_json(run/"latest_checkpoint.json")["round"])
            oldhandlers={}
            def request_stop(signum,frame):
                requested_stop[0]=True
                log(f"STOP_REQUESTED signal={signum}; checkpoint at next completed round boundary")
            for sig in (signal.SIGTERM,signal.SIGINT):
                oldhandlers[sig]=signal.signal(sig,request_stop)
            try:
                configure_runtime(seed,threads)
                log(f"START {json.dumps(dict(time=utc_now(),method=method,seed=seed,device=device,target=target,resume=resume))}")
                source=source_manifest();env=environment()
                identity=numerical_identity(cfg,method,seed)
                data=load_data(cfg,root/data_root if not Path(data_root).is_absolute() else data_root)
                data_hash=digest(data.metadata)
                refmeta=reference_manifest(root,reference,cfg,seed,source["sha256"],data_hash)
                if get_method(method).allocation=="matched" and refmeta is None:
                    raise ValueError("Matched baseline requires --reference-run with repository-relative path")
                meta={"schema":"fedspt_run_v1","config":cfg,"method":method,"seed":seed,"source_sha256":source["sha256"],
                      "numerical_identity_sha256":digest(identity),"environment":env,"data_sha256":data_hash,"reference":refmeta}
                history={"round_metrics":[],"global_metrics":[],"endpoint_metrics":[],"reference_hashes":{}}
                model=build_model(cfg,data.metadata,seed,bayesian=get_method(method).learner=="pvi",device=device)
                engine=Engine(model,data,cfg,method,seed,log)
                if "prior_mean" in engine.state:
                    meta["prior_mean_sha256"]=prior_center_sha256(engine.state)
                if resume and (run/"latest_checkpoint.json").exists():
                    old=read_json(run/"run_config.json")
                    for key in ("numerical_identity_sha256","source_sha256","data_sha256","reference"):
                        if old[key]!=meta[key]: raise ValueError(f"Resume identity mismatch: {key}")
                    # Changing GPU assignment is allowed; changing numerical library
                    # versions is not silently accepted as exact continuation.
                    for key in ("python","torch","numpy","scipy","cuda_build"):
                        if old["environment"][key]!=env[key]: raise ValueError(f"Resume environment mismatch: {key}")
                    saved,pointer=load_checkpoint(run);last_durable=pointer["round"]
                    if saved["identity"]!=digest(identity) or saved["source"]!=source["sha256"]:
                        raise ValueError("Checkpoint provenance mismatch")
                    if "prior_mean_sha256" in meta and (old.get("prior_mean_sha256")!=meta["prior_mean_sha256"] or prior_center_sha256(saved["state"])!=meta["prior_mean_sha256"]):
                        raise ValueError("Fixed prior center provenance mismatch")
                    engine.state=saved["state"];history=saved["history"]
                    if refmeta:
                        for ref_round,expected_sha in history.get("reference_hashes",{}).items():
                            path=within(root,refmeta["path"])/"metrics/clients"/f"round_{int(ref_round):06d}.csv.gz"
                            if file_sha(path)!=expected_sha:
                                raise ValueError("Previously consumed reference counts changed")
                    # Preserve abandoned post-checkpoint client shards as local evidence.
                    abandoned=run/"local_only"/("rolled_back_"+str(time.time_ns()))
                    for p in (run/"metrics/clients").glob("round_*.csv.gz"):
                        r=int(p.name.split('_')[1].split('.')[0])
                        if r>last_durable:
                            abandoned.mkdir(parents=True,exist_ok=True);p.rename(abandoned/p.name)
                    sync_metrics(run,history)
                    log(f"RESUME round={last_durable} checkpoint={pointer['path']}")
                elif resume and (run/"run_config.json").exists():
                    # An OOM during startup can happen before the first checkpoint.
                    old=read_json(run/"run_config.json")
                    if old["numerical_identity_sha256"]!=meta["numerical_identity_sha256"] or old["source_sha256"]!=meta["source_sha256"]:
                        raise ValueError("Cannot restart incompatible incomplete initialization")
                    log("RESUME_FROM_INITIALIZATION no durable checkpoint exists")
                if engine.state["round"]>target:
                    raise ValueError("Refusing to reduce an existing run horizon")
                meta["source_snapshot"] = save_source_snapshot(root, study, source)
                meta["output"] = rel
                atomic_json(run/"run_config.json",meta)
                atomic_json(run/"data_manifest.json",data.metadata)
                atomic_json(run/"source_manifest.json",source)
                atomic_json(run/"model_layout.json",model.layout())
                if (run/"status.json").exists():
                    previous=read_json(run/"status.json")
                    if previous.get("status")=="COMPLETE" and previous.get("completed_rounds")==target:
                        verdict=verify_run(run,target,checkpoint=True)
                        log("SKIP_COMPLETE "+json.dumps(verdict));return 0
                atomic_json(run/"status.json",{"status":"RUNNING","requested_rounds":target,"last_durable_round":last_durable,
                            "synthetic":cfg["dataset"]["synthetic"],"pid":os.getpid(),"started_at":utc_now()})
                def checkpoint():
                    nonlocal last_durable
                    payload={"schema":"fedspt_checkpoint_v1","identity":digest(identity),"source":source["sha256"],
                             "state":engine.state,"history":history,"rng_policy":"keyed_by_seed_round_client_v1"}
                    p=save_checkpoint(run,payload,cfg["training"]["keep_rounds"])
                    last_durable=p["round"]
                    sync_metrics(run,history)
                    log(f"CHECKPOINT round={last_durable} bytes={p['bytes']} sha256={p['sha256']}")
                if not history["global_metrics"]:
                    result=evaluate(model,engine.state,data,cfg,seed,cfg["evaluation"]["mc_samples"],log)
                    history["global_metrics"].append(result);log("EVAL "+json.dumps(result))
                    checkpoint()
                effective=min(target,stop_after) if stop_after is not None else target
                while engine.state["round"]<effective and not requested_stop[0]:
                    r=engine.state["round"]+1
                    ref=None
                    if refmeta:
                        reference_file=within(root,refmeta["path"])/"metrics/clients"/f"round_{r:06d}.csv.gz"
                        ref=read_client_csv(reference_file)
                    row,clients=engine.step(ref)
                    if refmeta: history["reference_hashes"][str(r)]=file_sha(reference_file)
                    row["cumulative_total_logical_bytes"]=sum(int(x["total_logical_bytes"]) for x in history["round_metrics"])+row["total_logical_bytes"]
                    row["cumulative_round_wall_seconds"]=sum(float(x["round_wall_seconds"]) for x in history["round_metrics"])+row["round_wall_seconds"]
                    history["round_metrics"].append(row)
                    write_client_csv(run/"metrics/clients"/f"round_{r:06d}.csv.gz",clients)
                    log("ROUND "+json.dumps(row,allow_nan=False))
                    if r==1 or r%cfg["evaluation"]["every"]==0 or r==target:
                        result=evaluate(model,engine.state,data,cfg,seed,cfg["evaluation"]["mc_samples"],log)
                        history["global_metrics"].append(result);log("EVAL "+json.dumps(result,allow_nan=False))
                    sync_metrics(run,history)
                    if r%cfg["training"]["checkpoint_every"]==0 or r==effective or requested_stop[0]: checkpoint()
                    atomic_json(run/"status.json",{"status":"RUNNING","requested_rounds":target,"completed_rounds":r,
                                "last_durable_round":last_durable,"synthetic":cfg["dataset"]["synthetic"],"pid":os.getpid()})
                if engine.state["round"]==target:
                    result=evaluate(model,engine.state,data,cfg,seed,cfg["evaluation"]["endpoint_mc_samples"],log,True)
                    history["endpoint_metrics"]=[x for x in history["endpoint_metrics"] if x["round"]!=target]+[result]
                    atomic_json(run/"final_metrics.json",result);checkpoint()
                    status={"status":"COMPLETE","completed_rounds":target,"last_durable_round":last_durable,"requested_rounds":target,
                            "synthetic":cfg["dataset"]["synthetic"],"finished_at":utc_now(),"invocation_wall_seconds":time.perf_counter()-started}
                    atomic_json(run/"status.json",status)
                    verdict=verify_run(run,target,checkpoint=False)
                    atomic_json(run/"verification.json",verdict)
                    log("FINISHED "+json.dumps(result,allow_nan=False))
                    return 0
                checkpoint()
                atomic_json(run/"status.json",{"status":"PAUSED","completed_rounds":engine.state["round"],"last_durable_round":last_durable,
                            "requested_rounds":target,"synthetic":cfg["dataset"]["synthetic"]})
                log(f"PAUSED round={engine.state['round']}")
                return 75
            except Exception as exc:
                kind="CUDA_OOM" if isinstance(exc,torch.cuda.OutOfMemoryError) else type(exc).__name__
                atomic_json(run/"status.json",{"status":"FAILED","error_kind":kind,"error":str(exc),"last_durable_round":last_durable,
                            "requested_rounds":target,"synthetic":cfg["dataset"]["synthetic"],"failed_at":utc_now()})
                import traceback
                log(traceback.format_exc())
                return 42 if kind=="CUDA_OOM" else 1
            finally:
                for sig,old in oldhandlers.items(): signal.signal(sig,old)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--study",required=True);p.add_argument("--case",default="baseline")
    p.add_argument("--method",default="fedspt");p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cpu");p.add_argument("--data-root",default="data")
    p.add_argument("--rounds",type=int);p.add_argument("--resume",action="store_true")
    p.add_argument("--reference-run");p.add_argument("--stop-after",type=int)
    p.add_argument("--cpu-threads",type=int,default=1)
    a=p.parse_args(argv);cfg=load_config(a.config)
    if a.rounds is not None:
        cfg["training"]["rounds"]=a.rounds
        from ..config import validate
        validate(cfg)
    from ..orchestration.study import register_individual_run
    register_individual_run(a.root,a.study,a.case,a.method,a.seed,cfg,a.resume,a.reference_run)
    return train(a.root,a.study,a.case,a.method,a.seed,cfg,a.device,a.data_root,a.resume,a.reference_run,a.stop_after,a.cpu_threads)
