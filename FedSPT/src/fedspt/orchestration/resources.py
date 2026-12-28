"""Read-only GPU observation; no process termination or device reconfiguration."""
from __future__ import annotations
import csv
import io
import subprocess


def query_gpus():
    p=subprocess.run(["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],
                     text=True,capture_output=True,timeout=15,check=True)
    result=[]
    for row in csv.reader(io.StringIO(p.stdout)):
        if len(row)!=4: raise RuntimeError("Unexpected nvidia-smi output")
        i,uuid,free,util=(x.strip() for x in row)
        result.append({"id":i,"uuid":uuid,"free_mib":int(free),"utilization_pct":None if util in ("N/A","[N/A]") else int(util)})
    return result


def parse_gpu_ids(spec,observed):
    if spec=="auto": return [g["id"] for g in observed]
    ids=spec.split(",")
    if len(set(ids))!=len(ids) or not set(ids)<={g["id"] for g in observed}:
        raise ValueError(f"Invalid GPU set {spec}")
    return ids


def eligible_gpus(observed,assigned,busy,cooldown,now,min_free):
    return sorted([g for g in observed if g["id"] in assigned and g["id"] not in busy
                   and g["free_mib"]>=min_free and cooldown.get(g["id"],0)<=now],
                  key=lambda g:(-g["free_mib"],g["id"]))


def retry_decision(exit_code,status,attempts,max_retries):
    """Only CUDA OOM is auto-retryable; assertions/numerical bugs are not masked."""
    is_oom=exit_code==42 or status.get("error_kind")=="CUDA_OOM"
    if is_oom and attempts<=max_retries:
        return "RETRY"
    if is_oom:
        return "OOM_RETRIES_EXHAUSTED"
    if exit_code==75:
        return "PAUSED"
    return "FAILED"
