"""Atomic CPU-only checkpoints, verified hashes, and explicit retention."""
from __future__ import annotations
import os
import shutil
import tempfile
from pathlib import Path
import torch
from .io import atomic_json, file_sha, read_json


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel()*value.element_size()
    if isinstance(value,dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value,(list,tuple)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def save_checkpoint(run, payload, keep_rounds):
    run=Path(run);folder=run/"checkpoints";folder.mkdir(parents=True,exist_ok=True)
    r=payload["state"]["round"]
    free=shutil.disk_usage(folder).free
    estimate=tensor_bytes(payload)
    if free < 2*estimate+256*1024**2:
        raise OSError(f"Insufficient disk headroom for atomic checkpoint: free={free}, tensor_bytes={estimate}")
    dest=folder/f"state_round_{r:06d}.pt"
    fd,tmp=tempfile.mkstemp(prefix="state_",suffix=".tmp",dir=folder);os.close(fd)
    try:
        torch.save(payload,tmp)
        with open(tmp,"rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    info={"round":r,"path":str(dest.relative_to(run)),"sha256":file_sha(dest),"bytes":dest.stat().st_size}
    atomic_json(run/"latest_checkpoint.json",info)
    inventory=read_json(run/"checkpoint_inventory.json") if (run/"checkpoint_inventory.json").exists() else []
    inventory=[x for x in inventory if x["round"]!=r]+[info]
    inventory.sort(key=lambda x:x["round"])
    retain=set(keep_rounds)|{x["round"] for x in inventory[-2:]}
    kept=[]
    for old in inventory:
        p=run/old["path"]
        if old["round"] in retain:
            kept.append(old)
        elif p.exists():
            p.unlink()  # explicit local checkpoint retention; never delete metrics
    atomic_json(run/"checkpoint_inventory.json",kept)
    return info


def load_checkpoint(run):
    run=Path(run)
    pointer=read_json(run/"latest_checkpoint.json")
    p=(run/pointer["path"]).resolve()
    if not p.is_relative_to((run/"checkpoints").resolve()) or file_sha(p)!=pointer["sha256"]:
        raise ValueError("Checkpoint path or hash mismatch")
    # This format contains only plain containers, scalars and tensors.
    saved=torch.load(p,map_location="cpu",weights_only=True)
    if saved["schema"]!="fedspt_checkpoint_v1" or saved["state"]["round"]!=pointer["round"]:
        raise ValueError("Checkpoint schema/round mismatch")
    return saved,pointer
