"""Actual fp32 increment packets and transactional CPU PVI state.

CPU site tables avoid materializing K*d state tensors on the GPU. The GPU holds
one active local network. No partial commit after malformed packets or invalid q.
"""
from __future__ import annotations
import struct
from hashlib import sha256
import numpy as np
import torch

HEADER = struct.Struct("<4sQIII")


def encode_packet(round_index, client, dimension, indices, dh, dl, side):
    indices = np.asarray(indices,dtype=np.int64)
    if len(indices)==0:
        return b""  # zero-transmission client really sends no model/BN payload
    if not np.array_equal(indices,np.sort(np.unique(indices))) or indices[0]<0 or indices[-1]>=dimension:
        raise ValueError("Invalid coordinate set")
    h=np.asarray(dh,dtype="<f4")[indices]
    pairs=h[:,None] if dl is None else np.stack([h,np.asarray(dl,dtype="<f4")[indices]],axis=1)
    if not np.isfinite(pairs).all() or not np.isfinite(side).all():
        raise FloatingPointError("Nonfinite packet")
    mask=np.zeros(dimension,dtype=np.uint8);mask[indices]=1
    bitmap=b"" if len(indices)==dimension else np.packbits(mask,bitorder="little").tobytes()
    return HEADER.pack(b"FSTP",round_index,client,dimension,len(indices))+bitmap+pairs.astype("<f4").tobytes()+np.asarray(side,dtype="<f4").tobytes()


def decode_packet(packet, round_index, client, dimension, count, scalars, side_floats):
    if count==0:
        if packet:
            raise ValueError("Zero-count client sent a packet")
        return np.empty(0,dtype=int),np.empty((0,scalars),dtype=np.float32),np.empty(0,dtype=np.float32)
    mask_bytes=(dimension+7)//8 if count<dimension else 0
    expected=HEADER.size+mask_bytes+4*count*scalars+4*side_floats
    if len(packet)!=expected:
        raise ValueError("Packet length/grant mismatch")
    if HEADER.unpack(packet[:HEADER.size])!=(b"FSTP",round_index,client,dimension,count):
        raise ValueError("Stale/wrong packet identity")
    offset=HEADER.size
    if mask_bytes:
        bits=np.unpackbits(np.frombuffer(packet,dtype=np.uint8,count=mask_bytes,offset=offset),bitorder="little")
        if bits[dimension:].any() or bits[:dimension].sum()!=count:
            raise ValueError("Bitmap count/padding mismatch")
        indices=np.flatnonzero(bits[:dimension])
    else:
        indices=np.arange(dimension)
    offset+=mask_bytes
    values=np.frombuffer(packet,dtype="<f4",count=count*scalars,offset=offset).reshape(count,scalars).copy()
    side=np.frombuffer(packet,dtype="<f4",count=side_floats,offset=offset+4*count*scalars).copy()
    if not np.isfinite(values).all() or not np.isfinite(side).all():
        raise FloatingPointError("Nonfinite decoded packet")
    return indices,values,side


def initial_state(model,sizes,cfg):
    d=model.flat_mean().numel()
    l=cfg["learning"]
    mean=model.flat_mean().cpu().double().clone()
    state={"round":0,"mean":mean,"bn":model.flat_bn().cpu().float().clone(),
           "sizes":list(sizes),"precision":None,"site_h":None,"site_lam":None,
           "memory":[None]*len(sizes),"site_age":torch.zeros((len(sizes),d),dtype=torch.int32),
           "site_seen":torch.zeros((len(sizes),d),dtype=torch.bool)}
    if model.bayesian:
        prior=l["prior_sigma"]**-2
        if l["initialization"] in ("prior", "centered_prior"):
            state["site_h"]=torch.zeros((len(sizes),d),dtype=torch.float64)
            state["site_lam"]=torch.zeros((len(sizes),d),dtype=torch.float64)
            if l["initialization"] == "centered_prior":
                # Fixed, data-independent center, sampled by the seeded model
                # constructor. Never updated by local fits or aggregation.
                state["prior_mean"] = mean.clone()
            else:
                state["mean"]=torch.zeros(d,dtype=torch.float64)
            state["precision"]=torch.full((d,),prior,dtype=torch.float64)
        else:
            weights=torch.tensor(sizes,dtype=torch.float64)/sum(sizes)
            initial=l["sigma0"]**-2
            state["site_h"]=(weights[:,None]*initial*mean[None,:]).float().double()
            state["site_lam"]=(weights[:,None]*torch.full_like(mean,initial-prior)[None,:]).float().double()
            state["precision"]=prior+state["site_lam"].sum(0)
            state["mean"]=state["site_h"].sum(0)/state["precision"]
    return state


def prior_center_sha256(state):
    """Hash the immutable center in its canonical little-endian fp64 encoding."""
    return sha256(state["prior_mean"].numpy().astype("<f8",copy=False).tobytes()).hexdigest()


def commit(state, packets, counts, cfg, bayesian):
    k,d=len(state["sizes"]),len(state["mean"])
    if len(packets)!=k or len(counts)!=k:
        raise ValueError("Incomplete client roster")
    decoded=[decode_packet(p,state["round"]+1,c,d,int(counts[c]),2 if bayesian else 1,len(state["bn"])) for c,p in enumerate(packets)]
    l=cfg["learning"]
    weights=np.asarray(state["sizes"],dtype=float)/sum(state["sizes"])
    bn=state["bn"].double().clone()
    age=state["site_age"].clone()+1
    seen=state["site_seen"].clone()
    if bayesian:
        h=state["site_h"].clone();lam=state["site_lam"].clone()
        for c,(ix,v,side) in enumerate(decoded):
            if len(ix):
                h[c,ix]+=l["damping"]*torch.from_numpy(v[:,0]).double()
                lam[c,ix]+=l["damping"]*torch.from_numpy(v[:,1]).double()
        precision=l["prior_sigma"]**-2+lam.sum(0)
        ok=torch.isfinite(precision)&(precision>l["precision_floor"])
        # A valid next cavity for every client, not just a proper global q.
        for site in lam:
            ok &= (precision-site)>l["precision_floor"]
        if not ok.all():
            if l["commit_policy"]=="strict":
                raise FloatingPointError(f"Invalid candidate posterior/cavity in {int((~ok).sum())} coordinates; state NOT committed")
            h[:,~ok]=state["site_h"][:,~ok];lam[:,~ok]=state["site_lam"][:,~ok]
            precision=l["prior_sigma"]**-2+lam.sum(0)
        if "prior_mean" in state:
            # h_q = lambda_p * mu_p + sum h_k. The centered expression
            # below is algebraically identical and exact at zero sites.
            center = state["prior_mean"]
            mean = center + (h.sum(0)-center*lam.sum(0))/precision
        else:
            mean=h.sum(0)/precision
    else:
        ok=torch.ones(d,dtype=torch.bool)
        mean=state["mean"].double().clone();h=lam=precision=None
        for c,(ix,v,side) in enumerate(decoded):
            if len(ix):
                mean[ix]+=weights[c]*torch.from_numpy(v[:,0]).double()
    for c,(ix,v,side) in enumerate(decoded):
        if len(ix):
            accepted=ix[ok[ix].numpy()]
            age[c,accepted]=0;seen[c,accepted]=True
            # Absent clients contribute the old side state (zero BN increment).
            bn+=weights[c]*(torch.from_numpy(side).double()-state["bn"].double())
    if not all(torch.isfinite(v).all() for v in (mean,bn)):
        raise FloatingPointError("Nonfinite committed tensor")
    new=dict(state,round=state["round"]+1,mean=mean,bn=bn.float(),precision=precision,site_h=h,site_lam=lam,site_age=age,site_seen=seen)
    return new,ok
