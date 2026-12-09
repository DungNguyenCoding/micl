"""Logical multicast, signed PVI sites, and coordinate-wise commit.

Server and client site copies are separate tensors. The client proposal is
computed using only the common snapshot and that client's retained site.
No physical networking or Flower transport is claimed by this simulator.
"""
from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np
import torch


def nbytes(t):
    return t.numel() * t.element_size()


def finite(*tensors):
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise FloatingPointError('Nonfinite Stage 41 state')


@dataclass(frozen=True)
class Snapshot:
    version: int
    mean: torch.Tensor
    precision: torch.Tensor | None
    bn: torch.Tensor

    @property
    def core_bytes(self):
        return nbytes(self.mean) + (0 if self.precision is None else nbytes(self.precision))


@dataclass(frozen=True)
class Reply:
    version: int
    client_id: int
    first: torch.Tensor  # candidate site eta for PVI; point means for FedAvg
    second: torch.Tensor | None  # candidate site lambda for PVI
    bn: torch.Tensor

    @property
    def core_bytes(self):
        return nbytes(self.first) + (0 if self.second is None else nbytes(self.second))


@torch.no_grad()
def cavity(snapshot, eta_site, lam_site, prior_precision):
    lam = snapshot.precision.double() - lam_site.double()
    eta = snapshot.mean.double() * snapshot.precision.double() - eta_site.double()
    ok = lam > prior_precision
    lam = lam.clamp_min(prior_precision)
    mu = torch.where(ok, eta / lam, snapshot.mean.double())
    finite(mu, lam)
    return mu, lam, int((~ok).sum().item())


@torch.no_grad()
def site_proposal(old_eta, old_lam, local_mu, local_lam, cavity_mu, cavity_lam, damping):
    """Damp the candidate likelihood site, not the posterior mean.

    Use cavity AFTER its floor/fallback, including when floor is active.
    This intentionally differs from a blind q_local/q_global delta then.
    """
    f_lam = local_lam.double() - cavity_lam.double()
    f_eta = local_lam.double()*local_mu.double() - cavity_lam.double()*cavity_mu.double()
    eta = ((1-damping)*old_eta.double() + damping*f_eta).float()
    lam = ((1-damping)*old_lam.double() + damping*f_lam).float()
    finite(eta, lam)
    return eta, lam


def encode_commit(version, ok):
    """8-byte little-endian version + 1-byte flag + optional packed mask.

    Mask contains 1 for accepted coordinates, 0 for rejected coordinates.
    A no-rejection round carries only the 9-byte header.
    """
    all_ok = bool(ok.all().item())
    header = struct.pack('<QB', version, int(all_ok))
    return header if all_ok else header + np.packbits(ok.cpu().numpy(), bitorder='little').tobytes()


def decode_commit(message, version, d, device):
    if len(message) < 9:
        raise ValueError('Truncated commit')
    v, flag = struct.unpack('<QB', message[:9])
    if v != version or flag not in (0,1):
        raise ValueError('Stale/invalid commit')
    if flag:
        if len(message) != 9:
            raise ValueError('Invalid all-accepted commit')
        return torch.ones(d,dtype=torch.bool,device=device)
    if len(message) != 9 + (d+7)//8:
        raise ValueError('Invalid commit mask length')
    bits = np.unpackbits(np.frombuffer(message[9:], dtype=np.uint8), bitorder='little')
    if bits[d:].any():
        raise ValueError('Nonzero unused commit bits')
    return torch.tensor(bits[:d].copy(),dtype=torch.bool,device=device)


class State:
    """Server with a mirrored per-client accepted-site table.

    Independent client site copies live in client_eta/client_lam. Optimizer
    memories are maintained separately by the training engine. The server
    never applies a new client site until every reply has been validated.
    """
    def __init__(self, mean, bn, sizes, *, pvi, prior_sigma=.05, sigma0=.01):
        self.pvi = pvi
        if not sizes or any(n<2 for n in sizes):
            raise ValueError('Invalid roster')
        self.sizes = list(sizes)
        self.weights = torch.tensor(sizes, dtype=torch.float64,device=mean.device) / sum(sizes)
        self.d = mean.numel()
        self.prior_precision = float(prior_sigma**-2)
        self.version = 0
        self.bn = bn.detach().float().clone()
        self.mean = mean.detach().float().clone()
        self.precision = None
        self.eta = self.lam = self.client_eta = self.client_lam = None
        self.client_versions = [0]*len(sizes)
        if pvi:
            if not 0<sigma0<prior_sigma:
                raise ValueError('Tight initial sigma must be less than prior sigma')
            initial_precision = sigma0**-2
            self.eta = (self.weights[:,None]*initial_precision*mean.double()[None,:]).float()
            self.lam = (self.weights[:,None]*(initial_precision-self.prior_precision)).expand(-1,self.d).float().contiguous()
            self.client_eta = self.eta.clone()
            self.client_lam = self.lam.clone()
            self.reconstruct()
        finite(self.mean, self.bn)

    @torch.no_grad()
    def reconstruct(self):
        lam = self.prior_precision + self.lam.sum(dim=0, dtype=torch.float64)
        eta = self.eta.sum(dim=0,dtype=torch.float64)
        finite(lam, eta)
        if not (lam > self.prior_precision).all():
            raise FloatingPointError('Committed raw global precision not above floor')
        self.precision = lam
        self.mean = eta / lam

    def snapshot(self, transport='multicast'):
        if transport not in ('multicast','reference'):
            raise ValueError('Unknown transport')
        # reference: no float32 serialization of the natural posterior sums.
        dtype = torch.float32 if transport=='multicast' else torch.float64
        return Snapshot(self.version, self.mean.to(dtype).clone(),
                        None if self.precision is None else self.precision.to(dtype).clone(),
                        self.bn.clone())

    def client_site(self, snapshot, cid):
        if not 0 <= cid < len(self.sizes) or snapshot.version != self.client_versions[cid]:
            raise ValueError('Wrong client or stale site snapshot')
        return self.client_eta[cid], self.client_lam[cid]

    @torch.no_grad()
    def commit(self, snapshot, replies, *, transport='multicast'):
        if snapshot.version != self.version:
            raise ValueError('Stale global snapshot')
        expected = self.snapshot(transport)
        if not torch.equal(snapshot.mean, expected.mean) or not torch.equal(snapshot.bn, expected.bn) or (self.pvi and not torch.equal(snapshot.precision,expected.precision)):
            raise ValueError('Broadcast changed during round')
        if len(replies)!=len(self.sizes) or {r.client_id for r in replies}!=set(range(len(self.sizes))):
            raise ValueError('Missing/duplicate client reply')
        replies = sorted(replies,key=lambda r:r.client_id)
        for r in replies:
            if r.version!=self.version or self.client_versions[r.client_id]!=self.version:
                raise ValueError('Stale reply or client state')
            tensors = [r.first,r.bn] + ([] if r.second is None else [r.second])
            finite(*tensors)
            if any(t.dtype!=torch.float32 or t.device!=self.bn.device for t in tensors):
                raise ValueError('Reply tensors must be float32 on protocol device')
            if r.first.shape!=(self.d,) or r.bn.shape!=self.bn.shape or ((r.second is not None)!=self.pvi) or (self.pvi and r.second.shape!=(self.d,)):
                raise ValueError('Invalid reply layout')
        candidate_bn = sum((w*r.bn.double() for w,r in zip(self.weights,replies)), torch.zeros_like(self.bn,dtype=torch.float64)).float()
        finite(candidate_bn)
        rejected = 0
        if self.pvi:
            a = torch.stack([r.first for r in replies]); t = torch.stack([r.second for r in replies])
            # The server's actual fp32 candidate values, summed in fp64.
            lam_new = self.prior_precision + t.sum(dim=0,dtype=torch.float64)
            finite(lam_new)
            ok = lam_new > self.prior_precision
            decision = encode_commit(self.version+1,ok)
            client_ok = decode_commit(decision,self.version+1,self.d,self.bn.device)
            if not torch.equal(ok,client_ok):
                raise RuntimeError('Commit decoding differs')
            rejected = int((~ok).sum().item())
            # Reject the same coordinate for ALL clients. Preserve signed sites.
            next_a = torch.where(ok[None,:],a,self.eta)
            next_t = torch.where(ok[None,:],t,self.lam)
            next_ca = torch.where(client_ok[None,:],a,self.client_eta)
            next_ct = torch.where(client_ok[None,:],t,self.client_lam)
            if not torch.equal(next_a,next_ca) or not torch.equal(next_t,next_ct):
                raise RuntimeError('Accepted client sites disagree with server mirror')
            next_lam = self.prior_precision + next_t.sum(dim=0,dtype=torch.float64)
            next_mu = next_a.sum(dim=0,dtype=torch.float64)/next_lam
            finite(next_mu,next_lam)
            if not (next_lam>self.prior_precision).all():
                raise FloatingPointError('Improper committed posterior')
            self.eta,self.lam,self.client_eta,self.client_lam = next_a,next_t,next_ca,next_ct
            self.mean,self.precision = next_mu,next_lam
        else:
            mean = sum((w*r.first.double() for w,r in zip(self.weights,replies)), torch.zeros_like(self.mean,dtype=torch.float64)).float()
            finite(mean)
            decision = encode_commit(self.version+1,torch.ones(self.d,dtype=torch.bool,device=self.bn.device))
            self.mean = mean
        self.bn = candidate_bn
        self.version += 1
        self.client_versions = [self.version]*len(self.sizes)
        # Both methods have identical metadata accounting. Core and BN bytes
        # are counted from actual simulated tensors, not estimated dimensions.
        if transport=='multicast':
            core_down=snapshot.core_bytes
            core_up=sum(r.core_bytes for r in replies)
            bn_down=nbytes(snapshot.bn)
            bn_up=sum(nbytes(r.bn) for r in replies)
            control=len(struct.pack('<Q',snapshot.version))+sum(len(struct.pack('<QI',r.version,r.client_id)) for r in replies)+len(decision)
        else:
            core_down=core_up=bn_down=bn_up=control=0
        return dict(round=self.version,downlink_messages=1 if transport=='multicast' else 0,
                    uplink_messages=len(replies) if transport=='multicast' else 0,
                    core_down_bytes=core_down,core_up_bytes=core_up,bn_down_bytes=bn_down,bn_up_bytes=bn_up,
                    control_bytes=control,rejected_coordinates=rejected,
                    reject_fraction=rejected/self.d,core_bytes=core_down+core_up,
                    array_bytes=core_down+core_up+bn_down+bn_up,
                    modeled_total_bytes=core_down+core_up+bn_down+bn_up+control)

    def state_dict(self):
        # The mirror is identical to client copies, verified at every commit.
        # Store it once; restore two distinct copies from it.
        if self.pvi and (not torch.equal(self.eta,self.client_eta) or not torch.equal(self.lam,self.client_lam)):
            raise RuntimeError('Cannot save divergent site mirrors')
        return dict(version=self.version,mean=self.mean,bn=self.bn,precision=self.precision,
                    eta=self.eta,lam=self.lam,sizes=self.sizes,client_versions=self.client_versions)

    def restore(self, saved):
        if saved['sizes']!=self.sizes or saved['mean'].shape!=(self.d,) or saved['bn'].shape!=self.bn.shape:
            raise ValueError('Checkpoint state layout differs')
        if saved['client_versions'] != [saved['version']]*len(self.sizes):
            raise ValueError('Checkpoint client versions differ')
        self.version=int(saved['version']); self.client_versions=list(saved['client_versions'])
        self.bn=saved['bn'].clone(); self.mean=saved['mean'].clone()
        if self.pvi:
            for key in ('eta','lam'):
                if saved[key].shape!=(len(self.sizes),self.d) or saved[key].dtype!=torch.float32:
                    raise ValueError('Site checkpoint shape/dtype mismatch')
            self.eta=saved['eta'].clone(); self.lam=saved['lam'].clone()
            self.client_eta=self.eta.clone(); self.client_lam=self.lam.clone()
            self.reconstruct()
            if not torch.equal(self.mean,saved['mean']) or not torch.equal(self.precision,saved['precision']):
                # Device-specific floating reduction order can differ slightly.
                if not torch.allclose(self.mean,saved['mean'],atol=1e-8,rtol=1e-7) or not torch.allclose(self.precision,saved['precision'],atol=1e-7,rtol=1e-7):
                    raise ValueError('Checkpoint posterior does not reconstruct')
        elif saved['eta'] is not None or saved['lam'] is not None or saved['precision'] is not None:
            raise ValueError('Point checkpoint contains Gaussian state')
        finite(self.mean,self.bn)
