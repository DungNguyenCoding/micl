"""Sparse accepted-site messages; no physical networking is claimed.

The wire header is <QI (round version, client ID). Core = optional packed
little-endian bitmap + all selected eta values + all selected signed lambda
values, both blocks little-endian float32 in increasing coordinate order.
BatchNorm is an unchanged dense float32 block. The receiver knows D and m
from the locked protocol, so no per-message length/index header is needed.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import struct
import numpy as np
import torch
from ..stage41.protocol import State, Reply, finite, nbytes


def keep_count(d, ratio):
    if not isinstance(d, int) or d < 1:
        raise ValueError('Invalid dimension')
    r = Fraction(str(ratio))
    if not 0 < r <= 1:
        raise ValueError('Keep ratio must lie in (0,1]')
    return (d*r.numerator + r.denominator-1)//r.denominator


def budget(d, k, m, bn_floats):
    if not 1 <= m <= d or k < 1 or bn_floats < 0:
        raise ValueError('Invalid payload dimensions')
    mask = 0 if m == d else (d+7)//8
    return dict(core_down_bytes=8*d, core_up_bytes=k*(8*m+mask),
                selected_pair_bytes=k*8*m, selection_bitmap_bytes=k*mask,
                core_bytes=8*d+k*(8*m+mask), bn_down_bytes=4*bn_floats,
                bn_up_bytes=k*4*bn_floats, array_bytes=8*d+k*(8*m+mask)+4*bn_floats*(k+1))


@torch.no_grad()
def kl_scores(snapshot, old_eta, old_lam, candidate_eta, candidate_lam):
    """KL(global || global after this single candidate site replacement).

    Calculate from the *received* fp32 multicast posterior and actual fp32
    candidate/old sites, in fp64. Sites may be signed. Strictly reject an
    improper hypothetical Gaussian; no clipping or hidden priority rule.
    A positive precision below the prior floor is proper for scoring; the
    original JOINT precision safeguard still controls acceptance.
    """
    if snapshot.precision is None:
        raise ValueError('PVI posterior required')
    mu, lam = snapshot.mean.double(), snapshot.precision.double()
    a, t = candidate_eta.double()-old_eta.double(), candidate_lam.double()-old_lam.double()
    finite(mu,lam,a,t)
    if not (lam>0).all():
        raise FloatingPointError('Improper broadcast posterior')
    proposed = lam+t
    finite(proposed)
    bad = proposed <= 0
    if bad.any():
        raise FloatingPointError(f'Improper one-client hypothetical posterior: {int(bad.sum())} coordinates; min precision={float(proposed.min()):.8g}; no round committed')
    # Algebraically equivalent to 0.5*(ratio-1-log(ratio) + proposed*(mu-new_mu)^2).
    # Use the stable natural increment expression for the mean difference.
    relative = t/lam
    # log1p is accurate for tiny increments; log(proposed/lam) handles a
    # relative increment rounded to -1 in very extreme fp64 arithmetic.
    log_ratio = torch.where(relative>-1, torch.log1p(relative), torch.log(proposed/lam))
    delta_h = a-mu*t
    score = .5*(relative-log_ratio+delta_h.square()/proposed)
    finite(score)
    if (score < -1e-12).any():
        raise FloatingPointError('Negative KL beyond numerical tolerance')
    return score.clamp_min(0)


@torch.no_grad()
def select_indices(scores, m, selector, *, seed, version, client_id):
    d=scores.numel()
    if not 1<=m<=d or selector not in ('kl','random','all') or (selector=='all' and m!=d):
        raise ValueError('Invalid selector or keep count')
    finite(scores)
    if m==d:
        return torch.arange(d,device=scores.device)
    if selector=='kl':
        # Stable ties: smaller coordinate index wins. Then sort for wire order.
        return torch.argsort(scores,descending=True,stable=True)[:m].sort().values
    # No global torch/NumPy RNG consumption: deterministic by job seed,
    # round version and client identity. Uniform sample without replacement.
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(version),int(client_id),0x53504931]))
    ids=np.sort(rng.choice(d,size=m,replace=False)).astype(np.int64,copy=False)
    return torch.from_numpy(ids).to(scores.device)


@dataclass(frozen=True)
class SparseReply:
    wire: bytes
    bn: torch.Tensor
    @property
    def version(self):
        if len(self.wire)<12: raise ValueError('Truncated sparse reply')
        return struct.unpack('<QI',self.wire[:12])[0]
    @property
    def client_id(self):
        if len(self.wire)<12: raise ValueError('Truncated sparse reply')
        return struct.unpack('<QI',self.wire[:12])[1]
    @property
    def core_bytes(self):
        return len(self.wire)-12


@torch.no_grad()
def encode(reply, ids, m):
    d=reply.first.numel()
    if (reply.second is None or reply.first.shape!=(d,) or reply.second.shape!=(d,) or
        reply.first.dtype!=torch.float32 or reply.second.dtype!=torch.float32 or
        reply.first.device!=reply.second.device or ids.shape!=(m,) or ids.dtype!=torch.long or
        ids.device!=reply.first.device or not 1<=m<=d):
        raise ValueError('Invalid sparse encode layout')
    finite(reply.first,reply.second,reply.bn)
    if int(ids[0])<0 or int(ids[-1])>=d or not (ids[1:]>ids[:-1]).all():
        raise ValueError('Indices must be increasing, unique and in range')
    header=struct.pack('<QI',reply.version,reply.client_id)
    mask=b''
    if m<d:
        flags=np.zeros(d,dtype=np.uint8); flags[ids.cpu().numpy()]=1
        mask=np.packbits(flags,bitorder='little').tobytes()
    def block(t): return t[ids].detach().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()
    return SparseReply(header+mask+block(reply.first)+block(reply.second),reply.bn.detach().clone())


@torch.no_grad()
def decode(packet, d, m, device):
    if not isinstance(packet,SparseReply) or not isinstance(packet.wire,bytes) or not 1<=m<=d:
        raise ValueError('Invalid packet or layout')
    masklen=0 if m==d else (d+7)//8
    if len(packet.wire)!=12+masklen+8*m:
        raise ValueError('Wrong sparse packet length')
    v,cid=struct.unpack('<QI',packet.wire[:12])
    if masklen:
        bits=np.unpackbits(np.frombuffer(packet.wire,dtype=np.uint8,count=masklen,offset=12),bitorder='little')
        if bits[d:].any(): raise ValueError('Nonzero bitmap padding')
        ids=np.flatnonzero(bits[:d]).astype(np.int64,copy=False)
        if len(ids)!=m: raise ValueError('Wrong bitmap population')
    else:
        ids=np.arange(d,dtype=np.int64)
    vals=np.frombuffer(packet.wire,dtype='<f4',count=2*m,offset=12+masklen).astype(np.float32,copy=True)
    a,t=torch.from_numpy(vals).to(device).split(m)
    finite(a,t,packet.bn)
    return v,cid,torch.from_numpy(ids).to(device),a,t


class SparseState(State):
    """Decode actual sparse wire payloads, then reuse the original commit.

    The dense replies below are reconstructed server-internal tensors, NOT
    counted as network messages. Separate client reconstruction must agree
    with the server before the original coordinate-wide acceptance decision.
    """
    @torch.no_grad()
    def commit_sparse(self,snapshot,packets,m):
        if not self.pvi or snapshot.version!=self.version:
            raise ValueError('Sparse commit requires current PVI snapshot')
        k=len(self.sizes)
        if len(packets)!=k or {p.client_id for p in packets}!=set(range(k)):
            raise ValueError('Missing/duplicate sparse reply')
        if not torch.equal(self.eta,self.client_eta) or not torch.equal(self.lam,self.client_lam):
            raise RuntimeError('Divergent retained site mirrors')
        replies=[]; coverage=torch.zeros(self.d,dtype=torch.int32,device=self.bn.device)
        for p in sorted(packets,key=lambda p:p.client_id):
            v,cid,ids,a,t=decode(p,self.d,m,self.bn.device)
            if v!=self.version or self.client_versions[cid]!=v:
                raise ValueError('Stale sparse reply')
            server_a=self.eta[cid].clone();server_t=self.lam[cid].clone()
            client_a=self.client_eta[cid].clone();client_t=self.client_lam[cid].clone()
            server_a[ids]=a;server_t[ids]=t
            client_a[ids]=a;client_t[ids]=t
            if not torch.equal(server_a,client_a) or not torch.equal(server_t,client_t):
                raise RuntimeError('Sparse reconstructions disagree')
            replies.append(Reply(v,cid,server_a,server_t,p.bn))
            coverage[ids]+=1
        # Original dense kernel checks snapshot, BN, global floor, version,
        # commit decision and mirrors. No mutation occurs before validation.
        row=super().commit(snapshot,replies,transport='multicast')
        actual_up=sum(p.core_bytes for p in packets)
        pair_bytes=8*m*k
        row.update(core_up_bytes=actual_up,selected_pair_bytes=pair_bytes,
                   selection_bitmap_bytes=actual_up-pair_bytes,
                   selected_coordinates_per_client=m,keep_fraction=m/self.d,
                   selection_union_coordinates=int((coverage>0).sum()),
                   selection_union_fraction=float((coverage>0).double().mean()),
                   selection_mean_clients=float(coverage.double().mean()))
        row['core_bytes']=row['core_down_bytes']+actual_up
        row['array_bytes']=row['core_bytes']+row['bn_down_bytes']+row['bn_up_bytes']
        row['modeled_total_bytes']=row['array_bytes']+row['control_bytes']
        expected=budget(self.d,k,m,self.bn.numel())
        if any(row[key]!=val for key,val in expected.items()):
            raise RuntimeError('Sparse wire-byte ledger mismatch')
        return row
