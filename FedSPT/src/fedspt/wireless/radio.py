"""Fixed-total-power rates, independent round channels, and bit accounting."""
from dataclasses import dataclass
import numpy as np
from ..utils.randomness import keyed_seed


@dataclass(frozen=True)
class Payload:
    dimension: int
    scalars: int=2
    side_floats: int=0
    mode: str="paper_core"
    scalar_bits: int=32

    def core_bits(self, counts):
        s=np.asarray(counts,dtype=np.int64)
        if np.any(s<0) or np.any(s>self.dimension):
            raise ValueError("Payload count outside coordinate range")
        return np.where(s==0,0,self.scalars*self.scalar_bits*s+np.where(s<self.dimension,self.dimension,0)).astype(np.int64)

    def bits(self, counts):
        s=np.asarray(counts,dtype=np.int64)
        core=self.core_bits(s)
        if self.mode=="paper_core":
            return core
        if self.mode!="full":
            raise ValueError("Unknown payload accounting mode")
        # Actual byte-padded core + 24-byte packet header + deterministic side state.
        return np.where(s==0,0,8*((core+7)//8+24+4*self.side_floats))


def rate(bandwidth, gamma):
    b,g=np.broadcast_arrays(np.asarray(bandwidth,dtype=float),np.asarray(gamma,dtype=float))
    if np.any(b<0) or np.any(g<=0) or not np.isfinite(b).all() or not np.isfinite(g).all():
        raise ValueError("Positive gamma and finite nonnegative bandwidth required")
    out=np.zeros_like(b)
    mask=b>0
    out[mask]=b[mask]*np.log1p(g[mask]/b[mask])/np.log(2.)
    return out


def minimum_bandwidth(bits, gamma, seconds, total_bandwidth):
    """Conservative upper-side inverse on [0,B], inf for options infeasible at B.

    Never interprets the fixed-PSD linear rate as a fixed-total-power inverse.
    """
    q=np.asarray(bits,dtype=float)/seconds
    out=np.full(q.shape,np.inf)
    out[q==0]=0.
    feasible=(q>0)&(q<=float(rate(total_bandwidth,gamma)))
    if not feasible.any():
        return out
    target=q[feasible]
    lo=np.zeros_like(target)
    hi=np.full_like(target,total_bandwidth)
    for _ in range(48):
        mid=(lo+hi)/2
        good=rate(mid,gamma)>=target
        hi=np.where(good,mid,hi)
        lo=np.where(good,lo,mid)
    out[feasible]=np.nextafter(hi,np.inf)
    return out


def maximum_count(payload, bandwidth, gamma, seconds):
    if bandwidth<=0:
        return 0
    capacity=float(rate(bandwidth,gamma))*seconds
    d=payload.dimension
    if float(payload.bits(d))<=capacity:
        return d
    lo,hi=0,d-1
    while lo<hi:
        mid=(lo+hi+1)//2
        if float(payload.bits(mid))<=capacity:
            lo=mid
        else:
            hi=mid-1
    return lo


def channel_trace(config, clients, round_index):
    w=config["wireless"]
    rng=np.random.default_rng(keyed_seed("topology",w["seed"],clients))
    distances=rng.uniform(w["distance_min_m"],w["distance_max_m"],clients)
    if w["fading"]=="rayleigh":
        r=np.random.default_rng(keyed_seed("channel",w["seed"],round_index,clients))
        fading=np.maximum(r.exponential(1.,clients),np.finfo(float).tiny)
    else:
        fading=np.ones(clients)
    gain=distances**(-w["path_loss_exponent"])*fading
    gamma=w["power_w"]*gain/w["noise_w_hz"]
    return gamma,distances,gain
