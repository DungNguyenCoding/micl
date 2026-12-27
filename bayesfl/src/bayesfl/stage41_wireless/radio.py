"""Synthetic fixed-PSD digital model; NOT measured device/network latency."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
from ..stage41.data import optimizer_steps
from .reports import Menu, GRANT, report_bytes, digest
from .allocation import equal_counts


@dataclass(frozen=True)
class RadioConfig:
    bandwidth_hz: float = 1e6
    target_retention: float = .25
    channel_seed: int = 20261221
    homogeneous: bool = False
    efficiency_min: float = 7.24036
    efficiency_max: float = 23.05202
    homogeneous_efficiency: float = 10.
    downlink_efficiency: float = 10.
    psd_w_hz: float = 1e-9
    noise_w_hz: float = 1e-17
    power_cap_w: float = .01
    prep_seconds_per_example: float = .001
    prep_seconds_per_step: float = .002
    prep_proposal_seconds: float = .02
    server_compute_reserve_seconds: float = 5.
    signaling_seconds: float = .006
    calibration_slack_fraction: float = 1e-10

    def validate(self):
        values = asdict(self)
        for key,v in values.items():
            if key not in ('channel_seed','homogeneous') and (not math.isfinite(v) or v <= 0):
                raise ValueError('Invalid radio parameter: '+key)
        if type(self.channel_seed) is not int or self.channel_seed < 0 or type(self.homogeneous) is not bool:
            raise ValueError('Invalid radio seed/homogeneous flag')
        if not 0 < self.target_retention <= 1 or self.efficiency_min > self.efficiency_max or self.efficiency_max > 100:
            raise ValueError('Invalid target/range')
        if self.psd_w_hz*self.bandwidth_hz > self.power_cap_w:
            raise ValueError('Power cap could bind: uncapped recovery not allowed')
        if self.calibration_slack_fraction > 1e-6:
            raise ValueError('Calibration slack must remain numerical only')


def calibrate_window(menu, beta, bandwidth, target, slack=1e-10):
    """Smallest all-EQ-feasible finite breakpoint meeting target, no scores."""
    beta = np.asarray(beta,dtype=np.float64)
    if beta.ndim!=1 or not len(beta) or not np.isfinite(beta).all() or (beta<=0).any() or not 0 < target <= 1:
        raise ValueError('Invalid calibration inputs')
    times = len(beta)*menu.costs[None,:]/(bandwidth*beta[:,None])
    breakpoints = np.unique(times)
    feasible_min = float(times.min(axis=1).max())
    def at(t):
        ix=[]
        for row in times:
            ok=np.flatnonzero(row<=t*(1+1e-12))
            if not len(ok): return None
            ix.append(int(ok[-1]))
        return tuple(menu.counts[i] for i in ix)
    lo,hi=0,len(breakpoints)-1
    while lo<hi:
        mid=(lo+hi)//2; counts=at(float(breakpoints[mid]))
        if counts is not None and float(np.mean(counts))/menu.d >= target:
            hi=mid
        else:
            lo=mid+1
    boundary=float(breakpoints[lo]); counts=at(boundary)
    if counts is None or float(np.mean(counts))/menu.d < target:
        raise ValueError('Unable to calibrate target')
    window=boundary*(1+slack)
    counts=equal_counts(menu,beta,bandwidth,window)
    return window,counts,boundary,feasible_min


@dataclass(frozen=True)
class RadioPlan:
    config: dict
    efficiencies: tuple[float, ...]
    gains: tuple[float, ...]
    window_seconds: float
    boundary_seconds: float
    equal_counts: tuple[int, ...]
    prep_seconds: tuple[float, ...]
    downlink_seconds: float
    control_reserve_seconds: float
    slot_seconds: float
    menu_id: str

    @property
    def identity(self):
        return digest(self.to_dict())

    @property
    def bandwidth(self):
        return self.config['bandwidth_hz']

    def to_dict(self):
        return asdict(self)

    def control_seconds(self, report_lengths, grant_lengths, commit_length):
        if len(report_lengths)!=len(self.efficiencies) or len(grant_lengths)!=len(self.efficiencies):
            raise ValueError('Wrong control roster')
        up=max(8*n/((self.bandwidth/len(self.efficiencies))*b) for n,b in zip(report_lengths,self.efficiencies))
        down=8*(sum(grant_lengths)+commit_length)/(self.bandwidth*self.config['downlink_efficiency'])
        return up+down+self.config['server_compute_reserve_seconds']+self.config['signaling_seconds']


def make_plan(menu, sizes, config=RadioConfig(), *, epochs=2,batch=32,efficiencies=None):
    config.validate()
    k=len(sizes)
    if not k or any(n<2 for n in sizes):
        raise ValueError('Invalid roster')
    rng=np.random.Generator(np.random.PCG64(config.channel_seed))
    beta=(np.repeat(config.homogeneous_efficiency,k) if config.homogeneous else
          np.exp(rng.uniform(np.log(config.efficiency_min),np.log(config.efficiency_max),size=k)))
    if efficiencies is not None:
        beta=np.asarray(efficiencies,dtype=np.float64)
        if beta.shape!=(k,) or not np.isfinite(beta).all() or (beta<=0).any() or (beta>100).any():
            raise ValueError('Invalid pinned spectral-efficiency vector')
    gains=np.expm1(beta*np.log(2.))*config.noise_w_hz/config.psd_w_hz
    window,counts,boundary,_=calibrate_window(menu,beta,config.bandwidth_hz,config.target_retention,config.calibration_slack_fraction)
    prep=tuple(config.prep_seconds_per_example*epochs*(n-int(n%batch==1))+
               config.prep_seconds_per_step*optimizer_steps([n],epochs,batch)+config.prep_proposal_seconds for n in sizes)
    down=8*(8*menu.d+4*menu.bn_floats+8)/(config.bandwidth_hz*config.downlink_efficiency)
    reserve=(max(8*report_bytes(menu)/((config.bandwidth_hz/k)*b) for b in beta)+
             8*(k*GRANT.size+9+(menu.d+7)//8)/(config.bandwidth_hz*config.downlink_efficiency)+
             config.server_compute_reserve_seconds+config.signaling_seconds)
    slot=down+max(prep)+reserve+window
    return RadioPlan(asdict(config),tuple(map(float,beta)),tuple(map(float,gains)),window,boundary,counts,prep,float(down),float(reserve),float(slot),menu.identity)
