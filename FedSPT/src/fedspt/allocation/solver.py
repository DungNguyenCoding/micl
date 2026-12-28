"""Full integer-domain allocation through convex-hull LP and recovery.

The compact reporting knots do NOT restrict transmitted counts. Every
non-dominated integer count is represented. The threshold acceleration skips
whole prefixes of the same greedy segment ordering as Algorithm 1.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import time
import numpy as np
from ..wireless.radio import minimum_bandwidth, maximum_count


@dataclass
class Options:
    counts: np.ndarray
    bandwidth: np.ndarray
    tail: np.ndarray


@dataclass
class Allocation:
    counts: list[int]
    bandwidth: list[float]
    objective: float
    lower_bound: float | None
    gap: float | None
    status: str
    solver_seconds: float


def options(report, gamma, payload, seconds, bandwidth):
    d=payload.dimension
    cap=maximum_count(payload,bandwidth,gamma,seconds)
    s=np.arange(0,min(cap,d-1)+1,dtype=np.int64)
    s=s[(s==0)|(payload.bits(s)<payload.bits(d))]
    if cap==d:
        s=np.r_[s,d]
    costs=minimum_bandwidth(payload.bits(s),gamma,seconds,bandwidth)
    ok=np.isfinite(costs)&(costs<=bandwidth*(1+1e-12))
    return Options(s[ok],costs[ok],report.evaluate(s[ok]))


def generic_hull(x,y):
    out=[]
    for i in range(len(x)):
        while len(out)>=2:
            a,b=out[-2:]
            if (y[b]-y[a])*(x[i]-x[b]) >= (y[i]-y[b])*(x[b]-x[a]):
                out.pop()
            else:
                break
        out.append(i)
    return np.asarray(out,dtype=int)


def convex_hull(opt):
    """Use the contiguous sparse-hull property; small instances use generic hull."""
    x,y=opt.bandwidth,opt.tail
    if len(x)<4 or len(x)<200:
        return generic_hull(x,y)
    first=1+int(np.argmax((y[0]-y[1:])/x[1:]))
    if first==len(x)-1:
        return np.array([0,first])
    # Tail is convex in count, inverse rate is convex in payload, and
    # non-dominated sparse payload is affine. Only the endpoints can skip spans.
    # The final endpoint is either dense or the final feasible sparse option.
    candidates=np.arange(first,len(x)-1)
    j=int(candidates[np.argmax((y[-1]-y[candidates])/(x[-1]-x[candidates]))])
    return np.r_[0,np.arange(first,j+1),len(x)-1]


def greedy_lp(tables, budget):
    """Return LP lower bound and all-option integer recovery (Eq. 49-52)."""
    started=time.perf_counter()
    hulls=[convex_hull(o) for o in tables]
    hx=[o.bandwidth[h] for o,h in zip(tables,hulls)]
    hy=[o.tail[h] for o,h in zip(tables,hulls)]
    eff=[(y[:-1]-y[1:])/np.diff(x) for x,y in zip(hx,hy)]
    if any(np.any(np.diff(e)>1e-8*max(1.,float(e.max()))) for e in eff if len(e)):
        # A real convexity violation is a bug, not a license for a silent heuristic.
        raise RuntimeError("Hull marginal efficiencies are not ordered")
    if sum(x[-1] for x in hx)<=budget:
        positions=[len(x)-1 for x in hx]
    else:
        scale=max((float(e[0]) for e in eff if len(e)),default=0.)
        positions=[0]*len(tables)
        if scale>0:
            low,high=0.,1.
            neg=[-e/scale for e in eff]
            for _ in range(72):
                mid=(low+high)/2
                pos=[int(np.searchsorted(ne,-mid,side="left")) for ne in neg]
                used=sum(x[p] for x,p in zip(hx,pos))
                if used<=budget:
                    high,positions=mid,pos
                else:
                    low=mid
    used=sum(x[p] for x,p in zip(hx,positions))
    shares=[float(x[p]) for x,p in zip(hx,positions)]
    lp=sum(float(y[p]) for y,p in zip(hy,positions))
    heap=[]
    for k,(p,e) in enumerate(zip(positions,eff)):
        if p<len(e):
            heapq.heappush(heap,(-float(e[p]),k,p))
    while heap and used<budget:
        ne,k,p=heapq.heappop(heap)
        dx=float(hx[k][p+1]-hx[k][p])
        dy=float(hy[k][p+1]-hy[k][p])
        remaining=max(0.,budget-used)
        if dx<=remaining:
            shares[k]=float(hx[k][p+1]);used+=dx;lp+=dy
            positions[k]=p+1
            if p+1<len(eff[k]):
                heapq.heappush(heap,(-float(eff[k][p+1]),k,p+1))
        else:
            fraction=remaining/dx
            shares[k]+=remaining
            lp+=fraction*dy
            break
    chosen=[];costs=[];obj=0.
    for o,b in zip(tables,shares):
        j=int(np.searchsorted(o.bandwidth,b,side="right")-1)
        j=max(j,0)
        chosen.append(int(o.counts[j]));costs.append(float(o.bandwidth[j]));obj+=float(o.tail[j])
    # Roundoff can place the lower bound just above the feasible value.
    lp=max(0.,min(float(lp),obj))
    if sum(costs)>budget*(1+1e-11):
        raise RuntimeError("Integer recovery violated the bandwidth budget")
    return Allocation(chosen,costs,obj,lp,max(0.,obj-lp),"lp_recovered_integer",time.perf_counter()-started)


def exact_milp(tables,budget,max_variables=10000,time_limit=30.,relative_gap=1e-8):
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import lil_matrix
    started=time.perf_counter()
    fallback=greedy_lp(tables,budget)
    n=sum(len(o.counts) for o in tables)
    if n>max_variables:
        raise ValueError(f"Exact MILP has {n} variables > configured {max_variables}; use greedy_lp or explicitly raise the cap")
    c=np.concatenate([o.tail for o in tables]);scale=max(float(c.max()),np.finfo(float).tiny)
    a=lil_matrix((len(tables)+1,n),dtype=float)
    start=0
    for k,o in enumerate(tables):
        a[k,start:start+len(o.counts)]=1
        a[-1,start:start+len(o.counts)]=o.bandwidth/budget
        start+=len(o.counts)
    result=milp(c/scale,integrality=np.ones(n),bounds=Bounds(0,1),
        constraints=LinearConstraint(a.tocsc(),np.r_[np.ones(len(tables)),-np.inf],np.ones(len(tables)+1)),
        options={"time_limit":time_limit,"mip_rel_gap":relative_gap})
    selected=fallback
    if result.x is not None:
        ix=[];start=0;valid=True
        for o in tables:
            part=result.x[start:start+len(o.counts)];j=int(np.argmax(part))
            valid &= bool(abs(part[j]-1)<1e-5 and np.sum(np.abs(part-np.eye(1,len(part),j)[0]))<1e-4)
            ix.append(j);start+=len(part)
        bw=[float(o.bandwidth[j]) for o,j in zip(tables,ix)]
        obj=sum(float(o.tail[j]) for o,j in zip(tables,ix))
        if valid and sum(bw)<=budget and obj<=fallback.objective+1e-10*max(1.,obj):
            selected=Allocation([int(o.counts[j]) for o,j in zip(tables,ix)],bw,obj,None,None,
                                "milp_tolerance_optimal" if result.status==0 else "milp_feasible_incumbent",0.)
    bound=getattr(result,"mip_dual_bound",None)
    lower=fallback.lower_bound
    if bound is not None and np.isfinite(bound):
        lower=max(lower,float(bound)*scale)
    selected.lower_bound=min(selected.objective,max(0.,lower))
    selected.gap=selected.objective-selected.lower_bound
    if selected is fallback:
        selected.status="milp_validated_lp_fallback"
    selected.solver_seconds=time.perf_counter()-started
    return selected


def allocate_joint(reports,gammas,payload,cfg,progress=None):
    start=time.perf_counter()
    w=cfg["wireless"]
    tables=[]
    for index,(report,gamma) in enumerate(zip(reports,gammas)):
        tables.append(options(report,gamma,payload,w["upload_seconds"],w["bandwidth_hz"]))
        if progress is not None and (index==0 or (index+1)%10==0 or index+1==len(reports)):
            progress(f"ALLOCATION_OPTIONS client={index+1}/{len(reports)} integer_options={len(tables[-1].counts)}")
    if cfg["allocation"]["solver"]=="milp":
        a=cfg["allocation"]
        result=exact_milp(tables,w["bandwidth_hz"],a["exact_max_variables"],a["exact_time_limit"],a["mip_relative_gap"])
    else:
        result=greedy_lp(tables,w["bandwidth_hz"])
    result.solver_seconds=time.perf_counter()-start
    return result
