"""Unweighted finite-menu allocation. Server input is decoded reports ONLY.

All choices (including dense without bitmap) are kept. Common objective
scaling and capacity scaling do not change relative client priorities.
No implicit dependency install and no claim of all-integer-count optimality.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import time
import numpy as np
from .reports import Menu, decode_report


@dataclass(frozen=True)
class SolverConfig:
    mip_rel_gap: float = 1e-8
    node_limit: int = 10000
    time_limit: float | None = None  # node limit, not wall-clock cutoff, by default

    def validate(self):
        if not math.isfinite(self.mip_rel_gap) or not 0 <= self.mip_rel_gap <= .01:
            raise ValueError('Invalid solver tolerance')
        if type(self.node_limit) is not int or self.node_limit < 1:
            raise ValueError('Invalid node limit')
        if self.time_limit is not None and (not math.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError('Invalid time limit')


def solver_environment():
    import scipy
    from scipy.optimize import milp  # fail explicitly if unavailable
    version = 'unknown (SciPy-bundled)'
    try:
        from scipy.optimize._highspy import _core as h
        version = '.'.join(str(getattr(h, 'HIGHS_VERSION_'+x)) for x in ('MAJOR','MINOR','PATCH'))
    except ImportError:
        try:
            from scipy.optimize._highs._highs_constants import HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH
            version = f'{HIGHS_VERSION_MAJOR}.{HIGHS_VERSION_MINOR}.{HIGHS_VERSION_PATCH}'
        except ImportError:
            pass
    return dict(scipy=scipy.__version__, highs=version)


def inputs(menu, efficiencies, bandwidth, window):
    beta = np.asarray(efficiencies, dtype=np.float64)
    if beta.ndim != 1 or len(beta) == 0 or not np.isfinite(beta).all() or (beta <= 0).any():
        raise ValueError('Positive finite efficiencies required')
    if not math.isfinite(bandwidth) or not math.isfinite(window) or min(bandwidth,window) <= 0:
        raise ValueError('Positive bandwidth/window required')
    cost = menu.costs[None,:] / beta[:,None]
    cap = bandwidth*window
    if not np.isfinite(cost).all() or not math.isfinite(cap):
        raise ValueError('Nonfinite resource model')
    if float(cost.min(axis=1).sum()) > cap*(1+1e-12):
        raise ValueError('Infeasible minimum payload; no clients may be dropped')
    return beta,cost,cap


def equal_counts(menu, efficiencies, bandwidth, window):
    beta,cost,cap = inputs(menu,efficiencies,bandwidth,window)
    choices = []
    for row in cost:
        feasible = np.flatnonzero(row <= cap/len(beta)*(1+1e-12))
        if not len(feasible):
            raise ValueError('Equal-bandwidth minimum payload infeasible')
        choices.append(int(feasible[-1]))
    return tuple(menu.counts[j] for j in choices)


@dataclass
class Allocation:
    counts: tuple[int, ...]
    bandwidths: tuple[float, ...]
    objective: float | None
    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    status: str
    solver_status: int | None
    solver_message: str
    solve_seconds: float
    resource_slack: float
    upload_seconds: float
    equal_objective: float | None = None
    solver_node_count: int | None = None
    objective_scale: float = 1.

    def to_dict(self):
        return asdict(self)


def recover(menu, efficiencies, bandwidth, window, counts, *, equal=False):
    beta,cost,cap = inputs(menu,efficiencies,bandwidth,window)
    if len(counts) != len(beta) or any(type(m) is not int or m not in menu.counts for m in counts):
        raise ValueError('Invalid retained count grant')
    ix = np.array([menu.counts.index(m) for m in counts])
    q = cost[np.arange(len(beta)), ix]
    if float(q.sum()) > cap*(1+1e-10):
        raise ValueError('Allocation failed post-solve resource validation')
    b = np.repeat(bandwidth/len(beta),len(beta)) if equal else bandwidth*q/q.sum()
    times = q/b
    if (not np.isfinite(b).all() or (b <= 0).any() or b.sum() > bandwidth*(1+1e-12) or
            times.max() > window*(1+1e-10)):
        raise ValueError('Bandwidth/time post-validation failed')
    return tuple(float(x) for x in b),float(cap-q.sum()),float(times.max())


def equal_allocate(menu, efficiencies, bandwidth, window):
    counts = equal_counts(menu,efficiencies,bandwidth,window)
    b,slack,t = recover(menu,efficiencies,bandwidth,window,counts,equal=True)
    return Allocation(counts,b,None,None,None,None,'equal_bandwidth',None,'No score reports required',0.,slack,t)


def joint_allocate(reports, *, version, selector, metric, menu, layout_id,
                   efficiencies, bandwidth, window, solver=SolverConfig()):
    """Bytes in, count/bandwidth grants out. Never accepts LocalScores."""
    solver.validate()
    beta,cost,cap = inputs(menu,efficiencies,bandwidth,window)
    k,l = cost.shape
    if set(reports) != set(range(k)):
        raise ValueError('Missing/duplicate report roster')
    table = np.stack([decode_report(reports[c],version,c,selector,metric,menu,layout_id) for c in range(k)])
    return solve_table(table,menu,beta,bandwidth,window,solver)


def solve_table(table, menu, efficiencies, bandwidth, window, solver=SolverConfig()):
    """Decoded finite-menu server table; separate API for analytical tests."""
    solver.validate()
    beta,cost,cap = inputs(menu,efficiencies,bandwidth,window)
    k,l = cost.shape
    table = np.asarray(table,dtype=np.float64)
    if (table.shape != cost.shape or not np.isfinite(table).all() or (table < 0).any() or
            (table[:,-1] != 0).any() or (np.diff(table,axis=1) > 0).any()):
        raise ValueError('Invalid menu objective table')
    start = time.perf_counter()
    try:
        eq = equal_counts(menu,beta,bandwidth,window)
    except ValueError:
        eq = None
    fallback = eq or tuple(menu.counts[int(j)] for j in cost.argmin(axis=1))
    def objective(counts):
        return float(math.fsum(table[c,menu.counts.index(m)] for c,m in enumerate(counts)))
    fallback_obj = objective(fallback)
    equal_obj = objective(eq) if eq is not None else None
    scale = float(table.max()) or 1.
    if not math.isfinite(fallback_obj):
        raise FloatingPointError('Nonfinite aggregate objective')
    # Analytical shortcuts have exact lower bound 0, with no MILP call.
    dense = tuple([menu.d]*k)
    if float(cost[:,-1].sum()) <= cap*(1+1e-12):
        chosen,status,message,lower,code,nodes = dense,'optimal_over_menu','All-dense feasible',0.,0,0
    elif fallback_obj == 0:
        chosen,status,message,lower,code,nodes = fallback,'optimal_over_menu','Zero nonnegative objective',0.,0,0
    else:
        from scipy.optimize import milp, Bounds, LinearConstraint
        from scipy.sparse import coo_matrix
        n = k*l
        cols = np.arange(n,dtype=np.int32)
        rows = np.repeat(np.arange(k,dtype=np.int32),l)
        matrix = coo_matrix((np.r_[np.ones(n),cost.ravel()/cap],
                            (np.r_[rows,np.full(n,k,dtype=np.int32)],np.r_[cols,cols])),shape=(k+1,n)).tocsc()
        options = dict(presolve=True,mip_rel_gap=solver.mip_rel_gap,node_limit=solver.node_limit)
        if solver.time_limit is not None:
            options['time_limit'] = solver.time_limit
        result = milp((table/scale).ravel(),integrality=np.ones(n,dtype=np.int32),
                      bounds=Bounds(np.zeros(n),np.ones(n)),
                      constraints=LinearConstraint(matrix,np.r_[np.ones(k),-np.inf],np.r_[np.ones(k),1.]),
                      options=options)
        code = int(result.status)
        message = str(result.message)
        nodes_raw = getattr(result,'mip_node_count',None)
        nodes = None if nodes_raw is None else int(nodes_raw)
        raw_bound = getattr(result,'mip_dual_bound',None)
        lower = 0. if raw_bound is None or not math.isfinite(float(raw_bound)) else max(0.,float(raw_bound)*scale)
        chosen = fallback
        valid_solver = False
        if result.x is not None and np.isfinite(result.x).all():
            x = result.x.reshape(k,l)
            rounded = np.rint(x)
            if np.max(np.abs(x-rounded)) <= 1e-5 and np.all(rounded.sum(axis=1)==1) and np.all((rounded==0)|(rounded==1)):
                proposal = tuple(menu.counts[int(j)] for j in rounded.argmax(axis=1))
                try:
                    recover(menu,beta,bandwidth,window,proposal)
                    if objective(proposal) <= fallback_obj:
                        chosen = proposal
                        valid_solver = True
                except ValueError:
                    pass
        obj = objective(chosen)
        # Never silently make an invalid bound look like a certificate.
        if lower > obj + 1e-7*max(scale,obj,1e-300):
            raise RuntimeError('Solver lower bound exceeds validated feasible objective')
        lower = min(lower,obj)  # only within floating bound tolerance above
        gap = obj-lower
        rel = gap/max(abs(obj),1e-300)
        if valid_solver and code == 0 and rel <= max(solver.mip_rel_gap,1e-7):
            status = 'tolerance_optimal_over_menu'
        else:
            status = 'feasible_incumbent' if valid_solver else 'feasible_fallback'
            if not valid_solver:
                message += '; returned validated fallback (equal share when available)'
    obj = objective(chosen)
    b,slack,t = recover(menu,beta,bandwidth,window,chosen)
    absolute = max(0.,obj-lower)
    relative = 0. if obj==0 and absolute==0 else absolute/max(abs(obj),1e-300)
    return Allocation(chosen,b,obj,lower,absolute,relative,status,code,message,
                      time.perf_counter()-start,slack,t,equal_obj,nodes,scale)
