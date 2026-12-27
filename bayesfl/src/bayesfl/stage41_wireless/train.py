"""Prepare ONCE -> compact reports -> grants -> sparse upload -> joint commit.

P01 fit_client, site damping and dense State.commit remain untouched. Candidate
sites, scores and pending Adam memories are cached on CPU. The original state
and its independent client mirrors remain on the protocol device.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import time
import json
import hashlib
import numpy as np
import torch
from ..stage41.protocol import Reply, Snapshot
from ..stage41.train import Engine, fit_client
from ..stage41.data import optimizer_steps
from ..stage41.runner import rng_save, rng_restore
from ..stage41_sparse.protocol import encode, SparseReply
from .scores import LocalScores, score_pair
from .reports import Menu, Grant, encode_report, upload_bytes, digest
from .allocation import SolverConfig, equal_allocate, joint_allocate, recover, Allocation
from .protocol import WirelessState
from .diagnostics import distortion

METHODS = ('EQ-KL','JOINT-KL','EQ-DN2','JOINT-DN2')


def cpu_copy(memory):
    if memory is None: return None
    return {k:(v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v) for k,v in memory.items()}


@dataclass
class Candidate:
    reply: Reply
    memory: dict
    stats: dict
    scores: LocalScores


@dataclass
class Prepared:
    snapshot: Snapshot
    candidates: list[Candidate]
    rng_before: dict
    prepare_wall_seconds: float


class WirelessEngine(Engine):
    def __init__(self,model,data,settings,menu,plan,method='EQ-KL',solver=SolverConfig()):
        settings.validate();solver.validate()
        if not settings.pvi or settings.transport!='multicast' or method not in METHODS:
            raise ValueError('Wireless engine requires multicast PVI and a primary method')
        self.model,self.data,self.settings=model,data,settings
        self.menu,self.plan,self.method,self.solver=menu,plan,method,solver
        self.state=WirelessState(model.flat_mean(),model.flat_bn(),data.sizes,pvi=True,
                                 prior_sigma=settings.prior_sigma,sigma0=settings.sigma0)
        if self.state.d!=menu.d or self.state.bn.numel()!=menu.bn_floats or len(plan.efficiencies)!=len(data.parts) or plan.menu_id!=menu.identity:
            raise ValueError('Plan/model/menu/roster mismatch')
        self.layout_id=digest(model.layout())
        self.memory=[None]*len(data.parts)
        self.last_update=torch.zeros((len(data.parts),self.state.d),dtype=torch.int32,device='cpu')
        self.pending=None
        self.last_allocation=None

    def abort(self):
        if self.pending is not None:
            rng_restore(self.pending.rng_before,self.state.bn.device)
            self.pending=None

    def prepare(self):
        if self.pending is not None:
            raise RuntimeError('Round already prepared; do not retrain for a count query')
        start=time.perf_counter();snap=self.state.snapshot('multicast')
        saved_rng=rng_save(self.state.bn.device);candidates=[]
        try:
            for cid,indices in enumerate(self.data.parts):
                site=self.state.client_site(snap,cid)
                reply,memory,stats=fit_client(self.model,snap,cid,indices,self.data.x,self.data.y,self.settings,
                                            site=site,memory=self.memory[cid])
                scores=LocalScores(score_pair(snap,*site,reply.first,reply.second))
                cached=Reply(reply.version,reply.client_id,reply.first.detach().cpu().clone(),
                             reply.second.detach().cpu().clone(),reply.bn.detach().cpu().clone())
                candidates.append(Candidate(cached,cpu_copy(memory),dict(stats),scores))
            expected=optimizer_steps(self.data.sizes,self.settings.epochs,self.settings.batch_size)
            if sum(c.stats['steps'] for c in candidates)!=expected:
                raise RuntimeError('Wrong local work before commit')
        except BaseException:
            rng_restore(saved_rng,self.state.bn.device)
            raise
        self.pending=Prepared(snap,candidates,saved_rng,time.perf_counter()-start)
        return self.pending

    def allocate(self, prepared, *, selector=None, policy=None, metric=None):
        policy0,selector0=self.method.split('-')
        selector=selector or selector0;policy=policy or policy0;metric=metric or selector
        if policy not in ('EQ','JOINT') or selector not in ('KL','DN2') or metric not in ('KL','DN2'):
            raise ValueError('Invalid selector/allocation policy')
        reports={}
        if policy=='JOINT':
            for cid,c in enumerate(prepared.candidates):
                tails=c.scores.tails(self.menu.counts,selector,metric)
                reports[cid]=encode_report(prepared.snapshot.version,cid,selector,metric,self.menu,self.layout_id,tails)
            allocation=joint_allocate(reports,version=prepared.snapshot.version,selector=selector,metric=metric,
                                      menu=self.menu,layout_id=self.layout_id,efficiencies=self.plan.efficiencies,
                                      bandwidth=self.plan.bandwidth,window=self.plan.window_seconds,solver=self.solver)
        else:
            allocation=equal_allocate(self.menu,self.plan.efficiencies,self.plan.bandwidth,self.plan.window_seconds)
        return selector,policy,metric,reports,allocation

    def finish(self, *, selector=None, policy=None, metric=None, fixed_allocation=None):
        if self.pending is None:
            raise RuntimeError('No prepared round')
        p=self.pending
        if p.snapshot.version!=self.state.version:
            raise ValueError('Stale prepared proposals')
        # State.commit replaces, rather than in-place edits, its tensor fields.
        # Preserve references for rollback if any later validation fails.
        old_fields=dict(self.state.__dict__);old_memory=self.memory;old_age=self.last_update
        try:
            if fixed_allocation is None:
                selector,policy,metric,reports,alloc=self.allocate(p,selector=selector,policy=policy,metric=metric)
            else:
                # Offline crossed-count branch only, explicitly labeled.
                selector=selector or self.method.split('-')[1];metric=metric or selector;policy='PROBE_FIXED'
                reports={};alloc=fixed_allocation
                recover(self.menu,self.plan.efficiencies,self.plan.bandwidth,self.plan.window_seconds,alloc.counts,
                        equal=alloc.status=='equal_bandwidth')
                alloc=replace(alloc,objective=None,lower_bound=None,absolute_gap=None,relative_gap=None,
                              equal_objective=None,status='crossed_counts_diagnostic',solver_status=None,
                              solver_message='Reused parent counts/bandwidth; no new optimization',solve_seconds=0.)
            k=len(p.candidates);packets=[];grants={};ids_by_client={};clients=[]
            for cid,c in enumerate(p.candidates):
                m=alloc.counts[cid]
                ids=c.scores.indices(m,selector);ids_by_client[cid]=ids
                grant=Grant(self.state.version,cid,m,alloc.bandwidths[cid],self.menu.identity,self.layout_id)
                grants[cid]=grant.encode()
                parsed=Grant.decode(grants[cid],self.state.version,cid,self.menu,self.layout_id)
                if parsed.count!=m: raise RuntimeError('Grant changed count')
                packet=encode(c.reply,ids,m)
                packets.append(SparseReply(packet.wire,packet.bn.to(self.state.bn.device)))
                nbytes=len(packet.wire)+4*packet.bn.numel()
                if nbytes!=upload_bytes(self.state.d,self.menu.bn_floats,m): raise RuntimeError('Wrong upload length')
                b=alloc.bandwidths[cid];beta=self.plan.efficiencies[cid]
                power=self.plan.config['psd_w_hz']*b
                if power>self.plan.config['power_cap_w']*(1+1e-12): raise RuntimeError('Power cap exceeded')
                clients.append({**c.stats,**c.scores.mask_metrics(ids),
                    'selected_coordinates':m,'keep_fraction':m/self.state.d,
                    'selection_core_bytes':packet.core_bytes,'upload_bytes':nbytes,
                    'score_report_bytes':len(reports.get(cid,b'')),'grant_bytes':len(grants[cid]),
                    'spectral_efficiency':beta,'bandwidth_hz':b,'upload_seconds':8*nbytes/(b*beta),
                    'transmit_power_w':power,'upload_energy_j':power*8*nbytes/(b*beta),
                    'modeled_prep_seconds':self.plan.prep_seconds[cid],
                    'menu_tails_kl_json':json.dumps(c.scores.tails(self.menu.counts,selector,'KL').tolist(),separators=(',',':')),
                    'menu_tails_dn2_json':json.dumps(c.scores.tails(self.menu.counts,selector,'DN2').tolist(),separators=(',',':')),
                    'score_report_sha256':hashlib.sha256(reports[cid]).hexdigest() if cid in reports else '',
                    'grant_sha256':hashlib.sha256(grants[cid]).hexdigest()})
            diag,components=distortion(self.state,p.snapshot,p.candidates,ids_by_client)
            for row,comps in zip(clients,components): row.update(comps)
            # All overhead is checked BEFORE mutation, budgeting the worst commit.
            report_lengths=[len(reports.get(cid,b'')) for cid in range(k)]
            grant_lengths=[len(grants[cid]) for cid in range(k)]
            worst_control=self.plan.control_seconds(report_lengths,grant_lengths,9+(self.state.d+7)//8)
            if worst_control>self.plan.control_reserve_seconds+1e-10:
                raise RuntimeError('Control reservation insufficient')
            row,accepted,decision,_=self.state.commit_wireless(p.snapshot,packets,grants,self.menu,self.layout_id)
            # Finish pending Adam only after all packets and common commit validate.
            self.memory=[c.memory for c in p.candidates]
            ages=old_age.clone();ok=accepted.cpu()
            for cid,ids in ids_by_client.items(): ages[cid,ids[ok[ids]]]=self.state.version
            self.last_update=ages
            row.update(diag)
            control=self.plan.control_seconds(report_lengths,grant_lengths,len(decision))
            active=self.plan.downlink_seconds+max(self.plan.prep_seconds)+control+max(c['upload_seconds'] for c in clients)
            if active>self.plan.slot_seconds+1e-8:
                raise RuntimeError('Active time exceeds fixed slot')
            # Headers are control in classification, but included once in data airtime.
            row.update(packet_header_bytes=8+12*k,score_report_up_bytes=sum(report_lengths),score_request_down_bytes=0,
                       allocation_down_bytes=sum(grant_lengths),csi_bytes=0,commit_down_bytes=len(decision))
            row['control_bytes']=row['packet_header_bytes']+row['score_report_up_bytes']+row['allocation_down_bytes']+row['commit_down_bytes']
            row['total_logical_down_bytes']=row['core_down_bytes']+row['bn_down_bytes']+8+row['allocation_down_bytes']+len(decision)
            row['total_logical_up_bytes']=row['core_up_bytes']+row['bn_up_bytes']+12*k+sum(report_lengths)
            row['total_logical_bytes']=row['total_logical_down_bytes']+row['total_logical_up_bytes']
            row['modeled_total_bytes']=row['total_logical_bytes']
            if row['total_logical_bytes']!=row['array_bytes']+row['control_bytes']:
                raise RuntimeError('Dynamic communication ledger does not sum')
            mu_lr,rho_lr=self.settings.lrs(p.snapshot.version)
            seen=sum(c['seen'] for c in clients)
            row.update(local_steps=sum(c['steps'] for c in clients),examples_seen=seen,mu_lr=mu_lr,rho_lr=rho_lr,
                       mean_ce=sum(c['mean_ce']*c['seen'] for c in clients)/seen,
                       local_train_accuracy=sum(c['train_accuracy']*c['seen'] for c in clients)/seen,
                       cavity_floor_fraction=sum(c['cavity_floor_coordinates'] for c in clients)/(k*self.state.d),
                       method=self.method,selector=selector,allocation_policy=policy,allocation_metric=metric,
                       allocation_objective=alloc.objective,allocation_lower_bound=alloc.lower_bound,
                       allocation_absolute_gap=alloc.absolute_gap,allocation_relative_gap=alloc.relative_gap,
                       allocation_equal_objective=alloc.equal_objective,solver_status=alloc.status,
                       solver_code=alloc.solver_status,solver_message=alloc.solver_message,
                       solver_nodes=alloc.solver_node_count,solver_wall_seconds=alloc.solve_seconds,
                       objective_scale=alloc.objective_scale,resource_slack_hz_seconds=alloc.resource_slack,
                       data_window_seconds=self.plan.window_seconds,modeled_ul_seconds=max(c['upload_seconds'] for c in clients),
                       modeled_dl_seconds=self.plan.downlink_seconds,modeled_prep_seconds=max(self.plan.prep_seconds),
                       modeled_control_seconds=control,control_reserve_seconds=self.plan.control_reserve_seconds,
                       modeled_active_seconds=active,modeled_slot_seconds=self.plan.slot_seconds,
                       modeled_idle_seconds=max(0.,self.plan.slot_seconds-active),prepare_wall_seconds=p.prepare_wall_seconds,
                       menu_id=self.menu.identity,radio_id=self.plan.identity)
            sigma=self.state.precision.rsqrt();q=torch.quantile(sigma,torch.tensor([.05,.5,.95],device=sigma.device,dtype=sigma.dtype))
            age=(self.state.version-self.last_update).double()
            row.update(sigma_q05=float(q[0]),sigma_median=float(q[1]),sigma_q95=float(q[2]),sigma_min=float(sigma.min()),
                       sigma_max=float(sigma.max()),global_precision_min=float(self.state.precision.min()),
                       global_precision_max=float(self.state.precision.max()),
                       sigma_cap_fraction=float((sigma>=self.settings.prior_sigma*(1-1e-6)).double().mean()),
                       site_age_mean=float(age.mean()),site_age_max=int(age.max()),site_never_updated_fraction=float((self.last_update==0).double().mean()))
            for key in ('total_kl','retained_kl','omitted_kl','total_dn2','retained_dn2','omitted_dn2',
                        'total_dn2_h','total_dn2_lambda','omitted_dn2_h','omitted_dn2_lambda'):
                row[key]=sum(c[key] for c in clients)
            if alloc.objective is not None and not np.isclose(row['omitted_'+metric.lower()],alloc.objective,rtol=1e-9,atol=1e-9):
                raise RuntimeError('Report objective disagrees with selected masks')
            self.last_allocation=alloc
            self.pending=None
            return row,clients
        except BaseException:
            self.state.__dict__.clear();self.state.__dict__.update(old_fields)
            self.memory=old_memory;self.last_update=old_age
            self.abort()
            raise

    def step(self):
        self.prepare()
        return self.finish()

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError('Cannot checkpoint uncommitted prepared round')
        return {**super().state_dict(),'last_update':self.last_update}

    def restore(self,saved):
        if self.pending is not None: raise RuntimeError('Abort pending round before restore')
        super().restore(saved)
        self.memory=[cpu_copy(m) for m in self.memory]
        a=saved['last_update'].cpu()
        if a.dtype!=torch.int32 or a.shape!=(len(self.memory),self.state.d) or (a<0).any() or (a>self.state.version).any():
            raise ValueError('Invalid site age checkpoint')
        self.last_update=a.clone()
