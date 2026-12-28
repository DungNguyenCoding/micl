"""One common train -> score -> report -> allocate -> transmit -> commit engine."""
from __future__ import annotations
import math
import time
import numpy as np
import torch
from ..methods import get_method
from ..learning.local import fit_client, learning_rates
from ..selection.scores import all_scores, rank, select, fisher_energy
from ..reporting.interpolation import make_report, encode_report, decode_report
from ..wireless.radio import Payload, channel_trace, maximum_count, rate
from ..allocation.solver import allocate_joint, Allocation
from ..datasets.partition import optimizer_steps
from ..utils.randomness import keyed_seed
from .protocol import initial_state, encode_packet, commit


class Engine:
    def __init__(self,model,data,cfg,method,seed,log=print):
        self.model,self.data,self.cfg=model,data,cfg
        self.method=get_method(method);self.method_id=method;self.seed=seed;self.log=log
        self.state=initial_state(model,data.sizes,cfg)
        self.d=len(self.state["mean"])
        self.payload=Payload(self.d,2 if model.bayesian else 1,len(self.state["bn"]),cfg["wireless"]["payload_mode"])

    def step(self,reference=None):
        start=time.perf_counter();cfg=self.cfg;s=self.state;m=self.method
        r=s["round"]+1;k=len(self.data.parts)
        self.log(f"ROUND_START round={r} method={self.method_id} clients={k}")
        prepared=[];score_time=0.;report_time=0.;report_bytes=0;reports=[]
        for client in range(k):
            candidate=fit_client(self.model,s,client,self.data,cfg,self.seed,s["memory"][client])
            before=time.perf_counter()
            if self.model.bayesian:
                scores=all_scores(s["mean"],s["precision"],candidate["dh"],candidate["dl"])
            else:
                scores={"magnitude":candidate["dh"].numpy().astype(float)**2}
            if m.selector=="random":
                rng=np.random.default_rng(keyed_seed("mask",self.seed,r,client))
                order=rng.permutation(self.d)
            elif m.selector=="all":
                order=np.arange(self.d)
            else:
                order=rank(scores[m.selector])
            candidate.update(scores=scores,order=order)
            score_time+=time.perf_counter()-before
            if m.allocation=="joint":
                before=time.perf_counter()
                rc=cfg["reporting"]
                report,rs=make_report(scores[m.selector][order],rc["mode"],rc["segments"],r,client,rc["relative_tolerance"])
                wire=encode_report(report)
                # The allocation API receives only the decoded compact report.
                reports.append(decode_report(wire,r,client,self.d))
                report_bytes+=len(wire);candidate["stats"].update(rs)
                report_time+=time.perf_counter()-before
            prepared.append(candidate)
            interval=cfg["training"]["client_progress_every"]
            if client==0 or (client+1)%interval==0 or client+1==k:
                self.log(f"CLIENT_DONE round={r} client={client+1}/{k} fit_seconds={candidate['stats']['local_fit_wall_seconds']:.3f}")
        prepare_time=time.perf_counter()-start
        gamma,dist,gain=channel_trace(cfg,k,r)
        w=cfg["wireless"];B=w["bandwidth_hz"];seconds=w["upload_seconds"]
        eqcounts=[maximum_count(self.payload,B/k,g,seconds) for g in gamma]
        self.log(f"ALLOCATION_START round={r} policy={m.allocation}")
        if m.allocation=="joint":
            allocation=allocate_joint(reports,gamma,self.payload,cfg,self.log)
        elif m.allocation=="matched":
            if reference is None or len(reference)!=k:
                raise ValueError("Matched selector requires a verified FedSPT count trace")
            counts=[int(row["transmitted_count"]) for row in reference]
            bw=[float(row["bandwidth_hz"]) for row in reference]
            if any(abs(float(row["gamma"])/g-1)>1e-10 for row,g in zip(reference,gamma)):
                raise ValueError("Reference channels differ")
            allocation=Allocation(counts,bw,0.,None,None,"reference_count_replay",0.)
        elif m.allocation=="equal":
            allocation=Allocation(eqcounts,[B/k]*k,0.,None,None,"equal_bandwidth",0.)
        elif m.allocation=="full_equal":
            allocation=Allocation([self.d if c==self.d else 0 for c in eqcounts],[B/k]*k,0.,None,None,"full_or_silent",0.)
        elif m.allocation in ("unconstrained","fixed"):
            count=self.d if m.allocation=="unconstrained" else math.ceil(self.d*cfg["training"]["keep_fraction"])
            allocation=Allocation([count]*k,[0.]*k,0.,None,None,"error_free_reference",0.)
        else:
            raise ValueError("Unknown allocation policy")
        constrained=m.allocation not in ("unconstrained","fixed")
        counts,bw=allocation.counts,allocation.bandwidth
        if constrained:
            if sum(bw)>B*(1+1e-10):
                raise RuntimeError("Bandwidth budget violated")
            for count,b,g in zip(counts,bw,gamma):
                if float(self.payload.bits(count))>seconds*float(rate(b,g))*(1+1e-10)+1e-7:
                    raise RuntimeError("Payload deadline violated")
        self.log(f"ALLOCATION_DONE round={r} status={allocation.status} seconds={allocation.solver_seconds:.3f} active={sum(c>0 for c in counts)}/{k}")
        packets=[];clients=[];om_h=np.zeros(self.d);om_l=np.zeros(self.d)
        transmitted_h=np.zeros(self.d);transmitted_l=np.zeros(self.d)
        local_fisher=local_dn2=total_fisher=0.;estimated_tail=equal_tail=0.
        for client,(candidate,count,b) in enumerate(zip(prepared,counts,bw)):
            selected=select(candidate["order"],count)
            mask=np.ones(self.d,dtype=bool);mask[selected]=False
            a=candidate["dh"].numpy();dl=candidate["dl"]
            dl=None if dl is None else dl.numpy()
            packet=encode_packet(r,client,self.d,selected,a,dl,candidate["bn"].numpy())
            packets.append(packet)
            cr=dict(candidate["stats"],transmitted_count=count,retention=count/self.d,bandwidth_hz=b,
                    gamma=float(gamma[client]),channel_gain=float(gain[client]),distance_m=float(dist[client]),
                    core_payload_bits=int(self.payload.core_bits(count)),budgeted_payload_bits=int(self.payload.bits(count)),
                    serialized_packet_bytes=len(packet),modeled_upload_seconds=(float(self.payload.bits(count))/float(rate(b,gamma[client]))) if constrained and count else 0.)
            if self.model.bayesian:
                sc=candidate["scores"]
                for metric,values in sc.items():
                    cr["total_"+metric]=float(values.sum())
                    cr["omitted_"+metric]=float(values[mask].sum())
                total_fisher+=cr["total_fisher"];local_fisher+=cr["omitted_fisher"];local_dn2+=cr["omitted_euclidean"]
                om_h+=np.where(mask,a,0.);om_l+=np.where(mask,dl,0.)
                transmitted_h+=np.where(mask,0.,a);transmitted_l+=np.where(mask,0.,dl)
            if m.allocation=="joint":
                cr["estimated_omitted_score"]=float(reports[client].evaluate(count))
                cr["same_state_equal_estimated_tail"]=float(reports[client].evaluate(eqcounts[client]))
                # Local diagnostic only, not accessible by server allocator.
                cr["same_state_equal_true_tail"]=float(candidate["scores"][m.selector][candidate["order"][eqcounts[client]:]].sum())
                estimated_tail+=cr["estimated_omitted_score"];equal_tail+=cr["same_state_equal_estimated_tail"]
            clients.append(cr)
        self.log(f"COMMIT_START round={r}")
        new,accepted=commit(s,packets,counts,cfg,self.model.bayesian)
        new["memory"]=[p["memory"] for p in prepared]
        expected=optimizer_steps(self.data.sizes,cfg["learning"]["epochs"],cfg["learning"]["batch_size"])
        if sum(c["local_steps"] for c in clients)!=expected:
            raise RuntimeError("Incorrect local work ledger")
        mu_lr,rho_lr=learning_rates(cfg,s["round"])
        denom=sum(c["examples_seen"] for c in clients)
        rejected=(~accepted).numpy()
        side_count=len(s["bn"])
        up=sum(len(p) for p in packets)
        down=(8*self.d+4*side_count if self.model.bayesian else 4*self.d+4*side_count)+8
        # Logical grant metadata is modeled, not a physical network implementation.
        grants=20*k if constrained else 0
        commit_bytes=9+((self.d+7)//8 if rejected.any() else 0)
        row={"round":r,"method":self.method_id,"local_steps":expected,"examples_seen":denom,
             "mean_ce":sum(c["mean_ce"]*c["examples_seen"] for c in clients)/denom,
             "local_train_accuracy":sum(c["local_train_accuracy"]*c["examples_seen"] for c in clients)/denom,
             "mu_lr":mu_lr,"rho_lr":rho_lr if self.model.bayesian else 0.,
             "mean_retention":float(np.mean(counts)/self.d),"min_retention":min(counts)/self.d,"max_retention":max(counts)/self.d,
             "active_clients":sum(c>0 for c in counts),"rejected_coordinates":int(rejected.sum()),
             "cavity_floor_coordinates":sum(c["cavity_floor_coordinates"] for c in clients),
             "core_uplink_bits":sum(c["core_payload_bits"] for c in clients),
             "serialized_uplink_bytes":up,"broadcast_bytes":down,"score_report_bytes":report_bytes,
             "grant_bytes":grants,"commit_bytes":commit_bytes,"total_logical_bytes":up+down+report_bytes+grants+commit_bytes,
             "modeled_upload_budget_seconds":seconds if constrained else None,
             "modeled_upload_seconds":max(c["modeled_upload_seconds"] for c in clients) if constrained else None,
             "bandwidth_used_hz":sum(bw) if constrained else None,
             "allocation_status":allocation.status,"estimated_allocation_objective":allocation.objective if m.allocation=="joint" else None,
             "allocation_lower_bound":allocation.lower_bound,"allocation_absolute_gap":allocation.gap,
             "same_state_equal_estimated_tail":equal_tail if m.allocation=="joint" else None,
             "prepare_wall_seconds":prepare_time,"local_training_wall_seconds":sum(c["local_fit_wall_seconds"] for c in clients),
             "scoring_wall_seconds":score_time,"reporting_wall_seconds":report_time,"allocation_wall_seconds":allocation.solver_seconds,
             "site_age_mean":float(new["site_age"].double().mean()),"site_never_updated_fraction":float((~new["site_seen"]).double().mean()),
             "radio_constrained":constrained,"payload_mode":w["payload_mode"]}
        if self.model.bayesian:
            energy=fisher_energy(s["mean"],s["precision"],om_h,om_l)
            rejectenergy=fisher_energy(s["mean"],s["precision"],np.where(rejected,transmitted_h,0),np.where(rejected,transmitted_l,0))
            sig=new["precision"].rsqrt()
            row.update(omitted_fisher=local_fisher,total_fisher=total_fisher,omitted_euclidean=local_dn2,
                       aggregate_omitted_fisher=energy,fisher_bound=k*local_fisher,
                       fisher_cancellation_ratio=energy/(k*local_fisher) if local_fisher>0 else 0.,
                       rejection_fisher=rejectenergy,damping=cfg["learning"]["damping"],
                       sigma_median=float(sig.median()),sigma_min=float(sig.min()),sigma_max=float(sig.max()))
            if energy>k*local_fisher*(1+1e-9)+1e-10:
                raise RuntimeError("Omitted Fisher inequality violated")
        row["round_wall_seconds"]=time.perf_counter()-start
        # Atomic logical commit: this is the only mutation of authoritative state.
        self.state=new
        self.log(f"COMMIT_DONE round={r} rejected={int(rejected.sum())}")
        return row,clients
