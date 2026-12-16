"""Unchanged Stage 41 fit_client; sparse transmission AFTER damped proposal."""
from __future__ import annotations
import torch
from ..stage41.train import Engine, fit_client
from ..stage41.data import optimizer_steps
from .protocol import SparseState, keep_count, kl_scores, select_indices, encode


class SparseEngine(Engine):
    def __init__(self,model,data,settings,ratio,selector):
        settings.validate()
        if not settings.pvi or settings.transport!='multicast':
            raise ValueError('Sparse engine requires multicast PVI')
        self.model,self.data,self.settings=model,data,settings
        self.state=SparseState(model.flat_mean(),model.flat_bn(),data.sizes,pvi=True,
                               prior_sigma=settings.prior_sigma,sigma0=settings.sigma0)
        self.memory=[None]*len(data.parts)
        self.m=keep_count(self.state.d,ratio)
        if selector not in ('kl','random','all') or (selector=='all' and self.m!=self.state.d):
            raise ValueError('Invalid selector')
        self.selector=selector

    def step(self):
        s=self.settings; snap=self.state.snapshot(s.transport)
        packets=[]; memories=[]; clients=[]
        for k,indices in enumerate(self.data.parts):
            site=self.state.client_site(snap,k)
            reply,memory,stats=fit_client(self.model,snap,k,indices,self.data.x,self.data.y,s,site=site,memory=self.memory[k])
            # Dense limit avoids selection, score arithmetic and all selector RNG.
            if self.m==self.state.d:
                ids=torch.arange(self.state.d,device=snap.mean.device)
                total_kl=kept_kl=None
            else:
                try:
                    scores=kl_scores(snap,*site,reply.first,reply.second)
                except FloatingPointError as exc:
                    raise FloatingPointError(f'Round {snap.version+1}, client {k}: {exc}') from exc
                ids=select_indices(scores,self.m,self.selector,seed=s.seed,version=snap.version,client_id=k)
                total_kl=float(scores.sum());kept_kl=float(scores[ids].sum())
            packet=encode(reply,ids,self.m)
            stats.update(selected_coordinates=self.m,selection_core_bytes=packet.core_bytes,
                         candidate_kl_sum=total_kl,retained_kl_sum=kept_kl)
            packets.append(packet);memories.append(memory);clients.append(stats)
        row=self.state.commit_sparse(snap,packets,self.m)
        self.memory=memories
        expected=optimizer_steps(self.data.sizes,s.epochs,s.batch_size)
        if sum(c['steps'] for c in clients)!=expected:
            raise RuntimeError('Local optimizer-step ledger mismatch')
        mu_lr,rho_lr=s.lrs(snap.version)
        seen=sum(c['seen'] for c in clients)
        row.update(local_steps=expected,examples_seen=seen,mu_lr=mu_lr,rho_lr=rho_lr,
                   mean_ce=sum(c['mean_ce']*c['seen'] for c in clients)/seen,
                   local_train_accuracy=sum(c['train_accuracy']*c['seen'] for c in clients)/seen,
                   cavity_floor_fraction=sum(c['cavity_floor_coordinates'] for c in clients)/(len(clients)*self.state.d))
        if self.m<self.state.d:
            total=sum(c['candidate_kl_sum'] for c in clients);kept=sum(c['retained_kl_sum'] for c in clients)
            row.update(candidate_kl_sum=total,retained_kl_sum=kept,
                       retained_kl_fraction=kept/total if total>0 else 1.)
        sigma=self.state.precision.rsqrt()
        q=torch.quantile(sigma,torch.tensor([.05,.5,.95],dtype=sigma.dtype,device=sigma.device))
        row.update(sigma_q05=float(q[0]),sigma_median=float(q[1]),sigma_q95=float(q[2]),sigma_min=float(sigma.min()),sigma_max=float(sigma.max()),
                   sigma_cap_fraction=float((sigma>=s.prior_sigma*(1-1e-6)).double().mean()),
                   global_precision_min=float(self.state.precision.min()),global_precision_max=float(self.state.precision.max()))
        return row,clients
