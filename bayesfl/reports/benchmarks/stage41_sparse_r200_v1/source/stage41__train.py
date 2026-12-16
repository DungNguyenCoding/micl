"""Stage 41 split local update and deterministic comparator.

The stochastic loss is CE + beta/n_k * KL with detached mean in KL.
Fresh momentum SGD acts on means + BN; the exact mean prox is outside its
momentum buffer. Adam's moments (not rho values) persist per logical client.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import torch
from torch.nn import functional as F
from .model import flatten
from .protocol import State, Reply, cavity, site_proposal, finite
from .data import optimizer_steps


@dataclass(frozen=True)
class Settings:
    method: str = 'pvi_vi'
    transport: str = 'multicast'
    seed: int = 0
    epochs: int = 2
    batch_size: int = 32
    mu_lr: float = .08
    rho_lr: float = .001
    momentum: float = .9
    beta: float = .1
    prior_sigma: float = .05
    sigma0: float = .01
    damping: float = .03
    sched_rounds: int = 500
    lr_min_frac: float = .01
    fedavg_weight_decay: float = 0.

    def validate(self):
        if self.method not in ('pvi_vi','fedavg') or self.transport not in ('multicast','reference'):
            raise ValueError('Unknown method/transport')
        if self.epochs not in range(1,11) or self.batch_size < 2 or self.seed < 0 or self.sched_rounds < 1:
            raise ValueError('Invalid epochs/batch/seed/schedule')
        if not all(math.isfinite(v) for v in (self.mu_lr,self.rho_lr,self.momentum,self.beta,self.prior_sigma,self.sigma0,self.damping,self.lr_min_frac,self.fedavg_weight_decay)):
            raise ValueError('Nonfinite settings')
        if min(self.mu_lr,self.rho_lr,self.beta,self.sigma0) <= 0 or not self.sigma0<self.prior_sigma or not 0<self.damping<=1 or not 0<self.lr_min_frac<=1 or not 0<=self.momentum<1 or self.fedavg_weight_decay<0:
            raise ValueError('Invalid optimizer/prior settings')
        if self.method=='pvi_vi' and self.fedavg_weight_decay!=0:
            raise ValueError('Stage 41 PVI does not use weight decay')

    @property
    def pvi(self):
        return self.method=='pvi_vi'

    def lrs(self, version):
        # version=0 for the first training round, independent of run horizon.
        f=self.lr_min_frac+(1-self.lr_min_frac)*.5*(1+math.cos(math.pi*min(version,self.sched_rounds)/self.sched_rounds))
        return self.mu_lr*f,self.rho_lr*f


@torch.no_grad()
def proximal_mean_step(params, cavity_mean, cavity_precision, lr, coef):
    sizes=[p.numel() for p in params]
    for p,cm,ct in zip(params,cavity_mean.split(sizes),cavity_precision.split(sizes)):
        a=(lr*coef*ct).to(p.dtype).view_as(p)
        p.copy_((p+a*cm.to(p.dtype).view_as(p))/(1+a))


def kl_detached_mean(means,rhos,cavity_mean,cavity_precision):
    mu=flatten(means).detach()
    var=F.softplus(flatten(rhos)).square()
    cm=cavity_mean.to(mu.dtype)
    ct=cavity_precision.to(mu.dtype)
    ratio=ct*var
    return .5*(ratio + ct*(mu-cm).square()-1-ratio.log()).sum()


def restore_adam(params, lr, memory):
    opt=torch.optim.Adam(params,lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    if memory is not None:
        sizes=[p.numel() for p in params]
        if memory['exp_avg'].numel()!=sum(sizes) or memory['exp_avg_sq'].numel()!=sum(sizes) or int(memory['step'])<1:
            raise ValueError('Invalid per-client Adam memory')
        for p,m,v in zip(params,memory['exp_avg'].split(sizes),memory['exp_avg_sq'].split(sizes)):
            opt.state[p]={'step':torch.tensor(float(memory['step']),dtype=torch.float32,device='cpu'),
                          'exp_avg':m.reshape_as(p).clone().to(p), 'exp_avg_sq':v.reshape_as(p).clone().to(p)}
    return opt


def save_adam(opt, params):
    steps=[int(opt.state[p]['step'].item()) for p in params]
    if len(set(steps))!=1:
        raise ValueError('Unexpected unequal Adam step counters')
    result=dict(step=steps[0],exp_avg=flatten([opt.state[p]['exp_avg'] for p in params]).detach(),
                exp_avg_sq=flatten([opt.state[p]['exp_avg_sq'] for p in params]).detach())
    finite(result['exp_avg'],result['exp_avg_sq'])
    return result


def fit_client(model,snapshot,client_id,indices,x,y,settings,*,site=None,memory=None):
    if model.bayesian != settings.pvi:
        raise ValueError('Wrong local model family')
    n=indices.numel()
    mu_lr,rho_lr=settings.lrs(snapshot.version)
    model.load_global(snapshot.mean,snapshot.precision,snapshot.bn)
    model.train()
    means=model.means(); rhos=model.rhos()
    # New momentum state every fit. No KL gradients enter the mean momentum.
    opt_mu=torch.optim.SGD(means+model.bn_affine(),lr=mu_lr,momentum=settings.momentum,
                          weight_decay=0. if settings.pvi else settings.fedavg_weight_decay,
                          nesterov=False,dampening=0.)
    initial_momentum_entries=len(opt_mu.state)
    opt_rho=None; cm=ct=None; cavity_floor=0
    adam_before=0 if memory is None else int(memory['step'])
    if settings.pvi:
        if site is None:
            raise ValueError('Missing retained client site')
        cm,ct,cavity_floor=cavity(snapshot,*site,settings.prior_sigma**-2)
        opt_rho=restore_adam(rhos,rho_lr,memory)
    steps=seen=correct=0
    ce_sum=kl_sum=0.
    coef=settings.beta/n
    for _ in range(settings.epochs):
        order=indices[torch.randperm(n,device=indices.device)]
        for ids in order.split(settings.batch_size):
            if ids.numel()==1:
                continue
            opt_mu.zero_grad(set_to_none=True)
            if opt_rho is not None:
                opt_rho.zero_grad(set_to_none=True)
            logits=model(x[ids],sample=settings.pvi)
            ce=F.cross_entropy(logits,y[ids],reduction='mean')
            kl=kl_detached_mean(means,rhos,cm,ct) if settings.pvi else ce.new_zeros(())
            loss=ce+coef*kl
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f'Nonfinite client {client_id} loss')
            loss.backward()
            opt_mu.step()
            if opt_rho is not None:
                proximal_mean_step(means,cm,ct,mu_lr,coef)
                opt_rho.step()
            b=int(ids.numel()); seen+=b; steps+=1
            ce_sum+=float(ce.detach())*b; kl_sum+=float(kl.detach())*b
            correct+=int((logits.detach().argmax(1)==y[ids]).sum())
    if steps!=optimizer_steps([n],settings.epochs,settings.batch_size):
        raise RuntimeError('Unexpected local step count')
    mean=model.flat_mean(); bn=model.flat_bn()
    finite(mean,bn)
    if settings.pvi:
        lam=model.flat_precision()
        finite(lam)
        if not (lam>0).all():
            raise FloatingPointError('Improper local precision')
        a,t=site_proposal(*site,mean.double(),lam,cm,ct,settings.damping)
        next_memory=save_adam(opt_rho,rhos)
        if next_memory['step']!=adam_before+steps:
            raise RuntimeError('Per-client Adam history lost')
    else:
        a,t=mean,None
        next_memory=None
    reply=Reply(snapshot.version,client_id,a,t,bn)
    return reply,next_memory,dict(round=snapshot.version+1,client_id=client_id,n=n,steps=steps,seen=seen,
        mean_ce=ce_sum/seen,mean_kl=kl_sum/seen,train_accuracy=correct/seen,
        adam_step_before=adam_before,adam_step_after=0 if next_memory is None else next_memory['step'],
        mean_sgd_initial_momentum_entries=initial_momentum_entries,cavity_floor_coordinates=cavity_floor)


class Engine:
    def __init__(self,model,data,settings):
        settings.validate()
        self.model,self.data,self.settings=model,data,settings
        self.state=State(model.flat_mean(),model.flat_bn(),data.sizes,pvi=settings.pvi,
                         prior_sigma=settings.prior_sigma,sigma0=settings.sigma0)
        self.memory=[None]*len(data.parts)

    def step(self):
        s=self.settings
        snap=self.state.snapshot(s.transport)
        replies=[]; memories=[]; clients=[]
        for k,indices in enumerate(self.data.parts):
            site=self.state.client_site(snap,k) if s.pvi else None
            reply,memory,stats=fit_client(self.model,snap,k,indices,self.data.x,self.data.y,s,site=site,memory=self.memory[k])
            replies.append(reply); memories.append(memory); clients.append(stats)
        stats=self.state.commit(snap,replies,transport=s.transport)
        self.memory=memories
        expected=optimizer_steps(self.data.sizes,s.epochs,s.batch_size)
        if sum(c['steps'] for c in clients)!=expected:
            raise RuntimeError('Local optimizer-step ledger mismatch')
        mu_lr,rho_lr=s.lrs(snap.version)
        stats.update(local_steps=expected,examples_seen=sum(c['seen'] for c in clients),mu_lr=mu_lr,
                     rho_lr=rho_lr if s.pvi else None,mean_ce=sum(c['mean_ce']*c['seen'] for c in clients)/sum(c['seen'] for c in clients),
                     local_train_accuracy=sum(c['train_accuracy']*c['seen'] for c in clients)/sum(c['seen'] for c in clients),
                     cavity_floor_fraction=sum(c['cavity_floor_coordinates'] for c in clients)/(len(clients)*self.state.d))
        if s.pvi:
            sigma=self.state.precision.rsqrt()
            q=torch.quantile(sigma,torch.tensor([.05,.5,.95],dtype=sigma.dtype,device=sigma.device))
            stats.update(sigma_q05=float(q[0]),sigma_median=float(q[1]),sigma_q95=float(q[2]),sigma_min=float(sigma.min()),sigma_max=float(sigma.max()),
                         sigma_cap_fraction=float((sigma>=s.prior_sigma*(1-1e-6)).double().mean()),
                         global_precision_min=float(self.state.precision.min()),global_precision_max=float(self.state.precision.max()))
        return stats,clients

    def state_dict(self):
        return {'state':self.state.state_dict(),'adam':self.memory}

    def restore(self,saved):
        self.state.restore(saved['state'])
        mem=saved['adam']
        if len(mem)!=len(self.data.parts):
            raise ValueError('Adam roster mismatch')
        for n,m in zip(self.data.sizes,mem):
            if self.settings.pvi and self.state.version>0:
                expected=self.state.version*optimizer_steps([n],self.settings.epochs,self.settings.batch_size)
                if m is None or m['step']!=expected or m['exp_avg'].shape!=(self.state.d,) or m['exp_avg_sq'].shape!=(self.state.d,):
                    raise ValueError('Adam memory step/layout mismatch')
                finite(m['exp_avg'],m['exp_avg_sq'])
            elif m is not None:
                raise ValueError('Unexpected Adam memory')
        self.memory=mem
