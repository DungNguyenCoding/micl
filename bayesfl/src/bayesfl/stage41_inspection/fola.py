"""Stage41-layout adaptation of the existing paper_reference FOLA equations.

Raw omega (possibly zero) is NOT a proper Gaussian precision at initialization.
Train the deterministic mean; deterministic BN is excluded from FOLA curvature.
"""
import math
import torch
from torch.nn import functional as F
from bayesfl.stage41.model import flatten
from bayesfl.stage41.protocol import Snapshot, Reply, finite, nbytes, encode_commit
from bayesfl.stage41.data import optimizer_steps

# From the archived selected CIFAR FOLA resolved_config.yaml, not a new sweep.
LAMBDA = .01
OMEGA0 = 0.
EPS = 1e-5


def curvature_step(omegas, grads, batch, n):
    for o,g in zip(omegas,grads):
        if g is not None:
            o.add_(g.detach().square(),alpha=batch/n)


def prior_term(params, global_means, global_omegas, round_number):
    return sum((o*(p-m).square()).sum() for p,m,o in zip(params,global_means,global_omegas))*(.5/round_number)


def aggregate(replies, sizes):
    total=sum(sizes)
    w=[n/total for n in sizes]
    omega=sum((a*r.second.double() for a,r in zip(w,replies)),torch.zeros_like(replies[0].second,dtype=torch.float64))
    eta=sum((a*r.first.double()*r.second.double() for a,r in zip(w,replies)),torch.zeros_like(omega))
    bn=sum((a*r.bn.double() for a,r in zip(w,replies)),torch.zeros_like(replies[0].bn,dtype=torch.float64))
    mu=(eta/(omega+EPS)).float();omega=omega.float();bn=bn.float()
    finite(mu,omega,bn)
    if (omega<0).any(): raise FloatingPointError('Negative raw FOLA omega')
    return mu,omega,bn


def fit(model,snap,cid,indices,x,y,settings):
    n=indices.numel(); r=snap.version+1
    lr,_=settings.lrs(snap.version)
    model.load_global(snap.mean,None,snap.bn);model.train()
    params=model.means();sizes=[p.numel() for p in params]
    gmeans=[v.view_as(p) for v,p in zip(snap.mean.split(sizes),params)]
    gomega=[v.view_as(p) for v,p in zip(snap.precision.split(sizes),params)]
    omega=[v.clone() for v in gomega]
    opt=torch.optim.SGD(params+model.bn_affine(),lr=lr,momentum=settings.momentum,weight_decay=0.)
    steps=seen=correct=0; ce_sum=prior_sum=0.
    for _ in range(settings.epochs):
        for ids in indices[torch.randperm(n,device=indices.device)].split(settings.batch_size):
            b=ids.numel()
            if b==1: continue
            opt.zero_grad(set_to_none=True)
            logits=model(x[ids],sample=False)
            ce=F.cross_entropy(logits,y[ids],reduction='mean')
            grads=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
            curvature_step(omega,grads,b,n)
            prior=prior_term(params,gmeans,gomega,r)
            loss=ce+LAMBDA*prior
            if not torch.isfinite(loss).item(): raise FloatingPointError('Nonfinite FOLA loss')
            loss.backward();opt.step()
            steps+=1;seen+=b;correct+=int((logits.detach().argmax(1)==y[ids]).sum())
            ce_sum+=float(ce.detach())*b;prior_sum+=float(prior.detach())*b
    if steps!=optimizer_steps([n],settings.epochs,settings.batch_size): raise RuntimeError('FOLA step mismatch')
    mu=model.flat_mean(); om=flatten(omega).detach();bn=model.flat_bn()
    finite(mu,om,bn)
    if (om<0).any(): raise FloatingPointError('Negative FOLA omega')
    return Reply(snap.version,cid,mu,om,bn),dict(round=r,client_id=cid,n=n,steps=steps,seen=seen,
                 mean_ce=ce_sum/seen,mean_prior=prior_sum/seen,train_accuracy=correct/seen,
                 omega_min=float(om.min()),omega_max=float(om.max()))


class FolaEngine:
    def __init__(self,model,data,settings):
        if model.bayesian or any(n<2 for n in data.sizes): raise ValueError('FOLA model/roster mismatch')
        self.model,self.data,self.settings=model,data,settings
        self.version=0;self.mean=model.flat_mean();self.omega=torch.full_like(self.mean,OMEGA0);self.bn=model.flat_bn()

    def step(self):
        snap=Snapshot(self.version,self.mean.clone(),self.omega.clone(),self.bn.clone())
        replies=[];clients=[]
        for k,ids in enumerate(self.data.parts):
            reply,c=fit(self.model,snap,k,ids,self.data.x,self.data.y,self.settings)
            replies.append(reply);clients.append(c)
        if [r.client_id for r in replies]!=list(range(len(self.data.parts))) or any(r.version!=self.version for r in replies):
            raise RuntimeError('Invalid FOLA reply roster')
        self.mean,self.omega,self.bn=aggregate(replies,self.data.sizes)
        self.version+=1
        cd=snap.core_bytes;cu=sum(r.core_bytes for r in replies);bd=nbytes(snap.bn);bu=sum(nbytes(r.bn) for r in replies)
        # Same version/client-id/commit headers as a no-rejection Stage41 round.
        control=8+12*len(replies)+len(encode_commit(self.version,torch.ones_like(self.mean,dtype=torch.bool)))
        seen=sum(c['seen'] for c in clients)
        steps=sum(c['steps'] for c in clients)
        if steps!=optimizer_steps(self.data.sizes,self.settings.epochs,self.settings.batch_size): raise RuntimeError('Unexpected FOLA steps')
        lr,_=self.settings.lrs(snap.version)
        return dict(round=self.version,downlink_messages=1,uplink_messages=len(replies),core_down_bytes=cd,core_up_bytes=cu,
                    bn_down_bytes=bd,bn_up_bytes=bu,control_bytes=control,core_bytes=cd+cu,array_bytes=cd+cu+bd+bu,
                    modeled_total_bytes=cd+cu+bd+bu+control,local_steps=steps,examples_seen=seen,mu_lr=lr,
                    mean_ce=sum(c['mean_ce']*c['seen'] for c in clients)/seen,
                    local_train_accuracy=sum(c['train_accuracy']*c['seen'] for c in clients)/seen,
                    omega_min=float(self.omega.min()),omega_max=float(self.omega.max()),omega_median=float(self.omega.median()),
                    omega_zero_fraction=float((self.omega==0).float().mean())),clients

    def state_dict(self):
        return dict(version=self.version,mean=self.mean,omega=self.omega,bn=self.bn)

    def restore(self,s):
        for name in ('mean','omega','bn'):
            t=s[name]
            if t.shape!=getattr(self,name).shape or t.dtype!=torch.float32: raise ValueError('Invalid FOLA checkpoint layout')
            finite(t)
            setattr(self,name,t.clone())
        if (self.omega<0).any() or not 0<=s['version']<=200: raise ValueError('Invalid FOLA checkpoint state')
        self.version=int(s['version'])
