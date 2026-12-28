"""Shared PVI/FedAvg local solver, adapted from the validated Stage41 trainer.

Means/BN: fresh momentum SGD; PVI mean KL handled by proximal step.
Rho: persistent per-client Adam moments; parameters restart from global q.
No training rule depends on the transmission selector.
"""
from __future__ import annotations
import math
import time
import torch
from torch.nn import functional as F
from ..models.networks import flatten
from ..utils.randomness import isolated_torch, keyed_seed

def finite(*tensors):
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise FloatingPointError("Nonfinite local tensor")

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



def learning_rates(cfg, round_index):
    l = cfg["learning"]
    factor = l["lr_min_fraction"]+(1-l["lr_min_fraction"])*.5*(1+math.cos(math.pi*min(round_index,l["schedule_rounds"])/l["schedule_rounds"]))
    return l["mu_lr"]*factor, l["rho_lr"]*factor


def cpu_memory(memory):
    if memory is None:
        return None
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else v for k,v in memory.items()}


def fit_client(model, state, client_id, data, cfg, seed, memory):
    started = time.perf_counter()
    device = next(model.parameters()).device
    l = cfg["learning"]
    round_index = state["round"]
    indices = data.parts[client_id]
    n = len(indices)
    mu_lr, rho_lr = learning_rates(cfg, round_index)
    mean, precision, bn = state["mean"], state.get("precision"), state["bn"]
    model.load_global(mean.to(device), None if precision is None else precision.to(device), bn.to(device))
    model.train()
    mu, rho = model.means(), model.rhos()
    opt_mu = torch.optim.SGD(mu+model.bn_affine(), lr=mu_lr, momentum=l["momentum"],
                             weight_decay=0 if model.bayesian else l["fedavg_weight_decay"])
    cm = cp = opt_rho = None
    floor_count = 0
    if model.bayesian:
        cp = precision.double()-state["site_lam"][client_id].double()
        ch = mean.double()*precision.double()-state["site_h"][client_id].double()
        if l["cavity_policy"] == "p01_floor":
            floor = l["prior_sigma"]**-2
            ok = cp > floor
            floor_count = int((~ok).sum())
            cp = cp.clamp_min(floor)
            cm = torch.where(ok, ch/cp, mean.double())
        else:
            if not torch.isfinite(cp).all() or not (cp > l["precision_floor"]).all():
                raise FloatingPointError(f"Improper cavity for client {client_id}; no silent clipping in strict profile")
            cm = ch/cp
        cm, cp = cm.to(device), cp.to(device)
        opt_rho = restore_adam(rho, rho_lr, memory)
    stats = dict(round=round_index+1, client_id=client_id, examples=n, local_steps=0,
                 examples_seen=0, mean_ce=0., mean_kl=0., local_train_accuracy=0., cavity_floor_coordinates=floor_count)
    before_step = 0 if memory is None else int(memory["step"])
    with isolated_torch(keyed_seed("local", seed, round_index, client_id), device):
        for epoch in range(l["epochs"]):
            order = indices[torch.randperm(n)]
            for ids in order.split(l["batch_size"]):
                if len(ids) == 1:
                    continue  # inherited singleton convention, recorded in work ledger
                x, y = data.x[ids].to(device), data.y[ids].to(device)
                opt_mu.zero_grad(set_to_none=True)
                if opt_rho is not None:
                    opt_rho.zero_grad(set_to_none=True)
                logits = model(x, sample=model.bayesian)
                ce = F.cross_entropy(logits, y)
                kl = kl_detached_mean(mu,rho,cm,cp) if model.bayesian else ce.new_zeros(())
                loss = ce + l["kl_beta"]/n * kl
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite local loss, client {client_id}")
                loss.backward()
                opt_mu.step()
                if opt_rho is not None:
                    proximal_mean_step(mu,cm,cp,mu_lr,l["kl_beta"]/n)
                    opt_rho.step()
                stats["local_steps"] += 1
                stats["examples_seen"] += len(ids)
                stats["mean_ce"] += float(ce.detach())*len(ids)
                stats["mean_kl"] += float(kl.detach())*len(ids)
                stats["local_train_accuracy"] += int((logits.argmax(1)==y).sum())
    for key in ("mean_ce", "mean_kl", "local_train_accuracy"):
        stats[key] /= stats["examples_seen"]
    local_mean = model.flat_mean().detach().cpu().clone()
    local_bn = model.flat_bn().detach().cpu().clone()
    next_memory = cpu_memory(save_adam(opt_rho,rho)) if opt_rho is not None else None
    local_precision = model.flat_precision().detach().cpu().clone() if model.bayesian else None
    finite(local_mean,local_bn)
    if model.bayesian:
        finite(local_precision)
        if not (local_precision>0).all():
            raise FloatingPointError("Improper local posterior")
        # Undamped Delta=(h_local-h_global, lambda_local-lambda_global).
        # Cast to the actual fp32 wire representation before scoring.
        dh = (local_mean.double()*local_precision-mean.double()*precision.double()).float()
        dl = (local_precision-precision.double()).float()
        if l["cavity_policy"] == "p01_floor":
            # Explicit reference-profile deviation when cavity fallback is active.
            dh = (local_mean.double()*local_precision-cm.cpu()*cp.cpu()-state["site_h"][client_id]).float()
            dl = (local_precision-cp.cpu()-state["site_lam"][client_id]).float()
        stats["adam_step_before"] = before_step
        stats["adam_step_after"] = next_memory["step"]
    else:
        dh = (local_mean-mean).float()
        dl = None
    finite(dh, *([] if dl is None else [dl]))
    stats["local_fit_wall_seconds"] = time.perf_counter()-started
    return dict(dh=dh, dl=dl, bn=local_bn, memory=next_memory, stats=stats)
