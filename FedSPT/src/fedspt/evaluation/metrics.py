"""Predictive MC metrics and genuine training-data global NELBO.

Predictive NLL: -log(mean_s p_s(y|x)). NELBO likelihood: mean_s[-log p_s(y|x)]
on TRAINING data. They are intentionally separate estimators.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from torch.nn import functional as F
from ..utils.randomness import isolated_torch, keyed_seed


def calibration(probs,targets,bins=15):
    confidence,pred=probs.max(1)
    correct=(pred==targets).double()
    result=0.
    # [0,1/bins], (1/bins,2/bins], ... includes confidence=0.
    for i in range(bins):
        mask=(confidence>=0 if i==0 else confidence>i/bins)&(confidence<=(i+1)/bins)
        if mask.any():
            result+=float(mask.double().mean()*torch.abs(correct[mask].mean()-confidence[mask].double().mean()))
    return 100*result


def prediction_metrics(probs,y):
    picked=probs[torch.arange(len(y)),y].clamp_min(1e-12)
    return {"accuracy_pct":100*float((probs.argmax(1)==y).double().mean()),
            "nll":float(-picked.log().mean()),"ece_pct":calibration(probs,y),
            "brier":float((probs-F.one_hot(y,probs.shape[1])).square().sum(1).mean())}


@torch.no_grad()
def evaluate(model,state,data,cfg,seed,mc_samples,log=print,endpoint=False):
    start=time.perf_counter();device=next(model.parameters()).device
    model.load_global(state["mean"].to(device),None if not model.bayesian else state["precision"].to(device),state["bn"].to(device))
    model.eval()
    e=cfg["evaluation"];bs=e["batch_size"]
    mean_probs=[];predictive=[]
    total=(len(data.test_y)+bs-1)//bs
    log(f"EVAL_START round={state['round']} mc={mc_samples if model.bayesian else 0} batches={total}")
    with isolated_torch(keyed_seed("predictive",seed,state["round"],mc_samples),device):
        for batch,a in enumerate(range(0,len(data.test_y),bs),1):
            x=data.test_x[a:a+bs].to(device)
            mean=F.softmax(model(x,sample=False),dim=1).cpu().double()
            if model.bayesian:
                pred=sum(F.softmax(model(x,sample=True),dim=1).double() for _ in range(mc_samples))/mc_samples
                pred=pred.cpu()
            else:
                pred=mean
            mean_probs.append(mean);predictive.append(pred)
            if batch==total or batch%e["progress_every_batches"]==0:
                log(f"EVAL_PROGRESS round={state['round']} batch={batch}/{total}")
    m=prediction_metrics(torch.cat(mean_probs),data.test_y)
    p=prediction_metrics(torch.cat(predictive),data.test_y)
    result={"round":state["round"],"mc_samples":mc_samples if model.bayesian else 0,"endpoint":endpoint,
            **{"mean_"+k:v for k,v in m.items()},**{"predictive_"+k:v for k,v in p.items()}}
    if e["nelbo"] and model.bayesian:
        sigma2=state["precision"].double().reciprocal();prior=cfg["learning"]["prior_sigma"]**2
        offset=state["mean"].double()
        if "prior_mean" in state:
            offset=offset-state["prior_mean"]
        kl=.5*torch.sum((sigma2+offset**2)/prior-1+np.log(prior)-torch.log(sigma2))
        expected_nll=0.
        samples=e["nelbo_mc_samples"]
        total=(len(data.y)+bs-1)//bs
        log(f"NELBO_START round={state['round']} training_examples={len(data.y)} mc={samples}")
        with isolated_torch(keyed_seed("nelbo",seed,state["round"]),device):
            for batch,a in enumerate(range(0,len(data.y),bs),1):
                x,y=data.x[a:a+bs].to(device),data.y[a:a+bs].to(device)
                for _ in range(samples):
                    expected_nll+=float(F.cross_entropy(model(x,sample=True),y,reduction="sum"))/samples
                if batch==total or batch%e["progress_every_batches"]==0:
                    log(f"NELBO_PROGRESS round={state['round']} batch={batch}/{total}")
        result.update(global_nelbo=float(kl)+expected_nll,global_nelbo_per_example=(float(kl)+expected_nll)/len(data.y),
                      global_prior_kl=float(kl),expected_training_nll_sum=expected_nll,nelbo_mc_samples=samples,
                      tempered_training_objective=cfg["learning"]["kl_beta"]*float(kl)+expected_nll)
    result["evaluation_wall_seconds"]=time.perf_counter()-start
    if not all(np.isfinite(v) for v in result.values() if isinstance(v,(float,int))):
        raise FloatingPointError("Nonfinite evaluation")
    return result
