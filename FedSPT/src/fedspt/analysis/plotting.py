"""Publication figures from portable numerical results; no Torch/CUDA imports."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
from ..methods import get_method
from ..utils.io import read_json,read_csv,atomic_csv,atomic_json
from .results import records,sample_stats

STYLE = {
    "fedspt": ("#D55E00","-","o"), "eq_fisher":("#D55E00","--","s"),
    "matched_euclidean":("#0072B2","-","^"), "matched_random":("#009E73","-.","v"),
    "full_equal":("#CC79A7",":","D"), "pvi_unconstrained":("#000000","-","x"),
    "sparse_fedavg":("#E69F00","--","P"), "fixed_fisher":("#D55E00","-","o"),
    "fixed_euclidean":("#0072B2","--","s"), "fixed_random":("#009E73","-.","^"),
    "eq_euclidean":("#0072B2","--","s"), "joint_euclidean":("#0072B2","-","o"),
    "eq_kl":("#CC79A7","--","s"), "joint_kl":("#CC79A7","-","o"),
}
TRAJECTORIES = {
    "convergence": [("predictive_accuracy_pct","Predictive test accuracy (%)","global_metrics"),
                    ("global_nelbo_per_example","Global NELBO per training example","global_metrics")],
    "predictive_uncertainty": [("predictive_nll","Predictive test NLL","global_metrics"),
                              ("predictive_ece_pct","Expected calibration error (%)","global_metrics")],
    "analysis_validation": [("omitted_fisher","Untransmitted Fisher score","round_metrics"),
                            ("aggregate_omitted_fisher","Aggregate omitted Fisher norm squared","round_metrics"),
                            ("allocation_absolute_gap","Integer recovery objective gap","round_metrics")],
}


def prepare_style(width,height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
        "font.size":8,"axes.labelsize":8,"legend.fontsize":6.5,"xtick.labelsize":7,"ytick.labelsize":7,
        "pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":.6,"savefig.dpi":600})
    return plt


def draw(data,key,ylabel,out,tag,xlabel="Communication round",width=3.5,height=2.7):
    plt=prepare_style(width,height)
    fig,ax=plt.subplots(figsize=(width,height),layout="constrained")
    for series in dict.fromkeys(r.get("series",r["method"]) for r in data):
        rows=sorted((r for r in data if r.get("series",r["method"])==series),key=lambda r:r["x"])
        method=rows[0]["method"]
        x=np.array([r["x"] for r in rows],float)
        mean=np.array([r["mean"] if r["mean"]!="" else np.nan for r in rows],float)
        sd=np.array([r["sd"] if r["sd"]!="" else np.nan for r in rows],float)
        color,style,marker=STYLE[method]
        label=get_method(method).display
        mode=rows[0].get("reporting_mode")
        if mode:
            style,marker={"adaptive":("-","o"),"common":("--","s"),"exact":(":","D")}[mode]
            label += " / " + mode
        ax.plot(x,mean,color=color,linestyle=style,marker=marker,markersize=2.8,linewidth=1.15,label=label)
        if any(r["n_seeds"]>1 for r in rows):ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.12,linewidth=0)
    if xlabel=="Number of report segments":
        ax.set_xscale("log",base=2)
        xlabel += " (log scale)"
    ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.22,linewidth=.4)
    ax.legend(frameon=False,ncol=2,loc="best")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf"):fig.savefig(out/f"{key}_{tag}.{ext}")
    plt.close(fig)
    atomic_csv(out/f"{key}_{tag}.csv",data)


def plot_study(root,study,group,seeds=None,methods=None,start_round=0,end_round=None,out_dir=None,
               allow_partial=False,width=3.5,height=2.7,target_accuracy=45.,x_parameter=None):
    root=Path(root);jobs=list(records(root,study,False))
    seeds=sorted(set(seeds if seeds is not None else [j[0]["seed"] for j in jobs]))
    if not seeds:raise ValueError("No result seeds available")
    jobs=[j for j in jobs if j[0]["seed"] in seeds and (methods is None or j[0]["method"] in methods)]
    if not jobs:raise ValueError("No matching numerical results")
    known={j[0]["method"] for j in jobs}
    if methods is not None and set(methods)-known:
        raise ValueError("Requested method is not present in this study")
    if not allow_partial and any(status.get("status")!="COMPLETE" or status.get("completed_rounds",0)<job["config"]["training"]["rounds"] for job,run,status in jobs):
        raise ValueError("Selected runs are incomplete; select completed seeds or explicitly use --allow-partial")
    out=Path(out_dir) if out_dir else root/"plots"/group/study
    tag="seeds-"+'-'.join(map(str,seeds))+f"_r{start_round}-{end_round if end_round is not None else 'available'}"
    files=[]
    if group in TRAJECTORIES:
        cases=sorted({j[0]["case"] for j in jobs})
        for case in cases:
            cj=[j for j in jobs if j[0]["case"]==case]
            for metric,label,csvname in TRAJECTORIES[group]:
                tables={};expected_methods=methods or list(dict.fromkeys(j[0]["method"] for j in cj))
                for job,run,status in cj:
                    path=run/"metrics"/(csvname+".csv")
                    if not path.exists():continue
                    rows=read_csv(path)
                    values={int(r["round"]):float(r[metric]) for r in rows if r.get(metric) not in (None,"")
                            and int(r["round"])>=start_round and (end_round is None or int(r["round"])<=end_round)
                            and (csvname!="global_metrics" or int(r["mc_samples"])==(0 if get_method(job["method"]).learner=="fedavg" else job["config"]["evaluation"]["mc_samples"]))}
                    if values:tables[(job["method"],job["seed"])]=values
                present=[m for m in expected_methods if any((m,s) in tables for s in seeds)]
                for method in expected_methods:
                    if method in present: continue
                    learner=get_method(method).learner
                    unsupported=(metric.startswith('global_nelbo') and learner!='pvi') or (('fisher' in metric) and learner!='pvi') or (metric=='allocation_absolute_gap' and get_method(method).allocation!='joint')
                    if not unsupported:
                        print(f"SKIP {case}/{method}/{metric}: no recorded values; no substitute used")
                if not present:
                    print(f"SKIP {case}/{metric}: required metric was not recorded; no substitute used")
                    continue
                if any((m,s) not in tables for m in present for s in seeds):
                    raise ValueError(f"Incomplete seed set for {case}/{metric}; requested seeds must all be present")
                allrounds=[set(tables[(m,s)]) for m in present for s in seeds]
                common=set.intersection(*allrounds)
                if not allow_partial and any(x!=allrounds[0] for x in allrounds):
                    raise ValueError("Mismatched evaluation rounds; no interpolation or variable seed counts allowed")
                aggregate=[]
                for method in present:
                    for r in sorted(common):
                        v=[tables[(method,s)][r] for s in seeds]
                        avg,sd=sample_stats(v)
                        aggregate.append({"case":case,"method":method,"x":r,"round":r,"metric":metric,"n_seeds":len(v),
                                          **{f"seed_{s}":value for s,value in zip(seeds,v)},"mean":avg,"sd":sd,"lower":avg-sd,"upper":avg+sd})
                if aggregate:
                    draw(aggregate,metric,label,out/case,tag,width=width,height=height)
                    files.append(f"{case}/{metric}_{tag}")
    else:
        if group=="selection_isolation":xkey="training.keep_fraction";xlabel="Transmitted fraction"
        elif group=="score_reporting":xkey="reporting.segments";xlabel="Number of report segments"
        elif group=="system_parameters":xkey=x_parameter or "wireless.bandwidth_hz";xlabel=xkey.replace('_',' ')
        else:raise ValueError("Unknown plot group")
        grouped={}
        for job,run,status in jobs:
            if status.get("status")!="COMPLETE":continue
            obj=job["config"]
            for part in xkey.split('.'):obj=obj[part]
            x=float(obj)
            if group=="score_reporting" and job["config"]["reporting"]["mode"]=="exact":
                x=sum(p["size"] for p in read_json(run/"model_layout.json"))
            if group=="system_parameters":
                rows=read_csv(run/"metrics/global_metrics.csv")
                crossing=[int(r["round"]) for r in rows if float(r["predictive_accuracy_pct"])>=target_accuracy]
                y=min(crossing) if crossing else None
            else:y=read_json(run/"final_metrics.json")["predictive_accuracy_pct"]
            mode=job["config"]["reporting"]["mode"] if group=="score_reporting" else ""
            key=(job["method"],mode,x)
            if job["seed"] in grouped.setdefault(key,{}):raise ValueError("Two cases map to the same method/seed/mode/x; use separate studies")
            grouped[key][job["seed"]]=y
        aggregate=[]
        for (method,mode,x),table in sorted(grouped.items()):
            if set(table)!=set(seeds):raise ValueError("Incomplete seed set for sweep plot")
            vals=[table[s] for s in seeds];reached=sum(v is not None for v in vals)
            avg,sd=sample_stats(vals) if reached==len(vals) else ("","")
            aggregate.append({"method":method,"series":method+("/"+mode if mode else ""),"reporting_mode":mode,"x":x,"n_seeds":len(vals),"n_reached":reached,
                              **{f"seed_{s}":("" if table[s] is None else table[s]) for s in seeds},"mean":avg,"sd":sd})
        key="rounds_to_target" if group=="system_parameters" else "endpoint_accuracy"
        ylabel=f"First measured round reaching {target_accuracy:g}%" if group=="system_parameters" else "Endpoint predictive accuracy (%)"
        draw(aggregate,key,ylabel,out,tag,xlabel,width,height);files.append(key+'_'+tag)
        # The reporting experiment also requires actual omitted Fisher at endpoint.
        if group=="score_reporting":
            grouped2={}
            for job,run,status in jobs:
                if status.get("status")!="COMPLETE":continue
                rr=read_csv(run/"metrics/round_metrics.csv")[-1]
                if not rr.get("omitted_fisher"):continue
                x=job["config"]["reporting"]["segments"]
                if job["config"]["reporting"]["mode"]=="exact":x=sum(p["size"] for p in read_json(run/"model_layout.json"))
                mode=job["config"]["reporting"]["mode"]
                grouped2.setdefault((job["method"],mode,x),{})[job["seed"]]=float(rr["omitted_fisher"])
            rows=[]
            for (method,mode,x),table in sorted(grouped2.items()):
                if set(table)!=set(seeds):raise ValueError("Incomplete Fisher seed set")
                vals=[table[s] for s in seeds];avg,sd=sample_stats(vals)
                rows.append({"method":method,"series":method+"/"+mode,"reporting_mode":mode,"x":x,"n_seeds":len(vals),"mean":avg,"sd":sd,
                             **{f"seed_{s}":table[s] for s in seeds}})
            if rows:
                draw(rows,"endpoint_omitted_fisher","Final-round untransmitted Fisher score",out,tag,xlabel,width,height)
                files.append("endpoint_omitted_fisher_"+tag)
    atomic_json(out/f"plot_manifest_{tag}.json",{"study":study,"group":group,"seeds":seeds,"figures":files,
                  "standard_deviation":"sample SD; zero shading for a single seed","interpolation":False,
                  "source":"recorded metrics only","sweep_endpoint":"MC endpoint records; not trajectory records"})
    print(f"PLOTS {out}")
    return out


def main(group,argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--study",required=True)
    p.add_argument("--seeds",nargs="+",type=int);p.add_argument("--methods",nargs="+")
    p.add_argument("--start-round",type=int,default=0);p.add_argument("--end-round",type=int)
    p.add_argument("--out-dir",type=Path);p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--width",type=float,default=3.5);p.add_argument("--height",type=float,default=2.7)
    p.add_argument("--target-accuracy",type=float,default=45.);p.add_argument("--x-parameter")
    a=p.parse_args(argv)
    plot_study(a.root,a.study,group,a.seeds,a.methods,a.start_round,a.end_round,a.out_dir,a.allow_partial,a.width,a.height,a.target_accuracy,a.x_parameter)
    return 0
