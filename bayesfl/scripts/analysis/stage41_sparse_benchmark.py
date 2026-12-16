#!/usr/bin/env python3
"""Verify and replot the frozen fixed-round CIFAR-10 PVI-FedKLS benchmark.
No datasets, CUDA, training imports, or checkpoints required.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics as stat
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import stage41_benchmark as dense

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "reports/benchmarks/stage41_sparse_r200_v1"
D, K, R = 269034, 100, 200
RATIOS = ("0.75", "0.5", "0.25", "0.1", "0.05")
METRICS = ("predictive_accuracy_pct", "mean_accuracy_pct", "predictive_nll",
           "predictive_ece_pct", "mean_nll", "mean_ece_pct", "sigma_median",
           "retained_kl_fraction", "selection_union_fraction")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def selected(ratio):
    return int((Decimal(ratio)*D).to_integral_value(rounding=ROUND_CEILING))

def core_round(ratio):
    return 8*D + K*(8*selected(ratio) + (0 if Decimal(ratio)==1 else (D+7)//8))

def load(base=DEFAULT):
    base = Path(base).resolve()
    m = load_json(base/"manifest.json")
    require(m["schema"]=="bayesfl.stage41_sparse_r200_v1", "Unexpected schema")
    paths=set()
    for item in m["files"]:
        rel=Path(item["path"])
        require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe manifest path")
        require(item["path"] not in paths, "Duplicate manifest file")
        paths.add(item["path"])
        p=base/rel
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==item["bytes"]
                and sha(p)==item["sha256"], f"Frozen evidence missing/changed: {rel}")
    require({p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
            == paths|{"manifest.json"}, "Unexpected/missing capsule file")
    dbase=base.parent/"stage41_dense_v1"
    require(sha(dbase/"manifest.json")==m["dense_reference"]["manifest_sha256"],
            "Dense reference manifest changed")
    ds=[x for x in dense.load(dbase) if x["group"]=="P01"]
    require(sorted(x["seed"] for x in ds)==[0,1,2,3],"Dense seed roster")
    require(sorted(x["id"] for x in ds)==sorted(m["dense_reference"]["ids"]),"Dense IDs")
    part=load_json(base/"partition.json")
    require(part==load_json(dbase/"partition.json"),"Partition differs from frozen dense")
    clients=part["manifest"]["clients"]
    ph=hashlib.sha256(";".join(",".join(map(str,c)) for c in clients).encode()).hexdigest()
    require(len(clients)==K and sorted(i for c in clients for i in c)==list(range(10000))
            and ph==part["partition_sha256"],"Partition membership/hash")
    expected={(sel,r,s) for r in RATIOS for sel in ("random","kl")
              for s in (range(4) if r in ("0.25","0.1") else (0,))}
    seen=set()
    result=[]
    for dr in ds:
        result.append(dict(dr,selector="all",keep_ratio="1"))
    dc=ds[0]["config"]
    for item in m["records"]:
        key=(item["selector"],item["keep_ratio"],item["seed"])
        require(key in expected and key not in seen, f"Unexpected/duplicate run: {key}")
        seen.add(key)
        sel,r,seed=key
        folder=base/item["run_dir"]
        require(folder.resolve().is_relative_to(base), "Unsafe run directory")
        c=load_json(folder/"run_config.json"); st=load_json(folder/"status.json")
        f=load_json(folder/"final_metrics.json")
        require(c["settings"]==dict(dc["settings"],seed=seed), f"{key}: settings changed")
        require(c["method"]=="pvi_fedkls" and c["selector"]==sel and c["keep_ratio"]==r
                and c["selected_coordinates"]==selected(r),f"{key}: selector/count")
        require(c["score"]=="KL_global_to_single_damped_site_replacement", "KL score changed")
        for field in ("partition_sha256","data_sha256","test_sha256","data_kind",
                      "mc_eval","mc_final","eval_every","eval_chunk","eval_rng_isolated"):
            require(c[field]==dc[field],f"{key}: {field} changed")
        require(load_json(folder/"layout.json")==load_json(dbase/ds[0]["run_dir"]/"layout.json"),"Layout mismatch")
        require(set(c["source_sha256"])==set(m["source_map"]), "Source map mismatch")
        for name,h in c["source_sha256"].items():
            p=base/m["source_map"][name]
            require(sha(p)==h, f"Source hash mismatch: {name}")
            if name.startswith("stage41/"):
                require(h==sha(dbase/"source"/Path(name).name),"Dense code mismatch")
        require(st["status"]=="COMPLETE" and not st["synthetic"]
                and st["completed_rounds"]==st["requested_rounds"]==f["round"]==R
                and f["mc_samples"]==32, f"{key}: completion/evaluation")
        for k,v in f.items():
            dense.number(v)
        require(all(0<=f[k]<=100 for k in ("mean_accuracy_pct","predictive_accuracy_pct")),"Accuracy range")
        rounds=dense.read_csv(folder/"metrics/round_metrics.csv")
        gg=dense.read_csv(folder/"metrics/global_metrics.csv")
        ee=dense.read_csv(folder/"metrics/endpoint_metrics.csv")
        require([dense.integer(x["round"]) for x in rounds]==list(range(1,R+1)),"Round roster")
        totals={k:0 for k in ("core_bytes","array_bytes","modeled_total_bytes")}
        for row in rounds:
            for v in row.values(): dense.number(v)
            require(dense.integer(row["local_steps"])==704
                    and dense.integer(row["selected_coordinates_per_client"])==selected(r)
                    and dense.integer(row["downlink_messages"])==1
                    and dense.integer(row["uplink_messages"])==K, "Local work or message roster")
            require(dense.integer(row["core_bytes"])==core_round(r)
                    and dense.integer(row["selected_pair_bytes"])==8*selected(r)*K
                    and dense.integer(row["selection_bitmap_bytes"])==K*((D+7)//8),
                    "Sparse byte accounting")
            require(dense.integer(row["rejected_coordinates"])==0
                    and dense.number(row["cavity_floor_fraction"])==0,"Unexpected safeguard record")
            for k in totals:
                totals[k]+=dense.integer(row[k])
                require(dense.integer(row["cumulative_"+k])==totals[k],"Cumulative ledger")
        require(totals==st["cumulative"],"Final ledger mismatch")
        require(dense.integer(gg[-1]["round"])==R and all(dense.integer(v["mc_samples"])==8 for v in gg),
                "MC-8 trajectory missing")
        require(dense.integer(ee[-1]["round"])==R
                and all(float(ee[-1][k])==float(v) for k,v in f.items()),"MC-32 endpoint mismatch")
        require(item["client_fit_count_audited"]==R*K,"Archived audit count")
        result.append(dict(item,config=c,status=st,final=f,rounds=rounds,trajectory=gg))
    require(seen==expected,"Missing sparse runs")
    return result

def endpoints(records):
    rows=[]
    for r in records:
        rr=r["rounds"]
        row={"id":r["id"],"selector":r["selector"],"keep_ratio":r["keep_ratio"],
             "seed":r["seed"],**r["final"],**r["status"]["cumulative"],
             "sigma_median":dense.number(rr[-1]["sigma_median"]),
             "archive_filename":r["archive_filename"],"archive_sha256":r["archive_sha256"]}
        for k in ("retained_kl_fraction","selection_union_fraction"):
            if k in rr[0]:
                row[k]=stat.mean(dense.number(v[k]) for v in rr)
        rows.append(row)
    return rows

def statistics_tables(records):
    raw=endpoints(records)
    by=defaultdict(list)
    for row in raw:
        by[(row["selector"],row["keep_ratio"])].append(row)
    groups=[];pairs=[]
    dense_by={v["seed"]:v for v in by[("all","1")]}
    for (sel,r),rows in sorted(by.items(),key=lambda x:(-float(x[0][1]),x[0][0])):
        n=len(rows)
        o={"selector":sel,"keep_ratio":r,"n_seeds":n,
           "seeds":";".join(str(v["seed"]) for v in sorted(rows,key=lambda v:v["seed"])),
           "core_bytes":rows[0]["core_bytes"],"modeled_total_bytes":rows[0]["modeled_total_bytes"],
           "core_saving_pct":100*(1-rows[0]["core_bytes"]/dense_by[0]["core_bytes"])}
        for metric in METRICS:
            if all(metric in v for v in rows):
                x=[v[metric] for v in rows]
                o[metric+"_mean"]=stat.mean(x)
                o[metric+"_sd"]=stat.stdev(x) if n>1 else ""
        groups.append(o)
    comparisons=[]
    for r in RATIOS:
        a={v["seed"]:v for v in by[("kl",r)]}
        b={v["seed"]:v for v in by[("random",r)]}
        require(a.keys()==b.keys(),"Unmatched paired seeds")
        pairrows=[]
        for seed in sorted(a):
            ka,ra,da=a[seed],b[seed],dense_by[seed]
            require(ka["core_bytes"]==ra["core_bytes"],"KL/random payload mismatch")
            x={"keep_ratio":r,"seed":seed,"core_bytes":ka["core_bytes"],
               "kl_mc32_accuracy_pct":ka["predictive_accuracy_pct"],
               "random_mc32_accuracy_pct":ra["predictive_accuracy_pct"],
               "dense_mc32_accuracy_pct":da["predictive_accuracy_pct"],
               "kl_minus_random_pp":ka["predictive_accuracy_pct"]-ra["predictive_accuracy_pct"],
               "kl_minus_dense_pp":ka["predictive_accuracy_pct"]-da["predictive_accuracy_pct"]}
            pairrows.append(x);pairs.append(x)
        o={"keep_ratio":r,"n_seeds":len(pairrows)}
        for k in ("kl_minus_random_pp","kl_minus_dense_pp"):
            x=[v[k] for v in pairrows]
            o[k+"_mean"]=stat.mean(x);o[k+"_sd"]=stat.stdev(x) if len(x)>1 else ""
        comparisons.append(o)
    return raw,groups,pairs,comparisons

def summarize(records,dest):
    raw,groups,pairs,comparisons=statistics_tables(records)
    for name,rows in [("per_seed",raw),("group_summary",groups),("paired_results",pairs),("comparison",comparisons)]:
        dense.table(dest/(name+".csv"),rows)
    traj=[]
    for r in records:
        costs={dense.integer(v["round"]):dense.integer(v["cumulative_core_bytes"]) for v in r["rounds"]}
        for v in r["trajectory"]:
            rd=dense.integer(v["round"])
            traj.append({"id":r["id"],"selector":r["selector"],"keep_ratio":r["keep_ratio"],
                         "seed":r["seed"],"core_bytes":costs.get(rd,0),**v})
    dense.table(dest/"trajectory.csv",traj)
    for x in comparisons:
        print(f"keep={x['keep_ratio']} n={x['n_seeds']} KL-random {x['kl_minus_random_pp_mean']:.2f} pp; "
              f"KL-dense {x['kl_minus_dense_pp_mean']:.2f} pp")
    print("Summary written:",dest)

def plot(records,dest,formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True,exist_ok=True)
    raw,groups,_,_=statistics_tables(records)
    def finish(fig,name):
        fig.tight_layout()
        for fmt in formats: fig.savefig(dest/f"{name}.{fmt}",dpi=220,bbox_inches="tight")
        plt.close(fig)
    # All ratios: use seed 0 only. Do not mix one-seed and four-seed estimates.
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    d0=next(v for v in raw if v["selector"]=="all" and v["seed"]==0)
    for sel,label in (("kl","PVI-FedKLS"),("random","Random sparse PVI")):
        rows=sorted([d0]+[v for v in raw if v["selector"]==sel and v["seed"]==0],
                    key=lambda x:-float(x["keep_ratio"]))
        ax.plot([100*(1-float(v["keep_ratio"])) for v in rows],
                [v["predictive_accuracy_pct"] for v in rows],marker="o",label=label)
    ax.set(xlabel="Sparsity (%)",ylabel="Final MC-32 test accuracy (%)",title="R200/H200 — seed 0")
    ax.grid(alpha=.25);ax.legend();finish(fig,"accuracy_sparsity_seed0")
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for sel,label in (("kl","PVI-FedKLS"),("random","Random sparse PVI"),("all","Dense PVI")):
        rows=sorted([v for v in groups if v["selector"]==sel and v["n_seeds"]==4],key=lambda v:v["core_bytes"])
        ax.errorbar([v["core_bytes"]/1e9 for v in rows],[v["predictive_accuracy_pct_mean"] for v in rows],
                    yerr=[v["predictive_accuracy_pct_sd"] for v in rows],fmt="o",capsize=4,label=label)
    ax.set(xlabel="R200 core payload (GB, 10⁹ bytes)",ylabel="Final MC-32 test accuracy (%)",
           title="Fixed-round endpoints — four training seeds")
    ax.grid(alpha=.25);ax.legend();finish(fig,"accuracy_payload_four_seeds")
    for ratio in ("0.25","0.1"):
        fig,ax=plt.subplots(figsize=(7.2,4.5))
        for sel,label in (("all","Dense PVI"),("kl","PVI-FedKLS"),("random","Random sparse PVI")):
            a=[r for r in records if r["selector"]==sel and r["keep_ratio"]==("1" if sel=="all" else ratio)]
            by=[{dense.integer(v["round"]):dense.number(v["predictive_accuracy_pct"])
                 for v in r["trajectory"]} for r in a]
            common=sorted(set.intersection(*(set(b) for b in by)))
            ax.errorbar(common,[stat.mean(b[t] for b in by) for t in common],
                        yerr=[stat.stdev(b[t] for b in by) for t in common],
                        fmt="-",capsize=2,label=label)
        ax.set(xlabel="Communication round",ylabel="MC-8 test accuracy (%)",
               title=f"Keep {100*float(ratio):g}% — four training seeds")
        ax.grid(alpha=.25);ax.legend();finish(fig,f"trajectory_keep{int(100*float(ratio)):02d}_four_seeds")
    print("Figures written:",dest)
    print("Error bars: sample SD; trajectories MC-8, final endpoints MC-32; no interpolation.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["verify","summary","plot"])
    p.add_argument("--benchmark",type=Path,default=DEFAULT)
    p.add_argument("--report-dir",type=Path,default=ROOT/"reports/stage41/sparse_r200_summary")
    p.add_argument("--plot-dir",type=Path,default=ROOT/"plots/stage41/sparse_r200_summary")
    p.add_argument("--formats",nargs="+",choices=["png","svg","pdf"],default=["png"])
    a=p.parse_args()
    rs=load(a.benchmark)
    print("PASS: 22 sparse + 4 reused dense PVI endpoints, frozen hashes, seeds, layout and ledgers")
    if a.command=="summary": summarize(rs,a.report_dir)
    elif a.command=="plot": plot(rs,a.plot_dir,a.formats)
if __name__=="__main__": main()
