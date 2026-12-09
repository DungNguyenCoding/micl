#!/usr/bin/env python3
"""Validate/replot frozen Stage 41 metrics without Torch, datasets or checkpoints."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/"reports/benchmarks/stage41_dense_v1"

def read_csv(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def number(v):
    n=float(v)
    if not math.isfinite(n): raise ValueError(f"Nonfinite metric {v}")
    return n
def integer(v):
    f=number(v)
    if f!=int(f): raise ValueError(f"Noninteger {v}")
    return int(f)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def load(base):
    manifest=json.loads((base/"manifest.json").read_text())
    for e in manifest["files"]:
        rel=Path(e["path"])
        if rel.is_absolute() or ".." in rel.parts: raise ValueError("Unsafe manifest path")
        path=base/rel
        if not path.is_file() or path.is_symlink() or path.stat().st_size!=e["bytes"] or sha(path)!=e["sha256"]:
            raise ValueError(f"Missing or changed frozen evidence: {rel}")
    records=[]
    identities=set()
    for item in manifest["records"]:
        if item["id"] in identities: raise ValueError("Duplicate run ID")
        identities.add(item["id"])
        run=base/item["run_dir"]
        config=json.loads((run/"run_config.json").read_text())
        status=json.loads((run/"status.json").read_text())
        final=json.loads((run/"final_metrics.json").read_text())
        rounds=read_csv(run/"metrics/round_metrics.csv")
        global_rows=read_csv(run/"metrics/global_metrics.csv")
        s=config["settings"]; R=integer(final["round"])
        if status["status"]!="COMPLETE" or status.get("synthetic"):
            raise ValueError(f"{item['id']}: not completed real-data training")
        if R!=integer(status["completed_rounds"]) or R!=item["completed_rounds"]:
            raise ValueError("Round mismatch")
        if [integer(x["round"]) for x in rounds]!=list(range(1,R+1)):
            raise ValueError("Incomplete/duplicate training rounds")
        if any(integer(x["local_steps"])!=704 for x in rounds):
            raise ValueError("Local work changed")
        core=(2 if s["method"]=="pvi_vi" else 1)*108689736
        for key in ("core_bytes","array_bytes","modeled_total_bytes"):
            total=sum(integer(x[key]) for x in rounds)
            if total!=integer(status["cumulative"][key]): raise ValueError("Ledger mismatch")
            if total!=integer(rounds[-1]["cumulative_"+key]): raise ValueError("Cumulative mismatch")
        if status["cumulative"]["core_bytes"]!=R*core: raise ValueError("Core budget mismatch")
        if not 0<=number(final["predictive_accuracy_pct"])<=100: raise ValueError("Bad accuracy")
        if integer(final["mc_samples"]) != (32 if s["method"]=="pvi_vi" else 0):
            raise ValueError("Unexpected endpoint predictive mode")
        if item["seed"]!=s["seed"]: raise ValueError("Seed mismatch")
        for name,h in config["source_sha256"].items():
            if sha(base/"source"/name)!=h: raise ValueError("Source provenance mismatch")
        expected_partition=json.loads((base/"partition.json").read_text())["partition_sha256"]
        if config["partition_sha256"]!=expected_partition: raise ValueError("Partition mismatch")
        records.append(dict(item,config=config,status=status,final=final,rounds=rounds,trajectory=global_rows))
    if len(records)!=16: raise ValueError("This frozen benchmark requires all 16 selected runs")
    for group in ("P04","F04","P01","F02"):
        if sorted(x["seed"] for x in records if x["group"]==group)!=[0,1,2,3]:
            raise ValueError("Incomplete paired group")
    return records

def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def summarize(records,dest):
    raw=[]
    for r in records:
        raw.append({"id":r["id"],"group":r["group"],"seed":r["seed"],
            **r["final"],**r["status"]["cumulative"],
            "archive_filename":r["archive_filename"],"archive_sha256":r["archive_sha256"]})
    table(dest/"per_seed.csv",raw)
    agg=[]
    metrics=["predictive_accuracy_pct","mean_accuracy_pct","predictive_nll","predictive_ece_pct"]
    for g in ("P04","F04","P01","F02"):
        a=[r for r in raw if r["group"]==g]; row={"group":g,"seeds":len(a)}
        for k in metrics:
            x=[number(r[k]) for r in a];row[k+"_mean"]=statistics.mean(x);row[k+"_sd"]=statistics.stdev(x)
        agg.append(row)
    table(dest/"summary.csv",agg)
    paired=[]
    for g,h in [("P04","F04"),("P01","F02")]:
        diffs=[]
        for seed in range(4):
            a=next(r for r in raw if r["group"]==g and r["seed"]==seed)
            b=next(r for r in raw if r["group"]==h and r["seed"]==seed)
            if a["core_bytes"]!=b["core_bytes"]: raise ValueError("Unequal paired core payload")
            delta=a["predictive_accuracy_pct"]-b["predictive_accuracy_pct"];diffs.append(delta)
            paired.append({"pair":g+"-"+h,"seed":seed,"gain_pp":delta,"core_bytes":a["core_bytes"]})
        print(g,"vs",h,"mean paired gain",f"{statistics.mean(diffs):.4f} pp; sample SD {statistics.stdev(diffs):.4f}")
    table(dest/"paired.csv",paired)
    rows=[]
    for r in records:
        ledger={integer(v["round"]):integer(v["cumulative_core_bytes"]) for v in r["rounds"]}
        for v in r["trajectory"]:
            rd=integer(v["round"])
            rows.append({"id":r["id"],"group":r["group"],"seed":r["seed"],
                         "core_bytes":ledger.get(rd,0),**v})
    table(dest/"trajectory.csv",rows)
    print("Summary written:",dest)

def plot(records,dest,formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True,exist_ok=True)
    for pg,fg in [("P04","F04"),("P01","F02")]:
        fig,ax=plt.subplots(figsize=(7.2,4.5))
        for group,label in [(pg,"PVI-VI (MC-8 trajectory)"),(fg,"FedAvg")]:
            rs=sorted([r for r in records if r["group"]==group],key=lambda r:r["seed"])
            by_seed=[]
            for r in rs:
                costs={integer(x["round"]):integer(x["cumulative_core_bytes"]) for x in r["rounds"]}
                by_seed.append({costs.get(integer(v["round"]),0):number(v["predictive_accuracy_pct"])
                                for v in r["trajectory"]})
            common=sorted(set.intersection(*(set(a) for a in by_seed)))
            means=[statistics.mean(a[x] for a in by_seed) for x in common]
            sd=[statistics.stdev(a[x] for a in by_seed) for x in common]
            x=[c/1e9 for c in common]
            ax.errorbar(x,means,yerr=sd,fmt="-",capsize=2,label=label)
            if group==pg:
                ys=[number(r["final"]["predictive_accuracy_pct"]) for r in rs]
                endpoint=rs[0]["status"]["cumulative"]["core_bytes"]/1e9
                ax.errorbar([endpoint],[statistics.mean(ys)],yerr=[statistics.stdev(ys)],
                            fmt="D",capsize=3,label="PVI final MC-32")
        ax.set_xlabel("Core multicast communication payload (GB, 10⁹ bytes)")
        ax.set_ylabel("Global test accuracy (%)")
        ax.grid(True,alpha=.25);ax.legend(fontsize=8)
        fig.tight_layout()
        for fmt in formats:
            fig.savefig(dest/f"accuracy_payload_{pg}_vs_{fg}.{fmt}",dpi=220,bbox_inches="tight")
        plt.close(fig)
    print("Figures written:",dest)
    print("Error bars: sample SD across four training seeds. No smoothing/interpolation of missing endpoints.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["verify","summary","plot"])
    p.add_argument("--benchmark",type=Path,default=DEFAULT)
    p.add_argument("--report-dir",type=Path,default=ROOT/"reports/stage41/dense_summary")
    p.add_argument("--plot-dir",type=Path,default=ROOT/"plots/stage41/dense_summary")
    p.add_argument("--formats",nargs="+",choices=["png","svg","pdf"],default=["png"])
    a=p.parse_args()
    records=load(a.benchmark.resolve())
    print("PASS: 16 frozen runs, byte hashes, source hashes, paired seeds and core payload")
    if a.command=="summary": summarize(records,a.report_dir)
    elif a.command=="plot": plot(records,a.plot_dir,a.formats)
if __name__=="__main__": main()
