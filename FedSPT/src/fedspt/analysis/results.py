"""CPU/GPU-free results discovery, summaries and portable review exports."""
from __future__ import annotations
import json
import statistics
import zipfile
from pathlib import Path
from datetime import datetime,timezone
from ..utils.io import read_json,read_csv,atomic_json,atomic_csv,atomic_bytes,within,file_sha,validate_name
from ..methods import get_method


def study_manifest(root,study):
    validate_name(study,True)
    return read_json(Path(root)/"outputs"/study/"study_manifest.json")


def records(root,study,complete_only=True):
    root=Path(root)
    manifest=study_manifest(root,study)
    for job in manifest["jobs"]:
        run=within(root,job["output"])
        status=read_json(run/"status.json") if (run/"status.json").exists() else {"status":"PENDING"}
        completed=status.get("status")=="COMPLETE" and status.get("completed_rounds",0)>=job["config"]["training"]["rounds"]
        if complete_only and not completed:continue
        yield job,run,status


def sample_stats(values):
    values=list(values)
    return statistics.mean(values),statistics.stdev(values) if len(values)>1 else 0.


def summarize_study(root,study):
    root=Path(root);out=root/"reports"/study;out.mkdir(parents=True,exist_ok=True)
    endpoints=[];statuses=[];bygroup={}
    for job,run,status in records(root,study,False):
        statuses.append({"run_id":job["id"],"status":status.get("status"),"completed_rounds":status.get("completed_rounds",0),
                         "durable_round":status.get("last_durable_round",0),"output":job["output"]})
        if status.get("status")!="COMPLETE" or status.get("completed_rounds",0)<job["config"]["training"]["rounds"]:continue
        endpoint=read_json(run/"final_metrics.json")
        row={"case":job["case"],"method":job["method"],"seed":job["seed"],**endpoint}
        endpoints.append(row);bygroup.setdefault((job["case"],job["method"]),[]).append(row)
    aggregate=[]
    metrics=("predictive_accuracy_pct","predictive_nll","predictive_ece_pct","global_nelbo","global_nelbo_per_example")
    for (case,method),rows in bygroup.items():
        item={"case":case,"method":method,"seeds":','.join(str(r["seed"]) for r in rows),"n_seeds":len(rows)}
        for metric in metrics:
            values=[float(r[metric]) for r in rows if metric in r]
            if values:
                avg,sd=sample_stats(values);item[metric+"_mean"]=avg;item[metric+"_sd"]=sd
        aggregate.append(item)
    atomic_csv(out/"run_status.csv",statuses)
    if endpoints:atomic_csv(out/"endpoints_by_seed.csv",endpoints)
    if aggregate:atomic_csv(out/"endpoints_mean_sd.csv",aggregate)
    paired=[]
    for case in sorted({x["case"] for x in endpoints}):
        ref={x["seed"]:x for x in endpoints if x["case"]==case and x["method"]=="fedspt"}
        for method in sorted({x["method"] for x in endpoints if x["case"]==case and x["method"]!="fedspt"}):
            for x in endpoints:
                if x["case"]==case and x["method"]==method and x["seed"] in ref:
                    paired.append({"case":case,"reference":"fedspt","comparison":method,"seed":x["seed"],
                                   "accuracy_difference_pp":ref[x["seed"]]["predictive_accuracy_pct"]-x["predictive_accuracy_pct"],
                                   "nll_difference":ref[x["seed"]]["predictive_nll"]-x["predictive_nll"]})
    if paired:atomic_csv(out/"paired_differences.csv",paired)
    lines=[f"# {study}","",f"Completed runs: {len(endpoints)} / {len(statuses)}.",
           "", "These summaries use fixed final endpoints. Trajectory MC records are separate.",
           "Sample SD is across available completed seeds; partial summaries explicitly report their seed sets.",
           "", "See run_status.csv, endpoints_by_seed.csv, endpoints_mean_sd.csv and paired_differences.csv."]
    atomic_bytes(out/"README.md",('\n'.join(lines)+'\n').encode())
    return {"completed":len(endpoints),"total":len(statuses),"report":str(out)}


def export_study(root,study):
    root=Path(root).resolve();summarize_study(root,study)
    # Portable paths preserve the normal repo layout for another PC.
    dest=root/"reports"/study/"local_only";dest.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive=dest/f"{study}_review_{stamp}.zip"
    sources=[];skipped=[]
    for base in (root/"outputs"/study,root/"logs"/study,root/"reports"/study):
        for p in sorted(base.rglob("*")):
            rel=p.relative_to(root)
            if not p.is_file() or p.is_symlink():continue
            if any(x in rel.parts for x in ("checkpoints","local_only","__pycache__")) or p.suffix in (".pt",".pth",".ckpt",".lock",".tmp"):
                continue
            if p.stat().st_size>50_000_000:
                skipped.append({"path":str(rel),"reason":"over 50 MB"});continue
            sources.append(p)
    # A single source snapshot, not one duplicate copy per run.
    for folder in ("src","scripts","docs","tests"):
        for p in sorted((root/folder).rglob("*")):
            if p.is_file() and p.suffix in (".py",".md",".yaml",".json",".toml",".txt",".pdf") and "__pycache__" not in p.parts and p.stat().st_size<=50_000_000:
                sources.append(p)
    for name in ("README.md","PROVENANCE.md","requirements.txt","requirements-analysis.txt","pyproject.toml",".gitignore",".gitattributes",".githooks/pre-commit"):
        if (root/name).exists():sources.append(root/name)
    # Read each file once to freeze its exact archived bytes if a queue is active.
    hashes={}
    import hashlib
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in dict.fromkeys(sources):
            rel=p.relative_to(root).as_posix();data=p.read_bytes()
            hashes[rel]=hashlib.sha256(data).hexdigest();z.writestr(rel,data)
        z.writestr("REVIEW_MANIFEST.json",json.dumps({"study":study,"created_at_utc":stamp,"file_hashes":hashes,
            "skipped":skipped,"note":"Checkpoint tensors and datasets intentionally excluded. Active runs are observational snapshots, not restart backups."},indent=2))
    return archive
