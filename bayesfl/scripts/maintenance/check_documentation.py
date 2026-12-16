#!/usr/bin/env python3
"""Read-only structural, link, archive and frozen-metric validation."""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess, sys, zipfile
from pathlib import Path
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-benchmark",action="store_true")
    a=p.parse_args()
    expected={".gitignore","README.md","requirements.txt"}
    rootfiles={f.name for f in ROOT.iterdir() if f.is_file() and f.name!=".git"}
    if rootfiles!=expected: raise RuntimeError(f"Root files: unexpected={rootfiles-expected}; missing={expected-rootfiles}")
    if not (ROOT/"packaging/pyproject.toml").is_file() or not (ROOT/"tests/pytest.ini").is_file():
        raise RuntimeError("Relocated packaging/test metadata missing")
    docs=sorted((ROOT/"docs").rglob("*.md"))
    required = {"README.md","CURRENT_STATE.md","WORKFLOW.md","RUNBOOK.md","REPOSITORY_MAP.md",
                "RESULTS_AND_GIT.md","PVI/README.md","PVI/METHOD.md","PVI/BENCHMARK.md",
                "PVI/LEGACY_PVIFL.md","PVI/SPARSE_BENCHMARK.md","PVI/SPARSE_FEDKLS.md",
                "FedKLS/README.md","wireless/README.md","archive/README.md"}
    found={path.relative_to(ROOT/"docs").as_posix() for path in docs}
    if not required<=found: raise RuntimeError("Missing core guides: "+repr(sorted(required-found)))
    errors=[]
    for path in [ROOT/"README.md",*docs]:
        text=path.read_text()
        # Only ordinary relative Markdown targets; source-path examples are code spans.
        for target in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)",text):
            if target.startswith(("https:","http:","mailto:","#")): continue
            filepart=unquote(target.split("#",1)[0])
            if not (path.parent/filepart).exists():
                errors.append(f"{path.relative_to(ROOT)} -> {target}")
    if errors: raise RuntimeError("Broken relative links:\n"+"\n".join(errors))
    idx=json.loads((ROOT/"docs/archive/INDEX.json").read_text())
    arc=ROOT/"docs/archive"/idx["archive"]
    if hashlib.sha256(arc.read_bytes()).hexdigest()!=idx["archive_sha256"]: raise RuntimeError("Historical capsule hash mismatch")
    with zipfile.ZipFile(arc) as z:
        for e in idx["files"]:
            b=z.read(e["path"])
            if len(b)!=e["bytes"] or hashlib.sha256(b).hexdigest()!=e["sha256"]:
                raise RuntimeError("Historical file mismatch: "+e["path"])
        if z.read("docs/EXPERIMENT_REGISTRY.json")!=(ROOT/"docs/EXPERIMENT_REGISTRY.json").read_bytes():
            raise RuntimeError("Legacy registry must remain byte-identical")
    # Avoid importing the training package solely to validate a documentation install.
    for base in ("scripts/analysis","scripts/maintenance","scripts/experiments"):
        for path in (ROOT/base).glob("*.py"):
            compile(path.read_text(),str(path),"exec")
    if not a.skip_benchmark:
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/analysis/stage41_sparse_benchmark.py"),"verify"],check=True)
        # The sparse verifier also checks the entire original 16-run dense capsule.
    print(f"PASS: root file contract, {len(docs)} guides/links, {len(idx['files'])} preserved files, legacy registry and helper syntax.")
if __name__=="__main__": main()
