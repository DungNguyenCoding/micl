#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,json
from fedspt.simulation.runner import verify_run
from fedspt.analysis.results import records
from fedspt.utils.io import within
p=argparse.ArgumentParser(description="Verify numerical evidence, work/communication ledgers and optional checkpoint hashes")
p.add_argument("--root",type=Path,required=True)
g=p.add_mutually_exclusive_group(required=True);g.add_argument("--run");g.add_argument("--study")
p.add_argument("--checkpoint",action="store_true");p.add_argument("--require-real",action="store_true")
p.add_argument("--completed-only",action="store_true",help="Explicitly permit a partial-study verification")
if __name__=="__main__":
    a=p.parse_args(argv_with_root())
    if a.run:print(json.dumps(verify_run(within(a.root,a.run),checkpoint=a.checkpoint,require_real=a.require_real),indent=2))
    else:
        results=[]
        for job,run,status in records(a.root,a.study,a.completed_only):
            results.append({"run":job["id"],**verify_run(run,job['config']['training']['rounds'],a.checkpoint,a.require_real)})
        if not results:raise SystemExit("No completed runs to verify")
        print(json.dumps(results,indent=2));print("PASS",len(results),"runs")
