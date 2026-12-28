#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,statistics
from fedspt.analysis.results import records
from fedspt.utils.io import read_csv
p=argparse.ArgumentParser(description="Read measured phase timings; no new training/profiling run")
p.add_argument("--root",type=Path,required=True);p.add_argument("--study",required=True)
if __name__=="__main__":
    a=p.parse_args(argv_with_root())
    for job,run,status in records(a.root,a.study,False):
        f=run/'metrics/round_metrics.csv'
        if not f.exists():continue
        rows=read_csv(f);print('\n',job['id'],'saved rounds=',len(rows))
        for key in ('local_training_wall_seconds','scoring_wall_seconds','reporting_wall_seconds','allocation_wall_seconds','round_wall_seconds'):
            vals=[float(r[key]) for r in rows if r.get(key)]
            if vals:print(f'{key}: {statistics.mean(vals):.3f} s/round')
