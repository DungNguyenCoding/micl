#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse
from fedspt.analysis.results import summarize_study
from fedspt.utils.io import read_csv,atomic_csv,validate_name
p=argparse.ArgumentParser(description="Combine labeled summaries from explicitly selected studies")
p.add_argument("--root",type=Path,required=True);p.add_argument("--studies",nargs="+",required=True)
p.add_argument("--report-name",required=True,help="full_ or debug_ report folder name")
if __name__=="__main__":
    a=p.parse_args(argv_with_root());validate_name(a.report_name,True);rows=[]
    for study in a.studies:
        summarize_study(a.root,study)
        f=a.root/"reports"/study/"endpoints_mean_sd.csv"
        if f.exists(): rows.extend({"study":study,**r} for r in read_csv(f))
    dest=a.root/"reports"/a.report_name/"cross_study_endpoints.csv"
    atomic_csv(dest,rows);print(dest)
