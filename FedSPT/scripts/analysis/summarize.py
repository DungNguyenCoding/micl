#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse
from fedspt.analysis.results import summarize_study,export_study
p=argparse.ArgumentParser(description="Summarize completed results without training or CUDA")
p.add_argument("--root",type=Path,required=True);p.add_argument("--study",required=True)
p.add_argument("--export",action="store_true")
if __name__=="__main__":
    a=p.parse_args(argv_with_root());print(summarize_study(a.root,a.study))
    if a.export:print("UPLOAD",export_study(a.root,a.study))
