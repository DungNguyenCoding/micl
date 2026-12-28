#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse
from fedspt.analysis.results import export_study
p=argparse.ArgumentParser(description="Create one portable study review ZIP; excludes checkpoint tensors")
p.add_argument("--root",type=Path,required=True);p.add_argument("--study",required=True)
if __name__=="__main__":
    a=p.parse_args(argv_with_root());print("UPLOAD",export_study(a.root,a.study))
