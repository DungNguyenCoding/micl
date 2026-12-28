#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse
from fedspt.utils.git_policy import staged_violations
p=argparse.ArgumentParser(description='Check actual Git index blobs, not only working-tree file sizes')
p.add_argument('--root',type=Path,required=True)
if __name__=='__main__':
    a=p.parse_args(argv_with_root());n,errors=staged_violations(a.root)
    for path,why in errors:print('REJECT',path,why)
    if errors:raise SystemExit(1)
    print('PASS:',n,'index entries satisfy naming and 50 MB policy')
