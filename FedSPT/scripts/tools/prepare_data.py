#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse
from fedspt.datasets.registry import raw_dataset
p=argparse.ArgumentParser(description="Explicit CIFAR-10/MNIST preparation; downloading requires --download")
p.add_argument("--root",type=Path,required=True);p.add_argument("--datasets",nargs="+",choices=["cifar10","mnist"],default=["cifar10","mnist"])
p.add_argument("--download",action="store_true")
if __name__=="__main__":
    a=p.parse_args(argv_with_root())
    for name in a.datasets:
        for train in (True,False):
            data=raw_dataset(name,a.root/'data',train,a.download)
            print(name,'train' if train else 'test','examples=',len(data))
