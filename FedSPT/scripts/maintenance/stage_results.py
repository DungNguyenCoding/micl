#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,subprocess
from fedspt.utils.git_policy import forbidden,LIMIT
from fedspt.utils.io import validate_name
p=argparse.ArgumentParser(description='Preview eligible official result files; --apply stages but never commits')
p.add_argument('--root',type=Path,required=True);p.add_argument('--study',required=True);p.add_argument('--apply',action='store_true')
if __name__=='__main__':
    a=p.parse_args(argv_with_root());validate_name(a.study,True)
    if not a.study.startswith('full_'):raise SystemExit('Only full_ studies are eligible')
    candidates=[]
    for folder in ('outputs','logs','reports'):
        for f in sorted((a.root/folder/a.study).rglob('*')):
            if not f.is_file() or f.is_symlink():continue
            rel=f.relative_to(a.root).as_posix();why=forbidden(rel)
            if why or f.stat().st_size>LIMIT:continue
            ignored=subprocess.run(['git','check-ignore','-q',rel],cwd=a.root).returncode==0
            if not ignored:candidates.append(rel);print('ELIGIBLE',rel)
    print('Eligible files:',len(candidates),'Mode:','STAGE' if a.apply else 'PREVIEW')
    if a.apply:
        for i in range(0,len(candidates),50):
            subprocess.run(['git','add','--',*candidates[i:i+50]],cwd=a.root,check=True)
        print('Staged only. Inspect git diff --cached before committing.')
