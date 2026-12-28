#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,os,subprocess
p=argparse.ArgumentParser(description='Install repository-local hooks only; does not change global Git config')
p.add_argument('--root',type=Path,required=True);p.add_argument('--replace-existing',action='store_true')
if __name__=='__main__':
    a=p.parse_args(argv_with_root())
    subprocess.run(['git','rev-parse','--show-toplevel'],cwd=a.root,check=True)
    current=subprocess.run(['git','config','--get','core.hooksPath'],cwd=a.root,capture_output=True,text=True).stdout.strip()
    if current not in ('','.githooks') and not a.replace_existing:
        raise SystemExit('Existing custom hooksPath: '+current+'; inspect before using --replace-existing')
    hook=a.root/'.githooks/pre-commit';hook.chmod(hook.stat().st_mode|0o111)
    subprocess.run(['git','config','--local','core.hooksPath','.githooks'],cwd=a.root,check=True)
    print('Installed .githooks locally. Reinstall on each clone.')
