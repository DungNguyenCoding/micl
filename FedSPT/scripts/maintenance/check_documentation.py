#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,ast,re
p=argparse.ArgumentParser(description='Check documented local links, Python syntax and configuration schemas')
p.add_argument('--root',type=Path,required=True)
if __name__=='__main__':
    a=p.parse_args(argv_with_root());errors=[];n=0
    for file in [a.root/'README.md',*(a.root/'docs').rglob('*.md')]:
        n+=1
        for dest in re.findall(r'\]\(([^)]+)\)',file.read_text()):
            if dest.startswith(('http:','https:','#','mailto:')):continue
            path=(file.parent/dest.split('#')[0]).resolve()
            if not path.exists():errors.append(f'{file}: missing link {dest}')
    pyfiles=[p for base in ('src','scripts','tests') for p in (a.root/base).rglob('*.py')]
    for file in pyfiles:
        try:ast.parse(file.read_text(),filename=str(file))
        except SyntaxError as e:errors.append(str(e))
    from fedspt.config import load_config
    from fedspt.orchestration.study import load_study
    for file in (a.root/'scripts/configs/base').glob('*.yaml'):
        try:load_config(file)
        except Exception as e:errors.append(f'{file}: {e}')
    for file in (a.root/'scripts/configs/studies').glob('*.yaml'):
        try:load_study(file,'debug_documentation_check' if file.name.startswith('debug_') else 'full_documentation_check')
        except Exception as e:errors.append(f'{file}: {e}')
    if errors:raise SystemExit('\n'.join(errors))
    print(f'PASS: {n} documents, {len(pyfiles)} Python files, local links and all configuration schemas')
