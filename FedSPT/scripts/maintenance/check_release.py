#!/usr/bin/env python3
"""Read-only validation of packaged maintained files; generated results are separate."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args(argv)
    manifest=a.root/'RELEASE_MANIFEST.json'
    if not manifest.exists():
        raise SystemExit('RELEASE_MANIFEST.json is missing; this is not a packaged release tree')
    data=json.loads(manifest.read_text());bad=[]
    root=a.root.resolve()
    for relative,expected in data['files'].items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            bad.append(relative+' : missing/unsafe')
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            bad.append(relative+' : changed')
    if bad:
        print('\n'.join(bad));return 1
    print(f"PASS: {len(data['files'])} packaged files match release {data['version']}")
    return 0

if __name__=='__main__':
    sys.exit(main(argv_with_root()))
