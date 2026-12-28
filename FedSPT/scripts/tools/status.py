#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,json,time
from fedspt.analysis.results import records
from fedspt.utils.io import read_json
p=argparse.ArgumentParser(description="Observe study status; Ctrl+C stops only this monitor")
p.add_argument("--root",type=Path,required=True);p.add_argument("--study",required=True)
p.add_argument("--watch",type=float,default=0)
if __name__=="__main__":
    a=p.parse_args(argv_with_root())
    try:
        while True:
            print("\nSTUDY",a.study,flush=True)
            controller=a.root/"logs"/a.study/"controller_status.json"
            if controller.exists():print(json.dumps(read_json(controller),indent=2))
            for job,run,status in records(a.root,a.study,False):
                print(f"{job['id']:<65} {status.get('status','PENDING'):<16} round={status.get('completed_rounds',0)} durable={status.get('last_durable_round',0)}")
            if a.watch<=0:break
            time.sleep(a.watch)
    except KeyboardInterrupt:pass
