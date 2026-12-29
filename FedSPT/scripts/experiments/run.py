#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root
import argparse
from fedspt.simulation.runner import main, run_relative
from fedspt.orchestration.checkpoint_lifecycle import retire_after_success, checkpoint_path
from fedspt.utils.io import read_json, exclusive_lock


def cli(argv):
    # Only identify the run for lifecycle operations; the numerical runner owns
    # all scientific argument parsing and validation.
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--root',type=Path);p.add_argument('--study')
    p.add_argument('--case',default='baseline');p.add_argument('--method',default='fedspt')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--resume',action='store_true')
    a,_=p.parse_known_args(argv)
    run = a.root.resolve()/run_relative(a.study,a.case,a.method,a.seed) if a.root and a.study else None
    if run is None:
        return main(argv)
    # Serialize lifecycle maintenance with the CLI worker, including the
    # gap between runner completion and postprocessing.
    with exclusive_lock(run/'lifecycle.lock'):
        return run_and_retire(argv, a, run)


def run_and_retire(argv, a, run):
    # Do not allow retired COMPLETE results to be marked FAILED by a resume
    # attempt. Queue-level resume already skips numerically verified COMPLETEs.
    if a.resume and run is not None and (run/'status.json').exists():
        status=read_json(run/'status.json')
        if status.get('status')=='COMPLETE':
            pointer=run/'latest_checkpoint.json'
            if not pointer.exists() or not checkpoint_path(run,read_json(pointer)).is_file():
                sys.exit('Completed run has no local final tensor; numerical evidence is preserved. Restore checkpoint to resume, or use a fresh study. For completed evidence use verify.py without --checkpoint.')
    code=main(argv)
    if code==0 and run is not None:
        try:
            reclaimed=retire_after_success(run)
            print(f'CHECKPOINT_LIFECYCLE keep-final reclaimed_bytes={reclaimed}',flush=True)
        except Exception as exc:
            # Scientific completion remains valid; failed maintenance must be
            # visible but must not trigger a training retry or final deletion.
            print(f'CHECKPOINT_LIFECYCLE_WARNING {exc!r}; use manage_checkpoints.py after review',flush=True)
    return code

if __name__ == '__main__':
    sys.exit(cli(argv_with_root()))
