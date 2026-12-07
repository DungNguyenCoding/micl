#!/usr/bin/env python3
"""Safely target one old Stage-22 controller by its exact nohup PID file.

Default is read-only. With --confirm, sends SIGTERM to that controller and
its currently observed descendants; never uses broad pkill patterns or an
unguarded process-group signal. Does not delete output files.

NOTE: Ray worker processes that daemonized outside the original process tree
may survive; inspect nvidia-smi / pgrep before launching the next queue.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import time

EXPECTED = 'mnist_stage22_s10_multiseed.py'


def processes():
    out = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,args='], text=True)
    result = {}
    for ln in out.splitlines():
        m = re.match(r'^\s*(\d+)\s+(\d+)\s+(.*)$', ln)
        if m:
            result[int(m[1])] = (int(m[2]), m[3])
    return result


def descendants(pid, proc):
    found = []
    todo = [pid]
    while todo:
        parent = todo.pop(0)
        for child, (ppid, _) in proc.items():
            if ppid == parent and child not in found and child != pid:
                found.append(child)
                todo.append(child)
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pidfile', type=Path, required=True)
    p.add_argument('--confirm', action='store_true', help='SIGTERM the verified controller tree')
    args = p.parse_args()
    if not args.pidfile.is_file():
        raise SystemExit(f'PID file not found: {args.pidfile}')
    pid = int(args.pidfile.read_text().strip())
    if pid <= 1 or pid == os.getpid():
        raise SystemExit('Invalid target PID')
    proc = processes()
    if pid not in proc:
        print(f'Controller PID {pid} no longer exists. Nothing to terminate.')
        return
    cmd = proc[pid][1]
    if EXPECTED not in cmd or 'run' not in cmd:
        raise SystemExit(f'REFUSING: PID {pid} does not identify the old Stage-22 controller. Command: {cmd}')
    children = descendants(pid, proc)
    targets = [*reversed(children), pid]
    print('Old Stage-22 controller process tree:')
    for target in targets:
        print(f'  PID={target:>8} CMD={proc.get(target, (None, "exited"))[1][:210]}')
    if not args.confirm:
        print('DRY RUN: no signals sent. Add --confirm to stop exactly these PIDs.')
        return
    print('Sending SIGTERM (not SIGKILL) to this captured process tree...')
    for target in targets:
        try:
            os.kill(target, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(3)
    remaining = [p for p in targets if p in processes()]
    if remaining:
        print('Some targeted PIDs still exist (may include exited zombies):', remaining)
        print('Inspect those processes manually; no forced SIGKILL performed.')
    else:
        print('No targeted PIDs remain.')
    print('Inspect: pgrep -af "bayesfl.main|mnist_stage22_s10_multiseed.py|raylet"; nvidia-smi')
    print('Keep interrupted outputs; use all5 continuation archive-partials AFTER confirming no worker remains.')


if __name__ == '__main__':
    main()
