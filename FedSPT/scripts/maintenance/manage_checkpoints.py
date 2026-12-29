#!/usr/bin/env python3
"""Inspect or retire verified completed-study checkpoints (dry run by default)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import argv_with_root
import argparse
from fedspt.orchestration.checkpoint_lifecycle import manage_study

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--study', required=True)
    p.add_argument('--mode', choices=('keep-final','remove-all'), default='keep-final')
    p.add_argument('--review-zip', type=Path, help='Required for remove-all; NOT a checkpoint backup')
    p.add_argument('--apply', action='store_true', help='Actually remove selected verified tensors')
    a=p.parse_args(argv_with_root())
    try:
        manage_study(a.root,a.study,a.mode,a.apply,a.review_zip)
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        sys.exit(f'ERROR: {exc}')
