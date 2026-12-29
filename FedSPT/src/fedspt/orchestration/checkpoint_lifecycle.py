"""Retire completed-run tensors without changing numerical state or evidence.

The original checkpoint inventory and latest pointer remain historical records.
A separate write-ahead receipt records authorization before unlinking. Only the
listed, hash-verified checkpoint files may be removed. A missing file without a
matching receipt is an error, not evidence of successful retirement.
"""
from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from ..utils.io import atomic_json, exclusive_lock, file_sha, read_json, utc_now, validate_name, within

RECEIPT = 'checkpoint_retirement.json'


def checkpoint_path(run, entry):
    r = entry['round']
    if not isinstance(r, int) or r < 0:
        raise ValueError('Invalid checkpoint round')
    expected = f'checkpoints/state_round_{r:06d}.pt'
    if entry['path'] != expected:
        raise ValueError(f'Unexpected checkpoint path: {entry["path"]}')
    path = run / expected
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Refusing checkpoint symlink: {path}')
    if not path.resolve().is_relative_to(run.resolve()):
        raise ValueError('Checkpoint escapes run')
    return path


def receipt(run):
    p = run / RECEIPT
    if p.is_symlink():
        raise ValueError('Retirement receipt is a symlink')
    value = read_json(p) if p.exists() else {'schema': 'fedspt_checkpoint_retirement_v1', 'entries': [], 'state': 'complete'}
    if value['schema'] != 'fedspt_checkpoint_retirement_v1':
        raise ValueError('Unknown retirement receipt schema')
    return value


def plan_run(run, mode='keep-final', expected_rounds=None):
    """Must be called with the run lock held. Read/verify only."""
    from ..simulation.runner import verify_run
    run = Path(run).resolve()
    if mode not in ('keep-final', 'remove-all'):
        raise ValueError('Invalid retirement mode')
    status = read_json(run/'status.json')
    rc = read_json(run/'run_config.json')
    target = rc['config']['training']['rounds']
    if status.get('status') != 'COMPLETE' or status.get('completed_rounds') != target or status.get('requested_rounds') != target:
        raise ValueError(f'Not a completed run at its requested horizon: {run}')
    if expected_rounds is not None and target != expected_rounds:
        raise ValueError('Frozen study horizon differs')
    pointer = read_json(run/'latest_checkpoint.json')
    inventory = read_json(run/'checkpoint_inventory.json')
    if not inventory or len({x['round'] for x in inventory}) != len(inventory) or pointer not in inventory or pointer['round'] != target or max(x['round'] for x in inventory) != target:
        raise ValueError('Final checkpoint inventory/pointer mismatch')
    previous = receipt(run)
    # Keep explicitly pinned snapshots as well as final (official studies pin none).
    pinned = set(rc['config']['training']['keep_rounds'])
    candidates = []
    for info in inventory:
        p = checkpoint_path(run, info)
        if not p.exists():
            if not any(x['checkpoint'] == info for x in previous['entries']):
                raise ValueError(f'Unexpected missing checkpoint: {p}; no retirement receipt')
            continue
        if not p.is_file() or p.stat().st_size != info['bytes'] or file_sha(p) != info['sha256']:
            raise ValueError(f'Checkpoint size/hash mismatch: {p}')
        if mode == 'remove-all' or info['round'] != target and info['round'] not in pinned:
            candidates.append(info)
    final_present = checkpoint_path(run, pointer).is_file()
    if mode == 'keep-final' and not final_present:
        raise ValueError('Final checkpoint is no longer present; numerical results remain available')
    # Actual checkpoint load/schema/fixed-prior check while it is still present.
    verify_run(run, target, checkpoint=final_present)
    return candidates


def execute_plan(run, candidates, mode, review_sha=None):
    """Write-ahead receipt then unlink. Lock must remain held through operation."""
    run = Path(run).resolve()
    if mode == 'remove-all' and not review_sha:
        raise ValueError('Removing final tensors requires verified review export')
    if not candidates:
        previous = receipt(run)
        if previous['state'] == 'planned':
            # A previous attempt may have been interrupted after unlinking.
            previous['state'] = 'complete'
            atomic_json(run/RECEIPT, previous)
        return 0
    record = receipt(run)
    # Journal exact identities, not just pathnames, before removing any file.
    for info in candidates:
        record['entries'].append({'checkpoint': info, 'mode': mode, 'authorized_at_utc': utc_now(), 'review_zip_sha256': review_sha})
    record['state'] = 'planned'
    atomic_json(run/RECEIPT, record)
    for info in candidates:
        checkpoint_path(run, info).unlink()
    record['state'] = 'complete'
    atomic_json(run/RECEIPT, record)
    return sum(x['bytes'] for x in candidates)


def retire_after_success(run):
    """Automatic policy for a successful CLI worker; no final deletion."""
    run = Path(run).resolve()
    with exclusive_lock(run/'run.lock'):
        items = plan_run(run)
        return execute_plan(run, items, 'keep-final')


def verify_review_export(root, study, archive, runs):
    """Check the exact exported scientific evidence against current files.

    An archive is NOT a tensor backup. Explicit final removal is irreversible
    unless the researcher independently retained a tensor copy.
    """
    root = Path(root).resolve()
    archive = Path(archive).resolve(strict=True)
    required = {f'outputs/{study}/study_manifest.json'}
    for run in runs:
        rel = run.relative_to(root)
        for name in ('run_config.json', 'data_manifest.json', 'source_manifest.json', 'model_layout.json', 'final_metrics.json', 'status.json', 'checkpoint_inventory.json', 'latest_checkpoint.json'):
            required.add((rel/name).as_posix())
        required.update(p.relative_to(root).as_posix() for p in (run/'metrics').rglob('*') if p.is_file())
        for name in ('round_metrics.csv','global_metrics.csv','endpoint_metrics.csv'):
            required.add((rel/'metrics'/name).as_posix())
        rc = read_json(run/'run_config.json')
        required.add(rc['source_snapshot']['path'])
        ref = run/'reference_counts_manifest.json'
        if ref.exists():
            required.add(ref.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError('Duplicate names in review ZIP')
        manifest = json.loads(z.read('REVIEW_MANIFEST.json'))
        if manifest['study'] != study:
            raise ValueError('Review ZIP is for another study')
        hashes = manifest['file_hashes']
        for rel in sorted(required):
            p = within(root, rel)
            if rel not in hashes or not p.is_file() or file_sha(p) != hashes[rel] or hashlib.sha256(z.read(rel)).hexdigest() != hashes[rel]:
                raise ValueError(f'Review ZIP missing or mismatched evidence: {rel}')
        # Also detect any corrupt or missing archived evidence, not only required files.
        for rel, expected in hashes.items():
            if hashlib.sha256(z.read(rel)).hexdigest() != expected:
                raise ValueError(f'Corrupt review ZIP entry: {rel}')
    return file_sha(archive)


def manage_study(root, study, mode='keep-final', apply=False, review_zip=None):
    """All requested jobs must be complete. Plan ALL before unlinking ANY."""
    root = Path(root).resolve(); validate_name(study, True)
    folder = root/'outputs'/study
    if not (folder/'study_manifest.json').is_file():
        raise ValueError('No study manifest')
    if mode == 'remove-all' and review_zip is None:
        raise ValueError('remove-all requires --review-zip for the completed study')
    plans = []
    with ExitStack() as locks:
        locks.enter_context(exclusive_lock(root/'logs'/study/'controller.lock'))
        locks.enter_context(exclusive_lock(folder/'manifest.lock'))
        manifest = read_json(folder/'study_manifest.json')
        if manifest['study'] != study or not manifest['jobs']:
            raise ValueError('Study manifest mismatch or empty study')
        for job in manifest['jobs']:
            from ..simulation.runner import run_relative
            expected = run_relative(study, job['case'], job['method'], job['seed'])
            if job['output'] != expected:
                raise ValueError('Manifest output path does not match run identity')
            run = within(root, expected)
            if not run.is_dir() or run != root/expected:
                raise ValueError(f'Missing or redirected run: {run}')
            locks.enter_context(exclusive_lock(run/'lifecycle.lock'))
            locks.enter_context(exclusive_lock(run/'run.lock'))
            rc = read_json(run/'run_config.json')
            if rc['config'] != job['config'] or rc['seed'] != job['seed'] or rc['method'] != job['method']:
                raise ValueError(f'Run configuration differs from frozen study: {run}')
            plans.append((run, plan_run(run, mode, job['config']['training']['rounds'])))
        review_sha = verify_review_export(root, study, review_zip, [r for r,_ in plans]) if mode == 'remove-all' else None
        total = sum(x['bytes'] for _,items in plans for x in items)
        print(f'{study}: {len(plans)} complete runs; {sum(len(items) for _,items in plans)} checkpoint tensors; {total/2**30:.3f} GiB reclaimable; mode={mode}')
        for run, items in plans:
            print(f'  {run.relative_to(root)}: {len(items)} files, {sum(x["bytes"] for x in items)/2**30:.3f} GiB')
        if apply:
            for run, items in plans:
                execute_plan(run, items, mode, review_sha)
            print(f'COMPLETE: filesystem available {shutil.disk_usage(root).free/2**30:.3f} GiB; metrics and historical inventories preserved')
        else:
            print('DRY RUN ONLY: no tensors removed')
    return total
