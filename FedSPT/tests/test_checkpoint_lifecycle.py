"""Completed-only checkpoint retirement; CPU fixtures, no GPU claims."""
import json
from pathlib import Path
import subprocess
import sys
import pytest
from fedspt.orchestration.checkpoint_lifecycle import manage_study, plan_run, retire_after_success, RECEIPT
from fedspt.orchestration.study import register_individual_run, load_study
from fedspt.simulation.runner import train, verify_run
from fedspt.utils.io import read_json, file_sha, exclusive_lock
from fedspt.analysis.results import export_study
from fedspt.utils.provenance import source_manifest

ROOT=Path(__file__).resolve().parents[1]
STUDY='debug_lifecycle'


def make_run(root,cfg,case='baseline',stop=None):
    register_individual_run(root,STUDY,case,'fedspt',0,cfg)
    assert train(root,STUDY,case,'fedspt',0,cfg,stop_after=stop)==(75 if stop is not None else 0)
    return root/'outputs'/STUDY/case/'fedspt/seed_000'


def tensors(run):
    return sorted((run/'checkpoints').glob('*.pt'))


def metric_hashes(run):
    return {str(p.relative_to(run)):file_sha(p) for p in (run/'metrics').rglob('*') if p.is_file()}


def test_manual_keep_final_and_idempotence(tmp_path,tiny_config):
    run=make_run(tmp_path,tiny_config)
    old=tensors(run);assert len(old)==2
    original=metric_hashes(run);inventory=(run/'checkpoint_inventory.json').read_bytes()
    size=old[0].stat().st_size
    assert manage_study(tmp_path,STUDY)==size
    assert tensors(run)==old
    assert manage_study(tmp_path,STUDY,apply=True)==size
    assert tensors(run)==old[1:]
    assert (run/'checkpoint_inventory.json').read_bytes()==inventory
    assert read_json(run/RECEIPT)['state']=='complete'
    assert verify_run(run,2,True)['status']=='PASS'
    assert manage_study(tmp_path,STUDY,apply=True)==0
    assert metric_hashes(run)==original


def test_remove_all_needs_export_and_keeps_numeric(tmp_path,tiny_config):
    run=make_run(tmp_path,tiny_config)
    original=metric_hashes(run)
    with pytest.raises(ValueError,match='review-zip'):
        manage_study(tmp_path,STUDY,'remove-all',True)
    assert len(tensors(run))==2
    export=export_study(tmp_path,STUDY)
    # A modified metric is not covered by the previously exported archive.
    endpoint=run/'metrics/endpoint_metrics.csv';data=endpoint.read_bytes()
    endpoint.write_bytes(data+b'\n')
    with pytest.raises(ValueError,match='mismatched evidence'):
        manage_study(tmp_path,STUDY,'remove-all',True,export)
    assert len(tensors(run))==2
    endpoint.write_bytes(data)
    assert manage_study(tmp_path,STUDY,'remove-all',True,export)>0
    assert tensors(run)==[]
    assert verify_run(run,2,False)['status']=='PASS'
    assert manage_study(tmp_path,STUDY,'remove-all',True,export)==0
    assert metric_hashes(run)==original
    # A CLI resume must refuse without changing the already COMPLETE status.
    status=(run/'status.json').read_bytes()
    r=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/experiments/run.py'),'--root',str(tmp_path),'--study',STUDY,'--config',str(ROOT/'scripts/configs/base/synthetic_test.yaml'),'--resume'],capture_output=True,text=True)
    assert r.returncode!=0 and 'no local final tensor' in r.stderr
    assert (run/'status.json').read_bytes()==status
    r=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/tools/verify.py'),'--root',str(tmp_path),'--study',STUDY,'--checkpoint'],capture_output=True,text=True)
    assert r.returncode!=0 and 'strict' in r.stderr


def test_refuse_paused_or_locked_study(tmp_path,tiny_config):
    run=make_run(tmp_path,tiny_config,stop=1)
    original=tensors(run)
    with pytest.raises(ValueError,match='Not a completed run'):
        manage_study(tmp_path,STUDY,apply=True)
    assert tensors(run)==original
    with exclusive_lock(run/'run.lock'):
        with pytest.raises(RuntimeError,match='holds the lock'):
            manage_study(tmp_path,STUDY,apply=True)
    assert tensors(run)==original


def test_refuse_corrupt_and_missing_without_receipt(tmp_path,tiny_config):
    run=make_run(tmp_path,tiny_config)
    old=tensors(run);data=old[0].read_bytes();old[0].write_bytes(data+b'x')
    with pytest.raises(ValueError,match='size/hash mismatch'):
        manage_study(tmp_path,STUDY,apply=True)
    assert tensors(run)==old
    old[0].unlink()
    with pytest.raises(ValueError,match='Unexpected missing checkpoint'):
        manage_study(tmp_path,STUDY,apply=True)
    assert old[1].exists()


def test_preflight_entire_study_before_any_removal(tmp_path,tiny_config):
    a=make_run(tmp_path,tiny_config,case='a')
    b=make_run(tmp_path,tiny_config,case='b')
    old=tensors(a);tensors(b)[0].write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='size/hash mismatch'):
        manage_study(tmp_path,STUDY,apply=True)
    assert tensors(a)==old and not (a/RECEIPT).exists()


def test_cli_pause_resume_automatic_retention(tmp_path):
    cmd=[sys.executable,'-B',str(ROOT/'scripts/experiments/run.py'),'--root',str(tmp_path),'--study',STUDY,'--config',str(ROOT/'scripts/configs/base/synthetic_test.yaml')]
    r=subprocess.run(cmd+['--stop-after','1'],capture_output=True,text=True)
    assert r.returncode==75,r.stderr
    run=tmp_path/'outputs'/STUDY/'baseline/fedspt/seed_000'
    assert len(tensors(run))==2 and not (run/RECEIPT).exists()
    r=subprocess.run(cmd+['--resume'],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    assert 'CHECKPOINT_LIFECYCLE keep-final' in r.stdout and len(tensors(run))==1
    assert verify_run(run,2,True)['status']=='PASS'


def test_pinned_rounds_preserved(tmp_path,tiny_config):
    tiny_config['training']['keep_rounds']=[0]
    run=make_run(tmp_path,tiny_config)
    assert len(tensors(run))==3
    assert retire_after_success(run)>0
    assert [p.name for p in tensors(run)]==['state_round_000000.pt','state_round_000002.pt']


def test_item5_matrix_and_source_identity():
    m=load_study(ROOT/'scripts/configs/studies/full_score_reporting_cifar10_seed0.yaml','full_score_reporting_test')
    assert len(m['jobs'])==9
    assert {j['seed'] for j in m['jobs']}=={0}
    assert all(j['config']['training']['rounds']==200 and j['config']['wireless']['bandwidth_hz']==8e6 and j['config']['learning']['initialization']=='centered_prior' for j in m['jobs'])
    assert {j['config']['reporting']['mode'] for j in m['jobs']}=={'adaptive','common','exact'}
    assert source_manifest()['sha256']=='3df113d699c5b46b4c3edf2cb294fd92503f36c81625b3b71b7f4ae7894e9650'
