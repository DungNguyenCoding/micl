import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from fedspt.simulation.runner import train,verify_run
from fedspt.utils.checkpoint import load_checkpoint
from fedspt.utils.io import read_json,read_csv
from fedspt.orchestration.study import load_study
from fedspt.orchestration.resources import eligible_gpus,retry_decision


def compare_state(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:compare_state(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare_state(x,y)
    else:assert a==b


def test_exact_resume_and_rollback(tmp_path,tiny_config):
    a=tmp_path/'straight';b=tmp_path/'resumed'
    assert train(a,'debug_test','baseline','fedspt',0,tiny_config)==0
    assert train(b,'debug_test','baseline','fedspt',0,tiny_config,stop_after=1)==75
    run=b/'outputs/debug_test/baseline/fedspt/seed_000'
    extra=run/'metrics/clients/round_000099.csv.gz';extra.write_bytes(b'not committed')
    assert train(b,'debug_test','baseline','fedspt',0,tiny_config,resume=True)==0
    assert not extra.exists() and len(list((run/'local_only').rglob('round_000099.csv.gz')))==1
    sa,_=load_checkpoint(a/'outputs/debug_test/baseline/fedspt/seed_000');sb,_=load_checkpoint(run)
    compare_state(sa['state'],sb['state'])
    fa=read_json(a/'outputs/debug_test/baseline/fedspt/seed_000/final_metrics.json')
    fb=read_json(run/'final_metrics.json')
    for key in fa:
        if key!='evaluation_wall_seconds':assert fa[key]==fb[key]
    assert verify_run(run,2,True)['status']=='PASS'


def test_resume_rejects_numerical_config_change(tmp_path,tiny_config):
    assert train(tmp_path,'debug_identity','baseline','fedspt',0,tiny_config,stop_after=1)==75
    cfg=copy.deepcopy(tiny_config);cfg['learning']['mu_lr']*=.5
    assert train(tmp_path,'debug_identity','baseline','fedspt',0,cfg,resume=True)==1
    status=read_json(tmp_path/'outputs/debug_identity/baseline/fedspt/seed_000/status.json')
    assert 'identity mismatch' in status['error']


def test_matched_counts_replay(tmp_path,tiny_config):
    assert train(tmp_path,'debug_matched','baseline','fedspt',0,tiny_config)==0
    ref='outputs/debug_matched/baseline/fedspt/seed_000'
    assert train(tmp_path,'debug_matched','baseline','matched_euclidean',0,tiny_config,reference=ref)==0
    from fedspt.simulation.runner import read_client_csv
    for r in (1,2):
        a=read_client_csv(tmp_path/ref/'metrics/clients'/f'round_{r:06d}.csv.gz')
        b=read_client_csv(tmp_path/'outputs/debug_matched/baseline/matched_euclidean/seed_000/metrics/clients'/f'round_{r:06d}.csv.gz')
        assert [x['transmitted_count'] for x in a]==[x['transmitted_count'] for x in b]
        assert [x['bandwidth_hz'] for x in a]==[x['bandwidth_hz'] for x in b]


def test_study_matrix_and_dependency_manifest():
    root=Path(__file__).resolve().parents[1]
    m=load_study(root/'scripts/configs/studies/full_convergence_cifar10.yaml','full_example')
    assert len(m['jobs'])==28
    matches=[j for j in m['jobs'] if j['method']=='matched_euclidean']
    assert len(matches)==4 and all(len(j['dependencies'])==1 for j in matches)
    assert all(not Path(j['output']).is_absolute() for j in m['jobs'])


def test_dynamic_dual_gpu_eligibility_and_bounded_oom():
    devices=[{'id':'0','free_mib':10000},{'id':'1','free_mib':1000}]
    assert [x['id'] for x in eligible_gpus(devices,['0','1'],{}, {},100,4096)]==['0']
    devices[1]['free_mib']=12000
    assert [x['id'] for x in eligible_gpus(devices,['0','1'],{}, {},100,4096)]==['1','0']
    assert [x['id'] for x in eligible_gpus(devices,['0','1'],{'0':1}, {},100,4096)]==['1']
    assert eligible_gpus(devices,['0','1'],{'0':1},{'1':200},100,4096)==[]
    assert retry_decision(42,{},1,2)=='RETRY'
    assert retry_decision(42,{},2,2)=='RETRY'
    assert retry_decision(42,{},3,2)=='OOM_RETRIES_EXHAUSTED'
    assert retry_decision(1,{'error_kind':'FloatingPointError'},0,2)=='FAILED'


def test_duplicate_lock_and_safe_names(tmp_path):
    from fedspt.utils.io import exclusive_lock,validate_name,within
    with exclusive_lock(tmp_path/'controller.lock'):
        with pytest.raises(RuntimeError):
            with exclusive_lock(tmp_path/'controller.lock'):pass
    with pytest.raises(ValueError):validate_name('normal_study',True)
    with pytest.raises(ValueError):validate_name('full_../../escape',True)
    with pytest.raises(ValueError):within(tmp_path,'../escape')


def test_json_resolved_config_roundtrip(tmp_path,tiny_config):
    from fedspt.config import load_config
    from fedspt.utils.io import atomic_json
    p=tmp_path/'resolved.json'
    atomic_json(p,tiny_config)
    assert load_config(p)==tiny_config


def test_individual_run_manifest_and_frozen_queue(tmp_path,tiny_config):
    import copy
    from fedspt.orchestration.study import register_individual_run
    from fedspt.utils.io import read_json,atomic_json
    register_individual_run(tmp_path,'debug_individual','baseline','fedspt',0,tiny_config)
    path=tmp_path/'outputs/debug_individual/study_manifest.json'
    original=read_json(path)
    assert len(original['jobs'])==1
    register_individual_run(tmp_path,'debug_individual','baseline','eq_fisher',0,tiny_config)
    assert len(read_json(path)['jobs'])==2
    changed=copy.deepcopy(tiny_config);changed['learning']['damping']=.5
    import pytest
    with pytest.raises(ValueError):
        register_individual_run(tmp_path,'debug_individual','baseline','fedspt',0,changed,resume=True)
    queued=copy.deepcopy(original);queued.pop('kind');atomic_json(path,queued)
    register_individual_run(tmp_path,'debug_individual','baseline','fedspt',0,tiny_config)
    assert read_json(path)==queued


def test_deterministic_source_snapshot(tmp_path):
    from fedspt.utils.provenance import source_manifest,save_source_snapshot
    from fedspt.utils.io import file_sha
    m=source_manifest()
    first=save_source_snapshot(tmp_path,'debug_one',m)
    second=save_source_snapshot(tmp_path,'debug_two',m)
    assert first['sha256']==second['sha256']
    assert save_source_snapshot(tmp_path,'debug_one',m)==first


def test_training_label_identity_recorded(tiny_config,tmp_path):
    import hashlib
    from fedspt.datasets.loader import load_data
    data=load_data(tiny_config,tmp_path)
    assert data.metadata['train_labels_sha256']==hashlib.sha256(data.y.numpy().tobytes()).hexdigest()
