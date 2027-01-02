"""Fixture tests for the analysis-only combined bandwidth reader.

The tiny hand-written records are test fixtures, not research results.
"""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('combined_bandwidth_cli', ROOT/'scripts/plot/bandwidth_sweep_combined.py')
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_study(root, name, bandwidth, *, source='same-source', alpha=0.1):
    jobs = []
    cfg = {'dataset': {'synthetic': False, 'clients': 2, 'alpha': alpha},
           'wireless': {'bandwidth_hz': bandwidth*1e6},
           'training': {'rounds': 20},
           'evaluation': {'mc_samples': 8, 'endpoint_mc_samples': 32, 'every': 10}}
    for method in MOD.METHODS:
        output = f'outputs/{name}/baseline/{method}/seed_000'
        run = root/output
        job = {'case': 'baseline', 'method': method, 'seed': 0, 'output': output, 'config': copy.deepcopy(cfg)}
        jobs.append(job)
        write_json(run/'status.json', {'status': 'COMPLETE', 'completed_rounds': 20, 'synthetic': False})
        write_json(run/'run_config.json', {'config': cfg, 'method': method, 'seed': 0,
                   'source_sha256': source, 'data_sha256': 'same-data', 'prior_mean_sha256': 'same-prior'})
        write_json(run/'source_manifest.json', {'sha256': source})
        write_json(run/'verification.json', {'status': 'PASS', 'rounds': 20, 'client_records': 40})
        mc = 0 if method == 'sparse_fedavg' else 8
        end_mc = 0 if method == 'sparse_fedavg' else 32
        accuracies = [10, 12, 28, 32] if method != 'full_equal' else [10, 10, 12, 15]
        write_json(run/'final_metrics.json', {'round': 20, 'endpoint': True, 'mc_samples': end_mc,
                   'predictive_accuracy_pct': accuracies[-1]})
        path = run/'metrics/global_metrics.csv'; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as f:
            w = csv.writer(f); w.writerow(['round','mc_samples','endpoint','predictive_accuracy_pct'])
            w.writerows((r,mc,False,y) for r,y in zip([0,1,10,20],accuracies))
    write_json(root/'outputs'/name/'study_manifest.json', {'study': name, 'jobs': jobs})


def test_combines_compatible_cells_and_censors(tmp_path):
    fixture_study(tmp_path, 'full_new', 4)
    fixture_study(tmp_path, 'full_reference', 8)
    rows, src = MOD.collect(tmp_path, ['full_new','full_reference'], [0], [4,8], 30)
    assert src == 'same-source' and len(rows) == 14
    assert rows[4,'fedspt',0]['first_recorded_round'] == 20
    assert rows[8,'full_equal',0]['first_recorded_round'] == ''
    assert rows[8,'full_equal',0]['target_reached'] is False
    assert rows[8,'full_equal',0]['censoring_round'] == 20


def test_rejects_missing_and_duplicate_cells(tmp_path):
    fixture_study(tmp_path, 'full_reference', 8)
    with pytest.raises(ValueError, match='Missing requested cells'):
        MOD.collect(tmp_path, ['full_reference'], [0], [4,8], 30)
    fixture_study(tmp_path, 'full_duplicate', 8)
    with pytest.raises(ValueError, match='Duplicate numerical cell'):
        MOD.collect(tmp_path, ['full_reference','full_duplicate'], [0], [8], 30)


@pytest.mark.parametrize('difference', ['source', 'config'])
def test_rejects_non_bandwidth_changes(tmp_path, difference):
    fixture_study(tmp_path, 'full_reference', 8)
    kwargs = {'source':'different-source'} if difference == 'source' else {'alpha':0.3}
    fixture_study(tmp_path, 'full_new', 4, **kwargs)
    with pytest.raises(ValueError, match='identity differs|Non-bandwidth configuration difference'):
        MOD.collect(tmp_path, ['full_new','full_reference'], [0], [4,8], 30)
