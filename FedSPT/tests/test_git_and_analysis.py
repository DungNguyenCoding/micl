from pathlib import Path
import importlib
import subprocess
import sys
import numpy as np
import pytest
from fedspt.utils.git_policy import forbidden,staged_violations
from fedspt.utils.io import atomic_json,atomic_csv,read_csv
from fedspt.analysis.results import sample_stats,export_study
from fedspt.analysis.plotting import plot_study


def test_prefix_gitignore_and_forced_checkpoint(tmp_path):
    root=Path(__file__).resolve().parents[1]
    (tmp_path/'.gitignore').write_bytes((root/'.gitignore').read_bytes())
    subprocess.run(['git','init','-q'],cwd=tmp_path,check=True)
    paths=['outputs/debug_smoke/a.csv','outputs/full_main/a.csv','outputs/full_main/checkpoints/a.pt','logs/full_main/a.log','plots/a.png']
    for path in paths:
        f=tmp_path/path;f.parent.mkdir(parents=True,exist_ok=True);f.write_text('x')
    checks=[subprocess.run(['git','check-ignore','-q',p],cwd=tmp_path).returncode==0 for p in paths]
    assert checks==[True,False,True,False,True]
    subprocess.run(['git','add','outputs/full_main/a.csv'],cwd=tmp_path,check=True)
    assert staged_violations(tmp_path)[1]==[]
    subprocess.run(['git','add','-f','outputs/full_main/checkpoints/a.pt'],cwd=tmp_path,check=True)
    assert any('checkpoint' in reason or 'local-only' in reason for _,reason in staged_violations(tmp_path)[1])


def test_staged_blob_size_not_worktree_size(tmp_path):
    subprocess.run(['git','init','-q'],cwd=tmp_path,check=True)
    path=tmp_path/'large.bin'
    with path.open('wb') as f:f.truncate(50_000_001)
    subprocess.run(['git','add','large.bin'],cwd=tmp_path,check=True)
    path.write_bytes(b'small now')
    assert any('exceeds' in reason for _,reason in staged_violations(tmp_path)[1])


def test_statistics_and_portable_plot_without_torch(tmp_path,tiny_config):
    root=Path(__file__).resolve().parents[1]
    code="""import sys
class RejectTorch:
 def find_spec(self,name,path=None,target=None):
  if name=='torch' or name.startswith('torch.') or name=='torchvision':raise RuntimeError('Torch must not be imported by plotting')
sys.meta_path.insert(0,RejectTorch())
import fedspt.analysis.plotting
print('PASS')
"""
    import os
    env=os.environ.copy();env['PYTHONPATH']=str(root/'src')
    proc=subprocess.run([sys.executable,'-c',code],env=env,text=True,capture_output=True)
    assert proc.returncode==0,proc.stderr
    assert sample_stats([1.,3.])==pytest.approx((2.,np.sqrt(2)))
    study='full_plot_fixture';jobs=[]
    for method in ('fedspt','eq_fisher'):
        for seed in (0,1,2,3):
            relative=f'outputs/{study}/baseline/{method}/seed_{seed:03d}';run=tmp_path/relative
            jobs.append(dict(id=f'{method}_{seed}',case='baseline',method=method,seed=seed,config=tiny_config,output=relative))
            atomic_json(run/'status.json',{'status':'COMPLETE','completed_rounds':2})
            rows=[dict(round=r,mc_samples=2,predictive_accuracy_pct=20+r+2*seed,predictive_nll=2-r*.1,
                       predictive_ece_pct=5+r,global_nelbo_per_example=3-r*.1) for r in (0,1,2)]
            atomic_csv(run/'metrics/global_metrics.csv',rows)
    atomic_json(tmp_path/'outputs'/study/'study_manifest.json',{'jobs':jobs})
    dest=plot_study(tmp_path,study,'convergence',seeds=[0,1,2,3])
    csv=read_csv(next((dest/'baseline').glob('predictive_accuracy_pct_*.csv')))
    assert float(csv[0]['mean'])==23.
    assert float(csv[0]['sd'])==pytest.approx(np.sqrt(20/3))
    assert len(list(dest.rglob('*.pdf')))==2


@pytest.mark.parametrize('group', ['selection_isolation','score_reporting','system_parameters'])
def test_sweep_plotting(tmp_path,tiny_config,group):
    import copy
    study='full_sweep_fixture';jobs=[]
    cases=[('one','adaptive',2),('two','common',2),('three','exact',4)] if group=='score_reporting' else [('one','adaptive',2),('two','adaptive',4)]
    for name,mode,n in cases:
        for seed in (0,1):
            cfg=copy.deepcopy(tiny_config)
            cfg['reporting'].update(mode=mode,segments=n)
            cfg['training']['keep_fraction']=n/10
            cfg['wireless']['bandwidth_hz']=n*1000
            relative=f'outputs/{study}/{name}/fedspt/seed_{seed:03d}';run=tmp_path/relative
            jobs.append(dict(id=f'{name}_{seed}',case=name,method='fedspt',seed=seed,config=cfg,output=relative))
            atomic_json(run/'status.json',{'status':'COMPLETE','completed_rounds':2})
            atomic_json(run/'final_metrics.json',{'predictive_accuracy_pct':50+n+seed})
            atomic_json(run/'model_layout.json',[{'name':'x','size':10}])
            atomic_csv(run/'metrics/global_metrics.csv',[{'round':r,'mc_samples':2,'predictive_accuracy_pct':40+5*r+seed} for r in (0,1,2)])
            atomic_csv(run/'metrics/round_metrics.csv',[{'round':2,'omitted_fisher':10/n}])
    atomic_json(tmp_path/'outputs'/study/'study_manifest.json',{'jobs':jobs})
    out=plot_study(tmp_path,study,group,seeds=[0,1])
    assert len(list(out.glob('*.pdf')))==(2 if group=='score_reporting' else 1)
    if group=='score_reporting':
        rows=read_csv(next(out.glob('endpoint_accuracy_*.csv')))
        assert {row['reporting_mode'] for row in rows}=={'adaptive','common','exact'}
