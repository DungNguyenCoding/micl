"""Read-only partition checks, FOLA arithmetic parity and synthetic integration."""
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys
import numpy as np
import pytest
import torch
from torch import nn
from bayesfl.stage41.model import flatten, copy_flat, initialize, D, BN_FLOATS
from bayesfl.stage41.protocol import Snapshot, Reply
from bayesfl.stage41.train import Settings, Engine
from bayesfl.stage41.data import synthetic
from bayesfl.stage41_inspection.data import partition, ALPHA01_SHA, ALPHA001_SHA
from bayesfl.stage41_inspection.fola import fit, aggregate, FolaEngine, EPS
from bayesfl.stage41_inspection.runner import verify_base
from bayesfl.training.fola import _train_fola_paper_reference
from bayesfl.posterior.aggregation import aggregate_fola
from bayesfl.posterior.packing import ParameterLayout
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1);yield;torch.set_num_threads(old)


def test_partition_lock_and_repair():
    for a,sha,steps,moves in [(.1,ALPHA01_SHA,704,0),(.01,ALPHA001_SHA,786,110)]:
        p,d=partition(a)
        assert len(p)==100 and min(map(len,p))>=2 and sorted(sum(p,[]))==list(range(10000))
        assert d['partition_sha256']==sha and d['expected_steps_per_round']==steps and len(d['repair_moves'])==moves
        assert (p,d)==partition(a)
    _,d=partition(.01)
    assert (d['raw_empty'],d['raw_singleton'])==(49,12)
    assert np.median(d['client_sizes'])==2 and d['mean_classes']==pytest.approx(1.61)


class Tiny(nn.Module):
    bayesian=False
    def __init__(self):super().__init__();self.fc=nn.Linear(3,2)
    def forward(self,x,sample=False):return self.fc(x)
    def means(self):return list(self.fc.parameters())
    def bn_affine(self):return []
    def flat_mean(self):return flatten(self.means()).detach()
    def flat_bn(self):return torch.empty(0)
    def load_global(self,mu,prec,bn):copy_flat(self.means(),mu)


def test_local_fola_matches_legacy_arithmetic():
    torch.manual_seed(41)
    model=Tiny();other=Tiny();mu=model.flat_mean();omega=torch.linspace(.1,.5,mu.numel())
    copy_flat(other.means(),mu);snap=Snapshot(3,mu,omega,torch.empty(0))
    x=torch.randn(8,3);y=torch.tensor([0,1,1,0,0,1,1,0]);ids=torch.arange(8)
    s=Settings(method='fedavg',epochs=1,batch_size=4,sched_rounds=200)
    lr,_=s.lrs(3);torch.manual_seed(13)
    order=torch.randperm(8);batches=[(x[i],y[i]) for i in order.split(4)]
    torch.manual_seed(13);reply,stats=fit(model,snap,0,ids,x,y,s)
    sizes=[p.numel() for p in other.means()]
    ms=[v.view_as(p).numpy() for p,v in zip(other.means(),mu.split(sizes))];ps=[v.view_as(p).numpy() for p,v in zip(other.means(),omega.split(sizes))]
    cfg=SimpleNamespace(training=SimpleNamespace(lr_schedule='constant',lr=lr,momentum=.9,weight_decay=0.,local_epochs=1,grad_clip_norm=None),fola=SimpleNamespace(prior_lambda=.01))
    prec,old=_train_fola_paper_reference(other,batches,cfg,server_round=4,device=torch.device('cpu'),global_mean_arrays=ms,global_precision_arrays=ps,client_size=8)
    torch.testing.assert_close(reply.first,other.flat_mean(),rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(reply.second,torch.tensor(np.concatenate([v.ravel() for v in prec])),rtol=1e-6,atol=1e-7)
    assert stats['steps']==old['local_steps']==2


def test_aggregation_matches_legacy_including_zero():
    a=Reply(0,0,torch.tensor([1.,2.,3.]),torch.tensor([0.,2.,4.]),torch.tensor([1.,2.]))
    b=Reply(0,1,torch.tensor([2.,1.,3.]),torch.tensor([0.,3.,2.]),torch.tensor([3.,4.]))
    mu,om,bn=aggregate([a,b],[2,6])
    cfg=SimpleNamespace(fola=SimpleNamespace(mode='paper_reference',aggregation_epsilon=EPS))
    legacy=aggregate_fola([[a.first.numpy(),a.second.numpy()],[b.first.numpy(),b.second.numpy()]],[.25,.75],layout=ParameterLayout(('a',),((3,),)),cfg=cfg)
    torch.testing.assert_close(mu,torch.tensor(legacy[0]),rtol=0,atol=0)
    torch.testing.assert_close(om,torch.tensor(legacy[1]),rtol=0,atol=0)
    assert mu[0]==0 and om[0]==0
    torch.testing.assert_close(bn,torch.tensor([2.5,3.5]))


def test_initialization_matches_frozen_family():
    verify_base();a=initialize(0,True);b=initialize(0,False)
    assert a.layout()==b.layout() and torch.equal(a.flat_mean(),b.flat_mean()) and torch.equal(a.flat_bn(),b.flat_bn())


@pytest.mark.parametrize('case',['FOLA_a01','PVI_a001'])
def test_two_round_cli_resume(tmp_path,case):
    run=tmp_path/'run'
    cmd=[sys.executable,'-B','-m','bayesfl.stage41_inspection.runner','train','--case',case,'--run-dir',str(run),'--synthetic','--device','cpu','--deterministic']
    for flags in [['--rounds','1'],['--rounds','2','--resume']]:
        cp=subprocess.run(cmd+flags,cwd=ROOT,capture_output=True,text=True)
        assert cp.returncode==0,cp.stdout+cp.stderr
    s=json.loads((run/'status.json').read_text());m=json.loads((run/'final_metrics.json').read_text())
    assert s['completed_rounds']==2 and s['synthetic'] and s['cumulative']['core_bytes']==2*3*8*D
    assert s['cumulative']['array_bytes']==2*3*(8*D+4*BN_FLOATS)
    assert m['mc_samples']==(32 if case.startswith('PVI') else 0)
    # Export must include recorded source, not weights/checkpoints.
    cp=subprocess.run([sys.executable,'-B','-m','bayesfl.stage41_inspection.runner','export','--run-dir',str(run)],cwd=ROOT,capture_output=True,text=True)
    assert cp.returncode==0,cp.stdout+cp.stderr
    import zipfile
    with zipfile.ZipFile(next(tmp_path.glob('run_results_*.zip'))) as z:
        assert 'src/bayesfl/stage41_inspection/fola.py' in z.namelist()
        assert not any(n.endswith('.pt') for n in z.namelist())
