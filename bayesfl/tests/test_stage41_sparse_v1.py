"""Sparse site codec, mathematical score, dense limit and CPU recovery tests."""
from pathlib import Path
import itertools
import json
import math
import subprocess
import sys
import zipfile
import numpy as np
import pytest
import torch
from bayesfl.stage41.protocol import Snapshot, State, Reply
from bayesfl.stage41.data import synthetic
from bayesfl.stage41.model import D,BN_FLOATS,initialize
from bayesfl.stage41.train import Settings,Engine
from bayesfl.stage41.runner import rng_save,rng_restore
from bayesfl.stage41_sparse.protocol import (SparseReply,SparseState,keep_count,budget,
    kl_scores,select_indices,encode,decode)
from bayesfl.stage41_sparse.train import SparseEngine
from bayesfl.stage41_sparse.runner import verify,export,verify_base

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_exact_budgets_and_rounding():
    for ratio,m,expected in [('1',269034,217379472),('0.75',201776,166936072),('0.5',134517,113128872),('0.25',67259,59322472),('0.1',26904,27038472),('0.05',13452,16276872)]:
        assert keep_count(D,ratio)==m
        b=budget(D,100,m,BN_FLOATS)
        assert b['core_bytes']==expected and b['array_bytes']==expected+1111808
        assert b['selection_bitmap_bytes']==(0 if ratio=='1' else 3363000)
    with pytest.raises(ValueError):keep_count(D,'0')
    verify_base()


def test_kl_orientation_and_topk_optimality():
    snap=Snapshot(0,torch.tensor([.1,.2,-.4,.3]),torch.tensor([100.,200.,300.,400.]),torch.zeros(2))
    olda=torch.tensor([0.,2.,4.,8.]);oldt=torch.tensor([5.,-10.,0.,5.])
    newa=torch.tensor([7.,-12.,6.,20.]);newt=torch.tensor([-25.,40.,0.,-50.])
    scores=kl_scores(snap,olda,oldt,newa,newt)
    lam=snap.precision.double();mu=snap.mean.double();t=lam+newt.double()-oldt.double()
    m=(mu*lam+newa.double()-olda.double())/t
    a=torch.distributions.Normal(mu,lam.rsqrt());b=torch.distributions.Normal(m,t.rsqrt())
    torch.testing.assert_close(scores,torch.distributions.kl_divergence(a,b),atol=1e-12,rtol=1e-12)
    # Sum of omitted-coordinate forward KL is minimized by top-k.
    ids=select_indices(scores,2,'kl',seed=0,version=0,client_id=0).tolist()
    err=lambda subset:sum(float(scores[j]) for j in range(4) if j not in subset)
    assert err(ids)==min(err(x) for x in itertools.combinations(range(4),2))
    assert not torch.allclose(scores,torch.distributions.kl_divergence(b,a))


def test_zero_tiny_kl_and_improper_candidate():
    snap=Snapshot(0,torch.tensor([0.,1.]),torch.tensor([10000.,10000.]),torch.zeros(2))
    old=torch.zeros(2)
    assert torch.equal(kl_scores(snap,old,old,old,old),torch.zeros(2,dtype=torch.float64))
    x=kl_scores(snap,old,old,torch.tensor([.0001,.0001]),torch.tensor([.00001,.00001]))
    assert (x>0).all()
    with pytest.raises(FloatingPointError,match='Improper one-client'):kl_scores(snap,old,old,old,torch.tensor([-10000.,0.]))


def test_selector_rng_isolation_and_stable_ties():
    s=torch.ones(100,dtype=torch.float64)
    assert select_indices(s,4,'kl',seed=0,version=1,client_id=0).tolist()==[0,1,2,3]
    t0=torch.get_rng_state().clone();n0=np.random.get_state()
    a=select_indices(s,10,'random',seed=0,version=1,client_id=2)
    b=select_indices(s,10,'random',seed=0,version=1,client_id=2)
    c=select_indices(s,10,'random',seed=0,version=2,client_id=2)
    assert torch.equal(a,b) and not torch.equal(a,c) and len(set(a.tolist()))==10
    assert torch.equal(torch.get_rng_state(),t0)
    n1=np.random.get_state();assert n0[0]==n1[0] and np.array_equal(n0[1],n1[1]) and n0[2:]==n1[2:]


def test_wire_roundtrip_and_malformed_packets():
    a=torch.arange(9,dtype=torch.float32);t=-a
    r=Reply(12,3,a,t,torch.ones(2));ids=torch.tensor([0,3,8]);p=encode(r,ids,3)
    assert p.core_bytes==26 and len(p.wire)==38
    assert p.wire[12:14]==bytes([9,1])
    v,cid,i,x,y=decode(p,9,3,'cpu');assert (v,cid)==(12,3)
    assert torch.equal(i,ids) and torch.equal(x,a[ids]) and torch.equal(y,t[ids])
    with pytest.raises(ValueError,match='length'):decode(SparseReply(p.wire[:-1],p.bn),9,3,'cpu')
    bad=bytearray(p.wire);bad[13]|=128
    with pytest.raises(ValueError,match='padding'):decode(SparseReply(bytes(bad),p.bn),9,3,'cpu')
    bad=bytearray(p.wire);bad[12]|=2
    with pytest.raises(ValueError,match='population'):decode(SparseReply(bytes(bad),p.bn),9,3,'cpu')
    with pytest.raises(ValueError,match='unique'):encode(r,torch.tensor([0,0,8]),3)
    with pytest.raises(ValueError,match='range'):encode(r,torch.tensor([0,2,9]),3)
    dense=encode(r,torch.arange(9),9);assert dense.core_bytes==72
    assert torch.equal(decode(dense,9,9,'cpu')[3],a)


def test_sparse_commit_omissions_signed_sites_and_global_rejection():
    s=SparseState(torch.tensor([.1,.2,.3,.4,.5]),torch.ones(4),[4,6],pvi=True)
    snap=s.snapshot();a0=s.eta.clone();t0=s.lam.clone()
    # At j=0, a signed site is valid jointly. At j=1 both selected updates
    # sum to negative precision and are rejected for every client. Other
    # coords omitted by one or both clients retain historical state.
    ra=Reply(0,0,torch.tensor([1.,2.,3.,4.,5.]),torch.tensor([-2.,-500.,100.,100.,100.]),torch.ones(4)*2)
    rb=Reply(0,1,torch.tensor([6.,7.,8.,9.,10.]),torch.tensor([50.,-20.,100.,100.,100.]),torch.ones(4)*4)
    p0=encode(ra,torch.tensor([0,1,2]),3);p1=encode(rb,torch.tensor([0,1,3]),3)
    row=s.commit_sparse(snap,[p1,p0],3)
    assert s.lam[0,0]==-2 and s.lam[1,0]==50
    assert torch.equal(s.lam[:,1],t0[:,1]) and torch.equal(s.eta[:,1],a0[:,1])
    assert s.eta[0,2]==3 and s.eta[1,3]==9
    assert s.eta[1,2]==a0[1,2] and s.eta[0,3]==a0[0,3] and torch.equal(s.eta[:,4],a0[:,4])
    assert torch.equal(s.eta,s.client_eta) and torch.equal(s.lam,s.client_lam)
    assert row['rejected_coordinates']==1 and row['selection_union_coordinates']==4
    assert row['control_bytes']==8+24+9+1 and row['core_bytes']==40+2*25
    torch.testing.assert_close(s.bn,torch.full((4,),3.2))
    with pytest.raises(ValueError,match='current'):s.commit_sparse(snap,[p0,p1],3)


def test_malformed_round_is_atomic():
    s=SparseState(torch.ones(5),torch.ones(2),[2,3],pvi=True);snap=s.snapshot();a=s.eta.clone();b=s.bn.clone()
    p=encode(Reply(0,0,torch.ones(5),torch.ones(5),b),torch.tensor([1,2]),2)
    q=encode(Reply(0,1,torch.ones(5),torch.ones(5),b),torch.tensor([1,2]),2)
    with pytest.raises(ValueError,match='Missing/duplicate'):s.commit_sparse(snap,[p,p],2)
    with pytest.raises(ValueError,match='length'):s.commit_sparse(snap,[p,SparseReply(q.wire[:-1],q.bn)],2)
    assert s.version==0 and torch.equal(s.eta,a) and torch.equal(s.bn,b)


def engine(ratio=None,selector='kl'):
    data=synthetic('cpu');s=Settings(sched_rounds=200);model=initialize(0,True)
    return Engine(model,data,s) if ratio is None else SparseEngine(model,data,s,ratio,selector)


def compare(a,b):
    assert a.state.version==b.state.version
    for k in ('mean','precision','bn','eta','lam','client_eta','client_lam'):
        assert torch.equal(getattr(a.state,k),getattr(b.state,k)),k
    assert a.state.client_versions==b.state.client_versions
    for x,y in zip(a.memory,b.memory):
        assert x['step']==y['step']
        for k in ('exp_avg','exp_avg_sq'):assert torch.equal(x[k],y[k]),k


def test_full_retention_dense_two_round_exact():
    a=engine();dense=[a.step() for _ in range(2)];rng=torch.get_rng_state().clone()
    b=engine('1','kl');sparse=[b.step() for _ in range(2)]
    compare(a,b);assert torch.equal(rng,torch.get_rng_state())
    for (x,xc),(y,yc) in zip(dense,sparse):
        assert all(y[k]==v for k,v in x.items())
        for i,j in zip(xc,yc):assert all(j[k]==v for k,v in i.items())
        assert y['selection_bitmap_bytes']==0


@pytest.mark.parametrize('selector,ratio',[('random','0.1'),('kl','0.5')])
def test_sparse_resume_exact(selector,ratio,tmp_path):
    a=engine(ratio,selector);a.step();path=tmp_path/'checkpoint.pt'
    torch.save(dict(engine=a.state_dict(),rng=rng_save(torch.device('cpu'))),path)
    x,xc=a.step();rng=torch.get_rng_state().clone()
    b=engine(ratio,selector);saved=torch.load(path,weights_only=True,map_location='cpu');b.restore(saved['engine']);rng_restore(saved['rng'],torch.device('cpu'))
    y,yc=b.step();compare(a,b);assert x==y and xc==yc and torch.equal(rng,torch.get_rng_state())
    m=keep_count(D,ratio);assert x['core_bytes']==budget(D,2,m,BN_FLOATS)['core_bytes']
    assert x['selection_bitmap_bytes']==2*((D+7)//8)


def test_cli_resume_verify_export(tmp_path):
    run=tmp_path/'sparse_run'
    cmd=[sys.executable,'-B','-m','bayesfl.stage41_sparse.runner']
    common=['train','--synthetic','--device','cpu','--deterministic','--run-dir',str(run),
        '--selector','kl','--keep-ratio','0.5','--eval-every','1','--mc-eval','1','--mc-final','2','--eval-chunk','10','--checkpoint-every','1']
    def call(*args,ok=True):
        p=subprocess.run([*cmd,*args],cwd=ROOT,text=True,capture_output=True)
        if ok:assert p.returncode==0,(p.stdout,p.stderr)
        return p
    call(*common,'--rounds','1');call(*common,'--rounds','2','--resume')
    v=verify(run,rounds=2,selector='kl',ratio='0.5',seed=0)
    assert v['mc_samples']==2 and v['status']=='COMPLETE'
    assert call(*common,'--rounds','2','--resume','--keep-ratio','0.1',ok=False).returncode!=0
    z=export(run)
    with zipfile.ZipFile(z) as arc:
        assert arc.testzip() is None and 'source/stage41_sparse/protocol.py' in arc.namelist()
        assert not any(n.endswith('.pt') for n in arc.namelist())
    # A tampered ledger must not pass verification.
    p=run/'metrics/round_metrics.csv';s=p.read_text();lines=s.splitlines();fields=lines[0].split(',');values=lines[1].split(',');values[fields.index('selection_bitmap_bytes')]='0';lines[1]=','.join(values);p.write_text('\n'.join(lines)+'\n')
    with pytest.raises(RuntimeError,match='ledger'):verify(run)


def test_preview_no_writes():
    study='SPARSE_PREVIEW_TEST'
    paths=[ROOT/d/'stage41'/study for d in ('outputs','logs','reports')]
    assert not any(p.exists() for p in paths)
    p=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/experiments/stage41_sparse_queue.py'),'--study',study],cwd=ROOT,text=True,capture_output=True)
    assert p.returncode==0,(p.stdout,p.stderr)
    assert 'PREVIEW ONLY' in p.stdout and '22625774400' in p.stdout and '5407694400' in p.stdout
    assert not any(p.exists() for p in paths)


def test_first_round_same_local_fits_different_selection():
    a=engine('0.5','random');ra,ca=a.step();rng=torch.get_rng_state().clone()
    b=engine('0.5','kl');rb,cb=b.step()
    assert torch.equal(rng,torch.get_rng_state())
    assert ra['core_bytes']==rb['core_bytes'] and ra['candidate_kl_sum']==rb['candidate_kl_sum']
    assert rb['retained_kl_sum']>=ra['retained_kl_sum']
    for x,y in zip(ca,cb):
        assert all(x[k]==y[k] for k in x if k!='retained_kl_sum')
    for x,y in zip(a.memory,b.memory):
        assert x['step']==y['step'] and torch.equal(x['exp_avg'],y['exp_avg']) and torch.equal(x['exp_avg_sq'],y['exp_avg_sq'])
