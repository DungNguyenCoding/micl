"""Analytic and CPU integration checks for isolated Stage 41."""
import math
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from bayesfl.stage41.model import (D, BN_AFFINE, BN_FLOATS, ResNet20, FlipoutOp,
    initialize, inverse_softplus, flatten)
from bayesfl.stage41.data import make_partition, make_manifest, optimizer_steps, synthetic, check_companion
from bayesfl.stage41.protocol import State, Reply, cavity, site_proposal, encode_commit, decode_commit, Snapshot
from bayesfl.stage41.train import Settings, Engine, proximal_mean_step, kl_detached_mean, restore_adam, save_adam
from bayesfl.stage41.runner import evaluate_engine, rng_save, rng_restore, save, source_hashes

@pytest.fixture(autouse=True)
def one_thread():
    prev=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def test_partition_and_steps(tmp_path):
    parts=make_partition();sizes=list(map(len,parts))
    assert (len(parts),sum(sizes),min(sizes),np.median(sizes),max(sizes))==(100,10000,4,70,702)
    assert optimizer_steps(sizes)==704
    m=make_manifest(np.tile(np.arange(10),5000));assert len(set(m['subset_orig_index']))==10000
    assert not check_companion(m,None)
    import json
    p=tmp_path/'ref.json';p.write_text(json.dumps(m));assert check_companion(m,p)
    m['clients_orig'][0][0]=-1
    with pytest.raises(ValueError,match='companion mismatch'):check_companion(m,p)


def test_layout_matched_initialization():
    a=initialize(0,True);b=initialize(0,False)
    assert a.layout()==b.layout()
    assert a.layout()[0]['name']=='fc.weight' and a.layout()[1]['name']=='fc.bias'
    assert a.flat_mean().numel()==D and len(a.rhos())==40
    assert len(a.bn_layers())==19 and len(a.flat_bn())==BN_FLOATS
    assert sum(p.numel() for p in a.bn_affine())==BN_AFFINE
    assert torch.equal(a.flat_mean(),b.flat_mean())
    assert torch.equal(a.flat_bn(),b.flat_bn())
    a.eval();b.eval();x=torch.randn(2,3,32,32)
    torch.testing.assert_close(a(x,sample=False),b(x,sample=False),rtol=0,atol=0)
    assert a(x,sample=True).shape==(2,10)


@pytest.mark.parametrize('conv',[True,False])
def test_flipout_shared_bias_and_exact_formula(conv):
    op=FlipoutOp(2,3,conv=conv,bayesian=True)
    x=torch.randn((4,2,5,5) if conv else (4,2))
    from bayesfl.stage41.model import signs
    torch.manual_seed(765)
    got=op(x,True)
    torch.manual_seed(765)
    dw=F.softplus(op.weight_rho)*torch.randn_like(op.weight_mu)
    db=F.softplus(op.bias_rho)*torch.randn_like(op.bias_mu)
    si=signs(x,2,conv);so=signs(x,3,conv)
    expected=op.op(x,op.weight_mu,op.bias_mu+db)+so*op.op(x*si,dw)
    torch.testing.assert_close(got,expected,rtol=0,atol=0)
    z=op(torch.zeros_like(x),True)
    assert torch.equal(z[0],z[1])
    z.sum().backward();assert op.bias_rho.grad is not None


def test_softplus_and_kl_gradient():
    sigma=torch.tensor([.01,.03,.05],dtype=torch.float64)
    torch.testing.assert_close(F.softplus(inverse_softplus(sigma)),sigma)
    mu=nn.Parameter(torch.tensor([.01,-.03,.02],dtype=torch.float64))
    rho=nn.Parameter(inverse_softplus(sigma))
    cm=torch.tensor([.02,0.,-.02],dtype=torch.float64)
    ct=torch.tensor([500.,1000.,400.],dtype=torch.float64)
    kl=kl_detached_mean([mu],[rho],cm,ct);kl.backward()
    assert mu.grad is None
    torch.testing.assert_close(rho.grad,(ct*sigma-1/sigma)*rho.sigmoid())
    old=mu.detach().clone();proximal_mean_step([mu],cm,ct,.08,.1/5)
    a=.08*.1/5*ct
    torch.testing.assert_close(mu,(old+a*cm)/(1+a))


def test_site_initialization_and_unchanged_candidate():
    mu=torch.tensor([.1,-.2,.0,1.],dtype=torch.float32)
    bn=torch.tensor([1.,0.,0.,1.]);s=State(mu,bn,[4,6,10],pvi=True)
    torch.testing.assert_close(s.mean,mu.double(),atol=1e-7,rtol=1e-7)
    torch.testing.assert_close(s.precision,torch.full((4,),10000.,dtype=torch.float64),atol=.002,rtol=1e-7)
    old_eta=s.eta.clone();old_lam=s.lam.clone();snap=s.snapshot('reference');replies=[]
    for i in range(3):
        site=s.client_site(snap,i);cm,ct,_=cavity(snap,*site,s.prior_precision)
        a,t=site_proposal(*site,snap.mean,snap.precision,cm,ct,.03)
        replies.append(Reply(0,i,a,t,bn))
    row=s.commit(snap,replies,transport='reference')
    torch.testing.assert_close(s.eta,old_eta,rtol=1e-7,atol=1e-5)
    torch.testing.assert_close(s.lam,old_lam,rtol=1e-7,atol=1e-5)
    assert row['rejected_coordinates']==0


def test_floor_and_coordinate_wide_rejection_and_signed_site():
    mu=torch.tensor([.2,-.4,.1]);bn=torch.tensor([1.,0.,0.,1.]);s=State(mu,bn,[4,6],pvi=True)
    old_eta=s.eta.clone();old_lam=s.lam.clone();snap=s.snapshot()
    # Explicit floor rule: use global mean, not divided cavity eta.
    cm,ct,floor=cavity(snap,torch.tensor([123.,0.,0.]),snap.precision.clone(),s.prior_precision)
    assert floor==3;torch.testing.assert_close(cm,snap.mean.double());assert (ct==s.prior_precision).all()
    # First coord valid signed site; second invalid global precision;
    # third equals floor exactly and must be rejected as well.
    r0=Reply(0,0,torch.tensor([5.,6.,7.]),torch.tensor([-20.,-500.,-10.]),torch.tensor([2.,1.,3.,4.]))
    r1=Reply(0,1,torch.tensor([8.,9.,10.]),torch.tensor([50.,-20.,10.]),torch.tensor([4.,2.,6.,8.]))
    row=s.commit(snap,[r1,r0]);assert row['rejected_coordinates']==2
    assert s.lam[0,0]==-20 and s.precision[0]>s.prior_precision
    assert torch.equal(s.lam[:,1:],old_lam[:,1:]) and torch.equal(s.eta[:,1:],old_eta[:,1:])
    assert torch.equal(s.eta,s.client_eta) and torch.equal(s.lam,s.client_lam)
    torch.testing.assert_close(s.bn,.4*r0.bn+.6*r1.bn)
    assert row['control_bytes']==8+2*12+9+1
    with pytest.raises(ValueError,match='stale|Stale'):s.client_site(snap,0)
    with pytest.raises(ValueError,match='Stale'):s.commit(snap,[r0,r1])


def test_missing_duplicate_and_mask_version():
    s=State(torch.zeros(3),torch.zeros(2),[2,3],pvi=False);snap=s.snapshot()
    r=Reply(0,0,torch.ones(3),None,torch.ones(2))
    with pytest.raises(ValueError,match='Missing/duplicate'):s.commit(snap,[r,r])
    assert s.version==0
    mask=torch.tensor([True,False,True,False,True,True,False,True,False])
    msg=encode_commit(4,mask);assert torch.equal(mask,decode_commit(msg,4,9,'cpu'))
    with pytest.raises(ValueError):decode_commit(msg,5,9,'cpu')


def test_adam_restoration_and_new_lr():
    p=nn.Parameter(torch.tensor([.1,.2]));opt=restore_adam([p],.001,None)
    for i in range(3):
        opt.zero_grad();p.square().sum().backward();opt.step()
    m=save_adam(opt,[p]);assert m['step']==3
    q=nn.Parameter(torch.tensor([-.1,.2]));o=restore_adam([q],.0005,m)
    assert o.param_groups[0]['lr']==.0005
    torch.testing.assert_close(o.state[q]['exp_avg'],m['exp_avg'])
    assert o.state[q]['step'].item()==3
    o.zero_grad();q.square().sum().backward();o.step();m2=save_adam(o,[q])
    assert m2['step']==4 and m['step']==3


def test_reference_schedule():
    s=Settings();assert s.lrs(0)==(.08,.001)
    assert s.lrs(500)==(.0008,.00001) and s.lrs(600)==s.lrs(500)


def new_engine(method='pvi_vi',transport='multicast'):
    s=Settings(method=method,transport=transport,epochs=1,batch_size=4)
    data=synthetic('cpu');return Engine(initialize(0,s.pvi),data,s)


def test_two_rounds_resume_and_actual_payload(tmp_path):
    a=new_engine();r1,c1=a.step();r1seed=rng_save(torch.device('cpu'))
    ckpt=tmp_path/'state.pt';torch.save({'engine':a.state_dict(),'rng':r1seed},ckpt)
    assert r1['local_steps']==2 and r1['examples_seen']==8
    assert r1['core_bytes']==3*8*D and r1['array_bytes']==3*4*(2*D+BN_FLOATS)
    assert r1['downlink_messages']==1 and r1['uplink_messages']==2
    assert [c['adam_step_after'] for c in c1]==[1,1]
    r2,c2=a.step();assert [c['adam_step_before'] for c in c2]==[1,1]
    assert [c['adam_step_after'] for c in c2]==[2,2]
    b=new_engine();saved=torch.load(ckpt,weights_only=True,map_location='cpu');b.restore(saved['engine']);rng_restore(saved['rng'],torch.device('cpu'))
    row,clients=b.step();assert row==r2 and clients==c2
    for name in ('mean','precision','eta','lam','bn'):
        assert torch.equal(getattr(a.state,name),getattr(b.state,name)),name
    for x,y in zip(a.memory,b.memory):
        assert x['step']==y['step'];assert torch.equal(x['exp_avg'],y['exp_avg']) and torch.equal(x['exp_avg_sq'],y['exp_avg_sq'])
    before=torch.get_rng_state().clone();ev=evaluate_engine(a,2,10)
    assert torch.equal(torch.get_rng_state(),before)
    assert math.isfinite(ev['predictive_nll'])
    f=new_engine('fedavg');rr,_=f.step()
    assert rr['core_bytes']*2==r1['core_bytes'] and rr['array_bytes']==3*4*(D+BN_FLOATS)
    assert f.state.precision is None and all(m is None for m in f.memory)


def test_reference_vs_multicast_same_seed_one_round():
    # The only difference is the broadcast's float32 quantization, so one
    # round should remain numerically close. This is a local implementation
    # parity test, not validation against the missing original fl.py.
    ref=new_engine(transport='reference');r,_=ref.step()
    mc=new_engine();q,_=mc.step()
    assert r['core_bytes']==0 and q['core_bytes']>0
    torch.testing.assert_close(mc.state.mean,ref.state.mean,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(mc.state.precision,ref.state.precision,atol=.02,rtol=2e-5)
    torch.testing.assert_close(mc.state.bn,ref.state.bn,atol=2e-6,rtol=2e-5)
