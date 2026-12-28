"""Regression and mathematical tests for an optional fixed random prior center."""
import copy
import hashlib
import numpy as np
import pytest
import torch
from fedspt.config import resolve_config
from fedspt.datasets.loader import load_data
from fedspt.models.registry import build_model
from fedspt.simulation.protocol import initial_state, encode_packet, commit
from fedspt.simulation.engine import Engine
from fedspt.simulation.runner import train, verify_run
from fedspt.evaluation.metrics import evaluate
from fedspt.utils.checkpoint import load_checkpoint
from fedspt.utils.io import read_json
from fedspt.utils.randomness import configure_runtime


def centered(cfg, sigma=.05):
    cfg=copy.deepcopy(cfg)
    cfg['learning'].update(initialization='centered_prior',prior_sigma=sigma,sigma0=sigma)
    return resolve_config(cfg)


@pytest.mark.parametrize('sigma',[.05,.01])
def test_centered_q0_and_fixed_prior(tiny_config,sigma):
    cfg=centered(tiny_config,sigma)
    data=load_data(cfg,'unused')
    m=build_model(cfg,data.metadata,0)
    s=initial_state(m,data.sizes,cfg)
    p=s['prior_mean'].clone()
    assert torch.count_nonzero(p)>0
    assert torch.equal(s['mean'],p) and torch.equal(m.flat_mean().double(),p)
    assert torch.count_nonzero(s['site_h'])==torch.count_nonzero(s['site_lam'])==0
    torch.testing.assert_close(s['precision'],torch.full_like(p,sigma**-2))
    assert torch.equal(initial_state(build_model(cfg,data.metadata,0),data.sizes,cfg)['prior_mean'],p)
    assert not torch.equal(initial_state(build_model(cfg,data.metadata,1),data.sizes,cfg)['prior_mean'],p)
    out=evaluate(m,s,data,cfg,0,2,lambda _:None)
    assert out['global_prior_kl']==pytest.approx(0,abs=1e-9)
    assert out['global_nelbo']==pytest.approx(out['expected_training_nll_sum'])
    d=len(p)
    no,ok=commit(s,[b'',b''],[0,0],cfg,True)
    assert ok.all() and torch.equal(no['mean'],p) and torch.equal(no['prior_mean'],p)
    dh=np.linspace(-1,1,d,dtype=np.float32);dl=np.linspace(-.5,.5,d,dtype=np.float32)
    msg=encode_packet(1,0,d,np.arange(d),dh,dl,np.empty(0,np.float32))
    new,ok=commit(s,[msg,b''],[d,0],cfg,True)
    rho=cfg['learning']['damping'];lp=sigma**-2
    h_expected=p*lp+rho*torch.from_numpy(dh).double()
    lam_expected=lp+rho*torch.from_numpy(dl).double()
    torch.testing.assert_close(new['precision'],lam_expected,rtol=0,atol=0)
    torch.testing.assert_close(new['mean'],h_expected/lam_expected,rtol=1e-12,atol=1e-14)
    assert torch.equal(new['prior_mean'],p) and torch.equal(s['mean'],p)
    # Removing the only changed site recovers the fixed prior cavity.
    torch.testing.assert_close(new['mean']*new['precision']-new['site_h'][0],p*lp,rtol=1e-12,atol=1e-12)
    # Reference distribution KL for a deliberately shifted posterior.
    new['mean']=p+.02;new['precision']=torch.full_like(p,2*lp)
    out=evaluate(m,new,data,cfg,0,2,lambda _:None)
    expected=d*.5*(.5+.02**2/sigma**2-1+np.log(2))
    assert out['global_prior_kl']==pytest.approx(expected,rel=1e-12)


@pytest.mark.parametrize('sigma',[.05,.01])
def test_centered_local_and_aggregate_invariant(tiny_config,sigma):
    cfg=centered(tiny_config,sigma)
    configure_runtime(0)
    data=load_data(cfg,'unused');model=build_model(cfg,data.metadata,0)
    engine=Engine(model,data,cfg,'fedspt',0,lambda _:None)
    p=engine.state['prior_mean'].clone()
    for _ in range(2):
        row,clients=engine.step();s=engine.state
        assert row['rejected_coordinates']==row['cavity_floor_coordinates']==0
        assert torch.equal(s['prior_mean'],p)
        torch.testing.assert_close(s['mean']*s['precision'],p*sigma**-2+s['site_h'].sum(0),rtol=1e-10,atol=1e-10)
        assert (s['precision']-s['site_lam']>0).all()


def test_centered_prior_validation(tiny_config):
    cfg=centered(tiny_config)
    for changes in [{'sigma0':.01},{'kl_beta':.1},{'cavity_policy':'p01_floor'},{'commit_policy':'reject'}]:
        bad=copy.deepcopy(cfg);bad['learning'].update(changes)
        with pytest.raises(ValueError):resolve_config(bad)


def test_centered_restart_preserves_prior_and_state(tmp_path,tiny_config):
    cfg=centered(tiny_config,.01)
    a,b=tmp_path/'straight',tmp_path/'restart'
    assert train(a,'debug_centered','baseline','pvi_unconstrained',0,cfg)==0
    assert train(b,'debug_centered','baseline','pvi_unconstrained',0,cfg,stop_after=1)==75
    assert train(b,'debug_centered','baseline','pvi_unconstrained',0,cfg,resume=True)==0
    rel='outputs/debug_centered/baseline/pvi_unconstrained/seed_000'
    x,_=load_checkpoint(a/rel);y,_=load_checkpoint(b/rel)
    def eq(x,y):
        if torch.is_tensor(x): assert torch.equal(x,y)
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x: eq(x[k],y[k])
        elif isinstance(x,list):
            assert len(x)==len(y)
            for p,q in zip(x,y):eq(p,q)
        else: assert x==y
    eq(x['state'],y['state'])
    meta=read_json(b/rel/'run_config.json')
    assert meta['prior_mean_sha256']==hashlib.sha256(y['state']['prior_mean'].numpy().astype('<f8').tobytes()).hexdigest()
    assert verify_run(b/rel,2,True)['status']=='PASS'
    f=read_json(a/rel/'final_metrics.json');g=read_json(b/rel/'final_metrics.json')
    assert all(f[k]==g[k] for k in f if k!='evaluation_wall_seconds')


def test_resnet_center_is_independent_of_sigma_and_matches_p01():
    from fedspt.datasets.registry import DATASETS
    cfg=resolve_config({})
    a=build_model(centered(cfg,.05),DATASETS['cifar10'],0)
    b=build_model(centered(cfg,.01),DATASETS['cifar10'],0)
    p01=copy.deepcopy(cfg)
    p01['learning'].update(profile='custom',initialization='p01',sigma0=.01)
    c=build_model(resolve_config(p01),DATASETS['cifar10'],0)
    assert torch.equal(a.flat_mean(),b.flat_mean()) and torch.equal(b.flat_mean(),c.flat_mean())
    assert torch.count_nonzero(a.flat_mean())>0
    zero=build_model(cfg,DATASETS['cifar10'],0)
    assert torch.count_nonzero(zero.flat_mean())==0
