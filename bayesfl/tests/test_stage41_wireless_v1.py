"""Unit, finite-menu, protocol and CPU learner regression tests."""
import copy
import itertools
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from bayesfl.stage41.protocol import State, Snapshot, Reply
from bayesfl.stage41.train import Settings, Engine
from bayesfl.stage41.model import initialize, D, BN_FLOATS
from bayesfl.stage41.data import synthetic, make_partition
from bayesfl.stage41.runner import rng_save, rng_restore
from bayesfl.stage41_sparse.protocol import encode, SparseReply
from bayesfl.stage41_sparse.train import SparseEngine
from bayesfl.stage41_wireless.scores import score_pair, LocalScores
from bayesfl.stage41_wireless.reports import Menu, Grant, upload_bytes, encode_report, decode_report, report_bytes, GRANT, digest
from bayesfl.stage41_wireless.radio import RadioConfig, make_plan, calibrate_window
from bayesfl.stage41_wireless.allocation import solve_table, equal_counts, joint_allocate, SolverConfig
from bayesfl.stage41_wireless.protocol import WirelessState
from bayesfl.stage41_wireless.train import WirelessEngine, METHODS

@pytest.fixture(autouse=True)
def threads():
    prev=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def scores(v,w=None):
    return LocalScores({'KL':torch.tensor(v,dtype=torch.float64),'DN2':torch.tensor(v if w is None else w,dtype=torch.float64)})


def test_actual_scores_and_rng():
    snap=Snapshot(0,torch.tensor([.1,-.2,0.]),torch.tensor([500.,900.,400.]),torch.zeros(1))
    old_h=torch.tensor([1.,2.,3.]);old_l=torch.tensor([4.,5.,6.])
    new_h=torch.tensor([2.,-3.,3.00001]);new_l=torch.tensor([5.,4.,6.00001])
    before=torch.get_rng_state().clone();got=score_pair(snap,old_h,old_l,new_h,new_l)
    dh=new_h.double()-old_h.double();dl=new_l.double()-old_l.double();lp=snap.precision.double()+dl
    mp=(snap.precision.double()*snap.mean.double()+dh)/lp
    direct=.5*(lp/snap.precision.double()-1-torch.log(lp/snap.precision.double())+lp*(snap.mean.double()-mp).square())
    torch.testing.assert_close(got['KL'],direct,atol=1e-15,rtol=1e-9)
    assert torch.equal(got['DN2'],dh.square()+.25*dl.square())
    s=LocalScores(got);s.tails((1,2,3),'KL','DN2')
    assert torch.equal(before,torch.get_rng_state())
    with pytest.raises(FloatingPointError):score_pair(snap,old_h,old_l,new_h,old_l-1000)


def test_stable_ties_crossed_tails_and_exhaustive_topm():
    s=scores([1,4,4,0],[7,1,2,0]);assert s.rank('KL').tolist()==[1,2,0,3]
    assert s.indices(2,'KL').tolist()==[1,2]
    assert s.tails((1,2,4),'KL','DN2').tolist()==[9,7,0]
    for metric in ('KL','DN2'):
        for m in (1,2,3):
            got=float(s.values[metric].sum()-s.values[metric][s.indices(m,metric)].sum())
            best=min(float(s.values[metric].sum()-s.values[metric][list(ids)].sum()) for ids in itertools.combinations(range(4),m))
            assert got==best
            assert torch.equal(s.rank(metric),torch.argsort(s.values[metric].sqrt(),descending=True,stable=True))


def test_same_and_different_rank_examples():
    z=torch.zeros(2);dh=torch.tensor([2.,1.])
    s=Snapshot(0,z,torch.tensor([500.,500.]),z)
    v=LocalScores(score_pair(s,z,z,dh,z));assert torch.equal(v.rank('KL'),v.rank('DN2'))
    s=Snapshot(0,z,torch.tensor([10000.,500.]),z)
    v=LocalScores(score_pair(s,z,z,dh,z));assert v.rank('KL').tolist()!=v.rank('DN2').tolist()


def test_menu_payload_and_control_codec():
    menu=Menu.build(D,BN_FLOATS);lid=digest({'layout':'test'})
    assert len(menu.counts)==15 and report_bytes(menu)==196 and GRANT.size==92
    assert upload_bytes(D,BN_FLOATS,1)==44658 and upload_bytes(D,BN_FLOATS,D)==2163292
    tails=np.arange(14,-1,-1,dtype=float)
    wire=encode_report(3,2,'KL','DN2',menu,lid,tails)
    assert len(wire)==196 and np.array_equal(decode_report(wire,3,2,'KL','DN2',menu,lid),tails)
    with pytest.raises(ValueError):decode_report(wire,4,2,'KL','DN2',menu,lid)
    with pytest.raises(ValueError):decode_report(wire[:-1],3,2,'KL','DN2',menu,lid)
    bad=bytearray(wire);bad[-1]=127
    with pytest.raises(ValueError):decode_report(bytes(bad),3,2,'KL','DN2',menu,lid)
    g=Grant(3,2,menu.counts[4],123.,menu.identity,lid)
    assert Grant.decode(g.encode(),3,2,menu,lid)==g
    with pytest.raises(ValueError):Grant.decode(g.encode(),2,2,menu,lid)
    with pytest.raises(ValueError):Grant.decode(g.encode(),3,2,menu,digest('other'))
    assert Menu.build(2,0).counts[-1]==2


def test_no_equal_feasibility_hidden_by_joint():
    m=Menu(10,0,(1,5,10));cost=m.costs[0]
    beta=[1.,100.];B=100.;U=1.1*cost/B
    with pytest.raises(ValueError,match='Equal-bandwidth'):equal_counts(m,beta,B,U)
    a=solve_table([[5,2,0],[5,2,0]],m,beta,B,U)
    assert a.upload_seconds<=U*(1+1e-10)
    with pytest.raises(ValueError,match='minimum'):solve_table([[5,2,0],[5,2,0]],m,beta,B,.1)


@pytest.mark.parametrize('scale',[1.,1e-20,1e20])
def test_milp_exhaustive(scale):
    menu=Menu(12,2,(1,3,6,12));beta=np.array([4.,7.,10.]);B=1e3
    table=np.array([[8,5,2,0],[9,3,1,0],[4,2,1,0]],dtype=float)*scale
    for U in (.14,.20,.29):
        choices=[]
        for indices in itertools.product(range(4),repeat=3):
            cost=sum(menu.costs[j]/beta[k] for k,j in enumerate(indices))
            if cost<=B*U*(1+1e-12): choices.append(sum(table[k,j] for k,j in enumerate(indices)))
        if not choices:
            with pytest.raises(ValueError): solve_table(table,menu,beta,B,U)
        else:
            result=solve_table(table,menu,beta,B,U)
            assert np.isclose(result.objective,min(choices),rtol=1e-8,atol=1e-27)
            assert result.lower_bound<=result.objective+1e-7*max(1.,result.objective)
            if result.equal_objective is not None: assert result.objective<=result.equal_objective
            repeat=solve_table(table,menu,beta,B,U)
            assert result.counts==repeat.counts
            assert sum(result.bandwidths)==pytest.approx(B)


def test_reports_only_api_zero_and_dense():
    m=Menu(12,0,(1,3,6,12));lid=digest('layout')
    rs={cid:encode_report(0,cid,'KL','KL',m,lid,[3,2,1,0]) for cid in range(2)}
    got=joint_allocate(rs,version=0,selector='KL',metric='KL',menu=m,layout_id=lid,efficiencies=[10.,10.],bandwidth=1000.,window=1.)
    assert got.counts==(12,12) and got.objective==0
    zero=solve_table(np.zeros((2,4)),m,[10,10],1000,.05)
    assert zero.objective==0 and zero.lower_bound==0
    with pytest.raises(ValueError):joint_allocate({0:rs[0]},version=0,selector='KL',metric='KL',menu=m,layout_id=lid,efficiencies=[10.,10.],bandwidth=1000.,window=1.)


def test_radio_calibration_isolated_and_common():
    m=Menu.build(D,BN_FLOATS);sizes=list(map(len,make_partition()))
    before=np.random.get_state();tb=torch.get_rng_state()
    p=make_plan(m,sizes);q=make_plan(m,sizes)
    assert p==q and p.identity==q.identity
    assert sum(p.equal_counts)/(100*D)>=.25
    assert p.window_seconds==pytest.approx(41.516345788066126)
    assert p.slot_seconds>p.window_seconds+max(p.prep_seconds)
    after=np.random.get_state();assert all(np.array_equal(a,b) for a,b in zip(before,after))
    assert torch.equal(tb,torch.get_rng_state())
    with pytest.raises(ValueError,match='cap'):make_plan(m,sizes,RadioConfig(power_cap_w=1e-6))


def test_heterogeneous_protocol_rejection_and_atomic_failure():
    s=WirelessState(torch.tensor([.1,.2,.3,.4,.5]),torch.ones(4),[4,6],pvi=True)
    menu=Menu(5,4,(2,3,5));lid=digest('toy');snap=s.snapshot();a0=s.eta.clone();t0=s.lam.clone()
    ra=Reply(0,0,torch.tensor([1.,2.,3.,4.,5.]),torch.tensor([-2.,-500.,100.,100.,100.]),torch.ones(4)*2)
    rb=Reply(0,1,torch.tensor([6.,7.,8.,9.,10.]),torch.tensor([50.,-20.,100.,100.,100.]),torch.ones(4)*4)
    packets=[encode(ra,torch.tensor([0,1]),2),encode(rb,torch.tensor([0,1,3]),3)]
    grants={cid:Grant(0,cid,m,100.,menu.identity,lid).encode() for cid,m in enumerate((2,3))}
    bad=[packets[0],SparseReply(packets[1].wire[:-1],packets[1].bn)]
    with pytest.raises(ValueError):s.commit_wireless(snap,bad,grants,menu,lid)
    assert s.version==0 and torch.equal(s.eta,a0) and torch.equal(s.lam,t0)
    row,ok,decision,ids=s.commit_wireless(snap,packets,grants,menu,lid)
    assert row['rejected_coordinates']==1 and not ok[1]
    assert s.lam[0,0]==-2 and s.lam[1,0]==50
    assert torch.equal(s.eta[:,1],a0[:,1]) and torch.equal(s.lam[:,1],t0[:,1])
    assert s.eta[0,3]==a0[0,3] and s.eta[1,3]==9
    assert torch.equal(s.eta,s.client_eta)
    assert row['selected_coordinates_total']==5


def build_engine(method='EQ-KL',target=.25,ratios=None):
    s=Settings(sched_rounds=200);data=synthetic(torch.device('cpu'));model=initialize(0,True)
    menu=Menu.build(D,BN_FLOATS) if ratios is None else Menu(D,BN_FLOATS,ratios)
    plan=make_plan(menu,data.sizes,RadioConfig(target_retention=target))
    return WirelessEngine(model,data,s,menu,plan,method)


def assert_engine(a,b):
    for field in ('eta','lam','client_eta','client_lam','mean','precision','bn'):
        assert torch.equal(getattr(a.state,field),getattr(b.state,field)),field
    for aa,bb in zip(a.memory,b.memory):
        assert aa['step']==bb['step']
        assert torch.equal(aa['exp_avg'],bb['exp_avg']) and torch.equal(aa['exp_avg_sq'],bb['exp_avg_sq'])


def test_full_retention_matches_frozen_dense_engine():
    data=synthetic(torch.device('cpu'));settings=Settings(sched_rounds=200)
    dense=Engine(initialize(0,True),data,settings)
    dense.step();rng=torch.get_rng_state().clone()
    wireless=build_engine(target=1.,ratios=(D,))
    wireless.step();assert_engine(dense,wireless)
    assert torch.equal(rng,torch.get_rng_state())


def test_uniform_counts_match_old_sparse():
    data=synthetic(torch.device('cpu'));settings=Settings(sched_rounds=200)
    from bayesfl.stage41_sparse.protocol import keep_count
    m=keep_count(D,'0.25');old=SparseEngine(initialize(0,True),data,settings,'0.25','kl')
    old.step();rng=torch.get_rng_state().clone()
    w=build_engine(ratios=(m,D));assert w.plan.equal_counts==(m,m)
    w.step();assert_engine(old,w);assert torch.equal(rng,torch.get_rng_state())


def test_prepare_once_failure_rolls_back_rng_memories(monkeypatch):
    from bayesfl.stage41_wireless import train as module
    original=module.fit_client;calls=[]
    def wrapped(*args,**kwargs):
        calls.append(args[2]);return original(*args,**kwargs)
    monkeypatch.setattr(module,'fit_client',wrapped)
    w=build_engine('JOINT-KL');before=torch.get_rng_state().clone();state=copy.deepcopy(w.state_dict())
    p=w.prepare();w.allocate(p);w.allocate(p,selector='DN2');assert calls==[0,1]
    with pytest.raises(RuntimeError,match='already prepared'):w.prepare()
    with pytest.raises(RuntimeError,match='uncommitted'):w.state_dict()
    def fail(*args,**kwargs): raise ValueError('injected')
    monkeypatch.setattr(w.state,'commit_wireless',fail)
    with pytest.raises(ValueError,match='injected'):w.finish()
    assert w.state.version==0 and w.memory==[None,None] and w.pending is None
    assert torch.equal(before,torch.get_rng_state()) and torch.equal(w.state.eta,state['state']['eta'])


@pytest.mark.parametrize('method',METHODS)
def test_dynamic_engine_resume_and_accounting(method):
    w=build_engine(method);row,clients=w.step();saved=copy.deepcopy(w.state_dict());rng=rng_save(torch.device('cpu'))
    first_counts=tuple(c['selected_coordinates'] for c in clients)
    a,ac=w.step();final_rng=torch.get_rng_state().clone()
    resumed=build_engine(method);resumed.restore(saved);rng_restore(rng,torch.device('cpu'))
    b,bc=resumed.step();assert_engine(w,resumed);assert torch.equal(final_rng,torch.get_rng_state())
    assert a['total_logical_bytes']==b['total_logical_bytes']
    assert a['total_logical_bytes']==a['array_bytes']+a['control_bytes']
    assert a['modeled_active_seconds']<=a['modeled_slot_seconds']+1e-8
    assert a['modeled_ul_seconds']<=a['data_window_seconds']+1e-8
    assert a['cancellation_ratio']<=1+1e-9
    assert a['score_report_up_bytes']==(2*196 if method.startswith('JOINT') else 0)
    if method.startswith('EQ'): assert first_counts==resumed.plan.equal_counts


def test_same_state_probes_have_single_fit_set(monkeypatch):
    from bayesfl.stage41_wireless.probe import compare_prepared
    from bayesfl.stage41_wireless import train as module
    original=module.fit_client;calls=[]
    def wrapped(*args,**kwargs): calls.append(args[2]);return original(*args,**kwargs)
    monkeypatch.setattr(module,'fit_client',wrapped)
    base=build_engine();initial=copy.deepcopy(base.state_dict());p=base.prepare()
    hist=compare_prepared(base,p,initial,evaluate=False)
    assert calls==[0,1] and len(hist['probe_metrics'])==6
    assert base.state.version==0 and base.memory==[None,None]
    assert len(hist['probe_client_metrics'])==12


def test_failure_after_commit_is_atomic():
    w=build_engine('JOINT-KL');before=copy.deepcopy(w.state_dict());rng=torch.get_rng_state().clone()
    w.plan=replace(w.plan,slot_seconds=0.001)
    w.prepare()
    with pytest.raises(RuntimeError,match='fixed slot'):w.finish()
    assert w.state.version==0 and w.pending is None and w.memory==[None,None]
    assert torch.equal(w.state.eta,before['state']['eta']) and torch.equal(w.last_update,before['last_update'])
    assert torch.equal(rng,torch.get_rng_state())


def test_runner_safe_checkpoint_resume_verify_and_rejected_identity(tmp_path):
    from types import SimpleNamespace
    from bayesfl.stage41_wireless.runner import train,verify,DEFAULT,read
    args=SimpleNamespace(rounds=1,seed=0,cpu_threads=1,run_dir=tmp_path/'run',config=DEFAULT,
                         device='cpu',synthetic=True,deterministic=True,data_root=tmp_path/'data',
                         reference_json=None,method='JOINT-KL',resume=False,readiness_file=None)
    train(args)
    saved=torch.load(args.run_dir/'checkpoints/latest.pt',map_location='cpu',weights_only=True)
    assert saved['engine']['state']['version']==1
    args.rounds=2;args.resume=True;train(args)
    result=verify(args.run_dir,rounds=2);assert result['status']=='PASS' and result['synthetic']
    status=(args.run_dir/'status.json').read_bytes()
    args.method='EQ-KL'
    with pytest.raises(RuntimeError,match='Resume source'):train(args)
    assert (args.run_dir/'status.json').read_bytes()==status
    with pytest.raises(RuntimeError,match='Synthetic'):verify(args.run_dir,require_real=True)


def test_randomized_menu_optimality_thirty_instances():
    rng=np.random.default_rng(901)
    menu=Menu(9,1,(1,3,5,9));B=1000.
    for case in range(30):
        beta=rng.uniform(2,15,3)
        values=np.sort(rng.lognormal(0,2,(3,9)),axis=1)[:,::-1]
        table=np.array([[row[m:].sum() for m in menu.counts] for row in values])
        cost=menu.costs[None,:]/beta[:,None]
        cap=float(cost[:,0].sum()+(cost[:,-1].sum()-cost[:,0].sum())*rng.uniform())
        result=solve_table(table,menu,beta,B,cap/B)
        optimum=min(sum(table[k,j] for k,j in enumerate(ids)) for ids in itertools.product(range(4),repeat=3)
                    if sum(cost[k,j] for k,j in enumerate(ids))<=cap*(1+1e-12))
        assert result.objective==pytest.approx(optimum,rel=1e-7,abs=1e-10)
        assert result.lower_bound<=optimum+1e-7*max(1,optimum)
        assert result.upload_seconds<=cap/B*(1+1e-10)


def test_dense_endpoint_dominates_near_dense_sparse_options():
    m=Menu.build(200,3,ratios=('0.99','1'))
    assert 198 not in m.counts and m.counts[-1]==200
    with pytest.raises(FloatingPointError):scores([1,float('nan')])
    with pytest.raises(ValueError):encode_report(0,0,'KL','KL',Menu(3,0,(1,2,3)),digest('x'),[1,2,0])
