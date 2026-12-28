import itertools
import numpy as np
import pytest
from scipy.optimize import linprog
from fedspt.selection.scores import all_scores,rank
from fedspt.reporting.interpolation import tail_from_scores,adaptive_knots,chord_error,make_report,encode_report,decode_report
from fedspt.wireless.radio import rate,minimum_bandwidth,Payload,maximum_count,channel_trace
from fedspt.allocation.solver import options,greedy_lp,exact_milp,generic_hull,convex_hull,Options

@pytest.mark.parametrize('seed',range(6))
def test_fisher_matrix_and_closed_form(seed):
    rng=np.random.default_rng(seed);mu=rng.normal(size=23);v=rng.uniform(.1,2,23)
    muk=mu+rng.normal(0,.2,23);vk=v*rng.uniform(.5,1.5,23)
    dh=muk/vk-mu/v;dl=1/vk-1/v
    result=all_scores(mu,1/v,dh,dl)
    closed=v*(muk-mu)**2/vk**2+.5*(v/vk-1)**2
    np.testing.assert_allclose(result['fisher'],closed,rtol=1e-12,atol=1e-12)
    for i in range(len(mu)):
        I=np.array([[v[i],2*mu[i]*v[i]],[2*mu[i]*v[i],4*mu[i]**2*v[i]+2*v[i]**2]])
        u=np.array([dh[i],-.5*dl[i]])
        assert result['fisher'][i]==pytest.approx(u@I@u,rel=1e-12,abs=1e-12)
    kl=.5*(np.log(vk/v)+v/vk+(mu-muk)**2/vk-1)
    np.testing.assert_allclose(result['kl'],kl,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(result['euclidean'],dh**2+.25*dl**2)


def test_top_selection_and_zero_ties():
    np.testing.assert_array_equal(rank(np.array([1.,3.,3.,0.])),[1,2,0,3])
    np.testing.assert_array_equal(rank(np.zeros(6)),np.arange(6))
    s=np.array([.2,.4,.9,.1,.3])
    for n in range(6):
        chosen=set(rank(s)[:n]);best=min(sum(s[i] for i in range(5) if i not in mask) for mask in map(set,itertools.combinations(range(5),n)))
        assert sum(s[i] for i in range(5) if i not in chosen)==pytest.approx(best)


def test_fisher_is_not_dn2():
    scores=all_scores(np.zeros(2),np.array([10000.,100.]),np.array([2.,1.]),np.zeros(2))
    assert rank(scores['fisher'])[0]==1
    assert rank(scores['euclidean'])[0]==0

@pytest.mark.parametrize('seed',range(6))
def test_adaptive_minimax_matches_exhaustive(seed):
    rng=np.random.default_rng(seed);s=np.sort(rng.random(9))[::-1];y=tail_from_scores(s)
    for n in (1,2,3,4):
        knots=adaptive_knots(y,n,1e-10)
        actual=max(chord_error(y,int(a),int(b)) for a,b in zip(knots[:-1],knots[1:]))
        best=float('inf')
        for inner in itertools.combinations(range(1,9),n-1):
            ix=(0,*inner,9);err=max(chord_error(y,a,b) for a,b in zip(ix[:-1],ix[1:]));best=min(best,err)
        assert actual<=best+1e-8*max(y[0],1)
        assert actual<=y[0]/n+1e-8

@pytest.mark.parametrize('mode',['adaptive','common','exact'])
def test_reporting_codec_and_convexity(mode):
    s=np.array([4.,3.,1.,.1,0.])
    r,stats=make_report(s,mode,3,7,2)
    wire=encode_report(r);restored=decode_report(wire,7,2,5)
    np.testing.assert_array_equal(r.values,restored.values)
    np.testing.assert_array_equal(r.counts,restored.counts)
    y=tail_from_scores(s);estimated=restored.evaluate(np.arange(6))
    assert np.min(estimated-y)>=-1e-12
    assert np.all(np.diff(np.diff(estimated))>=-1e-12)
    with pytest.raises(ValueError):decode_report(wire,8,2,5)
    with pytest.raises(ValueError):decode_report(wire[:-1],7,2,5)
    if mode=='exact':np.testing.assert_allclose(y,estimated)

@pytest.mark.parametrize('gamma',[1e2,1e5,1e9])
def test_fixed_power_inverse(gamma):
    B=1000.;seconds=2.
    demands=np.linspace(0,float(rate(B,gamma))*seconds*.99,100)
    inverse=minimum_bandwidth(demands,gamma,seconds,B)
    assert inverse[0]==0
    assert np.all(np.diff(inverse)>=0)
    np.testing.assert_allclose(rate(inverse[1:],gamma)*seconds,demands[1:],rtol=1e-10,atol=1e-8)
    assert np.isinf(minimum_bandwidth(np.array([gamma/np.log(2)*seconds]),gamma,seconds,B)[0])

@pytest.mark.parametrize('scalars',[1,2])
@pytest.mark.parametrize('mode',['paper_core','full'])
def test_payload_endpoints_and_count(scalars,mode):
    p=Payload(137,scalars,12,mode)
    assert p.bits(0)==0
    assert p.core_bits(137)==137*32*scalars
    assert p.core_bits(1)==137+32*scalars
    count=maximum_count(p,1000.,1e6,.2)
    assert 0<=count<=137
    assert p.bits(count)<=float(rate(1000.,1e6))*.2

@pytest.mark.parametrize('seed',range(8))
def test_lp_and_milp_against_independent_references(seed):
    rng=np.random.default_rng(seed);k=3;d=8;B=7.;payload=Payload(d)
    tables=[]
    for i in range(k):
        score=np.sort(rng.random(d))[::-1]
        report,_=make_report(score,'adaptive',3,1,i)
        tables.append(options(report,100.,payload,20.,B))
    result=greedy_lp(tables,B)
    allchoices=list(itertools.product(*(range(len(o.counts)) for o in tables)))
    best=min(sum(o.tail[j] for o,j in zip(tables,choice)) for choice in allchoices if sum(o.bandwidth[j] for o,j in zip(tables,choice))<=B)
    n=sum(len(o.counts) for o in tables);A=np.zeros((k,n));cost=np.zeros(n);objective=np.zeros(n);start=0
    for i,o in enumerate(tables):
        m=len(o.counts);A[i,start:start+m]=1;cost[start:start+m]=o.bandwidth;objective[start:start+m]=o.tail;start+=m
    lp=linprog(objective,A_ub=cost[None,:],b_ub=[B],A_eq=A,b_eq=np.ones(k),bounds=(0,None),method='highs')
    assert lp.success
    assert result.lower_bound==pytest.approx(lp.fun,rel=1e-8,abs=1e-8)
    assert result.lower_bound<=best+1e-8
    assert result.objective>=best-1e-8
    assert sum(result.bandwidth)<=B*(1+1e-12)
    exact=exact_milp(tables,B,time_limit=10)
    assert exact.objective==pytest.approx(best,rel=1e-8,abs=1e-8)


def test_large_fast_hull_matches_generic():
    rng=np.random.default_rng(76)
    for _ in range(6):
        d=1000;s=np.sort(rng.exponential(size=d))[::-1]
        report,_=make_report(s,'adaptive',12,1,0)
        table=options(report,1e6,Payload(d),20.,10000.)
        fast=convex_hull(table);slow=generic_hull(table.bandwidth,table.tail)
        # Redundant collinear vertices may differ but piecewise curves must agree.
        vals=np.interp(table.bandwidth,table.bandwidth[fast],table.tail[fast])
        ref=np.interp(table.bandwidth,table.bandwidth[slow],table.tail[slow])
        np.testing.assert_allclose(vals,ref,rtol=1e-10,atol=1e-10)


def test_channel_rng_independent_and_repeatable(tiny_config):
    np.random.seed(49);before=np.random.get_state()
    a=channel_trace(tiny_config,10,1);b=channel_trace(tiny_config,10,1);c=channel_trace(tiny_config,10,2)
    np.testing.assert_array_equal(a[0],b[0]);assert not np.array_equal(a[0],c[0])
    after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1])
