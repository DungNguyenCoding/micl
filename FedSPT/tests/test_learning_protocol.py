import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from fedspt.config import resolve_config,load_config
from fedspt.datasets.partition import partition,partition_hash,LEGACY_SHA,optimizer_steps
from fedspt.datasets.loader import load_data
from fedspt.models.registry import build_model
from fedspt.models.networks import ResNet20,LeNet
from fedspt.learning.local import proximal_mean_step,kl_detached_mean
from fedspt.simulation.protocol import encode_packet,decode_packet,initial_state,commit
from fedspt.simulation.engine import Engine
from fedspt.evaluation.metrics import evaluate
from fedspt.utils.randomness import configure_runtime


def test_legacy_partition_preserved():
    c=resolve_config({})
    parts=partition(np.repeat(np.arange(10),1000),c['dataset'])
    assert partition_hash(parts)==LEGACY_SHA
    sizes=list(map(len,parts));assert (min(sizes),np.median(sizes),max(sizes))==(4,70,702)
    assert optimizer_steps(sizes,2,32)==704

@pytest.mark.parametrize('dataset',['cifar10','mnist'])
def test_dataset_shapes_and_reproducibility(tiny_config,dataset):
    cfg=copy.deepcopy(tiny_config);cfg['dataset']['name']=dataset
    a=load_data(cfg,'unused');b=load_data(cfg,'unused')
    assert torch.equal(a.x,b.x)
    assert a.x.shape[1:]==((3,32,32) if dataset=='cifar10' else (1,28,28))
    assert a.sizes==[10,10]


def test_original_resnet_layout():
    model=ResNet20()
    assert len(model.flat_mean())==269034
    assert len(model.flat_bn())==2752
    assert model.layout()[0]['name']=='fc.weight'
    assert sum(x['size'] for x in model.layout())==269034


def test_mnist_model_forward():
    m=LeNet();m.eval()
    assert m(torch.randn(2,1,28,28)).shape==(2,10)
    assert len(m.flat_bn())==0


def test_prox_and_detached_mean():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));cm=torch.tensor([.5,-1.]);cp=torch.tensor([4.,5.])
    expected=(p.detach()+.1*.2*cp*cm)/(1+.1*.2*cp)
    proximal_mean_step([p],cm,cp,.1,.2);torch.testing.assert_close(p,expected)
    rho=torch.nn.Parameter(torch.tensor([-3.,-4.]));p.grad=None
    loss=kl_detached_mean([p],[rho],cm,cp);loss.backward()
    assert p.grad is None and rho.grad is not None

@pytest.mark.parametrize('n',[0,1,4,9])
@pytest.mark.parametrize('scalars',[1,2])
def test_packet_roundtrip(n,scalars):
    d=9;ix=np.arange(n);dh=np.linspace(-.5,1.,d,dtype=np.float32);dl=dh/2 if scalars==2 else None
    msg=encode_packet(1,2,d,ix,dh,dl,np.array([.1,.2],np.float32))
    actual,v,bn=decode_packet(msg,1,2,d,n,scalars,2)
    np.testing.assert_array_equal(actual,ix)
    if n:
        np.testing.assert_array_equal(v[:,0],dh[ix]);np.testing.assert_array_equal(bn,[np.float32(.1),np.float32(.2)])
        with pytest.raises(ValueError):decode_packet(msg,2,2,d,n,scalars,2)
        with pytest.raises(ValueError):decode_packet(msg[:-1],1,2,d,n,scalars,2)
    else:assert msg==b''


def test_padding_rejected():
    msg=bytearray(encode_packet(1,0,9,[0],np.zeros(9),np.zeros(9),np.empty(0)))
    msg[25]|=128
    with pytest.raises(ValueError):decode_packet(msg,1,0,9,1,2,0)


def test_zero_transmission_and_transactional_failure(tiny_config):
    data=load_data(tiny_config,'unused');model=build_model(tiny_config,data.metadata,0)
    s=initial_state(model,data.sizes,tiny_config);d=len(s['mean'])
    new,ok=commit(s,[b'',b''],[0,0],tiny_config,True)
    assert torch.equal(new['mean'],s['mean']) and torch.equal(new['site_lam'],s['site_lam'])
    assert s['round']==0 and new['round']==1
    msg=encode_packet(1,0,d,[0],np.zeros(d),np.full(d,-1e8),np.empty(0))
    with pytest.raises(FloatingPointError):commit(s,[msg,b''],[1,0],tiny_config,True)
    assert s['round']==0 and torch.count_nonzero(s['site_lam'])==0
    cfg=copy.deepcopy(tiny_config);cfg['learning']['commit_policy']='reject'
    new,ok=commit(s,[msg,b''],[1,0],cfg,True)
    assert not ok[0] and torch.equal(new['site_lam'],s['site_lam'])

@pytest.mark.parametrize('method',['fedspt','eq_fisher','fixed_fisher','fixed_euclidean','fixed_random','full_equal','pvi_unconstrained','sparse_fedavg','joint_euclidean','eq_kl'])
def test_two_round_methods(tiny_config,method):
    configure_runtime(0)
    data=load_data(tiny_config,'unused');bayesian=method!='sparse_fedavg'
    model=build_model(tiny_config,data.metadata,0,bayesian)
    engine=Engine(model,data,tiny_config,method,0,lambda x:None)
    for r in (1,2):
        row,clients=engine.step()
        assert row['round']==r and row['local_steps']==6
        assert len(clients)==2 and np.isfinite(row['mean_ce'])
        if bayesian:
            assert row['aggregate_omitted_fisher']<=row['fisher_bound']+1e-10
            assert engine.state['memory'][0]['step']==3*r


def test_eval_records_actual_nelbo_and_preserves_rng(tiny_config):
    data=load_data(tiny_config,'unused');model=build_model(tiny_config,data.metadata,0)
    engine=Engine(model,data,tiny_config,'fedspt',0,lambda x:None)
    engine.step();before=torch.get_rng_state().clone()
    row=evaluate(model,engine.state,data,tiny_config,0,2,lambda x:None)
    assert torch.equal(before,torch.get_rng_state())
    assert row['global_nelbo']==pytest.approx(row['global_prior_kl']+row['expected_training_nll_sum'])
    assert row['global_nelbo_per_example']==pytest.approx(row['global_nelbo']/20)
    assert row['global_nelbo']!=pytest.approx(row['predictive_nll'])


def test_config_rejects_silent_math_changes():
    with pytest.raises(ValueError):resolve_config({'learning':{'kl_beta':.1}})
    with pytest.raises(ValueError):resolve_config({'dataset':{'synthetic':'false'}})
    with pytest.raises(ValueError):resolve_config({'unknown':1})
    with pytest.raises(ValueError):resolve_config({'dataset':{'clients':20}})


def test_real_image_normalization_interfaces():
    import numpy as np
    from fedspt.datasets.loader import normalize
    from fedspt.datasets.registry import DATASETS
    for name,shape in [('mnist',(2,28,28)),('cifar10',(2,32,32,3))]:
        meta=DATASETS[name]
        out=normalize(np.zeros(shape,dtype=np.uint8),meta)
        assert tuple(out.shape)==(2,meta['channels'],meta['height'],meta['width'])
        for channel in range(meta['channels']):
            assert float(out[0,channel,0,0])==pytest.approx(-meta['mean'][channel]/meta['std'][channel])
