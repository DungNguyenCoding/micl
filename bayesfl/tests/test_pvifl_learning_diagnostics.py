from pathlib import Path
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bayesfl.config import load_config
from bayesfl.communication import array_bytes, payload_components
from bayesfl.experiment_state import RunState, config_fingerprint
from bayesfl.posterior.packing import ParameterLayout, model_to_ndarrays
from bayesfl.posterior.pvifl import SynchronousPVIState, initial_pvifl_state, pack_pvifl, unpack_pvifl
from bayesfl.posterior.pvifl_diagnostics import factor_diagnostics
from bayesfl.training.pvifl import train_pvifl


def config():
    cfg = load_config("scripts/configs/pvifl/pvifl_mnist_s10.yaml")
    cfg.pvifl.prior_std = .03
    cfg.pvifl.lr = .0005
    cfg.pvifl.damping = .05
    cfg.training.local_epochs = 2
    cfg.training.batch_size = 4
    return cfg


def toy():
    torch.manual_seed(123)
    model = nn.Linear(2, 2)
    arrays = model_to_ndarrays(model)
    prec = [np.full_like(a, 1000) for a in arrays]
    loader = DataLoader(TensorDataset(torch.tensor([[1.,0.], [0.,1.], [-1.,0.], [0.,-1.]]),
                                       torch.tensor([0,1,1,0])), batch_size=4, shuffle=False)
    return model, arrays, prec, loader


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_probes_do_not_change_training_or_rng(optimizer):
    cfg = config()
    cfg.pvifl.optimizer = optimizer
    model, means, prec, loader = toy()
    kwargs = dict(device=torch.device("cpu"), cavity_mean_arrays=means,
                  cavity_precision_arrays=prec, client_size=4)
    torch.manual_seed(765)
    a, ma = train_pvifl(model, loader, cfg, **kwargs)
    rng1 = torch.get_rng_state().clone()
    cfg.pvifl.diagnostics = True
    torch.manual_seed(765)
    b, mb = train_pvifl(model, loader, cfg, **kwargs)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert torch.equal(rng1, torch.get_rng_state())
    assert ma == {k:v for k,v in mb.items() if not k.startswith("pvi_diag_")}
    assert np.isfinite(mb["pvi_diag_probe_objective_change"])
    assert mb["pvi_diag_probe_kl_mu_grad_l2_before"] == 0


def test_global_init_uses_distinct_kl_reference():
    cfg = config()
    cfg.pvifl.local_init = "global"
    cfg.pvifl.diagnostics = True
    model, means, prec, loader = toy()
    start = [(a+.01).astype(np.float32) for a in means]
    kwargs = dict(device=torch.device("cpu"), cavity_mean_arrays=means,
                  cavity_precision_arrays=prec, client_size=4)
    with pytest.raises(ValueError, match="requires the previous posterior"):
        train_pvifl(model, loader, cfg, **kwargs)
    _, metrics = train_pvifl(model, loader, cfg, **kwargs,
                            initial_mean_arrays=start, initial_precision_arrays=prec)
    expected = .5 * sum(float(np.sum(p*(a-b)**2)) for a,b,p in zip(start,means,prec))
    assert metrics["pvi_diag_probe_kl_before"] == pytest.approx(expected, rel=2e-4, abs=1e-6)
    assert metrics["pvi_diag_probe_kl_mu_grad_l2_before"] > 0


def test_warm_init_no_step_preserves_factors_and_cavity_shrinks():
    model, means, _, _ = toy()
    layout = ParameterLayout.from_model(model)
    state = SynchronousPVIState(layout=layout,num_clients=2,prior_mean_arrays=means,
                                prior_std=.03,damping=.05)
    g = state.global_arrays()
    # Create nonzero factors first.
    m,p=unpack_pvifl(g,layout)
    proposal=state.propose_updates({0:pack_pvifl([a+.01 for a in m],p),
                                    1:pack_pvifl([a-.005 for a in m],p)})
    state.commit(proposal)
    current=state.global_arrays()
    warm=state.propose_updates({0:current,1:current})
    cold=state.propose_updates({0:state.cavity_arrays(0),1:state.cavity_arrays(1)})
    # Wire float32 rounding introduces a very small difference.
    assert np.allclose(warm.eta1_factors,state.eta1_factors,rtol=1e-4,atol=5e-6)
    assert np.allclose(cold.eta1_factors,.95*state.eta1_factors,rtol=1e-4,atol=5e-6)
    metrics, clients=factor_diagnostics(state,cold,current)
    assert len(clients)==2
    assert 0 <= metrics["pvi_diag_mean_update_alignment"] <= 1
    assert metrics["pvi_diag_mean_contribution_identity_error_rms"] < 1e-12


@pytest.mark.parametrize("mode", ["cavity", "global"])
def test_accounting_matches_actual_pvifl_wire_messages(tmp_path,mode):
    cfg=config();cfg.pvifl.local_init=mode
    cfg.federation.num_clients=cfg.federation.clients_per_round=2
    cfg.validate()
    model,means,_,_=toy();layout=ParameterLayout.from_model(model)
    initial=initial_pvifl_state(means,prior_std=cfg.pvifl.prior_std)
    state=RunState(cfg,layout,initial,tmp_path/"run")
    size=array_bytes(initial)
    payload=initial+initial if mode=="global" else initial
    comp=payload_components(payload,method="pvifl",tensor_count=layout.size)
    assert comp["mean_bytes"]==comp["covariance_bytes"]==array_bytes(payload)//2
    assert state.next_round_cost()==2*(array_bytes(payload)+size)
    if mode=="global":
        with pytest.raises(ValueError,match="explicit downlink accounting"):
            state.prepare_round(1,["0","1"],initial)
    state.prepare_round(1,["0","1"],initial,
                        client_downlinks={str(k):(payload,array_bytes(payload)+99) for k in range(2)})
    masks=[]
    for k in range(2):
        _,mask=state.receive_packet(round_id=1,recipient_id=str(k),arrays=initial,
                                    metrics={"client_id":k,"local_steps":2},num_examples=4,
                                    expected_client_id=k,serialized_tensor_bytes=size+50)
        masks.append(mask)
    state.finish_round(initial,masks=masks,counts=[4,4],client_metrics=[{"local_steps":2}]*2)
    assert state.budget_used==2*(array_bytes(payload)+size)
    fields=state.evaluation_fields()
    assert fields["cumulative_train_downlink_array_bytes"]==2*array_bytes(payload)
    assert fields["cumulative_train_uplink_array_bytes"]==2*size


def test_default_config_serialization_unchanged():
    cfg=config()
    assert "local_init" not in cfg.to_dict()["pvifl"]
    assert "diagnostics" not in cfg.to_dict()["pvifl"]
    before=config_fingerprint(cfg)
    cfg.pvifl.local_init="global"
    assert config_fingerprint(cfg)!=before
    cfg.pvifl.local_init="invalid"
    with pytest.raises(ValueError,match="local_init"):
        cfg.validate()


def test_flower_client_warm_start_packet(tmp_path,monkeypatch):
    pytest.importorskip("flwr")
    import bayesfl.client as client
    from bayesfl.posterior.sparse import layout_manifest, snapshot_id
    cfg=config();cfg.pvifl.local_init="global";cfg.pvifl.diagnostics=True
    model,means,prec,loader=toy();layout=ParameterLayout.from_model(model)
    monkeypatch.setattr(client,"load_client_loader",lambda *a,**k:(loader,4))
    monkeypatch.setattr(client,"build_model",lambda *a,**k:model)
    monkeypatch.setattr(client,"resolve_device",lambda *a:torch.device("cpu"))
    monkeypatch.setattr(client,"release_cuda_memory",lambda:None)
    global_arrays=pack_pvifl([a+.01 for a in means],prec)
    packet=pack_pvifl(means,prec)+global_arrays
    c=client.BayesFLNumPyClient(client_id=0,cfg=cfg,partition_path=tmp_path/"unused",average_client_size=4)
    msg={"pvi_client_id":0,"server_round":1,"pvi_local_init":"global",
         "covariance_representation":"precision",
         "layout_id":layout_manifest(layout,representation="mean_and_variational_precision")["layout_id"],
         "base_snapshot_id":snapshot_id(global_arrays,layout,1,representation="mean_and_variational_precision")}
    result,count,metrics=c.fit(packet,msg)
    assert count==4 and len(result)==len(global_arrays)
    assert metrics["pvi_diag_probe_kl_mu_grad_l2_before"]>0
    with pytest.raises(ValueError,match="snapshot mismatch"):
        c.fit(packet,{**msg,"base_snapshot_id":"wrong"})


def test_core_round_cost_for_warm_start():
    from bayesfl.communication import core_round_bytes
    assert core_round_bytes(100,20,method='pvifl',pvifl_local_init='global') == {
        'down_bytes':32000,'up_bytes':16000,'total_bytes':48000}
    assert core_round_bytes(100,20,method='pvifl')['total_bytes']==32000
    with pytest.raises(ValueError,match='unicast PVIFL'):
        core_round_bytes(100,20,method='pvifl',downlink_mode='multicast',pvifl_local_init='global')


def test_pooled_vi_keeps_fixed_prior_and_warm_starts(tmp_path,monkeypatch):
    import importlib.util
    import sys
    import yaml
    from bayesfl.data.partition import _hash_partitions
    import bayesfl.evaluation as evaluation
    spec=importlib.util.spec_from_file_location('central_pvi_diag_test', 'scripts/pvifl_central_vi_diag.py')
    central=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(central)
    raw=yaml.safe_load(Path('scripts/configs/pvifl_diag_v1/reference/mnist.yaml').read_text())
    raw['run_name']='test_central'
    raw['federation']={'num_clients':2,'clients_per_round':2}
    raw['training'].update(rounds=2,local_epochs=5,batch_size=2)
    raw['pvifl'].update(local_init='global',diagnostics=True,mc_eval=2)
    raw['runtime']['central_eval_device']='cpu'
    raw['output'].update(outputs_dir=str(tmp_path/'outputs'),logs_dir=str(tmp_path/'logs'))
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(raw))
    parts=[np.array([0,1]),np.array([2,3])]
    sha=_hash_partitions(parts)
    ds=TensorDataset(torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]),torch.tensor([0,1,1,0]))
    def init(cfg):
        torch.manual_seed(cfg.runtime.seed)
        return nn.Linear(2,10)
    monkeypatch.setattr(central,'prepare_partition',lambda cfg:(tmp_path/'fake.npz',{'sha256':sha,'total_samples_used':4}))
    monkeypatch.setattr(central,'load_partition',lambda p:parts)
    monkeypatch.setattr(central,'_cached_transformed_dataset',lambda *a:ds)
    monkeypatch.setattr(central,'load_test_loader',lambda cfg:DataLoader(ds,batch_size=4))
    monkeypatch.setattr(central,'initialize_model',init)
    monkeypatch.setattr(evaluation,'build_model',init)
    monkeypatch.setattr(central,'resolve_device',lambda *a:torch.device('cpu'))
    actual=central.train_pvifl
    records=[]
    def checked(*a,**kw):
        result,metrics=actual(*a,**kw)
        records.append((kw['cavity_mean_arrays'],kw['cavity_precision_arrays'],
                        kw['initial_mean_arrays'],kw['initial_precision_arrays'],result))
        return result,metrics
    monkeypatch.setattr(central,'train_pvifl',checked)
    monkeypatch.setattr(sys,'argv',['central','--config',str(path),'--partition-sha256',sha])
    central.main()
    assert len(records)==2
    for i in (0,1):assert all(np.array_equal(a,b) for a,b in zip(records[0][i],records[1][i]))
    assert all(np.array_equal(a,b) for a,b in zip(records[0][4],records[1][2]+records[1][3]))
    run=next((tmp_path/'outputs').glob('test_central_*'))
    import csv
    assert len(list(csv.DictReader((run/'metrics/global_metrics.csv').open())))==3
    assert not (run/'communication').exists()
    assert (run/'checkpoints/central_vi_final.npz').is_file()


def test_flower_strategy_warmstart_round(tmp_path,monkeypatch):
    pytest.importorskip('flwr')
    from flwr.common import Code, Status, FitRes, ndarrays_to_parameters, parameters_to_ndarrays
    from types import SimpleNamespace
    import logging
    from bayesfl.strategies.research_strategy import ResearchStrategy
    import bayesfl.client as client
    cfg=config();cfg.pvifl.local_init='global';cfg.pvifl.diagnostics=True
    cfg.federation.num_clients=cfg.federation.clients_per_round=2
    cfg.validate()
    model,means,prec,loader=toy();layout=ParameterLayout.from_model(model)
    initial=initial_pvifl_state(means,prior_std=cfg.pvifl.prior_std)
    monkeypatch.setattr(client,'load_client_loader',lambda *a,**k:(loader,4))
    monkeypatch.setattr(client,'build_model',lambda *a,**k:nn.Linear(2,2))
    monkeypatch.setattr(client,'resolve_device',lambda *a:torch.device('cpu'))
    monkeypatch.setattr(client,'release_cuda_memory',lambda:None)
    state=RunState(cfg,layout,initial,tmp_path/'run')
    strategy=ResearchStrategy(cfg=cfg,layout=layout,initial_arrays=initial,
        run_dir=tmp_path/'run',logger=logging.getLogger('test_pvi'),state=state,pvifl_prior_mean_arrays=means)
    class Proxy:
        def __init__(self,k):self.cid=str(k);self.k=k
        def get_properties(self,*args,**kwargs):
            return SimpleNamespace(status=Status(code=Code.OK,message=''),properties={'client_id':self.k})
    proxies={str(k):Proxy(k) for k in range(2)}
    manager=SimpleNamespace(wait_for=lambda *a,**k:True,all=lambda:proxies)
    params=ndarrays_to_parameters(initial)
    for rnd in (1,2):
        instructions=strategy.configure_fit(rnd,params,manager)
        results=[]
        for proxy,ins in instructions:
            wire=parameters_to_ndarrays(ins.parameters)
            assert len(wire)==4*layout.size
            c=client.BayesFLNumPyClient(client_id=proxy.k,cfg=cfg,partition_path=tmp_path/'unused',average_client_size=4)
            output,n,metrics=c.fit(wire,ins.config)
            results.append((proxy,FitRes(status=Status(code=Code.OK,message=''),parameters=ndarrays_to_parameters(output),num_examples=n,metrics=metrics)))
        params,metrics=strategy.aggregate_fit(rnd,results,[])
        assert state.round_id==rnd
        assert state.budget_used==rnd*2*24*state.d
        assert 'pvi_diag_mean_update_alignment' in metrics
    strategy.pvifl_state.validate_global_matches(parameters_to_ndarrays(params))
