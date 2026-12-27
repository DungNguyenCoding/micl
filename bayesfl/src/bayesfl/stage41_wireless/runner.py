"""Wireless PVI runner: explicit config, immutable provenance, dynamic ledgers.

Real-data runs require CUDA and the frozen CIFAR partition. CPU mode uses the
existing tiny synthetic dataset and is not a learning-performance experiment.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ..stage41.model import initialize, D, BN_FLOATS
from ..stage41.data import load_cifar, synthetic, optimizer_steps, make_partition
from ..stage41.train import Settings
from ..stage41.runner import atomic_json, atomic_save, device_for, evaluate_engine, rng_save, rng_restore, persist_csv
from ..stage41_sparse.runner import verify_base, FROZEN
from . import __version__
from .reports import Menu, canonical, digest, report_bytes, GRANT, upload_bytes, encode_report, Grant
from .radio import RadioConfig, make_plan
from .allocation import SolverConfig, solver_environment
from .train import WirelessEngine, METHODS

ROOT=Path(__file__).resolve().parents[3]
DEFAULT=ROOT/'scripts/configs/stage41/wireless_moderate_v1.json'
LEDGERS=('core_bytes','array_bytes','total_logical_bytes','modeled_total_bytes',
         'total_logical_down_bytes','total_logical_up_bytes','modeled_slot_seconds','modeled_active_seconds')


def require(ok,message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text())
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def load_config(path):
    c=read(path)
    require(set(c)=={'schema','learner','radio','solver','menu_ratios','evaluation','checkpoint_every','probe_versions','channel_trace'},'Unknown/missing study config field')
    require(c['schema']=='stage41_wireless_study_v1' and c['learner']=='P01_R200_H200_unchanged','Wrong study schema/learner')
    RadioConfig(**c['radio']).validate();SolverConfig(**c['solver']).validate()
    trace=c['channel_trace'];beta=trace['spectral_efficiencies']
    require(len(beta)==100 and all(isinstance(v,(int,float)) and math.isfinite(v) and 0<v<=100 for v in beta), 'Invalid pinned 100-client channel trace')
    require(trace['sha256']==digest(beta), 'Channel trace hash mismatch')
    require(c['evaluation']==dict(eval_every=10,eval_chunk=2000,mc_eval=8,mc_final=32),'P01 evaluation settings cannot change')
    require(c['checkpoint_every']==10 and c['probe_versions']==[0,10,50,100,199],'Unexpected checkpoint protocol')
    require(c['menu_ratios'] and all(isinstance(r,str) for r in c['menu_ratios']),'Menu ratios must be exact decimal strings')
    return c


def sources():
    base=Path(__file__).resolve().parents[1]
    result={f'{module}/{p.name}':p for module in ('stage41','stage41_sparse','stage41_wireless') for p in sorted((base/module).glob('*.py'))}
    for rel in ('scripts/experiments/stage41_wireless_queue.py','scripts/analysis/stage41_wireless_study.py'):
        result[rel]=ROOT/rel
    return result


def source_hashes(): return {n:sha_file(p) for n,p in sources().items()}


def snapshot_sources(run):
    for n,p in sources().items():
        dest=run/'source'/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())


def check_sources(run,expected):
    actual={p.relative_to(run/'source').as_posix():sha_file(p) for p in (run/'source').rglob('*.py')}
    require(actual==expected,'Source snapshot inconsistent')


def environment(device):
    return dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__),
                scipy_highs=solver_environment(),device_type=device.type,
                cuda_runtime=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),
                device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.machine())


def construct(a, cfg=None):
    cfg=load_config(a.config) if cfg is None else cfg
    reference=verify_base()
    device=device_for(a)
    data=synthetic(device) if a.synthetic else load_cifar(a.data_root,device,a.reference_json)
    if not a.synthetic:
        require(not a.deterministic,'Do not change frozen real-GPU behavior')
        require(data.metadata['partition_sha256']==reference['partition_sha256'] and
                data.metadata['subset_sha256']==reference['data_sha256'] and
                data.metadata['test_sha256']==reference['test_sha256'] and
                data.metadata['manifest']==read(FROZEN/'partition.json')['manifest'],'Data differs from frozen P01')
    settings=Settings(sched_rounds=200,seed=a.seed)
    model=initialize(a.seed,True,settings.sigma0,device)
    menu=Menu.build(D,BN_FLOATS,cfg['menu_ratios'])
    plan=make_plan(menu,data.sizes,RadioConfig(**cfg['radio']),efficiencies=cfg['channel_trace']['spectral_efficiencies'][:len(data.parts)])
    engine=WirelessEngine(model,data,settings,menu,plan,a.method,SolverConfig(**cfg['solver']))
    provenance=dict(schema='stage41_wireless_run_v1',version=__version__,method=a.method,settings=asdict(settings),
                    study_config=cfg,config_sha256=digest(cfg),source_sha256=source_hashes(),
                    data_kind=data.metadata['kind'],partition_sha256=data.metadata['partition_sha256'],
                    data_sha256=data.metadata.get('subset_sha256'),test_sha256=data.metadata.get('test_sha256'),
                    menu=menu.to_dict(),menu_sha256=menu.identity,layout_sha256=engine.layout_id,
                    radio=plan.to_dict(),radio_sha256=plan.identity,environment=environment(device),
                    deterministic=a.deterministic,cpu_threads=a.cpu_threads,eval_rng_isolated=True,
                    packet_schema='site_abs_eta_lambda_f32_le_bitmap_v1',report_schema='PWR1',grant_schema='PWG1',
                    weighting='unit_client_objective',score_dn2='delta_h^2+0.25*delta_lambda^2',
                    sampling='fixed_channel_PCG64_independent_of_training',cache='CPU_candidates_scores_Adam',
                    timing='synthetic_fixed_slot_common_control_reserve_native_bytes')
    return engine,json.loads(canonical(provenance))


def setup_wire(engine,provenance):
    # One pre-shared setup multicast, separate from repeated-round totals.
    return canonical(dict(schema='PWS1',menu=engine.menu.to_dict(),layout_id=engine.layout_id,
                          radio=engine.plan.to_dict(),config_id=provenance['config_sha256'],methods=list(METHODS)))


def save(run,engine,provenance,history, *, retain=False):
    payload=dict(schema='stage41_wireless_checkpoint_v1',provenance=provenance,engine=engine.state_dict(),
                 history=json.loads(canonical(history)),rng=rng_save(engine.state.bn.device))
    latest=run/'checkpoints/latest.pt';atomic_save(latest,payload)
    if retain:
        target=run/'checkpoints'/f'state_r{engine.state.version:04d}.pt'
        if not target.exists():
            # Latest is atomically replaced, so an immutable hard link is safe.
            try: os.link(latest,target)
            except OSError:
                import shutil
                shutil.copy2(latest,target)
    persist_csv(run,history)


def load_committed(run,engine,provenance,checkpoint=None):
    ckpt=Path(checkpoint) if checkpoint else run/'checkpoints/latest.pt'
    require(ckpt.is_file(),'No committed checkpoint')
    saved=torch.load(ckpt,map_location=engine.state.bn.device,weights_only=True)
    require(saved.get('schema')=='stage41_wireless_checkpoint_v1','Not a wireless full-state checkpoint')
    require(saved['provenance']==provenance and read(run/'run_config.json')==provenance,
            'Resume source/config/data/runtime/metric changed: create a new run, not an unsafe resume')
    check_sources(run,provenance['source_sha256'])
    engine.restore(saved['engine']);history=saved['history']
    require([r['round'] for r in history['round_metrics']]==list(range(1,engine.state.version+1)),'Checkpoint history is inconsistent')
    require(len(history['client_metrics'])==engine.state.version*len(engine.data.parts),'Checkpoint client history missing')
    rng_restore(saved['rng'],engine.state.bn.device)
    return history


def check_main_readiness(path,provenance):
    require(path is not None and Path(path).is_file(),
            'R200 is gated: supply a reviewed readiness file after real smoke/probe/four-method pilot')
    gate=read(path)
    require(gate.get('schema')=='stage41_wireless_readiness_v1' and gate.get('approved_by_user') is True and bool(gate.get('approval_note')),
            'Missing explicit research review approval')
    require(gate.get('source_sha256')==provenance['source_sha256'] and gate.get('config_sha256')==provenance['config_sha256'],
            'Readiness refers to a different source/configuration')
    require(set(gate.get('pilot_methods',[]))==set(METHODS) and gate.get('real_restart_smoke') is True and gate.get('real_same_state_probe') is True,
            'Readiness is missing a required gate')
    require(gate.get('evidence_sha256')==digest(gate.get('evidence')), 'Readiness evidence checksum mismatch')
    return gate


def train(a):
    require(1<=a.rounds<=200 and (not a.synthetic or a.rounds<=10),'Invalid requested rounds')
    require(a.seed>=0 and a.cpu_threads>=1,'Invalid seed/thread count')
    run=Path(a.run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    with (run/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ckpt=run/'checkpoints/latest.pt'
        if not a.resume:
            require(set(p.name for p in run.iterdir())<= {'run.lock'},'Existing output; use --resume or a fresh directory')
        engine=None; authorized=False
        try:
            engine,provenance=construct(a)
            if not a.synthetic and a.rounds>20:
                check_main_readiness(a.readiness_file,provenance)
            for name in ('metrics','checkpoints'): (run/name).mkdir(exist_ok=True)
            ev=provenance['study_config']['evaluation']
            if a.resume:
                history=load_committed(run,engine,provenance)
                authorized=True
                persist_csv(run,history)
            else:
                authorized=True
                atomic_json(run/'run_config.json',provenance);snapshot_sources(run)
                atomic_json(run/'partition.json',engine.data.metadata)
                atomic_json(run/'layout.json',dict(gaussian_dimension=D,bn_floats=BN_FLOATS,parameters=engine.model.layout(),
                            client_sizes=engine.data.sizes,expected_steps_per_round=optimizer_steps(engine.data.sizes)))
                wire=setup_wire(engine,provenance);(run/'setup_wire.json').write_bytes(wire)
                atomic_json(run/'communication.json',dict(setup_down_bytes=len(wire),
                    setup_modeled_seconds=8*len(wire)/(engine.plan.bandwidth*engine.plan.config['downlink_efficiency']),
                    setup_sha256=sha_bytes(wire),setup_in_round_cumulative=False,report_bytes=report_bytes(engine.menu),
                    grant_bytes=GRANT.size,commit_header_bytes=9,reply_header_bytes=12,
                    note='Setup once; fixed slots start after setup. Native control bytes, common conservative reserve.'))
                history={k:[] for k in ('round_metrics','client_metrics','global_metrics','endpoint_metrics')}
                history['global_metrics'].append(evaluate_engine(engine,ev['mc_eval'],ev['eval_chunk']))
                save(run,engine,provenance,history,retain=True)
            require(engine.state.version<=a.rounds,'Target below committed version')
            atomic_json(run/'status.json',dict(status='RUNNING',completed_rounds=engine.state.version,requested_rounds=a.rounds,synthetic=a.synthetic))
            cumulative={key:sum(r[key] for r in history['round_metrics']) for key in LEDGERS}
            while engine.state.version<a.rounds:
                started=time.perf_counter();row,clients=engine.step();r=engine.state.version
                row['round_wall_seconds']=time.perf_counter()-started
                for key in LEDGERS:
                    cumulative[key]+=row[key];row['cumulative_'+key]=cumulative[key]
                history['round_metrics'].append(row);history['client_metrics'].extend(clients)
                if r==1 or r%ev['eval_every']==0:
                    result=evaluate_engine(engine,ev['mc_eval'],ev['eval_chunk']);history['global_metrics'].append(result)
                    print('EVAL',json.dumps(result,allow_nan=False),flush=True)
                if r==200:
                    history['endpoint_metrics'].append(evaluate_engine(engine,ev['mc_final'],ev['eval_chunk']))
                print('ROUND',json.dumps(row,allow_nan=False),flush=True)
                retain=r in provenance['study_config']['probe_versions']
                if retain or r%provenance['study_config']['checkpoint_every']==0 or r==a.rounds:
                    save(run,engine,provenance,history,retain=retain)
            final=(history['endpoint_metrics'][-1] if history['endpoint_metrics'] and history['endpoint_metrics'][-1]['round']==engine.state.version
                   else evaluate_engine(engine,ev['mc_final'],ev['eval_chunk']))
            # Final requested endpoints are immutable separate MC-32 records.
            history['endpoint_metrics']=[e for e in history['endpoint_metrics'] if e['round']!=engine.state.version]+[final]
            save(run,engine,provenance,history,retain=True)
            atomic_json(run/'final_metrics.json',final)
            atomic_json(run/'checkpoint_inventory.json',[
                dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha_file(p)) for p in sorted((run/'checkpoints').glob('*.pt'))])
            atomic_json(run/'status.json',dict(status='COMPLETE',completed_rounds=engine.state.version,requested_rounds=a.rounds,
                         synthetic=a.synthetic,stop_reason='max_rounds',cumulative=cumulative))
            print('PASS: completed committed run',run,flush=True)
        except BaseException as exc:
            if a.resume and not authorized:
                raise  # a rejected resume attempt must not relabel an old result
            if engine is not None: engine.abort()
            # Do not checkpoint mid-round or label an in-memory version durable.
            durable=None
            if ckpt.is_file():
                try:
                    durable=torch.load(ckpt,map_location='cpu',weights_only=True)['engine']['state']['version']
                except Exception: pass
            atomic_json(run/'status.json',dict(status='FAILED',requested_rounds=a.rounds,last_durable_round=durable,
                         synthetic=a.synthetic,error=type(exc).__name__+': '+str(exc)))
            raise


def rows(path):
    path=Path(path)
    if not path.exists(): return []
    with path.open(newline='') as f: return list(csv.DictReader(f))


def verify(run, *, rounds=None,require_real=False):
    run=Path(run);cfg=read(run/'run_config.json');st=read(run/'status.json');layout=read(run/'layout.json');end=read(run/'final_metrics.json')
    require(cfg['schema']=='stage41_wireless_run_v1' and cfg['version']==__version__ and cfg['method'] in METHODS,'Wrong wireless method/schema')
    require(cfg['settings']==asdict(Settings(seed=cfg['settings']['seed'],sched_rounds=200)),'P01 learner changed')
    check_sources(run,cfg['source_sha256'])
    require(cfg['source_sha256']==source_hashes(),'Installed source differs; inspect archived source rather than claiming current validation')
    require(cfg['config_sha256']==digest(cfg['study_config']),'Config hash mismatch')
    require(st['status']=='COMPLETE' and st['completed_rounds']==st['requested_rounds'] and st['stop_reason']=='max_rounds','Incomplete run')
    r=int(st['completed_rounds']);require(rounds is None or r==rounds,'Wrong horizon')
    real=cfg['data_kind']=='cifar10';require(not require_real or real,'Synthetic run cannot establish CUDA/CIFAR evidence')
    require(st['synthetic']==(not real),'Status/data-kind mismatch')
    sizes=layout['client_sizes'];k=len(sizes);d=layout['gaussian_dimension'];bn=layout['bn_floats']
    require(d==D and bn==BN_FLOATS,'Wrong model dimension')
    require(digest(layout['parameters'])==cfg['layout_sha256'] and sum(x['size'] for x in layout['parameters'])==d,'Wrong coordinate layout')
    part=read(run/'partition.json');base=verify_base()
    if real:
        require(cfg['environment']['device_type']=='cuda' and k==100 and sum(sizes)==10000,'Wrong real roster/device')
        require(part['manifest']==read(FROZEN/'partition.json')['manifest'] and sizes==part['manifest']['client_sizes'],'Wrong real partition')
        require(cfg['partition_sha256']==base['partition_sha256']==part['partition_sha256'] and cfg['data_sha256']==part['subset_sha256']==base['data_sha256'] and cfg['test_sha256']==part['test_sha256']==base['test_sha256'],'Wrong image hashes')
    menu=Menu.build(d,bn,cfg['study_config']['menu_ratios']);plan=make_plan(menu,sizes,RadioConfig(**cfg['study_config']['radio']),efficiencies=cfg['study_config']['channel_trace']['spectral_efficiencies'][:len(sizes)])
    require(menu.identity==cfg['menu_sha256'] and plan.identity==cfg['radio_sha256'] and canonical(plan.to_dict())==canonical(cfg['radio']),'Radio/menu identity mismatch')
    setup=read(run/'communication.json');wire=(run/'setup_wire.json').read_bytes()
    require(len(wire)==setup['setup_down_bytes'] and sha_bytes(wire)==setup['setup_sha256'],'Setup wire mismatch')
    rr=rows(run/'metrics/round_metrics.csv');cc=rows(run/'metrics/client_metrics.csv')
    require([int(x['round']) for x in rr]==list(range(1,r+1)) and len(cc)==r*k,'Missing round/client history')
    by_round={j:[] for j in range(1,r+1)};seen_keys=set()
    for c in cc:
        j,cid=int(c['round']),int(c['client_id']);key=(j,cid)
        require(1<=j<=r and 0<=cid<k and key not in seen_keys,'Wrong client roster');seen_keys.add(key);by_round[j].append(c)
        ns=optimizer_steps([sizes[cid]]);m=int(c['selected_coordinates'])
        require(m in menu.counts and int(c['n'])==sizes[cid] and int(c['steps'])==ns and int(c['seen'])==2*(sizes[cid]-int(sizes[cid]%32==1)),'Wrong client work/count')
        require(int(c['adam_step_before'])==(j-1)*ns and int(c['adam_step_after'])==j*ns and int(c['mean_sgd_initial_momentum_entries'])==0,'Optimizer state changed')
        require(int(c['upload_bytes'])==upload_bytes(d,bn,m) and int(c['selection_core_bytes'])==upload_bytes(d,bn,m)-12-4*bn,'Wrong client bytes')
        require(int(c['score_report_bytes'])==(report_bytes(menu) if cfg['method'].startswith('JOINT') else 0) and int(c['grant_bytes'])==GRANT.size,'Wrong control sizes')
        beta=float(c['spectral_efficiency']);b=float(c['bandwidth_hz']);t=float(c['upload_seconds'])
        require(math.isclose(beta,plan.efficiencies[cid],rel_tol=1e-12) and b>0 and math.isclose(t,8*upload_bytes(d,bn,m)/(b*beta),rel_tol=1e-10) and t<=plan.window_seconds*(1+1e-9),'Invalid radio allocation')
        require(math.isclose(float(c['transmit_power_w']),plan.config['psd_w_hz']*b,rel_tol=1e-10) and float(c['transmit_power_w'])<=plan.config['power_cap_w']*(1+1e-12),'Power ledger/cap mismatch')
        require(math.isclose(float(c['upload_energy_j']),float(c['transmit_power_w'])*t,rel_tol=1e-10),'Energy ledger mismatch')
        require(all(math.isfinite(float(c[key])) for key in ('mean_ce','mean_kl','train_accuracy')), 'Nonfinite local training statistics')
        selector=cfg['method'].split('-')[1]
        grant=Grant(j-1,cid,m,b,menu.identity,cfg['layout_sha256']).encode()
        require(sha_bytes(grant)==c['grant_sha256'],'Grant wire hash mismatch')
        for metric in ('kl','dn2'):
            tails=json.loads(c['menu_tails_'+metric+'_json'])
            require(len(tails)==len(menu.counts) and tails[-1]==0 and all(math.isfinite(v) and v>=0 for v in tails) and all(x>=y for x,y in zip(tails,tails[1:])), 'Invalid local menu diagnostic table')
            require(math.isclose(tails[menu.counts.index(m)],float(c['omitted_'+metric]),rel_tol=1e-9,abs_tol=1e-9),'Selected tail mismatch')
        if cfg['method'].startswith('JOINT'):
            wire=encode_report(j-1,cid,selector,selector,menu,cfg['layout_sha256'],json.loads(c['menu_tails_'+selector.lower()+'_json']))
            require(sha_bytes(wire)==c['score_report_sha256'],'Report wire hash mismatch')
        else:
            require(not c['score_report_sha256'],'EQ baseline must not report score tails')
        if cfg['method'].startswith('EQ'):
            require(m==plan.equal_counts[cid] and math.isclose(b,plan.bandwidth/k,rel_tol=1e-12),'EQ baseline changed bandwidth/counts')
        for metric in ('kl','dn2'):
            total=float(c['total_'+metric]);kept=float(c['retained_'+metric]);omitted=float(c['omitted_'+metric])
            require(all(math.isfinite(v) and v>=0 for v in (total,kept,omitted)) and math.isclose(total,kept+omitted,rel_tol=1e-9,abs_tol=1e-9),'Invalid score ledger')
    cum={key:0 for key in LEDGERS}
    for row in rr:
        j=int(row['round']);cs=by_round[j];reject=int(row['rejected_coordinates'])
        counts=[int(c['selected_coordinates']) for c in cs]
        up=sum(upload_bytes(d,bn,m)-12-4*bn for m in counts)
        expected=dict(core_down_bytes=8*d,core_up_bytes=up,bn_down_bytes=4*bn,bn_up_bytes=4*bn*k,
                      selected_pair_bytes=8*sum(counts),selection_bitmap_bytes=sum((d+7)//8 for m in counts if m<d),
                      packet_header_bytes=8+12*k,score_report_up_bytes=sum(int(c['score_report_bytes']) for c in cs),
                      allocation_down_bytes=GRANT.size*k,commit_down_bytes=9+((d+7)//8 if reject else 0),score_request_down_bytes=0,csi_bytes=0)
        for key,val in expected.items(): require(int(row[key])==val,'Bad round ledger: '+key)
        core=8*d+up;arrays=core+4*bn*(k+1)
        down=8*d+4*bn+8+expected['allocation_down_bytes']+expected['commit_down_bytes']
        uplink=up+4*bn*k+12*k+expected['score_report_up_bytes']
        for key,val in dict(core_bytes=core,array_bytes=arrays,total_logical_down_bytes=down,total_logical_up_bytes=uplink,
                            total_logical_bytes=down+uplink,modeled_total_bytes=down+uplink,control_bytes=down+uplink-arrays).items():
            require(int(row[key])==val,'Wrong total '+key)
        require(0<=reject<=d and int(row['local_steps'])==optimizer_steps(sizes) and int(row['examples_seen'])==sum(int(c['seen']) for c in cs),'Wrong round work/rejections')
        require(math.isclose(sum(float(c['bandwidth_hz']) for c in cs),plan.bandwidth,rel_tol=1e-10),'Bandwidth sum mismatch')
        require(float(row['modeled_active_seconds'])<=plan.slot_seconds+1e-8 and math.isclose(float(row['modeled_slot_seconds']),plan.slot_seconds,rel_tol=1e-12),'Bad fixed-slot time')
        ctrl=plan.control_seconds([int(c['score_report_bytes']) for c in sorted(cs,key=lambda c:int(c['client_id']))],[GRANT.size]*k,expected['commit_down_bytes'])
        ul=max(float(c['upload_seconds']) for c in cs)
        active=plan.downlink_seconds+max(plan.prep_seconds)+ctrl+ul
        for key,value in dict(modeled_ul_seconds=ul,modeled_dl_seconds=plan.downlink_seconds,modeled_prep_seconds=max(plan.prep_seconds),modeled_control_seconds=ctrl,modeled_active_seconds=active,modeled_idle_seconds=max(0,plan.slot_seconds-active),control_reserve_seconds=plan.control_reserve_seconds,data_window_seconds=plan.window_seconds).items():
            require(math.isclose(float(row[key]),value,rel_tol=1e-10,abs_tol=1e-8),'Timing ledger mismatch: '+key)
        require(ctrl<=plan.control_reserve_seconds+1e-10,'Control exceeds reserve')
        require(max(counts)<=int(row['selection_union_coordinates'])<=min(d,sum(counts)),'Invalid selection union')
        require(all(math.isfinite(float(row[key])) for key in ('mean_ce','sigma_median','global_precision_min','global_precision_max','cavity_floor_fraction','raw_omission_energy','rejection_energy','local_omission_energy_sum')), 'Nonfinite round diagnostics')
        require(0<=float(row['cancellation_ratio'])<=1+1e-9,'Invalid omission bound')
        for key in LEDGERS:
            value=float(row[key]) if key.endswith('seconds') else int(row[key]);cum[key]+=value
            require(math.isclose(cum[key],float(row['cumulative_'+key]),rel_tol=1e-10,abs_tol=1e-8),'Cumulative ledger mismatch')
        for key in ('omitted_kl','omitted_dn2'):
            require(math.isclose(float(row[key]),sum(float(c[key]) for c in cs),rel_tol=1e-9,abs_tol=1e-9),'Wrong score sum')
        if cfg['method'].startswith('JOINT'):
            objective=float(row['allocation_objective']);lower=float(row['allocation_lower_bound'])
            require(lower<=objective+1e-7*max(1,objective) and objective<=float(row['allocation_equal_objective'])+1e-7*max(1,objective),'Invalid solver bound/equal fallback')
    require(all(math.isclose(cum[key],st['cumulative'][key],rel_tol=1e-10,abs_tol=1e-8) for key in LEDGERS),'Status cumulative mismatch')
    ev=cfg['study_config']['evaluation'];gg=rows(run/'metrics/global_metrics.csv')
    require([int(e['round']) for e in gg]==[0]+[j for j in range(1,r+1) if j==1 or j%ev['eval_every']==0],'Wrong evaluation history')
    keys=('mean_accuracy_pct','mean_nll','mean_ece_pct','predictive_accuracy_pct','predictive_nll','predictive_ece_pct')
    for e in gg+[end]:
        require(all(math.isfinite(float(e[key])) for key in keys),'Nonfinite evaluation')
    require(end['round']==r and end['mc_samples']==ev['mc_final'] and all(int(e['mc_samples'])==ev['mc_eval'] for e in gg),'Wrong MC count')
    diagnostic=dict(final_sigma_median=float(rr[-1]['sigma_median']),
                    mean_keep_fraction=sum(float(x['keep_fraction']) for x in rr)/len(rr),
                    rejected_coordinates_total=sum(int(x['rejected_coordinates']) for x in rr),
                    cavity_floor_fraction_max=max(float(x['cavity_floor_fraction']) for x in rr),
                    max_allocation_relative_gap=max((float(x['allocation_relative_gap']) for x in rr if x['allocation_relative_gap']),default=None),
                    solver_status_counts={s:sum(x['solver_status']==s for x in rr) for s in sorted({x['solver_status'] for x in rr})})
    return dict(status='PASS',diagnostics=diagnostic,method=cfg['method'],seed=cfg['settings']['seed'],rounds=r,synthetic=not real,
                final=end,cumulative=cum,setup_down_bytes=setup['setup_down_bytes'],
                total_including_setup_bytes=cum['total_logical_bytes']+setup['setup_down_bytes'])


def preflight(config=DEFAULT):
    verify_base();cfg=load_config(config)
    env=solver_environment();menu=Menu.build(D,BN_FLOATS,cfg['menu_ratios'])
    sizes=list(map(len,make_partition()));plan=make_plan(menu,sizes,RadioConfig(**cfg['radio']),efficiencies=cfg['channel_trace']['spectral_efficiencies'])
    result=dict(status='PASS',environment=env,cuda_available=torch.cuda.is_available(),
                menu=menu.to_dict(),menu_sha256=menu.identity,radio=plan.to_dict(),radio_sha256=plan.identity,
                report_bytes=report_bytes(menu),grant_bytes=GRANT.size,
                achieved_equal_mean_retention=float(np.mean(plan.equal_counts))/D,
                steps_per_round=optimizer_steps(sizes),examples_per_round=2*sum(n-int(n%32==1) for n in sizes),
                note='Read-only synthetic radio calibration; no dataset download, training, or files written')
    print(json.dumps(result,indent=2,allow_nan=False));return result


def common(q):
    q.add_argument('--config',type=Path,default=DEFAULT);q.add_argument('--data-root',type=Path,default=ROOT/'data')
    q.add_argument('--reference-json',type=Path);q.add_argument('--seed',type=int,default=0)
    q.add_argument('--method',choices=METHODS,default='EQ-KL');q.add_argument('--device',default='cuda')
    q.add_argument('--synthetic',action='store_true');q.add_argument('--deterministic',action='store_true');q.add_argument('--cpu-threads',type=int,default=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('preflight');q.add_argument('--config',type=Path,default=DEFAULT)
    q=sub.add_parser('train');common(q);q.add_argument('--run-dir',type=Path,required=True);q.add_argument('--rounds',type=int,default=20);q.add_argument('--resume',action='store_true');q.add_argument('--readiness-file',type=Path)
    q=sub.add_parser('verify');q.add_argument('--run-dir',type=Path,required=True);q.add_argument('--rounds',type=int);q.add_argument('--require-real',action='store_true')
    q=sub.add_parser('probe');common(q);q.add_argument('--output-dir',type=Path,required=True);q.add_argument('--from-run',type=Path);q.add_argument('--checkpoint',type=Path)
    a=p.parse_args()
    if a.command=='train': train(a)
    elif a.command=='preflight': preflight(a.config)
    elif a.command=='verify': print('PASS:',json.dumps(verify(a.run_dir,rounds=a.rounds,require_real=a.require_real),allow_nan=False))
    else:
        from .probe import run_probe
        run_probe(a)

if __name__=='__main__': main()
