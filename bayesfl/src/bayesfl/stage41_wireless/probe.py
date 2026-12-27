"""Same-state branch audit: fit each client once, then compare six branches."""
from __future__ import annotations
from pathlib import Path
import copy
import json
import time
import torch
from ..stage41.runner import atomic_json, persist_csv, evaluate_engine, rng_save, rng_restore
from .runner import construct, read, require, load_committed, source_hashes, snapshot_sources, sha_file
from .train import WirelessEngine, METHODS


def compare_prepared(base, prepared, initial_state, *, evaluate=True, samples=32, chunk=2000):
    """Branches never call fit_client. A full accepted state is cloned per branch."""
    rows=[];clients=[];layers=[];allocations={};evaluations={}
    model=base.model;data=base.data
    specs=[(m,None) for m in METHODS]+[('JOINT-KL_counts_DN2','JOINT-KL'),('JOINT-DN2_counts_KL','JOINT-DN2')]
    for label,parent in specs:
        method=label if parent is None else parent
        engine=WirelessEngine(model,data,base.settings,base.menu,base.plan,method,base.solver)
        engine.restore(initial_state)
        engine.pending=prepared
        selector=method.split('-')[1] if parent is None else ('DN2' if parent=='JOINT-KL' else 'KL')
        row,cc=engine.finish(selector=selector,fixed_allocation=None if parent is None else allocations[parent])
        if parent is None: allocations[label]=engine.last_allocation
        row['branch']=label
        if evaluate:
            ev=evaluate_engine(engine,samples,chunk);row.update(ev);evaluations[label]=ev
        overlaps=[];jaccards=[];spearmans=[]
        for cid,c in enumerate(prepared.candidates):
            m=engine.last_allocation.counts[cid]
            kl=c.scores.indices(m,'KL');dn=c.scores.indices(m,'DN2')
            kl_mask=torch.zeros(base.state.d,dtype=torch.bool);kl_mask[kl]=True
            overlap=int(kl_mask[dn].sum());union=2*m-overlap
            overlaps.append(overlap/m);jaccards.append(overlap/union)
            # Rank correlation for deterministic stable ranks (ties broken by ID).
            rank_a=torch.empty(base.state.d,dtype=torch.float64);rank_b=rank_a.clone()
            rank_a[c.scores.rank('KL')]=torch.arange(base.state.d,dtype=torch.float64)
            rank_b[c.scores.rank('DN2')]=torch.arange(base.state.d,dtype=torch.float64)
            spearman=1.-6*float((rank_a-rank_b).square().sum())/(base.state.d*(base.state.d**2-1)) if base.state.d>1 else 1.
            spearmans.append(spearman)
            mask=torch.zeros(base.state.d,dtype=torch.bool);mask[c.scores.indices(m,selector)]=True
            offset=0
            for layer in base.model.layout():
                n=layer['size'];layers.append(dict(branch=label,client_id=cid,layer=layer['name'],size=n,selected=int(mask[offset:offset+n].sum())))
                offset+=n
            cc[cid].update(branch=label,fixed_count_kl_dn2_overlap=overlap/m,fixed_count_jaccard=overlap/union,stable_rank_spearman=spearman)
        row.update(mean_fixed_count_kl_dn2_overlap=sum(overlaps)/len(overlaps),
                   mean_fixed_count_jaccard=sum(jaccards)/len(jaccards),mean_stable_rank_spearman=sum(spearmans)/len(spearmans))
        rows.append(row);clients.extend(cc)
    by={r['branch']:r for r in rows}
    for metric in ('KL','DN2'):
        joint=by['JOINT-'+metric];eq=by['EQ-'+metric];key='omitted_'+metric.lower()
        require(joint[key]<=eq[key]+1e-8*max(1,eq[key]),'Same-state joint objective worse than EQ')
        if metric=='KL': crossed=by['JOINT-KL_counts_DN2']
        else: crossed=by['JOINT-DN2_counts_KL']
        require(joint[key]<=crossed[key]+1e-8*max(1,crossed[key]),'Top-m own-metric optimality failed')
    return {'probe_metrics':rows,'probe_client_metrics':clients,'probe_layer_metrics':layers}


def run_probe(a):
    output=Path(a.output_dir).resolve()
    require(not output.exists(),'Probe output exists; choose a fresh directory')
    require(a.checkpoint is None or a.from_run is not None,'--checkpoint requires --from-run')
    cfg=None;source=None
    if a.from_run:
        cfg_saved=read(a.from_run/'run_config.json')
        a.method=cfg_saved['method'];a.seed=cfg_saved['settings']['seed']
        a.synthetic=cfg_saved['data_kind']=='synthetic_test_only'
        a.deterministic=cfg_saved['deterministic'];a.cpu_threads=cfg_saved['cpu_threads']
        cfg=cfg_saved['study_config']
    engine,provenance=construct(a,cfg)
    if a.from_run:
        ckpt=a.checkpoint or a.from_run/'checkpoints/latest.pt'
        load_committed(a.from_run,engine,provenance,ckpt)
        source=dict(run=str(a.from_run.resolve()),checkpoint=str(ckpt.resolve()),checkpoint_sha256=sha_file(ckpt))
    output.mkdir(parents=True);(output/'metrics').mkdir()
    snapshot_sources(output)
    saved_rng=rng_save(engine.state.bn.device);version=engine.state.version
    initial=engine.state_dict()  # freeze committed state BEFORE prepare
    atomic_json(output/'probe_config.json',dict(schema='stage41_wireless_probe_v1',provenance=provenance,source_checkpoint=source,
                    snapshot_version=version,evaluated=True,mc_samples=32,local_fits_expected=len(engine.data.parts),
                    description='4 primary branches + 2 crossed-count diagnostics; identical cached proposals'))
    try:
        prepared=engine.prepare()
        history=compare_prepared(engine,prepared,initial,evaluate=True)
        persist_csv(output,history)
        # A compact, reproducible proposal fingerprint; proposals remain local.
        import hashlib
        h=hashlib.sha256()
        for c in prepared.candidates:
            for t in (c.reply.first,c.reply.second,c.reply.bn): h.update(t.numpy().tobytes())
        atomic_json(output/'status.json',dict(status='COMPLETE',synthetic=a.synthetic,snapshot_version=version,
                    local_fit_calls=len(prepared.candidates),branches=len(history['probe_metrics']),
                    candidate_sha256=h.hexdigest(),source_checkpoint=source))
        print('PASS: same-state probe',output,flush=True)
    except BaseException as exc:
        atomic_json(output/'status.json',dict(status='FAILED',error=type(exc).__name__+': '+str(exc)))
        raise
    finally:
        engine.pending=None
        rng_restore(saved_rng,engine.state.bn.device)
