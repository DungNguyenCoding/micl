#!/usr/bin/env python3
"""Verify/summarize/export an explicitly named wireless study. No training."""
from __future__ import annotations
import argparse
import csv
import json
import math
import statistics
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from bayesfl.stage41_wireless.runner import verify,read,rows,sha_file,source_hashes
from bayesfl.stage41_wireless.reports import digest
from bayesfl.stage41_wireless.train import METHODS
from bayesfl.stage41.runner import atomic_json,write_csv


def study_path(study):
    if not study or Path(study).name!=study or study in ('.','..'):
        raise ValueError('Study ID must be one path component')
    return ROOT/'outputs/stage41'/study


def inspect_study(study):
    root=study_path(study);manifest=read(root/'study_manifest.json')
    results=[];statuses=[];probes=[]
    for job in manifest['jobs']:
        run=ROOT/job['output']
        if job['kind']=='probe':
            st=read(run/'status.json') if (run/'status.json').exists() else {'status':'MISSING'}
            if st.get('status')=='COMPLETE':
                cfg=read(run/'probe_config.json')
                rr=rows(run/'metrics/probe_metrics.csv')
                if len(rr)!=6 or st.get('local_fit_calls')!=len(cfg['provenance']['radio']['efficiencies']):
                    raise RuntimeError('Probe branch/fit count mismatch')
                if cfg['provenance']['source_sha256']!=source_hashes(): raise RuntimeError('Probe source mismatch')
                probes.append(dict(path=str(run),status=st,config=cfg))
            statuses.append(dict(job=job['name'],kind='probe',status=st.get('status'),output=str(run)))
            continue
        st=read(run/'status.json') if (run/'status.json').exists() else {'status':'MISSING'}
        status=st.get('status')
        if status=='COMPLETE':
            try:
                result=verify(run,rounds=job['rounds'])
                result['run_path']=str(run)
                results.append(result)
                status='VERIFIED_COMPLETE'
            except Exception as exc:
                status='VERIFICATION_FAILED: '+str(exc)
        statuses.append(dict(job=job['name'],kind='training',status=status,output=str(run)))
    return manifest,results,statuses,probes


def summarize(study,export=False,plots=False):
    manifest,results,statuses,probes=inspect_study(study)
    dest=ROOT/'reports/stage41'/study;dest.mkdir(parents=True,exist_ok=True)
    atomic_json(dest/'verification.json',dict(study=study,statuses=statuses,verified=results,probe_count=len(probes)))
    table=[]
    for x in results:
        table.append(dict(method=x['method'],seed=x['seed'],rounds=x['rounds'],synthetic=x['synthetic'],
                          **x['final'],**x['cumulative'],total_including_setup_bytes=x['total_including_setup_bytes'],run_path=x['run_path']))
    write_csv(dest/'endpoints.csv',table)
    comparisons=[]
    pairs=[('JOINT-KL','EQ-KL'),('JOINT-DN2','EQ-DN2'),('EQ-KL','EQ-DN2'),('JOINT-KL','JOINT-DN2')]
    # Require matching horizons, sources, config, data and seed before pairing.
    for a,b in pairs:
        aa={x['seed']:x for x in results if x['method']==a};bb={x['seed']:x for x in results if x['method']==b}
        for seed in sorted(aa.keys()&bb.keys()):
            x,y=aa[seed],bb[seed];cx=read(Path(x['run_path'])/'run_config.json');cy=read(Path(y['run_path'])/'run_config.json')
            if x['rounds']!=y['rounds'] or any(cx[key]!=cy[key] for key in ('source_sha256','config_sha256','partition_sha256','data_sha256','radio_sha256')):
                continue
            comparisons.append(dict(comparison=a+' minus '+b,seed=seed,rounds=x['rounds'],
                accuracy_gain_pp=x['final']['predictive_accuracy_pct']-y['final']['predictive_accuracy_pct'],
                nll_difference=x['final']['predictive_nll']-y['final']['predictive_nll'],
                total_bytes_difference=x['total_including_setup_bytes']-y['total_including_setup_bytes']))
    write_csv(dest/'paired_differences.csv',comparisons)
    lines=['# Wireless PVI study review','',f'Study: `{study}`. Stage: `{manifest["stage"]}`.',
           '', 'Synthetic runs are implementation tests, not CIFAR-10 evidence. MC-32 endpoints are separate from MC-8 histories.',
           '', '| Job | State |','|---|---|']
    lines += [f'| {s["job"]} | {s["status"]} |' for s in statuses]
    lines += ['', '| Method | Seed | Rounds | MC-32 accuracy (%) | NLL | Total with setup (GB) |', '|---|---:|---:|---:|---:|---:|']
    for x in results:
        lines.append(f'| {x["method"]} | {x["seed"]} | {x["rounds"]} | {x["final"]["predictive_accuracy_pct"]:.4f} | {x["final"]["predictive_nll"]:.6f} | {x["total_including_setup_bytes"]/1e9:.6f} |')
    for label in sorted({c['comparison'] for c in comparisons}):
        vals=[c['accuracy_gain_pp'] for c in comparisons if c['comparison']==label]
        sd=statistics.stdev(vals) if len(vals)>1 else None
        lines += ['',f'{label}: paired accuracy mean {statistics.mean(vals):+.4f} pp; '+(f'sample SD {sd:.4f} pp' if sd is not None else 'one pair; no sample SD')+f' (n={len(vals)}).']
    lines += ['', '## Interpretation limits','',
              'Fixed resources and fixed slots do not mean equal transmitted bytes. No method is assumed to win. '
              'A bounded MILP incumbent is not a certified unrestricted-count optimum. '
              'The unchanged P01 learner is not the manuscript one-step natural-gradient algorithm. '
              'Completed runs share one data partition; no independent-partition claim is made.',
              '', 'Large checkpoints remain local; see each run\'s checkpoint_inventory.json for exact paths and hashes.']
    (dest/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    if plots and results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plotroot=ROOT/'plots/stage41'/study;plotroot.mkdir(parents=True,exist_ok=True)
        for axis,label in [('round','Round'),('bytes','Cumulative total logical bytes (GB)'),('time','Modeled fixed-slot time (s)')]:
            fig,ax=plt.subplots(figsize=(8,5))
            for x in results:
                run=Path(x['run_path']);rr={int(r['round']):r for r in rows(run/'metrics/round_metrics.csv')}
                gg=rows(run/'metrics/global_metrics.csv');setup=read(run/'communication.json')
                xx=[]
                for g in gg:
                    r=int(g['round'])
                    xx.append(r if axis=='round' else ((float(rr[r]['cumulative_total_logical_bytes']) if r else 0)+setup['setup_down_bytes'])/1e9 if axis=='bytes' else (float(rr[r]['cumulative_modeled_slot_seconds']) if r else 0)+setup['setup_modeled_seconds'])
                ax.plot(xx,[float(g['predictive_accuracy_pct']) for g in gg],label=f'{x["method"]} s{x["seed"]}')
            ax.set_xlabel(label);ax.set_ylabel('MC-8 predictive accuracy (%)');ax.legend();fig.tight_layout()
            fig.savefig(plotroot/f'accuracy_vs_{axis}.png',dpi=160);plt.close(fig)
    if export:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        bundle=dest/f'{study}_review_{stamp}.zip'
        with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
            for p in dest.glob('*'):
                if p.is_file() and p.suffix in ('.json','.csv','.md'): z.write(p,'reports/'+p.name)
            z.write(study_path(study)/'study_manifest.json','study_manifest.json')
            for job in manifest['jobs']:
                run=ROOT/job['output']
                if not run.exists(): continue
                for p in run.rglob('*'):
                    rel=p.relative_to(run)
                    if not p.is_file() or 'checkpoints' in rel.parts or p.suffix in ('.pt','.pth','.ckpt') or p.name=='run.lock': continue
                    if p.suffix in ('.json','.csv','.py','.md','.txt'): z.write(p,'runs/'+job['name']+'/'+rel.as_posix())
            logroot=ROOT/'logs/stage41'/study
            if logroot.exists():
                for p in logroot.rglob('*'):
                    if p.is_file() and p.suffix in ('.log','.json','.exitcode','.pid'): z.write(p,'logs/'+p.relative_to(logroot).as_posix())
            plotroot=ROOT/'plots/stage41'/study
            if plotroot.exists():
                for p in plotroot.glob('*.png'): z.write(p,'plots/'+p.name)
        print('UPLOAD ONE COMBINED ZIP:',bundle)
    print('SUMMARY:',dest/'SUMMARY.md')
    return statuses


def approve(pilot_study,smoke_study,note):
    """Explicit post-review action; never called automatically by queues."""
    if not note.strip(): raise ValueError('An explicit user review note is required')
    _,pilot,statuses,_=inspect_study(pilot_study)
    _,smoke,smoke_status,probes=inspect_study(smoke_study)
    if len(pilot)!=4 or {x['method'] for x in pilot}!=set(METHODS) or any(x['synthetic'] or x['rounds']!=20 for x in pilot):
        raise RuntimeError('All four real R20 pilots must verify before main approval')
    if not any(not x['synthetic'] and x['rounds']==2 for x in smoke) or not any(not p['status']['synthetic'] for p in probes):
        raise RuntimeError('Real two-round restart smoke and real same-state probe required')
    cfgs=[read(Path(x['run_path'])/'run_config.json') for x in pilot+smoke]
    if len({c['config_sha256'] for c in cfgs})!=1 or any(c['source_sha256']!=source_hashes() for c in cfgs):
        raise RuntimeError('Gate evidence uses different configs/sources')
    for p in probes:
        if p['config']['provenance']['config_sha256']!=cfgs[0]['config_sha256']: raise RuntimeError('Probe config mismatch')
    # Restart completion is logged by the queue, not inferred from two rounds.
    smoke_root=ROOT/'logs/stage41'/smoke_study
    restart=read(smoke_root/'restart_smoke.restart.json')
    if restart.get('separate_process_resume') is not True or restart.get('status')!='PASS':
        raise RuntimeError('Missing separate-process restart record')
    evidence=dict(pilot=pilot,smoke=smoke,probes=[p['status'] for p in probes],restart=restart)
    gate=dict(schema='stage41_wireless_readiness_v1',approved_by_user=True,approval_note=note,
              source_sha256=source_hashes(),config_sha256=cfgs[0]['config_sha256'],pilot_methods=list(METHODS),
              real_restart_smoke=True,real_same_state_probe=True,evidence=evidence,evidence_sha256=digest(evidence))
    dest=ROOT/'reports/stage41'/pilot_study/'MAIN_APPROVED.json'
    if dest.exists(): raise FileExistsError('Approval exists; do not silently overwrite review evidence')
    dest.parent.mkdir(parents=True,exist_ok=True);atomic_json(dest,gate);print('READINESS:',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('summarize');q.add_argument('--study',required=True);q.add_argument('--export',action='store_true');q.add_argument('--plots',action='store_true')
    q=sub.add_parser('approve-main');q.add_argument('--pilot-study',required=True);q.add_argument('--smoke-study',required=True);q.add_argument('--approval-note',required=True)
    a=p.parse_args()
    if a.command=='summarize': summarize(a.study,a.export,a.plots)
    else: approve(a.pilot_study,a.smoke_study,a.approval_note)

if __name__=='__main__': main()
