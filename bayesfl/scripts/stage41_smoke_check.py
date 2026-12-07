#!/usr/bin/env python3
"""Read-only verification and compact export of the two real-data R2 smoke runs."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import zipfile
from datetime import datetime
from bayesfl.stage41.data import PARTITION_SHA, optimizer_steps
from bayesfl.stage41.model import D, BN_FLOATS


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(run, method):
    conf=load_json(run/'run_config.json');status=load_json(run/'status.json')
    s=conf['settings'];pvi=method=='pvi_vi'
    need(status['status']=='COMPLETE' and status['completed_rounds']==2 and not status['synthetic'], 'Expected completed real-data R2 run')
    need(conf['data_kind']=='cifar10' and conf['partition_sha256']==PARTITION_SHA,'Wrong reference dataset')
    need(s['method']==method and s['transport']=='multicast' and s['seed']==0 and s['epochs']==2 and s['batch_size']==32,'Wrong smoke settings')
    need((s['mu_lr'],s['rho_lr'],s['beta'],s['prior_sigma'],s['sigma0'],s['damping'],s['sched_rounds'],s['lr_min_frac'])==(.08,.001,.1,.05,.01,.03,500,.01),'Non-reference smoke hyperparameters')
    layout=load_json(run/'layout.json');sizes=layout['client_sizes']
    need(layout['gaussian_dimension']==D and layout['bn_floats']==BN_FLOATS and len(sizes)==100 and sum(sizes)==10000 and optimizer_steps(sizes)==704,'Wrong layout/roster')
    rr=rows(run/'metrics/round_metrics.csv');cc=rows(run/'metrics/client_metrics.csv')
    need([int(r['round']) for r in rr]==[1,2] and len(cc)==200,'Incomplete round/client metrics')
    roster={(int(r['round']),int(r['client_id'])):r for r in cc}
    need(set(roster)=={(i,k) for i in (1,2) for k in range(100)},'Invalid client roster')
    core=101*4*D*(2 if pvi else 1);array=core+101*4*BN_FLOATS
    for i,r in enumerate(rr,1):
        need(int(r['local_steps'])==704 and int(r['downlink_messages'])==1 and int(r['uplink_messages'])==100,'Incorrect steps/transport roster')
        need(int(r['core_bytes'])==core and int(r['array_bytes'])==array and int(r['cumulative_core_bytes'])==i*core,'Incorrect actual-array ledger')
        for k,n in enumerate(sizes):
            c=roster[i,k];steps=optimizer_steps([n])
            need(int(c['steps'])==steps and int(c['n'])==n,'Local step/size mismatch')
            need(int(c['mean_sgd_initial_momentum_entries'])==0,'SGD momentum did not reset')
            need(int(c['adam_step_before'])==((i-1)*steps if pvi else 0) and int(c['adam_step_after'])==(i*steps if pvi else 0),'Adam history mismatch')
        if pvi:
            need(0<float(r['global_precision_min'])<=float(r['global_precision_max']) and 0<float(r['sigma_median'])<=s['prior_sigma'],'Improper Gaussian')
            need(0<=float(r['reject_fraction'])<=1,'Invalid safeguard ratio')
    need(status['cumulative']['core_bytes']==2*core and status['cumulative']['array_bytes']==2*array,'Final ledger mismatch')
    final=load_json(run/'final_metrics.json')
    need(final['round']==2 and final['mc_samples']==(32 if pvi else 0),'Wrong final evaluation')
    need(all(math.isfinite(float(final[k])) for k in ('mean_accuracy_pct','predictive_accuracy_pct','predictive_nll')),'Nonfinite evaluation')
    need((run/'checkpoints/latest.pt').is_file(),'Missing resumable checkpoint')
    print('PASS',method,'R2, 200 client fits, 704 steps/round, core bytes/round',core,flush=True)
    return conf,final,rr


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    pc,pf,pr=check(root/'pvi','pvi_vi');fc,ff,fr=check(root/'fedavg','fedavg')
    for k in ('partition_sha256','data_sha256','test_sha256','companion_verified','source_sha256'):
        need(pc[k]==fc[k],f'Unmatched provenance: {k}')
    need(int(pr[0]['core_bytes'])==2*int(fr[0]['core_bytes']),'Not exact 2x core payload')
    print('PASS matched partition/image bytes/source and exact 2x core payload')
    print('PVI R2 MC-32:',pf['predictive_accuracy_pct'],'%; sigma median:',pr[-1]['sigma_median'])
    print('FedAvg R2:',ff['predictive_accuracy_pct'],'%')
    print('These are smoke diagnostics, NOT an equal-budget or convergence comparison.')
    dest=root.parent/('Stage41_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(root.rglob('*')):
            if file.is_file() and file.suffix in ('.json','.csv','.log') and 'checkpoints' not in file.parts:
                z.write(file,str(file.relative_to(root)))
    print('UPLOAD:',dest)

if __name__=='__main__':main()
