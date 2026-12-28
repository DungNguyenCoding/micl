#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _bootstrap import ROOT, argv_with_root

import argparse,json,shutil
from fedspt.config import load_config
from fedspt.datasets.registry import DATASETS
from fedspt.models.registry import build_model
from fedspt.utils.provenance import environment,source_manifest
from fedspt.wireless.radio import Payload,channel_trace,maximum_count
p=argparse.ArgumentParser(description="Read-only config/environment/model/radio inspection; never downloads data")
p.add_argument("--root",type=Path,required=True);p.add_argument("--config",type=Path,required=True)
p.add_argument("--data-root",default="data");p.add_argument("--data-check",action="store_true");p.add_argument("--device",default="cpu")
if __name__=="__main__":
    a=p.parse_args(argv_with_root());cfg=load_config(a.config)
    import torch
    if a.device.startswith("cuda") and not torch.cuda.is_available():raise SystemExit("CUDA requested but unavailable")
    model=build_model(cfg,DATASETS[cfg['dataset']['name']],0)
    d=len(model.flat_mean());side=len(model.flat_bn());k=cfg['dataset']['clients']
    payload=Payload(d,2,side,cfg['wireless']['payload_mode'])
    gamma,dist,gain=channel_trace(cfg,k,1);w=cfg['wireless']
    counts=[maximum_count(payload,w['bandwidth_hz']/k,g,w['upload_seconds']) for g in gamma]
    # Site fp64 pairs + Adam fp32 pairs + ages int32 + seen bool.
    state_bytes=k*d*(16+8+4+1)+d*16+side*4
    result={'status':'PASS','environment':environment(),'cuda_available':torch.cuda.is_available(),
            'dataset':cfg['dataset']['name'],'synthetic':cfg['dataset']['synthetic'],'model':cfg['model']['name'],
            'gaussian_coordinates':d,'side_floats':side,'clients':k,'learning_profile':cfg['learning']['profile'],
            'source_sha256':source_manifest()['sha256'],'first_round_equal_mean_retention':sum(counts)/(k*d),
            'first_round_equal_active_clients':sum(c>0 for c in counts),'estimated_state_bytes':state_bytes,
            'free_disk_bytes':shutil.disk_usage(a.root).free,
            'note':'Memory estimate excludes cached proposals and library overhead. Radio parameters are unvalidated example settings.'}
    if a.data_check:
        from fedspt.datasets.loader import load_data
        data=load_data(cfg,a.root/a.data_root if not Path(a.data_root).is_absolute() else a.data_root);result['partition_sha256']=data.metadata['partition_sha256']
    print(json.dumps(result,indent=2))
