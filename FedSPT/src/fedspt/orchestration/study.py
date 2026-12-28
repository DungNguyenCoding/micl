"""Readable study matrices and frozen repository-relative run manifests."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml
from ..config import load_config,merge,validate
from ..methods import get_method
from ..utils.io import validate_name,digest


def run_path(study,case,method,seed):
    return f"outputs/{study}/{case}/{method}/seed_{seed:03d}"


def load_study(path,study):
    validate_name(study,True)
    path=Path(path).resolve();spec=yaml.safe_load(path.read_text())
    allowed={"schema","description","base_config","seeds","methods","cases"}
    if not isinstance(spec,dict) or set(spec)-allowed or spec.get("schema")!="fedspt_study_v1":
        raise ValueError("Invalid study configuration")
    cfg=load_config(path.parent/spec["base_config"])
    cases=spec.get("cases",[{"name":"baseline","overrides":{}}])
    seeds=spec["seeds"];methods=spec["methods"]
    if not seeds or len(set(seeds))!=len(seeds) or any(not isinstance(s,int) or s<0 for s in seeds):
        raise ValueError("Unique nonnegative seeds required")
    if not methods or len(set(methods))!=len(methods):
        raise ValueError("Unique methods required")
    if len({c["name"] for c in cases})!=len(cases):
        raise ValueError("Duplicate study case")
    jobs=[]
    for case in cases:
        if set(case)-{"name","overrides"}: raise ValueError("Unknown case setting")
        name=validate_name(case["name"])
        current=merge(cfg,case.get("overrides",{}));validate(current)
        if current["dataset"]["synthetic"] and not study.startswith("debug_"):
            raise ValueError("Synthetic studies must use debug_ prefix")
        for seed in seeds:
            for method in methods:
                m=get_method(method)
                if m.reference and m.reference not in methods:
                    raise ValueError(f"{method} requires {m.reference} in the same study")
                jid=f"{name}__{method}__s{seed:03d}"
                reference=run_path(study,name,m.reference,seed) if m.reference else None
                jobs.append({"id":jid,"case":name,"method":method,"seed":seed,"config":copy.deepcopy(current),
                             "output":run_path(study,name,method,seed),
                             "log":f"logs/{study}/{name}/{method}/seed_{seed:03d}.log",
                             "dependencies":[f"{name}__{m.reference}__s{seed:03d}"] if m.reference else [],
                             "reference":reference})
    return {"schema":"fedspt_study_manifest_v1","study":study,"description":spec.get("description",""),
            "jobs":jobs,"configuration_sha256":digest(spec)}


def register_individual_run(root,study,case,method,seed,cfg,resume=False,reference=None):
    """Make individually launched runs discoverable by the same analysis tools.

    Queue-owned manifests remain immutable. Independent studies can add runs;
    only a resume with identical numerical settings may extend a run horizon.
    """
    from ..config import numerical_identity
    from ..utils.io import exclusive_lock,atomic_json,read_json
    validate_name(study,True);validate_name(case);get_method(method)
    root=Path(root).resolve();folder=root/'outputs'/study
    folder.mkdir(parents=True,exist_ok=True)
    jid=f'{case}__{method}__s{seed:03d}'
    output=run_path(study,case,method,seed)
    job={'id':jid,'case':case,'method':method,'seed':seed,'config':copy.deepcopy(cfg),
         'output':output,'log':f'logs/{study}/{case}/{method}/seed_{seed:03d}.log',
         'dependencies':[],'reference':reference}
    with exclusive_lock(folder/'manifest.lock'):
        path=folder/'study_manifest.json'
        manifest=read_json(path) if path.exists() else {
            'schema':'fedspt_study_manifest_v1','study':study,'kind':'individual_runs',
            'description':'Individually launched runs; numerical settings frozen per run.', 'jobs':[]}
        found=next((j for j in manifest['jobs'] if j['id']==jid),None)
        if manifest.get('kind')!='individual_runs':
            # Called by a queue child. It must not change its controller's plan.
            if found is None or found['config']!=cfg or found.get('reference')!=reference:
                raise ValueError('Run differs from the frozen queue manifest')
            return
        if found is not None:
            if found==job: return
            equal=numerical_identity(found['config'],method,seed)==numerical_identity(cfg,method,seed)
            if not resume or not equal or found.get('reference')!=reference or cfg['training']['rounds']<found['config']['training']['rounds']:
                raise ValueError('Existing individual run differs; use a new study/case for a new experiment')
            manifest['jobs'][manifest['jobs'].index(found)]=job
        else:
            manifest['jobs'].append(job)
        manifest['configuration_sha256']=digest(manifest['jobs'])
        atomic_json(path,manifest)
