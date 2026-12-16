"""Same CIFAR subset, deterministic min-two repair only for alpha=.01."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from bayesfl.stage41.data import make_partition, load_cifar, optimizer_steps

ALPHA01_SHA = 'a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904'
ALPHA001_SHA = 'd1ac8d3fb681a9694c52ce8a929db551d4034b93b93c61ba76bb8fb8f71d7f73'
ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT/'reports/benchmarks/stage41_dense_v1'


def partition(alpha):
    if alpha not in (.1, .01):
        raise ValueError('Only the two predeclared alpha values are supported')
    rng = np.random.RandomState(0)
    parts = [[] for _ in range(100)]
    for c in range(10):
        ix = np.arange(c*1000, (c+1)*1000)
        rng.shuffle(ix)
        cuts = (np.cumsum(rng.dirichlet(alpha*np.ones(100)))*len(ix)).astype(int)[:-1]
        for dest, ids in zip(parts, np.split(ix, cuts)):
            dest.extend(ids.tolist())
    raw = [sorted(p) for p in parts]
    raw_sizes = list(map(len, raw))
    repair_rng = np.random.RandomState(12345)
    moves = []
    for k, p in enumerate(parts):
        while len(p) < 2:
            donor = max(range(100), key=lambda j:len(parts[j]))
            if len(parts[donor]) <= 2:
                raise RuntimeError('No eligible donor')
            i = parts[donor].pop(int(repair_rng.randint(len(parts[donor]))))
            p.append(i)
            moves.append({'from':donor,'to':k,'subset_index':i})
    parts = [sorted(p) for p in parts]
    sizes = list(map(len, parts))
    digest = hashlib.sha256(';'.join(','.join(map(str,p)) for p in parts).encode('ascii')).hexdigest()
    expected = ALPHA01_SHA if alpha == .1 else ALPHA001_SHA
    if sorted(sum(parts,[])) != list(range(10000)) or min(sizes)<2 or digest!=expected:
        raise RuntimeError('Partition mismatch')
    if alpha==.1 and (parts!=make_partition() or moves):
        raise RuntimeError('Frozen partition modified')
    return parts, dict(alpha=alpha, partition_seed=0, subset_seed=0, repair_seed=12345,
                       raw_sizes=raw_sizes, raw_empty=sum(n==0 for n in raw_sizes),
                       raw_singleton=sum(n==1 for n in raw_sizes), repair_moves=moves,
                       repair_policy='ascending receiver; largest donor (first ID tie); random index; min 2',
                       raw_partition_sha256=hashlib.sha256(';'.join(','.join(map(str,p)) for p in raw).encode('ascii')).hexdigest(),
                       partition_sha256=digest, client_sizes=sizes,
                       mean_classes=float(np.mean([len(set(i//1000 for i in p)) for p in parts])),
                       expected_steps_per_round=optimizer_steps(sizes,2,32),
                       expected_seen_per_round=2*sum(n-int(n%32==1) for n in sizes))


def load(root,device,alpha):
    base=load_cifar(root,device)
    ref=json.loads((FROZEN/'partition.json').read_text())
    # Exact image IDs, labels, bytes and frozen alpha=.1 allocation must agree.
    for k in ('manifest','partition_sha256','subset_sha256','test_sha256'):
        if base.metadata[k]!=ref[k]:
            raise RuntimeError('CIFAR data/partition differs from frozen P01: '+k)
    parts, design=partition(alpha)
    m=dict(base.metadata['manifest'])
    orig=m['subset_orig_index']
    m.update(clients=parts,client_sizes=design['client_sizes'],clients_orig=[[orig[i] for i in p] for p in parts])
    metadata=dict(base.metadata,manifest=m,partition_sha256=design['partition_sha256'],inspection_design=design)
    return replace(base,parts=[torch.tensor(p,dtype=torch.long,device=device) for p in parts],metadata=metadata)
