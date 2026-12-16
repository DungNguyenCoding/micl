"""Stage 41 fixed subset/partition, with no implicit data downloads."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

PARTITION_SHA = 'a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904'
MEAN = (.4914, .4822, .4465)
STD = (.2470, .2435, .2616)


def make_partition(labels=None):
    labels = np.repeat(np.arange(10), 1000) if labels is None else np.asarray(labels)
    if not np.array_equal(labels, np.repeat(np.arange(10), 1000)):
        raise ValueError('Expected balanced subset in class order')
    rng = np.random.RandomState(0)
    clients = [[] for _ in range(100)]
    for c in range(10):
        ix = np.flatnonzero(labels == c)
        rng.shuffle(ix)
        cuts = (np.cumsum(rng.dirichlet(.1*np.ones(100))) * len(ix)).astype(int)[:-1]
        for dest, ids in zip(clients, np.split(ix, cuts)):
            dest.extend(ids.tolist())
    clients = [sorted(c) for c in clients]
    sha = hashlib.sha256(';'.join(','.join(map(str, c)) for c in clients).encode('ascii')).hexdigest()
    if sha != PARTITION_SHA or sorted(sum(clients, [])) != list(range(10000)) or not all(clients):
        raise ValueError('Reference partition mismatch')
    return clients


def optimizer_steps(sizes, epochs=2, batch=32):
    if any(n < 2 for n in sizes) or epochs < 1 or batch < 2:
        raise ValueError('BN-safe local batches require n>=2, batch>=2')
    return epochs * sum(n//batch + int(n % batch > 1) for n in sizes)


def make_manifest(labels):
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (50000,) or not np.array_equal(np.bincount(y), np.repeat(5000, 10)):
        raise ValueError('Unexpected CIFAR-10 labels')
    rng = np.random.RandomState(0)
    orig = np.concatenate([rng.choice(np.flatnonzero(y == c), 1000, replace=False) for c in range(10)])
    subset = y[orig]
    clients = make_partition(subset)
    sizes = list(map(len, clients))
    if optimizer_steps(sizes) != 704 or (min(sizes), np.median(sizes), max(sizes)) != (4,70,702):
        raise ValueError('Stage 41 local step count mismatch')
    return dict(clients=clients, clients_orig=[orig[c].tolist() for c in clients],
                subset_orig_index=orig.tolist(), subset_label=subset.tolist(), client_sizes=sizes)


def check_companion(manifest, path):
    if path is None:
        return False
    ref = json.loads(Path(path).read_text())
    for k, v in manifest.items():
        other = ref[k]
        if k in ('clients', 'clients_orig') and isinstance(other, dict):
            other = [other[str(i)] for i in range(100)]
        if v != other:
            raise ValueError(f'Independent companion mismatch: {k}')
    return True


def normalize(data, device):
    x = torch.as_tensor(np.ascontiguousarray(data), device=device).permute(0,3,1,2).float().div_(255.)
    mean = torch.tensor(MEAN, device=device).view(1,3,1,1)
    std = torch.tensor(STD, device=device).view(1,3,1,1)
    return ((x-mean)/std).contiguous()


@dataclass
class Dataset:
    x: torch.Tensor
    y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    parts: list[torch.Tensor]
    metadata: dict

    @property
    def sizes(self):
        return [int(p.numel()) for p in self.parts]


def load_cifar(root, device, reference_json=None):
    from torchvision.datasets import CIFAR10
    train = CIFAR10(root=str(root), train=True, download=False)
    test = CIFAR10(root=str(root), train=False, download=False)
    manifest = make_manifest(train.targets)
    verified = check_companion(manifest, reference_json)
    ids = manifest['subset_orig_index']
    # Include original image identity/data checksums in resume provenance.
    metadata = dict(partition_sha256=PARTITION_SHA, companion_verified=verified,
                    manifest=manifest, kind='cifar10', normalization={'mean':MEAN,'std':STD},
                    subset_sha256=hashlib.sha256(np.ascontiguousarray(train.data[ids]).tobytes()).hexdigest(),
                    test_sha256=hashlib.sha256(np.ascontiguousarray(test.data).tobytes()).hexdigest())
    return Dataset(normalize(train.data[ids],device), torch.tensor(manifest['subset_label'], device=device),
                   normalize(test.data,device), torch.tensor(test.targets,device=device),
                   [torch.tensor(c,device=device) for c in manifest['clients']],metadata)


def synthetic(device):
    # Explicit tiny test-only data, never marketed as CIFAR-10 training.
    g = torch.Generator().manual_seed(712)
    x = torch.randn((10,3,32,32), generator=g).to(device)
    y = torch.tensor([0,1,0,1,0,2,3,2,3,2],device=device)
    return Dataset(x,y,x.clone(),y.clone(),[torch.arange(5,device=device),torch.arange(5,10,device=device)],
                   {'kind':'synthetic_test_only','partition_sha256':'synthetic-2x5-v1','companion_verified':False})
