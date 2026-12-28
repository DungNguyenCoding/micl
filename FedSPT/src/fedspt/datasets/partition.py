"""Class-balanced subset selection and reproducible shared partitions."""
import hashlib
import numpy as np

LEGACY_SHA = "a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904"


def subset_indices(labels, size, seed, classes):
    labels = np.asarray(labels)
    if size > len(labels):
        raise ValueError("Requested subset is larger than the dataset")
    rng = np.random.RandomState(seed)
    out = []
    for c in range(classes):
        n = size//classes + int(c < size % classes)
        available = np.flatnonzero(labels == c)
        if n > len(available):
            raise ValueError(f"Class {c} cannot provide {n} examples")
        out.extend(rng.choice(available, n, replace=False).tolist())
    return np.array(out, dtype=np.int64)


def partition_hash(parts):
    return hashlib.sha256(';'.join(','.join(map(str, c)) for c in parts).encode('ascii')).hexdigest()


def partition(labels, cfg):
    labels = np.asarray(labels)
    k, minimum = cfg["clients"], cfg["min_client_samples"]
    rng = np.random.RandomState(cfg["partition_seed"])
    if cfg["partition"] == "iid":
        parts = [sorted(a.tolist()) for a in np.array_split(rng.permutation(len(labels)), k)]
    else:
        parts = None
        # Each retry is deterministic and recorded through the final partition.
        for attempt in range(1000):
            trial = [[] for _ in range(k)]
            for c in np.unique(labels):
                ix = np.flatnonzero(labels == c)
                rng.shuffle(ix)
                cuts = (np.cumsum(rng.dirichlet(cfg["alpha"]*np.ones(k)))*len(ix)).astype(int)[:-1]
                for dest, ids in zip(trial, np.split(ix, cuts)):
                    dest.extend(ids.tolist())
            if min(map(len, trial)) >= minimum:
                parts = [sorted(a) for a in trial]
                break
            if cfg["partition"] == "legacy_cifar10":
                raise ValueError("Legacy partition unexpectedly invalid")
        if parts is None:
            raise ValueError("Dirichlet rejection sampling exhausted: increase alpha/sample count or reduce clients")
    if sorted(sum(parts, [])) != list(range(len(labels))) or min(map(len, parts)) < minimum:
        raise ValueError("Partition must be disjoint, exhaustive and have adequate client data")
    if cfg["partition"] == "legacy_cifar10" and partition_hash(parts) != LEGACY_SHA:
        raise ValueError("P01 partition hash mismatch")
    return parts


def optimizer_steps(sizes, epochs, batch):
    return epochs * sum(n//batch + int(n % batch > 1) for n in sizes)
