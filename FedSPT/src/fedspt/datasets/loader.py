"""CPU-resident data; only the active minibatch is copied to the GPU."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import torch
from .registry import DATASETS, raw_dataset
from .partition import subset_indices, partition, partition_hash


@dataclass
class DataBundle:
    x: torch.Tensor
    y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    parts: list[torch.Tensor]
    metadata: dict

    @property
    def sizes(self):
        return [p.numel() for p in self.parts]


def normalize(raw, meta):
    a = torch.as_tensor(np.array(raw, copy=True))
    if a.ndim == 3:
        a = a.unsqueeze(1)
    else:
        a = a.permute(0,3,1,2)
    a = a.float().div_(255)
    mean = torch.tensor(meta["mean"]).view(1,-1,1,1)
    std = torch.tensor(meta["std"]).view(1,-1,1,1)
    return ((a-mean)/std).contiguous()


def load_data(config, root):
    cfg = config["dataset"]
    meta = dict(DATASETS[cfg["name"]])
    n, nt, classes = cfg["train_size"], cfg["test_size"], meta["classes"]
    if cfg["synthetic"]:
        g = torch.Generator().manual_seed(712 + cfg["subset_seed"])
        shape = (meta["channels"], meta["height"], meta["width"])
        x = torch.randn((n, *shape), generator=g)
        y = torch.arange(n) % classes
        tx = torch.randn((nt, *shape), generator=g)
        ty = torch.arange(nt) % classes
        ids = np.arange(n)
        raw_sha = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    else:
        train = raw_dataset(cfg["name"], root, True, False)
        test = raw_dataset(cfg["name"], root, False, False)
        labels = np.asarray(train.targets)
        ids = subset_indices(labels, n, cfg["subset_seed"], classes)
        test_ids = np.arange(len(test.targets)) if nt == len(test.targets) else subset_indices(np.asarray(test.targets), nt, cfg["subset_seed"], classes)
        raw = np.asarray(train.data)[ids]
        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        x, y = normalize(raw, meta), torch.tensor(labels[ids], dtype=torch.long)
        tx = normalize(np.asarray(test.data)[test_ids], meta)
        ty = torch.tensor(np.asarray(test.targets)[test_ids], dtype=torch.long)
    parts = partition(y.numpy(), cfg)
    metadata = dict(meta, dataset=cfg["name"], synthetic=cfg["synthetic"], subset_orig_index=ids.tolist(),
                    partition=parts, partition_sha256=partition_hash(parts), train_data_sha256=raw_sha,
                    train_labels_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(),
                    test_data_sha256=hashlib.sha256(tx.numpy().tobytes()+ty.numpy().tobytes()).hexdigest(),
                    client_sizes=list(map(len, parts)), train_size=n, test_size=nt)
    return DataBundle(x,y,tx,ty,[torch.tensor(p, dtype=torch.long) for p in parts],metadata)
