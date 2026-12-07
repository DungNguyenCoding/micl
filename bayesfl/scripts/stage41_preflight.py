#!/usr/bin/env python3
"""Read-only Stage 41 data preflight. No training or downloads.
No arguments: check client assignments in subset-index space.
--cifar-root: also reconstruct the 10,000 original CIFAR-10 training indices.
--reference-json: strictly compare that mapping to the companion file.
--write-manifest: create (never overwrite) a reconstructed companion-format JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

EXPECTED_SHA = "a22b167a36d9f6332893d76abc39f3e48bd357a15d14dce1dfcaacfc1e130904"

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def make_clients(labels):
    rng = np.random.RandomState(0)  # separate RNG from subset selection
    clients = [[] for _ in range(100)]
    for c in range(10):
        ix = np.flatnonzero(labels == c)
        rng.shuffle(ix)
        cuts = (np.cumsum(rng.dirichlet(0.1 * np.ones(100))) * len(ix)).astype(int)[:-1]
        for dest, ids in zip(clients, np.split(ix, cuts)):
            dest.extend(ids.tolist())
    require(all(clients), "Unexpected empty client; no repair was needed for this fixed reference.")
    return [sorted(c) for c in clients]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar-root", type=Path, help="torchvision root containing cifar-10-batches-py/")
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--write-manifest", type=Path)
    a = parser.parse_args()
    if not a.cifar_root and (a.reference_json or a.write_manifest):
        parser.error("--reference-json and --write-manifest require --cifar-root")
    labels = np.repeat(np.arange(10), 1000)
    clients = make_clients(labels)
    digest = hashlib.sha256(";".join(",".join(map(str, c)) for c in clients).encode("ascii")).hexdigest()
    sizes = np.array(list(map(len, clients)))
    nclass = [np.unique(labels[c]).size for c in clients]
    steps = int(2 * np.sum(sizes // 32 + (sizes % 32 > 1)))
    require(digest == EXPECTED_SHA, f"Subset-index hash mismatch: {digest}")
    require(np.array_equal(np.sort(np.concatenate(clients)), np.arange(10000)), "Coverage mismatch")
    require((sizes.min(), np.median(sizes), sizes.max(), sum(nclass), steps) == (4, 70, 702, 406, 704),
            "Partition summary or optimizer-step count mismatch")
    print(f"PASS: subset-index SHA-256 = {digest}")
    print("100 clients; size min/median/max 4/70/702; 4.06 classes/client; 704 minibatch steps/round")
    if not a.cifar_root:
        print("Original image indices NOT checked. Use --cifar-root and the original --reference-json to verify both index spaces.")
        return
    from torchvision.datasets import CIFAR10
    y = np.asarray(CIFAR10(root=str(a.cifar_root), train=True, download=False).targets)
    require(y.shape == (50000,) and np.array_equal(np.bincount(y), np.repeat(5000, 10)), "Unexpected CIFAR train labels")
    rng = np.random.RandomState(0)
    orig = np.concatenate([rng.choice(np.flatnonzero(y == c), 1000, replace=False) for c in range(10)])
    require(np.array_equal(y[orig], labels) and np.unique(orig).size == 10000, "Invalid balanced subset")
    result = dict(clients=clients, clients_orig=[orig[ids].tolist() for ids in clients],
                  subset_orig_index=orig.tolist(), subset_label=labels.tolist(), client_sizes=sizes.tolist())
    print("Reconstructed 10,000 distinct original training indices in class order.")
    if a.reference_json:
        ref = json.loads(a.reference_json.read_text(encoding="utf-8"))
        for k, v in result.items():
            other = ref[k]
            if k in ("clients", "clients_orig") and isinstance(other, dict):
                other = [other[str(i)] for i in range(100)]
            require(other == v, f"Reference mismatch in {k}")
        print("PASS: all five index/label/size fields match the companion JSON.")
    else:
        print("Original mapping reconstructed from the algorithm, NOT independently checked against the companion.")
    if a.write_manifest:
        a.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        with a.write_manifest.open("x", encoding="utf-8") as f:
            json.dump(result, f, separators=(",", ":"))
            f.write("\n")
        print("Wrote:", a.write_manifest)

if __name__ == "__main__":
    main()
