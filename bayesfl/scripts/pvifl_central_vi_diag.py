#!/usr/bin/env python3
"""Pooled-data diagnostic control: ordinary diagonal-Gaussian VI, no federation.

Each evaluation block traverses the same training multiset E times. The prior
is fixed for all blocks, while variational initialization is warm-started from
the preceding block. Like the federated trainer, the optimizer is reset each
block. Evaluation blocks are NOT communication rounds. No communication
ledger or client factor table is created.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from bayesfl.config import load_config
from bayesfl.data.datasets import (
    _cached_transformed_dataset, _dataset_args, prepare_partition, load_test_loader,
)
from bayesfl.data.partition import _hash_partitions, load_partition
from bayesfl.evaluation import CentralEvaluator
from bayesfl.logging_utils import (
    CsvRecorder, create_run_paths, save_environment, save_resolved_config, setup_logging,
)
from bayesfl.models.factory import initialize_model
from bayesfl.posterior.packing import ParameterLayout, model_to_ndarrays
from bayesfl.posterior.pvifl import initial_pvifl_state, unpack_pvifl
from bayesfl.runtime_utils import resolve_device, seed_everything
from bayesfl.training.pvifl import train_pvifl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--partition-sha256", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if (cfg.method != "pvifl" or cfg.pvifl.local_init != "global"
            or not cfg.pvifl.diagnostics or cfg.training.local_epochs != 5):
        raise ValueError("Expected the diagnostic pooled VI control config")
    if cfg.communication.max_communication_bytes is not None:
        raise ValueError("Pooled VI is not a federated communication experiment")
    torch.set_num_threads(max(1, int(cfg.runtime.torch_num_threads)))
    seed_everything(cfg.runtime.seed)
    partition_path, metadata = prepare_partition(cfg)
    parts = load_partition(partition_path)
    actual_hash = _hash_partitions(parts)
    if actual_hash != args.partition_sha256 or actual_hash != metadata["sha256"]:
        raise ValueError("Pooled control partition differs from the locked reference")
    if len(parts) != cfg.federation.num_clients or any(len(p) == 0 for p in parts):
        raise ValueError("Unexpected client partition roster")
    # Keep duplicates if the reference partition contains duplicates. The
    # likelihood must use exactly the same data multiset as the FL experiments.
    indices = np.concatenate(parts).astype(np.int64).tolist()
    data = Subset(_cached_transformed_dataset(*_dataset_args(cfg, train=True)), indices)
    if len(data) != int(metadata["total_samples_used"]):
        raise ValueError("Pooled likelihood sample count differs from reference")
    run_dir, log_path = create_run_paths(cfg)
    logger = setup_logging(log_path)
    logger.info("Run directory: %s", run_dir)
    logger.info("Pooled VI control: %d examples (%d unique), %d epochs/block, %d blocks",
                len(data), len(set(indices)), cfg.training.local_epochs, cfg.training.rounds)
    save_resolved_config(cfg, run_dir)
    save_environment(run_dir)
    shutil.copy2(args.config, run_dir / "source_config.yaml")
    (run_dir / "partition_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    (run_dir / "central_vi_protocol.json").write_text(json.dumps({
        "kind": "centralized_variational_inference_control",
        "communication_rounds": False,
        "prior_fixed": True,
        "optimizer_reset_per_block": True,
        "epochs_per_block": cfg.training.local_epochs,
        "batch_size": cfg.training.batch_size,
        "training_multiset_size": len(data),
        "training_unique_samples": len(set(indices)),
        "partition_sha256": actual_hash,
        "same_training_transforms": True,
        "communication_accounting": "not_applicable",
    }, indent=2))
    device = resolve_device("auto")
    model = initialize_model(cfg).to(device)
    layout = ParameterLayout.from_model(model)
    fixed_prior = initial_pvifl_state(model_to_ndarrays(model),
        prior_std=cfg.pvifl.prior_std, prior_mean_mode=cfg.pvifl.prior_mean_mode)
    kw = dict(precision_min=cfg.pvifl.precision_min, precision_max=cfg.pvifl.precision_max)
    prior_means, prior_precisions = unpack_pvifl(fixed_prior, layout, **kw)
    current = [a.copy() for a in fixed_prior]
    evaluator = CentralEvaluator(cfg, load_test_loader(cfg), run_dir, logger=logger, state=None)
    recorder = CsvRecorder(run_dir / "metrics" / "round_train_metrics.csv")
    evaluator.evaluate(0, current)
    total_steps = 0
    for block in range(1, cfg.training.rounds + 1):
        # Separate train and eval RNG streams, without relying on the RNG state
        # left by central evaluation. Identical initial model and fixed prior.
        seed = cfg.runtime.seed + 10_007 * block
        seed_everything(seed)
        loader = DataLoader(data, batch_size=cfg.training.batch_size, shuffle=True,
            num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=False,
            generator=torch.Generator().manual_seed(seed))
        means, precisions = unpack_pvifl(current, layout, **kw)
        current, metrics = train_pvifl(model, loader, cfg, device=device,
            cavity_mean_arrays=prior_means, cavity_precision_arrays=prior_precisions,
            initial_mean_arrays=means, initial_precision_arrays=precisions,
            client_size=len(data), first_block=(block == 1))
        total_steps += int(metrics["local_steps"])
        recorder.append({"round": block, **metrics,
            "evaluation_block": block,
            "cumulative_data_passes": block * cfg.training.local_epochs,
            "cumulative_local_training_steps": total_steps,
            "cumulative_local_examples_seen": block * cfg.training.local_epochs * len(data)})
        evaluator.evaluate(block, current)
        logger.info("Central VI block %d complete: data_passes=%d", block, block * cfg.training.local_epochs)
    # CentralEvaluator saves scheduled checkpoints; always retain the final
    # global variational state even when the block limit is not a multiple of 10.
    np.savez_compressed(run_dir / "checkpoints" / "central_vi_final.npz",
                        **{f"array_{i:04d}": a for i, a in enumerate(current)})
    logger.info("Central VI finished successfully: %s", run_dir)


if __name__ == "__main__":
    main()
