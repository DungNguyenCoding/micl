"""Flower NumPyClient implementation shared by all experiment modes."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import flwr as fl
import numpy as np
import torch

from bayesfl.config import ExperimentConfig
from bayesfl.data.datasets import load_client_loader
from bayesfl.models.factory import build_model
from bayesfl.posterior.diagnostics import bbb_posterior_summary, fola_posterior_summary, update_norms
from bayesfl.posterior.packing import (
    ParameterLayout,
    model_to_ndarrays,
    ndarrays_to_model,
    pack_fola,
    unpack_fola,
)
from bayesfl.posterior.sparse import compress_update, layout_manifest, snapshot_id
from bayesfl.posterior.pvifl import pack_pvifl, unpack_pvifl
from bayesfl.runtime_utils import release_cuda_memory, resolve_device, seed_everything
from bayesfl.training.bbb import train_bbb
from bayesfl.training.deterministic import train_fedavg
from bayesfl.training.fola import train_fola
from bayesfl.training.pvifl import train_pvifl


class BayesFLNumPyClient(fl.client.NumPyClient):
    def __init__(
        self,
        *,
        client_id: int,
        cfg: ExperimentConfig,
        partition_path: str | Path,
        average_client_size: float,
    ) -> None:
        self.client_id = int(client_id)
        self.cfg = cfg
        self.partition_path = str(partition_path)
        self.average_client_size = float(average_client_size)

    def get_properties(self, config):
        # Scalar identity handshake; no model parameters are transferred.
        return {"client_id": self.client_id}

    def get_parameters(self, config):
        model = build_model(self.cfg)
        arrays = model_to_ndarrays(model)
        if self.cfg.method == "fola":
            precisions = [np.full_like(a, self.cfg.fola.initial_precision, dtype=np.float32) for a in arrays]
            return pack_fola(arrays, precisions)
        if self.cfg.method == "pvifl":
            precisions = [np.full_like(a, 1.0 / (self.cfg.pvifl.prior_std ** 2), dtype=np.float32) for a in arrays]
            if self.cfg.pvifl.prior_mean_mode == "zero":
                arrays = [np.zeros_like(a, dtype=np.float32) for a in arrays]
            return pack_pvifl(arrays, precisions)
        return arrays

    def fit(self, parameters, config):
        server_round = int(config.get("server_round", 1))
        # Stable but client- and round-specific stochasticity.
        seed = self.cfg.runtime.seed + 1_000_003 * self.client_id + 10_007 * server_round
        seed_everything(seed)
        torch.set_num_threads(max(1, int(self.cfg.runtime.torch_num_threads)))
        device = resolve_device("auto")
        loader, client_size = load_client_loader(
            self.cfg,
            self.partition_path,
            self.client_id,
            shuffle_seed=seed,
        )
        model = build_model(self.cfg).to(device)
        layout = ParameterLayout.from_model(model)

        try:
            if self.cfg.method == "fedavg":
                ndarrays_to_model(model, parameters)
                metrics = train_fedavg(
                    model,
                    loader,
                    self.cfg,
                    server_round=server_round,
                    device=device,
                )
                updated = model_to_ndarrays(model)
                metrics.update(update_norms(updated, parameters))

            elif self.cfg.method == "bbb":
                layout.validate(parameters)
                ndarrays_to_model(model, parameters)
                metrics = train_bbb(
                    model,
                    loader,
                    self.cfg,
                    server_round=server_round,
                    device=device,
                    client_size=client_size,
                    average_client_size=self.average_client_size,
                    global_parameter_arrays=parameters,
                )
                updated = model_to_ndarrays(model)
                metrics.update(update_norms(updated, parameters))
                metrics.update(bbb_posterior_summary(model))

            elif self.cfg.method == "pvifl":
                if int(config.get("pvi_client_id", -1)) != self.client_id:
                    raise ValueError("PVIFL cavity was dispatched to the wrong logical client")
                if config.get("layout_id") != layout_manifest(layout, representation="mean_and_variational_precision")["layout_id"]:
                    raise ValueError("PVIFL cavity layout does not match the local model")
                if config.get("covariance_representation") != "precision":
                    raise ValueError("PVIFL requires precision-parameterized cavity messages")
                mode = self.cfg.pvifl.local_init
                if config.get("pvi_local_init", "cavity") != mode:
                    raise ValueError("PVIFL local initialization protocol mismatch")
                count = 2 * layout.size
                if len(parameters) != count * (2 if mode == "global" else 1):
                    raise ValueError("Unexpected PVIFL downlink array count")
                cavity_means, cavity_precisions = unpack_pvifl(
                    parameters[:count],
                    layout,
                    precision_min=self.cfg.pvifl.precision_min,
                    precision_max=self.cfg.pvifl.precision_max,
                )
                init_means = init_precisions = None
                if mode == "global":
                    global_arrays = parameters[count:]
                    if snapshot_id(global_arrays, layout, server_round,
                                   representation="mean_and_variational_precision") != config.get("base_snapshot_id"):
                        raise ValueError("PVIFL warm-start snapshot mismatch")
                    init_means, init_precisions = unpack_pvifl(
                        global_arrays, layout,
                        precision_min=self.cfg.pvifl.precision_min,
                        precision_max=self.cfg.pvifl.precision_max,
                    )
                updated, metrics = train_pvifl(
                    model,
                    loader,
                    self.cfg,
                    device=device,
                    cavity_mean_arrays=cavity_means,
                    cavity_precision_arrays=cavity_precisions,
                    client_size=client_size,
                    initial_mean_arrays=init_means,
                    initial_precision_arrays=init_precisions,
                    first_block=(server_round == 1),
                )
                local_means, _ = unpack_pvifl(
                    updated,
                    layout,
                    precision_min=self.cfg.pvifl.precision_min,
                    precision_max=self.cfg.pvifl.precision_max,
                )
                metrics.update(update_norms(local_means, cavity_means))

            elif self.cfg.method == "fola":
                broadcast = [np.asarray(a).copy() for a in parameters] if self.cfg.sparse_enabled else parameters
                global_means, global_precs = unpack_fola(broadcast, layout)
                ndarrays_to_model(model, global_means)
                local_precs, metrics = train_fola(
                    model,
                    loader,
                    self.cfg,
                    server_round=server_round,
                    device=device,
                    global_mean_arrays=global_means,
                    global_precision_arrays=global_precs,
                    client_size=client_size,
                    average_client_size=self.average_client_size,
                )
                local_means = model_to_ndarrays(model)
                updated = pack_fola(local_means, local_precs)
                if self.cfg.sparse_enabled:
                    updated, packet_metadata = compress_update(
                        broadcast, updated, layout, self.cfg,
                        round_id=server_round, client_id=self.client_id,
                        base_snapshot_id=str(config["base_snapshot_id"]),
                    )
                    metrics.update(packet_metadata)
                metrics.update(update_norms(local_means, global_means))
                metrics.update(
                    fola_posterior_summary(
                        local_means,
                        local_precs,
                        precision_min=self.cfg.fola.precision_min,
                    )
                )
            else:  # pragma: no cover
                raise ValueError(self.cfg.method)

            metrics = {
                **metrics,
                "client_id": int(self.client_id),
                "num_examples": float(client_size),
                "server_round": float(server_round),
            }
            return updated, client_size, metrics
        finally:
            del model
            release_cuda_memory()

    def evaluate(self, parameters, config):
        # Centralized server evaluation is used for consistent ECE/uncertainty metrics.
        return 0.0, 0, {}
