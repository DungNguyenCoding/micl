"""Natural-parameter utilities and synchronous PVI factor state.

The global approximation is a diagonal Gaussian q(theta) = N(mu, diag(1/tau)).
Each client owns an unnormalised diagonal-Gaussian likelihood factor t_k, represented
by natural parameters (eta1_k, eta2_k), where eta1 = tau * mu and eta2 = -tau/2.
The server stores factors centrally for this simulation and sends each client its
cavity q\t_k.  This is mathematically equivalent to sending q plus that client's
previous factor, while keeping the Flower payload at one Gaussian's size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from bayesfl.posterior.packing import ParameterLayout


def pack_pvifl(
    mean_arrays: Sequence[np.ndarray],
    precision_arrays: Sequence[np.ndarray],
) -> list[np.ndarray]:
    if len(mean_arrays) != len(precision_arrays):
        raise ValueError("PVIFL mean/precision array counts differ")
    out = [np.asarray(a, dtype=np.float32).copy() for a in mean_arrays]
    out += [np.asarray(a, dtype=np.float32).copy() for a in precision_arrays]
    return out


def unpack_pvifl(
    arrays: Sequence[np.ndarray], layout: ParameterLayout,
    *, precision_min: float = 1e-8, precision_max: float = 1e8,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(arrays) != 2 * layout.size:
        raise ValueError(
            f"Expected {2 * layout.size} PVIFL arrays, got {len(arrays)}"
        )
    means = [np.asarray(a) for a in arrays[:layout.size]]
    precisions = [np.asarray(a) for a in arrays[layout.size:]]
    layout.validate(means)
    layout.validate(precisions)
    for name, mean, precision in zip(layout.names, means, precisions):
        if mean.dtype != np.float32 or precision.dtype != np.float32:
            raise ValueError(f"PVIFL wire arrays must be float32 ({name})")
        if not np.isfinite(mean).all():
            raise ValueError(f"PVIFL mean is nonfinite ({name})")
        if not np.isfinite(precision).all() or np.any(precision <= 0):
            raise ValueError(f"PVIFL precision must be finite and positive ({name})")
        if np.any(precision < precision_min) or np.any(precision > precision_max):
            raise ValueError(f"PVIFL precision is outside configured bounds ({name})")
    return means, precisions


def initial_pvifl_state(
    model_arrays: Sequence[np.ndarray],
    *, prior_std: float,
    prior_mean_mode: str = "model_init",
) -> list[np.ndarray]:
    if not np.isfinite(prior_std) or prior_std <= 0:
        raise ValueError("PVIFL prior_std must be finite and positive")
    if prior_mean_mode == "model_init":
        means = [np.asarray(a, dtype=np.float32).copy() for a in model_arrays]
    elif prior_mean_mode == "zero":
        means = [np.zeros_like(a, dtype=np.float32) for a in model_arrays]
    else:
        raise ValueError("prior_mean_mode must be model_init or zero")
    precision = np.float32(1.0 / (float(prior_std) ** 2))
    precisions = [np.full_like(a, precision, dtype=np.float32) for a in means]
    return pack_pvifl(means, precisions)


def _flatten(arrays: Sequence[np.ndarray], layout: ParameterLayout) -> np.ndarray:
    layout.validate(arrays)
    return np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays])


def _unflatten(vector: np.ndarray, layout: ParameterLayout) -> list[np.ndarray]:
    vector = np.asarray(vector)
    expected = sum(int(np.prod(shape)) for shape in layout.shapes)
    if vector.ndim != 1 or vector.size != expected:
        raise ValueError("PVIFL flattened vector does not match parameter layout")
    result = []
    offset = 0
    for shape in layout.shapes:
        size = int(np.prod(shape))
        result.append(vector[offset:offset + size].reshape(shape).astype(np.float32))
        offset += size
    return result


@dataclass(frozen=True)
class PVIProposal:
    eta1_factors: np.ndarray
    eta2_factors: np.ndarray
    global_arrays: list[np.ndarray]
    min_global_precision: float
    max_global_precision: float


class SynchronousPVIState:
    """Server-side factor table for full-participation synchronous PVI.

    Damping follows the paper's power update:
        t_k(new) proportional to (q_k / q_global_old)**rho * t_k(old)
    hence eta_t_k(new) = eta_t_k(old) + rho * (eta_q_k - eta_q_global_old).
    Client factors need not be normalisable; the global and every cavity must be.
    """

    def __init__(
        self,
        *,
        layout: ParameterLayout,
        num_clients: int,
        prior_mean_arrays: Sequence[np.ndarray],
        prior_std: float,
        damping: float,
        precision_min: float = 1e-8,
        precision_max: float = 1e8,
        checkpoint_arrays: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        if num_clients < 1:
            raise ValueError("num_clients must be positive")
        if not 0.0 < float(damping) <= 1.0:
            raise ValueError("PVI damping must be in (0,1]")
        if not np.isfinite(prior_std) or prior_std <= 0:
            raise ValueError("PVI prior_std must be positive")
        self.layout = layout
        self.num_clients = int(num_clients)
        self.damping = float(damping)
        self.precision_min = float(precision_min)
        self.precision_max = float(precision_max)
        if not 0 < self.precision_min < self.precision_max:
            raise ValueError("Invalid PVIFL precision bounds")
        self.dimension = sum(int(np.prod(s)) for s in layout.shapes)
        prior_mean = _flatten(prior_mean_arrays, layout)
        prior_precision = 1.0 / (float(prior_std) ** 2)
        self.prior_eta1 = prior_mean * prior_precision
        self.prior_eta2 = np.full(self.dimension, -0.5 * prior_precision, dtype=np.float64)
        if checkpoint_arrays is None:
            self.eta1_factors = np.zeros((self.num_clients, self.dimension), dtype=np.float32)
            self.eta2_factors = np.zeros((self.num_clients, self.dimension), dtype=np.float32)
        else:
            self.eta1_factors = np.asarray(checkpoint_arrays["pvi_eta1_factors"], dtype=np.float32).copy()
            self.eta2_factors = np.asarray(checkpoint_arrays["pvi_eta2_factors"], dtype=np.float32).copy()
            expected = (self.num_clients, self.dimension)
            if self.eta1_factors.shape != expected or self.eta2_factors.shape != expected:
                raise ValueError(
                    f"PVIFL factor checkpoint shape must be {expected}, got "
                    f"{self.eta1_factors.shape}/{self.eta2_factors.shape}"
                )
            if not np.isfinite(self.eta1_factors).all() or not np.isfinite(self.eta2_factors).all():
                raise ValueError("PVIFL factor checkpoint contains nonfinite values")
        self._global_natural()

    def _global_natural(self, eta1_factors=None, eta2_factors=None):
        e1 = self.eta1_factors if eta1_factors is None else eta1_factors
        e2 = self.eta2_factors if eta2_factors is None else eta2_factors
        eta1 = self.prior_eta1 + np.sum(e1.astype(np.float64), axis=0)
        eta2 = self.prior_eta2 + np.sum(e2.astype(np.float64), axis=0)
        precision = -2.0 * eta2
        if not np.isfinite(eta1).all() or not np.isfinite(precision).all():
            raise FloatingPointError("PVIFL global natural parameters are nonfinite")
        if np.any(precision < self.precision_min) or np.any(precision > self.precision_max):
            pmin = float(np.min(precision))
            pmax = float(np.max(precision))
            raise FloatingPointError(
                "PVIFL global posterior is improper/out of bounds: "
                f"precision range [{pmin:.6g}, {pmax:.6g}]"
            )
        return eta1, eta2, precision

    def global_arrays(self, eta1_factors=None, eta2_factors=None) -> list[np.ndarray]:
        eta1, _, precision = self._global_natural(eta1_factors, eta2_factors)
        mean = eta1 / precision
        if not np.isfinite(mean).all():
            raise FloatingPointError("PVIFL global mean is nonfinite")
        return pack_pvifl(_unflatten(mean, self.layout), _unflatten(precision, self.layout))

    def cavity_arrays(self, client_id: int) -> list[np.ndarray]:
        cid = int(client_id)
        if not 0 <= cid < self.num_clients:
            raise IndexError(f"PVIFL client_id {cid} is out of range")
        eta1, eta2, _ = self._global_natural()
        cavity_eta1 = eta1 - self.eta1_factors[cid].astype(np.float64)
        cavity_eta2 = eta2 - self.eta2_factors[cid].astype(np.float64)
        cavity_precision = -2.0 * cavity_eta2
        if (
            not np.isfinite(cavity_precision).all()
            or np.any(cavity_precision < self.precision_min)
            or np.any(cavity_precision > self.precision_max)
        ):
            raise FloatingPointError(f"PVIFL cavity for client {cid} is improper/out of bounds")
        cavity_mean = cavity_eta1 / cavity_precision
        return pack_pvifl(
            _unflatten(cavity_mean, self.layout),
            _unflatten(cavity_precision, self.layout),
        )

    def propose_updates(self, client_posteriors: Mapping[int, Sequence[np.ndarray]]) -> PVIProposal:
        if set(map(int, client_posteriors)) != set(range(self.num_clients)):
            raise ValueError("Synchronous PVIFL requires exactly one update from every client")
        old_eta1, old_eta2, _ = self._global_natural()
        new_eta1_factors = self.eta1_factors.astype(np.float64).copy()
        new_eta2_factors = self.eta2_factors.astype(np.float64).copy()
        rho = self.damping
        for cid in range(self.num_clients):
            means, precisions = unpack_pvifl(
                client_posteriors[cid], self.layout,
                precision_min=self.precision_min,
                precision_max=self.precision_max,
            )
            local_mean = _flatten(means, self.layout)
            local_precision = _flatten(precisions, self.layout)
            local_eta1 = local_mean * local_precision
            local_eta2 = -0.5 * local_precision
            # Power-EP damping of the approximate likelihood factor.
            new_eta1_factors[cid] += rho * (local_eta1 - old_eta1)
            new_eta2_factors[cid] += rho * (local_eta2 - old_eta2)
        new_eta1_factors = new_eta1_factors.astype(np.float32)
        new_eta2_factors = new_eta2_factors.astype(np.float32)
        arrays = self.global_arrays(new_eta1_factors, new_eta2_factors)
        _, _, global_precision = self._global_natural(new_eta1_factors, new_eta2_factors)
        return PVIProposal(
            eta1_factors=new_eta1_factors,
            eta2_factors=new_eta2_factors,
            global_arrays=arrays,
            min_global_precision=float(np.min(global_precision)),
            max_global_precision=float(np.max(global_precision)),
        )

    def commit(self, proposal: PVIProposal) -> None:
        self.eta1_factors = proposal.eta1_factors.copy()
        self.eta2_factors = proposal.eta2_factors.copy()

    def checkpoint_arrays(self) -> dict[str, np.ndarray]:
        return {
            "pvi_eta1_factors": self.eta1_factors.copy(),
            "pvi_eta2_factors": self.eta2_factors.copy(),
        }

    def validate_global_matches(self, arrays: Sequence[np.ndarray], *, atol: float = 2e-5) -> None:
        expected = self.global_arrays()
        if len(arrays) != len(expected) or any(
            a.shape != b.shape or not np.allclose(a, b, rtol=2e-5, atol=atol)
            for a, b in zip(arrays, expected)
        ):
            raise ValueError("PVIFL factor checkpoint does not reconstruct the committed global posterior")
