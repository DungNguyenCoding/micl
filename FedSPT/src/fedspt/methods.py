"""Explicit method registry; no method-specific copy of the learner."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    display: str
    learner: str
    selector: str
    allocation: str
    reference: str | None = None


METHODS = {
    "fedspt": Method("FedSPT", "pvi", "fisher", "joint"),
    "eq_fisher": Method("EQ-Fisher", "pvi", "fisher", "equal"),
    "matched_euclidean": Method("Matched-Euclidean", "pvi", "euclidean", "matched", "fedspt"),
    "matched_random": Method("Matched-Random", "pvi", "random", "matched", "fedspt"),
    "full_equal": Method("Full-EQ", "pvi", "all", "full_equal"),
    "pvi_unconstrained": Method("Unconstrained-PVI", "pvi", "all", "unconstrained"),
    "sparse_fedavg": Method("Sparse-FedAvg", "fedavg", "magnitude", "equal"),
    "fixed_fisher": Method("Fixed-Fisher", "pvi", "fisher", "fixed"),
    "fixed_euclidean": Method("Fixed-Euclidean", "pvi", "euclidean", "fixed"),
    "fixed_random": Method("Fixed-Random", "pvi", "random", "fixed"),
    "eq_euclidean": Method("EQ-Euclidean", "pvi", "euclidean", "equal"),
    "joint_euclidean": Method("Joint-Euclidean", "pvi", "euclidean", "joint"),
    "eq_kl": Method("EQ-KL", "pvi", "kl", "equal"),
    "joint_kl": Method("Joint-KL", "pvi", "kl", "joint"),
}


def get_method(name):
    if name not in METHODS:
        raise ValueError(f"Unknown method {name!r}; choose from {sorted(METHODS)}")
    return METHODS[name]
