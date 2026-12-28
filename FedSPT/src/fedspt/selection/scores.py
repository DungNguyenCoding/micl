"""Scores on UNDAMPED fp32-serialized increments, promoted to float64.

Fisher = Delta.T I(q_global) Delta, not empirical likelihood Fisher and not KL.
Canonical block is (h, -lambda/2). See proposal equations (5), (11), (32).
"""
import numpy as np


def as64(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def all_scores(mean, precision, dh, dl):
    mu, lam, a, b = map(as64, (mean, precision, dh, dl))
    if not (mu.shape == lam.shape == a.shape == b.shape) or mu.ndim != 1:
        raise ValueError("Mismatched Gaussian coordinate arrays")
    if not all(np.isfinite(x).all() for x in (mu,lam,a,b)) or np.any(lam <= 0):
        raise FloatingPointError("Invalid Gaussian scoring input")
    centered = a-mu*b
    fisher = centered**2/lam + .5*(b/lam)**2
    dn2 = a*a+.25*b*b
    new_lam = lam+b
    if np.any(new_lam <= 0):
        raise FloatingPointError("Serialized local posterior has nonpositive precision")
    v = b/lam
    # For tiny v the leading v-log1p(v) needs a stable series.
    small = np.abs(v) < 1e-4
    variance_term = v-np.log1p(v)
    vs = v[small]
    variance_term[small] = vs**2*(.5+vs*(-1/3+vs*(.25-vs/5)))
    kl = .5*(variance_term+centered**2/new_lam)
    if not all(np.isfinite(x).all() for x in (fisher,dn2,kl)):
        raise FloatingPointError("Nonfinite importance score")
    return {"fisher": np.maximum(fisher,0), "euclidean": np.maximum(dn2,0), "kl": np.maximum(kl,0)}


def rank(scores):
    scores = as64(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Scores must be a finite nonnegative vector")
    return np.argsort(-scores, kind="stable")


def select(order, count):
    if not isinstance(count, (int,np.integer)) or not 0 <= count <= len(order):
        raise ValueError("Invalid transmitted count")
    return np.sort(np.asarray(order[:count], dtype=np.int64))


def fisher_energy(mean, precision, dh, dl):
    mu, lam, a, b = map(as64, (mean,precision,dh,dl))
    return float(np.sum((a-mu*b)**2/lam+.5*(b/lam)**2))
