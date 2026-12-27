"""Local scores only. Full score vectors never enter the allocation API."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import torch
from ..stage41.protocol import finite
from ..stage41_sparse.protocol import kl_scores

METRICS = ('KL', 'DN2')


@torch.no_grad()
def score_pair(snapshot, old_eta, old_lam, candidate_eta, candidate_lam):
    """Validate KL in BOTH variants, using actual fp32 sites promoted first."""
    for t in (old_eta, old_lam, candidate_eta, candidate_lam):
        if t.dtype != torch.float32 or t.shape != snapshot.mean.shape:
            raise ValueError('Scores require actual stored fp32 site coordinates')
    kl = kl_scores(snapshot, old_eta, old_lam, candidate_eta, candidate_lam)
    dh = candidate_eta.double() - old_eta.double()
    dl = candidate_lam.double() - old_lam.double()
    dn2 = dh.square() + .25 * dl.square()
    finite(kl, dn2)
    return {'KL': kl.detach().cpu(), 'DN2': dn2.detach().cpu()}


@dataclass
class LocalScores:
    values: dict[str, torch.Tensor]
    _ranks: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if set(self.values) != set(METRICS):
            raise ValueError('Both KL and canonical DN2 required')
        dims = {v.numel() for v in self.values.values()}
        if len(dims) != 1 or min(dims) < 1:
            raise ValueError('Invalid score dimensions')
        for v in self.values.values():
            if v.ndim != 1 or v.dtype != torch.float64 or v.device.type != 'cpu':
                raise ValueError('Local score cache must be CPU float64 vectors')
            finite(v)
            if (v < 0).any():
                raise ValueError('Negative score')

    @property
    def d(self):
        return self.values['KL'].numel()

    def rank(self, selector):
        if selector not in METRICS:
            raise ValueError('Unknown selector')
        if selector not in self._ranks:
            self._ranks[selector] = torch.argsort(self.values[selector], descending=True, stable=True)
        return self._ranks[selector]

    def indices(self, m, selector):
        if not isinstance(m, int) or not 1 <= m <= self.d:
            raise ValueError('Invalid integer count')
        if m == self.d:
            return torch.arange(self.d)
        return self.rank(selector)[:m].sort().values

    def tails(self, counts, selector, metric):
        """Crossed objective follows SELECTOR ranking, not metric ranking.

        Reverse cumulative sums avoid subtracting near-equal large totals.
        """
        if metric not in METRICS:
            raise ValueError('Unknown allocation metric')
        if any(not isinstance(m, int) or not 1 <= m <= self.d for m in counts):
            raise ValueError('Invalid menu counts')
        ordered = self.values[metric][self.rank(selector)].numpy()
        suffix = np.r_[np.cumsum(ordered[::-1], dtype=np.float64)[::-1], 0.]
        result = suffix[np.asarray(counts, dtype=np.int64)].copy()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite score tail')
        return result

    def mask_metrics(self, ids):
        mask = torch.ones(self.d, dtype=torch.bool)
        mask[ids] = False
        out = {}
        for metric, v in self.values.items():
            out.update({f'total_{metric.lower()}': float(v.sum()),
                        f'retained_{metric.lower()}': float(v[ids].sum()),
                        f'omitted_{metric.lower()}': float(v[mask].sum())})
        return out
