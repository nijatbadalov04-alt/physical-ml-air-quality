"""Batch multivalid conformal prediction (Jung et al., 2023).

Reference implementation. Iteratively adjusts per-group conformal thresholds so the target
``1 - alpha`` coverage holds simultaneously (multivalidly) across an overlapping collection of
groups, not just marginally. Each round patches the group whose empirical coverage is furthest
from nominal; the procedure converges to a per-group threshold map that is approximately
multivalid. Groups here are the meteorology / episode-risk cells.
"""
from __future__ import annotations

import numpy as np


class BatchMVP:
    """Approximate batch-multivalid thresholds over a fixed collection of (overlapping) groups."""

    def __init__(self, alpha: float = 0.1, rounds: int = 300, tol: float = 0.005):
        self.alpha = alpha
        self.rounds = rounds
        self.tol = tol
        self.q = None

    def fit(self, cal_resid, cal_groups):
        s = np.abs(np.asarray(cal_resid, "float64"))
        G = np.asarray(cal_groups, dtype=bool)            # [n, k] group membership
        finite = np.isfinite(s)
        target = 1.0 - self.alpha
        k = G.shape[1]
        q = np.full(k, np.nanquantile(s[finite], target))
        for _ in range(self.rounds):
            qi = np.where(G, q[None, :], -np.inf).max(axis=1)
            covered = (s <= qi) & finite
            cov = np.array([covered[G[:, j] & finite].mean() if (G[:, j] & finite).any() else target
                            for j in range(k)])
            j = int(np.argmax(np.abs(cov - target)))
            if abs(cov[j] - target) < self.tol:
                break
            sj = s[G[:, j] & finite]
            if sj.size:
                q[j] = float(np.quantile(sj, target, method="higher"))
        self.q = q
        return self

    def intervals(self, test_pred, test_groups):
        G = np.asarray(test_groups, dtype=bool)
        qi = np.where(G, self.q[None, :], -np.inf).max(axis=1)
        test_pred = np.asarray(test_pred, "float64")
        return test_pred - qi, test_pred + qi
