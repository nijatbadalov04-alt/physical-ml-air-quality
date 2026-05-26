"""Conditional-guarantee conformal prediction (Gibbs, Cherian and Candes, 2025).

Reference implementation of the off-the-shelf conditional method: instead of a single global
quantile, fit a linear model of the conformity score on a finite feature basis ``Phi(x)`` by
pinball (quantile) regression. This yields intervals with coverage guaranteed conditional on
every function in the linear span of ``Phi`` -- so passing the meteorology / episode-risk proxy
as the basis targets tail-conditional coverage. The exact experimental configuration is in
``scripts/04_run_calibration.py``.
"""
from __future__ import annotations

import numpy as np


def _pinball_fit(Phi, s, alpha, iters=800, lr=0.05):
    """Gradient descent on the pinball loss at level ``1 - alpha`` for ``s ~ Phi @ theta``."""
    n = Phi.shape[0]
    tau = 1.0 - alpha
    scale = np.std(Phi, axis=0)
    scale[scale == 0] = 1.0
    Z = Phi / scale
    theta = np.zeros(Z.shape[1])
    for _ in range(iters):
        resid = s - Z @ theta
        grad = -Z.T @ np.where(resid > 0, tau, tau - 1.0) / n
        theta -= lr * grad
    return theta / scale


class GCCConditional:
    """Conditional conformal via quantile regression of ``|residual|`` on a feature basis."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.theta = None

    def fit(self, cal_resid, cal_basis):
        s = np.abs(np.asarray(cal_resid, "float64"))
        Phi = np.column_stack([np.ones(len(s)), np.asarray(cal_basis, "float64")])
        m = np.isfinite(s) & np.all(np.isfinite(Phi), axis=1)
        self.theta = _pinball_fit(Phi[m], s[m], self.alpha)
        return self

    def quantile(self, basis) -> np.ndarray:
        Phi = np.column_stack([np.ones(len(basis)), np.asarray(basis, "float64")])
        return np.maximum(Phi @ self.theta, 0.0)

    def intervals(self, test_pred, basis):
        q = self.quantile(basis)
        test_pred = np.asarray(test_pred, "float64")
        return test_pred - q, test_pred + q
