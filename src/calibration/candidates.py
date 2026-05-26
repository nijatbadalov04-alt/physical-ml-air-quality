"""The four bespoke episode-targeted conformal candidates (A-D) from the paper.

* A ``risk_weighted``     -- weighted split conformal; calibration residuals weighted by an
                            episode-risk proxy so the quantile reflects high-risk hours
                            (weighted/non-exchangeable conformal, Tibshirani et al., 2019).
* B ``tail_cqr``          -- conformalized quantile regression on the upper tail
                            (Romano, Patterson and Candes, 2019).
* C ``episode_crc``       -- episode-conditional conformal using episode identity on the
                            calibration split. This is an ORACLE on calibration and is NOT
                            test-time deployable; it is the only candidate that approaches the
                            proxy-purity ceiling.
* D ``weighted_multivalid`` -- a risk-weighted multivalid variant over episode-risk bins.

Only candidate C approaches 1 - alpha/pi, and only because it uses calibration-time episode
identity; the deployable candidates (A, B, D) stay below the ceiling, which is exactly the
point of the bound in ``theory.proof_assertions``.
"""
from __future__ import annotations

import numpy as np

from .gcc import _pinball_fit
from .split_cp import conformal_quantile


def _weighted_quantile(values, weights, level):
    """Weighted quantile of ``values`` at probability ``level`` (weights need not sum to 1)."""
    v = np.asarray(values, "float64")
    w = np.asarray(weights, "float64")
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[m], w[m]
    if v.size == 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= w.sum()
    return float(np.interp(level, cw, v))


def candidate_a_risk_weighted(cal_resid, cal_risk, test_pred, test_risk, alpha=0.1):
    """A: weighted split conformal with weights proportional to the episode-risk proxy."""
    q = _weighted_quantile(np.abs(cal_resid), np.asarray(cal_risk, "float64") + 1e-6, 1 - alpha)
    test_pred = np.asarray(test_pred, "float64")
    return test_pred - q, test_pred + q


def candidate_b_tail_cqr(cal_lo_resid, cal_hi_resid, test_qlo, test_qhi, alpha=0.1):
    """B: conformalize a quantile-regression band via the CQR score E = max(qlo - y, y - qhi)."""
    e = np.maximum(np.asarray(cal_lo_resid, "float64"), np.asarray(cal_hi_resid, "float64"))
    q = conformal_quantile(e, alpha)
    return np.asarray(test_qlo, "float64") - q, np.asarray(test_qhi, "float64") + q


def candidate_c_episode_crc(cal_resid, cal_is_episode, test_pred, test_is_high_risk, alpha=0.1):
    """C: episode-conditional quantile from calibration episode identity (oracle on calibration)."""
    cal_resid = np.abs(np.asarray(cal_resid, "float64"))
    is_ep = np.asarray(cal_is_episode, dtype=bool)
    q_ep = conformal_quantile(cal_resid[is_ep], alpha)
    q_ne = conformal_quantile(cal_resid[~is_ep], alpha)
    test_pred = np.asarray(test_pred, "float64")
    q = np.where(np.asarray(test_is_high_risk, dtype=bool), q_ep, q_ne)
    return test_pred - q, test_pred + q


def candidate_d_weighted_multivalid(cal_resid, cal_risk_bin, test_pred, test_risk_bin,
                                    cal_weight=None, alpha=0.1, n_bins=4):
    """D: per-risk-bin weighted quantiles (a risk-weighted multivalid variant)."""
    cal_resid = np.abs(np.asarray(cal_resid, "float64"))
    cal_bin = np.asarray(cal_risk_bin, "int64")
    w = np.ones_like(cal_resid) if cal_weight is None else np.asarray(cal_weight, "float64")
    qbin = {}
    for b in range(n_bins):
        m = cal_bin == b
        qbin[b] = (_weighted_quantile(cal_resid[m], w[m], 1 - alpha) if m.any()
                   else conformal_quantile(cal_resid, alpha))
    q = np.array([qbin.get(int(b), conformal_quantile(cal_resid, alpha)) for b in test_risk_bin])
    test_pred = np.asarray(test_pred, "float64")
    return test_pred - q, test_pred + q
