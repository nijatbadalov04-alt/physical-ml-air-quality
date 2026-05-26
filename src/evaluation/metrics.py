"""Forecast metrics: point, episode-tail, event detection, interval, and probabilistic.

* Point      -- MAE, RMSE, bias (NaN-masked pairwise, so partial-missing actuals are fine).
* Tail       -- top-decile MAE: mean |error| over hours whose observation is in the top decile.
* Event      -- probability of detection (POD), false-alarm ratio (FAR), and critical success
                index (CSI) on the episode performance diagram (Roebber, 2009).
* Interval   -- Winkler interval score (Gneiting and Raftery, 2007).
* Probabilistic -- Brier score for the episode-alert probability.
"""
from __future__ import annotations

import numpy as np


def _mask(y_true, y_pred):
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    m = np.isfinite(yt) & np.isfinite(yp)
    return yt[m], yp[m]


def mae(y_true, y_pred) -> float:
    yt, yp = _mask(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def rmse(y_true, y_pred) -> float:
    yt, yp = _mask(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def bias(y_true, y_pred) -> float:
    """Mean signed error (pred - true). Negative => under-prediction."""
    yt, yp = _mask(y_true, y_pred)
    return float(np.mean(yp - yt)) if yt.size else float("nan")


def top_decile_mae(y_true, y_pred, q: float = 0.9) -> float:
    """MAE restricted to hours whose observation is at/above the ``q``-quantile of ``y_true``."""
    yt, yp = _mask(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    thr = np.quantile(yt, q)
    sel = yt >= thr
    return float(np.mean(np.abs(yt[sel] - yp[sel]))) if sel.any() else float("nan")


def event_scores(y_true, y_pred, threshold: float) -> dict:
    """POD/FAR/CSI for predicting exceedance of ``threshold`` (the episode threshold)."""
    yt, yp = _mask(y_true, y_pred)
    obs = yt >= threshold
    fc = yp >= threshold
    hits = int(np.sum(fc & obs))
    misses = int(np.sum(~fc & obs))
    false_alarms = int(np.sum(fc & ~obs))
    pod = hits / (hits + misses) if (hits + misses) else float("nan")
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) else float("nan")
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) else float("nan")
    return {"pod": pod, "far": far, "csi": csi,
            "hits": hits, "misses": misses, "false_alarms": false_alarms}


def winkler_score(y_true, lo, hi, alpha: float = 0.1) -> float:
    """Mean Winkler interval score for ``(1 - alpha)`` intervals (Gneiting and Raftery, 2007)."""
    yt = np.asarray(y_true, "float64")
    lo = np.asarray(lo, "float64")
    hi = np.asarray(hi, "float64")
    m = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    yt, lo, hi = yt[m], lo[m], hi[m]
    width = hi - lo
    below = (2.0 / alpha) * (lo - yt) * (yt < lo)
    above = (2.0 / alpha) * (yt - hi) * (yt > hi)
    return float(np.mean(width + below + above)) if yt.size else float("nan")


def brier_score(prob, event) -> float:
    """Brier score between forecast probabilities and a binary outcome."""
    p = np.asarray(prob, "float64")
    e = np.asarray(event, "float64")
    m = np.isfinite(p) & np.isfinite(e)
    return float(np.mean((p[m] - e[m]) ** 2)) if m.any() else float("nan")
