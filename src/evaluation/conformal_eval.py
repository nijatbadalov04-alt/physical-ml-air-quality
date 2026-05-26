"""Evaluation of prediction intervals: coverage, episode coverage, width, false reassurance.

The operationally meaningful quantity is *episode* coverage -- coverage restricted to hours whose
observation exceeds the episode threshold -- not marginal coverage. ``false_reassurance_rate``
counts the dangerous failure mode: the interval's upper bound lies below the truth during an
episode, i.e. the forecast says "safe" when it is not.
"""
from __future__ import annotations

import numpy as np

from .metrics import winkler_score  # re-exported for convenience


def _finite(y, lo, hi):
    y = np.asarray(y, "float64"); lo = np.asarray(lo, "float64"); hi = np.asarray(hi, "float64")
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return y[m], lo[m], hi[m], m


def coverage(y_true, lo, hi) -> float:
    """Marginal coverage: fraction of observations inside ``[lo, hi]``."""
    y, lo, hi, _ = _finite(y_true, lo, hi)
    return float(np.mean((y >= lo) & (y <= hi))) if y.size else float("nan")


def episode_coverage(y_true, lo, hi, threshold: float) -> float:
    """Coverage restricted to episodes (``y_true >= threshold``)."""
    y, lo, hi, _ = _finite(y_true, lo, hi)
    ep = y >= threshold
    if not ep.any():
        return float("nan")
    return float(np.mean((y[ep] >= lo[ep]) & (y[ep] <= hi[ep])))


def mean_width(lo, hi) -> float:
    lo = np.asarray(lo, "float64"); hi = np.asarray(hi, "float64")
    m = np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean(hi[m] - lo[m])) if m.any() else float("nan")


def false_reassurance_rate(y_true, hi, threshold: float) -> float:
    """Among episodes, the fraction whose interval upper bound is below the truth (``hi < y``)."""
    y = np.asarray(y_true, "float64"); hi = np.asarray(hi, "float64")
    m = np.isfinite(y) & np.isfinite(hi)
    y, hi = y[m], hi[m]
    ep = y >= threshold
    if not ep.any():
        return float("nan")
    return float(np.mean(hi[ep] < y[ep]))


def evaluate_intervals(y_true, lo, hi, threshold: float, alpha: float = 0.1) -> dict:
    """Bundle the interval diagnostics reported in the paper's conformal tables."""
    return {
        "coverage": coverage(y_true, lo, hi),
        "episode_coverage": episode_coverage(y_true, lo, hi, threshold),
        "width": mean_width(lo, hi),
        "winkler": winkler_score(y_true, lo, hi, alpha),
        "false_reassurance": false_reassurance_rate(y_true, hi, threshold),
    }
