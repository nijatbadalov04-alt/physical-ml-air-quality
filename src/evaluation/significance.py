"""Significance testing for forecast comparisons.

Two complementary methods, both with the forecast origin as the unit of analysis:

* Grouped (block) bootstrap over origin-days, vectorised as two matmuls -- a resample in which
  unit ``i`` appears ``c[i]`` times gives ``MAE = (C @ S) / (C @ N)`` where ``S[i]=nansum`` and
  ``N[i]=#finite`` per unit. Paired CIs on ``dMAE`` use the same resamples across models.
* Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction, plus
  Benjamini-Hochberg false-discovery-rate control for the family of pairwise claims.
"""
from __future__ import annotations

import numpy as np

PCT = (2.5, 97.5)


# --------------------------------------------------------------------------- block bootstrap
def make_boots(n_unit: int, n_boot: int, rng: np.random.Generator) -> list:
    """``n_boot`` resamples of ``n_unit`` indices, with replacement. Pass a seeded Generator."""
    return [rng.integers(0, n_unit, n_unit) for _ in range(n_boot)]


def count_matrix(boots, n_unit: int) -> np.ndarray:
    """List of index resamples -> ``[n_boot, n_unit]`` multiplicity matrix (for ``C @ S``)."""
    C = np.zeros((len(boots), n_unit), dtype=np.float64)
    for b, idx in enumerate(boots):
        C[b] = np.bincount(np.asarray(idx, dtype=np.int64), minlength=n_unit)
    return C


def unit_sums(arrays):
    """Per-unit nansum ``S[i]`` and finite-count ``N[i]`` from a list of 1-D arrays."""
    S = np.fromiter((np.nansum(a) for a in arrays), dtype=np.float64, count=len(arrays))
    N = np.fromiter((np.isfinite(np.asarray(a, dtype="float64")).sum() for a in arrays),
                    dtype=np.float64, count=len(arrays))
    return S, N


def _dist(S, N, C):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (C @ S) / (C @ N)


def mae_ci(arrays, C, *, pct=PCT):
    """Point MAE + bootstrap CI for one model. ``arrays``: list of per-origin |error| arrays."""
    S, N = unit_sums(arrays)
    point = S.sum() / N.sum()
    lo, hi = np.percentile(_dist(S, N, C), pct)
    return float(point), float(lo), float(hi)


def dmae_ci(arrays_a, arrays_b, C, *, pct=PCT):
    """CI on ``dMAE = MAE(a) - MAE(b)`` on the SAME resamples (paired). >0 => b better.

    Returns ``(point, lo, hi, significant)`` where ``significant`` = CI excludes 0.
    """
    Sa, Na = unit_sums(arrays_a)
    Sb, Nb = unit_sums(arrays_b)
    point = Sa.sum() / Na.sum() - Sb.sum() / Nb.sum()
    dist = _dist(Sa, Na, C) - _dist(Sb, Nb, C)
    lo, hi = np.percentile(dist, pct)
    return float(point), float(lo), float(hi), bool(lo > 0 or hi < 0)


# --------------------------------------------------------------------------- Diebold-Mariano + BH
def _t_sf(x, df: int):
    try:
        from scipy import stats
        return stats.t.sf(x, df=df)
    except ImportError:  # graceful fallback (df large -> ~normal)
        from math import erfc, sqrt
        return 0.5 * erfc(np.asarray(x) / sqrt(2.0))


def diebold_mariano(loss_a, loss_b, *, lag: int = 0) -> dict:
    """Paired DM test on two per-origin loss series (lower loss = better), HLN-corrected.

    Returns ``{dm, p, n, mean_diff}`` with ``mean_diff = mean(loss_a - loss_b)`` (>0 => B better).
    """
    a = np.asarray(loss_a, "float64"); b = np.asarray(loss_b, "float64")
    d = a - b
    d = d[np.isfinite(d)]
    n = d.size
    if n < 3 or np.allclose(d, 0):
        return {"dm": 0.0, "p": 1.0, "n": int(n), "mean_diff": float(np.mean(d) if n else 0.0)}
    dbar = d.mean()
    dev = d - dbar
    s = np.mean(dev * dev)
    for k in range(1, lag + 1):
        s += 2.0 * np.mean(dev[k:] * dev[:-k])
    var_dbar = s / n
    if var_dbar <= 0:
        return {"dm": 0.0, "p": 1.0, "n": int(n), "mean_diff": float(dbar)}
    dm = dbar / np.sqrt(var_dbar)
    h = lag + 1                                   # forecast "horizon" for the HLN correction
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    dm_hln = dm * hln
    p = float(2.0 * _t_sf(abs(dm_hln), df=n - 1))
    return {"dm": float(dm_hln), "p": min(p, 1.0), "n": int(n), "mean_diff": float(dbar)}


def benjamini_hochberg(pvals, alpha: float = 0.05):
    """BH FDR control. Returns ``(reject[bool], qvalues)`` aligned to input order."""
    p = np.asarray(pvals, "float64")
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, m + 1)
    q_raw = ranked * m / ranks
    q_sorted = np.minimum.accumulate(q_raw[::-1])[::-1]
    q = np.empty(m); q[order] = np.minimum(q_sorted, 1.0)
    return q <= alpha, q
