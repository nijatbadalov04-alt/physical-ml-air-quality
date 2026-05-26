"""Smoke tests: imports resolve, core functions run, and the theorem validation passes.

Run with ``pytest -q`` or ``python tests/test_smoke.py``. Needs only numpy/pandas/scipy.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_imports():
    # data
    from src.data import aurn, era5, cams                       # noqa: F401
    # models
    from src.models import baselines, classical, foundation, hybrid  # noqa: F401
    # calibration
    from src.calibration import split_cp, mmcp, gcc, batchmvp, candidates  # noqa: F401
    # theory + evaluation + figures
    from src.theory import proof_assertions                      # noqa: F401
    from src.evaluation import metrics, significance, conformal_eval  # noqa: F401
    from src.figures import plots                                # noqa: F401


def test_baselines_shapes():
    from src.models.baselines import persistence, seasonal_naive, climatology
    hist = np.arange(200, dtype="float64")
    assert persistence(hist, 24).shape == (24,)
    assert seasonal_naive(hist, 48, period=24).shape == (48,)
    assert climatology(hist, 24, origin_hour=0).shape == (24,)


def test_metrics():
    from src.evaluation.metrics import mae, top_decile_mae, event_scores, winkler_score, brier_score
    y = np.array([1.0, 2.0, 3.0, 50.0])
    p = np.array([1.0, 2.0, 3.0, 40.0])
    assert mae(y, p) == 2.5
    assert top_decile_mae(y, p, q=0.75) >= 0.0
    sc = event_scores(y, p, threshold=45.0)
    assert set(sc) >= {"pod", "far", "csi"}
    assert winkler_score(y, p - 5, p + 5, alpha=0.1) > 0
    assert 0.0 <= brier_score(np.array([0.2, 0.8]), np.array([0, 1])) <= 1.0


def test_split_conformal_marginal_coverage():
    from src.calibration.split_cp import split_conformal
    rng = np.random.default_rng(0)
    cal = rng.normal(0, 1, 5000)
    test_pred = np.zeros(5000)
    truth = rng.normal(0, 1, 5000)
    lo, hi, q = split_conformal(cal, test_pred, alpha=0.1)
    cov = np.mean((truth >= lo) & (truth <= hi))
    assert 0.85 <= cov <= 0.95
    assert q > 0


def test_significance_runs():
    from src.evaluation.significance import make_boots, count_matrix, dmae_ci, diebold_mariano
    rng = np.random.default_rng(1)
    a = [rng.random(10) for _ in range(30)]
    b = [rng.random(10) + 0.1 for _ in range(30)]
    C = count_matrix(make_boots(30, 200, rng), 30)
    point, lo, hi, sig = dmae_ci(a, b, C)
    assert lo <= point <= hi
    dm = diebold_mariano(rng.random(40), rng.random(40))
    assert "p" in dm and 0.0 <= dm["p"] <= 1.0


def test_conditional_methods_run():
    from src.calibration.gcc import GCCConditional
    from src.calibration.batchmvp import BatchMVP
    rng = np.random.default_rng(2)
    resid = rng.normal(0, 1, 1000)
    basis = rng.random((1000, 2))
    lo, hi = GCCConditional(alpha=0.1).fit(resid, basis).intervals(np.zeros(5), basis[:5])
    assert lo.shape == (5,) and np.all(hi >= lo)
    groups = rng.random((1000, 3)) > 0.5
    BatchMVP(alpha=0.1).fit(resid, groups)


def test_theorem_validation_passes():
    from src.theory.proof_assertions import main
    assert main() == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\nALL {len(fns)} SMOKE TESTS PASSED")
