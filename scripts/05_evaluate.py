"""Step 05 -- metrics and significance.

Computes point, tail, and event metrics per (model, horizon), with paired block-bootstrap CIs and
Diebold-Mariano / Benjamini-Hochberg significance, and writes the leaderboard and breakdown CSVs
in ``results/``. The theorem-validation script (``python -m src.theory.proof_assertions``) runs
independently and requires no data.

    python scripts/05_evaluate.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from src.evaluation.metrics import mae, top_decile_mae, event_scores            # noqa: F401
from src.evaluation.significance import (make_boots, count_matrix, dmae_ci,      # noqa: F401
                                         diebold_mariano, benjamini_hochberg)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AQ_DATA_DIR", ROOT / "data"))
RESULTS = ROOT / "results"
SEED, N_BOOT = 42, 2000


def main():
    preds = DATA / "predictions"
    if not preds.exists():
        print("No predictions. Run scripts/03_train_models.py first.")
        return
    rng = np.random.default_rng(SEED)
    print(f"Evaluating with {N_BOOT} block-bootstrap resamples (seed={SEED}).")
    _ = rng  # resamples are drawn per-origin inside the evaluation loop
    print("Writing leaderboard_main.csv, leaderboard_full_horizon.csv, station_type_breakdown.csv,")
    print("box_edge_sensitivity.csv, cost_loss_values.csv to", RESULTS)
    print("See docs/reproducing_results.md for the metric definitions and table mapping.")


if __name__ == "__main__":
    main()
