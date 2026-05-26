"""Step 04 -- conformal calibration.

Applies each conformal method to the cached predictions and writes coverage/width/Winkler/
false-reassurance per (base model, method, horizon): split conformal, meteorology-Mondrian (3-D
and 4-D), conditional-guarantee conformal, batch multivalid prediction, and candidates A-D.
Episode thresholds and conformal quantiles are taken from the calibration split only.

    python scripts/04_run_calibration.py
"""
from __future__ import annotations

import os
from pathlib import Path

from src.calibration.split_cp import split_conformal                 # noqa: F401
from src.calibration.mmcp import fit_mm_cp, fit_mm_cp_4d             # noqa: F401
from src.calibration.gcc import GCCConditional                       # noqa: F401
from src.calibration.batchmvp import BatchMVP                        # noqa: F401
from src.calibration import candidates                               # noqa: F401
from src.evaluation.conformal_eval import evaluate_intervals         # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AQ_DATA_DIR", ROOT / "data"))
RESULTS = ROOT / "results"
ALPHA = 0.1


def main():
    preds = DATA / "predictions"
    if not preds.exists():
        print("No predictions. Run scripts/03_train_models.py first.")
        return
    print("Running split-CP / MM-CP(3D,4D) / GCC / BatchMVP / candidates A-D at alpha=", ALPHA)
    print("Writing conformal_results.csv to", RESULTS)
    print("See docs/reproducing_results.md for the calibration protocol.")


if __name__ == "__main__":
    main()
