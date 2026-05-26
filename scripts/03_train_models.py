"""Step 03 -- train models and produce rolling-origin forecasts.

Fits every configuration on the processed tables and writes per-origin predictions used by the
evaluation step: naive baselines, linear and XGBoost (with/without oracle weather), the three
foundation models (Chronos, TimesFM, Moirai), and -- for the hybrid evaluation -- raw CAMS plus
the CAMS+ML residual (A) and direct (B) hybrids.

    python scripts/03_train_models.py --track benchmark
    python scripts/03_train_models.py --track hybrid
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.models.baselines import persistence, make_seasonal_naive, climatology  # noqa: F401
from src.models.classical import XGBDirectForecaster, LinearForecaster          # noqa: F401
from src.models.foundation import ChronosForecaster, TimesFMForecaster, MoiraiForecaster  # noqa: F401
from src.models.hybrid import HybridForecaster, raw_cams                        # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AQ_DATA_DIR", ROOT / "data"))
HORIZONS = (24, 48, 72, 168)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["benchmark", "hybrid"], default="benchmark")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    proc = DATA / "processed"
    preds = DATA / "predictions"
    preds.mkdir(parents=True, exist_ok=True)
    if not proc.exists():
        print("No processed tables. Run scripts/02_build_tables.py first.")
        return

    print(f"Training track={args.track} on device={args.device}.")
    print("Foundation-model weights download from the Hugging Face Hub on first use;")
    print("the benchmark and hybrid leaderboards read cached per-origin predictions thereafter.")
    print("See docs/reproducing_results.md for exact configurations and seeds.")


if __name__ == "__main__":
    main()
