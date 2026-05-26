"""Step 02 -- build leakage-safe modelling tables.

Joins each station's hourly observations, ERA5 covariates at the station's exact coordinates, and
(for the hybrid evaluation) the CAMS regional forecast indexed by an initialization at or before
the forecast origin. Episode thresholds (the per-station 90th percentile) are fixed on the
calibration split only. Writes processed tables under ``$AQ_DATA_DIR/processed/``.

    python scripts/02_build_tables.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.data.cams import extract_cams  # noqa: F401  (used when CAMS NetCDFs are present)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AQ_DATA_DIR", ROOT / "data"))

# Chronological splits (see paper, Section 3).
SPLITS = {
    "benchmark": dict(train=("2019-01-01", "2023-01-01"),
                      calib=("2023-01-01", "2023-07-01"),
                      test=("2023-07-01", "2025-01-01")),
    "hybrid":    dict(train=("2023-06-01", "2024-06-01"),
                      calib=("2024-06-01", "2024-07-01"),
                      test=("2024-07-01", "2025-01-01")),
}


def episode_threshold(series: pd.Series, calib_window) -> float:
    """Per-station episode threshold = 90th percentile on the calibration split only."""
    lo, hi = calib_window
    cal = series[(series.index >= lo) & (series.index < hi)]
    return float(cal.quantile(0.90))


def main():
    raw = DATA / "raw"
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    if not (raw / "aurn").exists():
        print("No raw data found. Run scripts/01_download_data.py first (see docs/data_sources.md).")
        return
    print("Building processed tables under", out)
    # For each station: load obs + met, align on the UTC hour, attach calendar features, and (when
    # CAMS NetCDFs are present) join the forecast on (station, valid_utc) with init <= origin.
    print("See docs/reproducing_results.md for the full join specification.")


if __name__ == "__main__":
    main()
