"""Step 01 -- download observations and meteorology.

Downloads DEFRA AURN station observations and Open-Meteo/ERA5 meteorology into the local data
directory (default ``./data``, override with the ``AQ_DATA_DIR`` environment variable). The CAMS
regional forecast must be retrieved separately from the Copernicus Atmosphere Data Store; see
``docs/data_sources.md`` for the CDS request template. No credentials are stored in this repo.

    python scripts/01_download_data.py
"""
from __future__ import annotations

import os
from pathlib import Path

from src.data.aurn import load_aurn_site, aurn_coords
from src.data.era5 import fetch_openmeteo_era5

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AQ_DATA_DIR", ROOT / "data"))
YEARS = range(2019, 2025)

# Public DEFRA AURN site identifiers used in the paper (four conurbations, five station types).
STATIONS = [
    "BIRR", "BMLD", "COAL", "LEAM", "LEAR",                       # Birmingham
    "BDMP", "BEX", "CA1", "CLL2", "HIL", "HP1", "HRL", "KC1", "MY1", "THUR",  # London
    "ECCL", "GLAZ", "MAN3", "WAR", "WIG5",                        # Manchester
    "BAR3", "CHLG", "CHS7", "SHBR", "SHDG", "SHE",                # Sheffield
]


def main():
    raw_obs = DATA / "raw" / "aurn"
    raw_met = DATA / "raw" / "era5"
    raw_obs.mkdir(parents=True, exist_ok=True)
    raw_met.mkdir(parents=True, exist_ok=True)

    coords = aurn_coords(STATIONS, raw_obs)
    for code in STATIONS:
        print(f"[AURN] {code}")
        df = load_aurn_site(code, YEARS, raw_obs)
        df.to_parquet(DATA / "raw" / "aurn" / f"{code}.parquet")
        if code in coords:
            lat, lon = coords[code]
            print(f"[ERA5] {code} ({lat:.4f}, {lon:.4f})")
            met = fetch_openmeteo_era5(lat, lon, start="2019-01-01", end="2024-12-31")
            met.to_parquet(raw_met / f"{code}.parquet")

    print("Observations + meteorology downloaded. For CAMS see docs/data_sources.md.")


if __name__ == "__main__":
    main()
