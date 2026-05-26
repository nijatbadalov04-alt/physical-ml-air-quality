# Reproducing the results

Two tiers of reproduction: **(A)** the parts that need no data (run immediately after cloning),
and **(B)** the full pipeline (needs the data sources in [`data_sources.md`](data_sources.md)).

## A. No data required

```bash
pip install -r requirements.txt

# 1. Machine-check the episode-coverage bound 1 - alpha/pi (synthetic; prints a 7/7 PASS table)
python -m src.theory.proof_assertions

# 2. Regenerate figures from the shipped result CSVs
python scripts/06_make_figures.py        # writes figures/horizon_decay.png, coverage_width.png, ...

# 3. Smoke tests
pytest -q                                 # or: python tests/test_smoke.py
```

The CSVs in `results/` are the numbers behind the paper tables, so figure regeneration and the
theorem check are fully self-contained.

## B. Full pipeline (with data)

Obtain the three data sources (see [`data_sources.md`](data_sources.md)), then:

```bash
export AQ_DATA_DIR=./data                 # or any path with room for the caches

python scripts/01_download_data.py        # AURN observations + ERA5 meteorology
#                                           (then fetch CAMS via the cdsapi template in the docs)
python scripts/02_build_tables.py         # leakage-safe (station, origin, lead) modelling tables
python scripts/03_train_models.py --track benchmark   # baselines, linear, XGBoost, foundation models
python scripts/03_train_models.py --track hybrid      # raw CAMS + CAMS+ML residual/direct hybrids
python scripts/04_run_calibration.py      # split-CP, MM-CP (3D/4D), GCC, BatchMVP, candidates A-D
python scripts/05_evaluate.py             # metrics + block-bootstrap / DM / BH significance
python scripts/06_make_figures.py         # figures from the recomputed tables
```

## Protocol summary

- **Episode** = per-station 90th percentile of observed concentration, fixed on the calibration
  split before any test evaluation.
- **Splits** (chronological): benchmark — train 2019–2022, calibrate 2023-H1, test 2023-H2–2024;
  hybrid — train 2023-06→2024-05, calibrate to 2024-07, test 2024-07→2024-12 (the CAMS forecast
  archive begins 2023-06). Forecast origins are daily 00 UTC; horizons 24/48/72 h (168 h is
  local-only, beyond CAMS lead range).
- **Significance**: paired block bootstrap by origin-day (seed 42, 2000 iterations), corroborated
  by Diebold–Mariano with the Harvey–Leybourne–Newbold correction and Benjamini–Hochberg control.
- **Leakage control**: no future observed PM2.5; no future ERA5 in deployable models; CAMS strictly
  by (initialization ≤ origin, lead); episode thresholds from calibration only; the CAMS reanalysis
  is treated as a labelled oracle, never a deployable input. See
  [`feature_dictionary.md`](feature_dictionary.md) for the per-feature classification.

## Result table mapping

| File | Paper table |
|------|-------------|
| `results/leaderboard_main.csv` | Benchmark leaderboard, 24 h (Table 1) |
| `results/leaderboard_full_horizon.csv` | Full benchmark, all horizons (Appendix C.1–C.2) |
| `results/hybrid_leaderboard.csv` | Hybrid leaderboard, 26 stations (Table 4) |
| `results/conformal_results.csv` | Tail-aware conformal, local vs hybrid (Table 5) |
| `results/station_type_breakdown.csv` | Station-type heterogeneity (Table 6) |
| `results/box_edge_sensitivity.csv` | CAMS-box-edge robustness (Appendix C.5) |
| `results/cost_loss_values.csv` | Cost-loss decision value (Table 7) |
