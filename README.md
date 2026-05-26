# Physical-ML Air Quality: Tail-Aware Forecasting and Conformal Calibration

Code and results for the paper:

**When Average Skill Fails the Tail: A Benchmark, a Tight Bound, and a Physical–ML Hybrid for Episodic Air-Quality Forecasting**
Nijat Badalov, 2026
Department of Automatic Control and Systems Engineering, The University of Sheffield
arXiv: pending

## What this is

This repository contains the code, results, and figures supporting the paper on tail-aware
forecasting of PM2.5 episodes in UK urban air quality. The work establishes three findings:

1. Time-series foundation models beat persistence on average PM2.5 MAE by 20–30% but show no
   significant improvement on the top-decile episode tail.
2. Episode coverage of any proxy-measurable conformal interval is bounded by 1 − α/π (proxy
   purity), and we prove this is a tight minimax ceiling.
3. Coupling regional physical forecasts (CAMS) to machine-learning bias correction substantially
   closes the gap across 26 UK stations.

## Quick start

```bash
git clone https://github.com/nijatbadalov04-alt/physical-ml-air-quality.git
cd physical-ml-air-quality
pip install -r requirements.txt

# These two run immediately -- no data download required:
python -m src.theory.proof_assertions    # machine-checks the 1 - alpha/pi bound (7/7)
python scripts/06_make_figures.py         # regenerates figures/ from the shipped result CSVs

# Full pipeline (needs the data sources in docs/data_sources.md):
python scripts/01_download_data.py
python scripts/02_build_tables.py
python scripts/03_train_models.py
python scripts/04_run_calibration.py
python scripts/05_evaluate.py
```

## Repository layout

- `src/` — core modules (data loaders, models, calibration, theory, evaluation, figures)
- `scripts/` — reproducible pipeline scripts, numbered in execution order
- `results/` — CSV outputs corresponding to the paper tables
- `figures/` — paper figures (PNG)
- `paper/` — Paper PDF (to be added after arXiv submission)
- `docs/` — data-source instructions, reproduction guide, feature dictionary
- `tests/` — smoke tests

## Data

Raw data is **not** included in this repository (size and licensing). See
[`docs/data_sources.md`](docs/data_sources.md) for instructions on obtaining:

- **AURN** reference-station observations (DEFRA, free, no API key)
- **ERA5** meteorology (Open-Meteo archive, keyless; or the Copernicus CDS with a free account)
- **CAMS** European regional forecasts (Copernicus ADS, free, requires an account)

The result CSVs and figures are included, so the theorem validation and figure regeneration run
without any download.

## Paper

**Status:** Manuscript prepared for arXiv submission. The PDF will be added to `paper/` following the arXiv release.

Once submitted:
- **arXiv:** [link pending]
- **Repository copy:** `paper/paper.pdf` [pending]
- **Zenodo archive:** [DOI pending v1.0.0 release]

## Citation

If you use this code or build on this work, please cite:

```bibtex
@article{badalov2026episodic,
  title   = {When Average Skill Fails the Tail: A Benchmark, a Tight Bound, and a Physical-ML Hybrid for Episodic Air-Quality Forecasting},
  author  = {Badalov, Nijat},
  year    = {2026},
  note    = {Preprint}
}
```

## License

- Code: MIT License (see [`LICENSE`](LICENSE)).
- Result CSVs and figures: CC-BY 4.0.

## Contact

Questions or issues: open a GitHub issue, or contact nijat.badalov.04@gmail.com.
