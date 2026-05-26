"""Physical-ML Air Quality: tail-aware PM2.5 episode forecasting and conformal calibration.

Source package supporting the paper. Submodules:

* ``data``        -- AURN observations, ERA5/Open-Meteo meteorology, and CAMS forecasts
* ``models``      -- naive baselines, classical (XGBoost / linear), foundation-model wrappers,
                     and the CAMS+ML hybrid architectures
* ``calibration`` -- split conformal, meteorology-Mondrian conformal, conditional-guarantee
                     conformal, batch multivalid prediction, and the bespoke candidates
* ``theory``      -- machine-checkable validation of the episode-coverage bound 1 - alpha/pi
* ``evaluation``  -- point and event metrics, significance testing, conformal evaluation
* ``figures``     -- regeneration of the paper figures from the result tables

Heavy or optional dependencies (xarray, xgboost, torch, chronos, timesfm, rdata) are imported
lazily inside the functions that need them, so the package imports cleanly in a minimal
environment.
"""

__version__ = "1.0.0"
