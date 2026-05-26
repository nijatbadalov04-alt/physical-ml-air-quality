"""CAMS + machine-learning hybrid forecasters for PM2.5 episodes.

The hybrid couples the CAMS European regional forecast (which carries the regional-transport
signal local autoregressive models lack) to a gradient-boosted correction trained on station
residuals. Following Sayeed et al. (2021) for the chemistry-transport-plus-ML bias-correction
template, we implement the two architectures reported in the paper:

* ``residual`` (A) -- learn ``Y - CAMS`` and add it back to the CAMS forecast.
* ``direct``   (B) -- learn ``Y`` directly with CAMS (and species) as features.

Both operate on a leakage-safe modelling table whose rows are (station, origin, lead) with the
CAMS forecast taken from an initialization at or before the origin. Feature construction is
shared so the two architectures are compared on identical inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# CAMS forecast feature columns (PM2.5 plus the eight species used in the paper).
CAMS_FEATURES = [
    "cams_pm2p5", "cams_pm10", "cams_no3", "cams_so4", "cams_nh4",
    "cams_sia", "cams_dust", "cams_pm_wildfire", "cams_om",
]
LOCAL_FEATURES = ["y0", "lag1", "lag3", "lag24", "rm24", "rs24"]
WEATHER_FEATURES = ["blh_o", "ws10_o", "u10_o", "v10_o", "t2m_c_o"]
CALENDAR_FEATURES = ["hsin", "hcos", "dsin", "dcos", "msin", "mcos", "lead"]


def feature_columns(use_cams: bool = True, use_spatial: bool = False) -> list:
    """Ordered feature-column list for the hybrid table."""
    cols = list(LOCAL_FEATURES + WEATHER_FEATURES + CALENDAR_FEATURES)
    if use_cams:
        cols = list(CAMS_FEATURES) + cols
    if use_spatial:
        cols += ["upwind_pm25", "region_mean_pm25"]
    return cols


@dataclass
class HybridForecaster:
    """CAMS+ML hybrid over a pre-built modelling table.

    Parameters
    ----------
    mode : {"residual", "direct"}
        ``residual`` predicts ``Y - cams_pm2p5``; ``direct`` predicts ``Y``.
    use_cams, use_spatial : bool
        Toggle the CAMS species block and the upwind/regional spatial block.
    """

    mode: str = "direct"
    use_cams: bool = True
    use_spatial: bool = False
    params: dict = field(default_factory=lambda: dict(
        n_estimators=500, max_depth=6, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", random_state=42))
    model: object = None
    cols: list = None

    def _design(self, table: pd.DataFrame):
        self.cols = feature_columns(self.use_cams, self.use_spatial)
        X = table.reindex(columns=self.cols).to_numpy("float64")
        return X

    def fit(self, table: pd.DataFrame, target_col: str = "y_true"):
        import xgboost as xgb  # lazy

        X = self._design(table)
        y = table[target_col].to_numpy("float64")
        if self.mode == "residual":
            y = y - table["cams_pm2p5"].to_numpy("float64")
        m = np.isfinite(y)
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X[m], y[m])
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        X = table.reindex(columns=self.cols).to_numpy("float64")
        pred = self.model.predict(X)
        if self.mode == "residual":
            pred = pred + table["cams_pm2p5"].to_numpy("float64")
        return pred


def raw_cams(table: pd.DataFrame) -> np.ndarray:
    """The uncorrected CAMS PM2.5 forecast -- the physical baseline before ML correction."""
    return table["cams_pm2p5"].to_numpy("float64")
