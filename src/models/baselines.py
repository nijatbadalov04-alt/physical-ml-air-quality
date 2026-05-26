"""Naive forecasting floors.

Each forecaster takes a 1-D history array (ending at the forecast origin) and returns an
``horizon``-step-ahead point forecast.

* ``persistence``     -- carry the last observed value forward (flat).
* ``seasonal_naive``  -- repeat the last ``period`` observed values (period=24 -> "same hour
                         yesterday").
* ``climatology``     -- the hour-of-day (and optionally month) mean from the training history.
"""
from __future__ import annotations

import numpy as np


def persistence(history: np.ndarray, horizon: int) -> np.ndarray:
    history = np.asarray(history, dtype="float64")
    return np.repeat(history[-1], horizon)


def seasonal_naive(history: np.ndarray, horizon: int, period: int = 24) -> np.ndarray:
    history = np.asarray(history, dtype="float64")
    season = history[-period:]
    reps = int(np.ceil(horizon / period))
    return np.tile(season, reps)[:horizon]


def make_seasonal_naive(period: int = 24):
    """Return a forecaster closure with a fixed seasonal period."""
    def _f(history: np.ndarray, horizon: int) -> np.ndarray:
        return seasonal_naive(history, horizon, period=period)
    _f.__name__ = f"seasonal_naive_{period}h"
    return _f


def climatology(history: np.ndarray, horizon: int, origin_hour: int = 0, period: int = 24) -> np.ndarray:
    """Hour-of-day climatological mean.

    The history is aligned so that ``history[-1]`` is the value at ``origin_hour``; the forecast
    for lead ``L`` is the historical mean of all observations sharing that hour-of-day.
    """
    history = np.asarray(history, dtype="float64")
    n = history.size
    hours = (np.arange(n) - (n - 1) + origin_hour) % period
    means = np.array([np.nanmean(history[hours == h]) if np.any(hours == h) else np.nan
                      for h in range(period)])
    lead_hours = (origin_hour + 1 + np.arange(horizon)) % period
    return means[lead_hours]
