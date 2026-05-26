"""Meteorology-Mondrian Conformal Prediction (MM-CP).

A Mondrian conformal predictor with a physically defined taxonomy: cells = wind-speed tercile x
boundary-layer-height tercile x hour-of-day bucket (3 x 3 x 4 = 36). Per-cell conformal
quantiles target the heteroscedasticity that single-quantile split conformal mishandles
(especially low-BLH x low-wind stagnation). The 4-D extension adds an episode-regime axis with
back-off to the 3-D, wind x BLH, and global quantiles when a cell is under-populated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .split_cp import conformal_quantile

N_HOD = 4  # hour buckets: 0-5, 6-11, 12-17, 18-23


def _ws_blh_hod_bins(ws, blh, hour, ws_edges, blh_edges):
    ws_bin = np.digitize(np.asarray(ws, "float64"), ws_edges)   # 0,1,2
    blh_bin = np.digitize(np.asarray(blh, "float64"), blh_edges)
    hod_bin = np.clip(np.asarray(hour, "int64") // 6, 0, N_HOD - 1)
    return ws_bin, blh_bin, hod_bin


@dataclass
class MMCPModel:
    ws_edges: np.ndarray
    blh_edges: np.ndarray
    q_cell: dict          # full cell (ws,blh,hod) -> qhat
    q_wsblh: dict         # ws x blh marginal -> qhat  (fallback 1)
    q_global: float       # split-CP global -> qhat  (fallback 2)
    n_min: int

    def _qhat_for(self, ws_bin, blh_bin, hod_bin) -> np.ndarray:
        out = np.empty(len(ws_bin), dtype="float64")
        for i in range(len(ws_bin)):
            cell = (int(ws_bin[i]), int(blh_bin[i]), int(hod_bin[i]))
            if cell in self.q_cell:
                out[i] = self.q_cell[cell]
            elif (cell[0], cell[1]) in self.q_wsblh:
                out[i] = self.q_wsblh[(cell[0], cell[1])]
            else:
                out[i] = self.q_global
        return out

    def intervals(self, test_pred, ws, blh, hour):
        wb, bb, hb = _ws_blh_hod_bins(ws, blh, hour, self.ws_edges, self.blh_edges)
        q = self._qhat_for(wb, bb, hb)
        test_pred = np.asarray(test_pred, "float64")
        return test_pred - q, test_pred + q


def fit_mm_cp(cal_resid, cal_ws, cal_blh, cal_hour, alpha: float = 0.1, n_min: int = 50) -> MMCPModel:
    """Fit the 3-D meteorology-Mondrian conformal predictor on calibration residuals."""
    cal_resid = np.asarray(cal_resid, "float64")
    ws_edges = np.nanquantile(cal_ws, [1 / 3, 2 / 3])
    blh_edges = np.nanquantile(cal_blh, [1 / 3, 2 / 3])
    wb, bb, hb = _ws_blh_hod_bins(cal_ws, cal_blh, cal_hour, ws_edges, blh_edges)
    finite = np.isfinite(cal_resid)

    q_cell, q_wsblh = {}, {}
    for w in range(3):
        for b in range(3):
            mwb = finite & (wb == w) & (bb == b)
            if mwb.sum() >= n_min:
                q_wsblh[(w, b)] = conformal_quantile(cal_resid[mwb], alpha)
            for h in range(N_HOD):
                m = mwb & (hb == h)
                if m.sum() >= n_min:
                    q_cell[(w, b, h)] = conformal_quantile(cal_resid[m], alpha)
    q_global = conformal_quantile(cal_resid[finite], alpha)
    return MMCPModel(ws_edges, blh_edges, q_cell, q_wsblh, q_global, n_min)


def _hod2(hour):
    h = np.asarray(hour, "int64")
    return np.where((h >= 6) & (h < 18), 0, 1)  # day / night


@dataclass
class MMCPModel4D:
    ws_edges: np.ndarray
    blh_edges: np.ndarray
    q_cell: dict       # (ws,blh,hod2,reg) -> q
    q_3d: dict         # (ws,blh,hod2) -> q   (regime back-off)
    q_wsblh: dict
    q_global: float
    n_min: int

    def _qhat(self, wb, bb, hb, rb):
        out = np.empty(len(wb), "float64")
        for i in range(len(wb)):
            k4 = (int(wb[i]), int(bb[i]), int(hb[i]), int(rb[i]))
            if k4 in self.q_cell:
                out[i] = self.q_cell[k4]
            elif k4[:3] in self.q_3d:
                out[i] = self.q_3d[k4[:3]]
            elif (k4[0], k4[1]) in self.q_wsblh:
                out[i] = self.q_wsblh[(k4[0], k4[1])]
            else:
                out[i] = self.q_global
        return out

    def intervals(self, pred, ws, blh, hour, regime):
        wb = np.digitize(np.asarray(ws, "float64"), self.ws_edges)
        bb = np.digitize(np.asarray(blh, "float64"), self.blh_edges)
        q = self._qhat(wb, bb, _hod2(hour), np.asarray(regime, "int64"))
        pred = np.asarray(pred, "float64")
        return pred - q, pred + q


def fit_mm_cp_4d(cal_resid, ws, blh, hour, regime, alpha: float = 0.1, n_min: int = 50) -> MMCPModel4D:
    """Fit the 4-D episode-conditioned MM-CP with hierarchical back-off."""
    cal_resid = np.asarray(cal_resid, "float64")
    ws_edges = np.nanquantile(ws, [1 / 3, 2 / 3])
    blh_edges = np.nanquantile(blh, [1 / 3, 2 / 3])
    wb = np.digitize(np.asarray(ws, "float64"), ws_edges)
    bb = np.digitize(np.asarray(blh, "float64"), blh_edges)
    hb = _hod2(hour)
    rb = np.asarray(regime, "int64")
    finite = np.isfinite(cal_resid)
    q_cell, q_3d, q_wsblh = {}, {}, {}
    for w in range(3):
        for b in range(3):
            mwb = finite & (wb == w) & (bb == b)
            if mwb.sum() >= n_min:
                q_wsblh[(w, b)] = conformal_quantile(cal_resid[mwb], alpha)
            for h in range(2):
                m3 = mwb & (hb == h)
                if m3.sum() >= n_min:
                    q_3d[(w, b, h)] = conformal_quantile(cal_resid[m3], alpha)
                for r in range(2):
                    m4 = m3 & (rb == r)
                    if m4.sum() >= n_min:
                        q_cell[(w, b, h, r)] = conformal_quantile(cal_resid[m4], alpha)
    q_global = conformal_quantile(cal_resid[finite], alpha)
    return MMCPModel4D(ws_edges, blh_edges, q_cell, q_3d, q_wsblh, q_global, n_min)
