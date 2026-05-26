"""Regenerate a representative set of paper figures from the shipped result tables.

These functions read the CSVs in ``results/`` (which ARE included in the repository), so the
figures regenerate without downloading any raw data. Matplotlib is imported lazily.

    python -m src.figures.plots          # regenerate all figures into figures/
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def horizon_decay_figure(out=None):
    """Episode-detection CSI versus horizon: local XGBoost vs the CAMS+ML hybrid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lb = pd.read_csv(RESULTS / "hybrid_leaderboard.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, label, color in [("xgb_local", "local XGBoost", "#2ca02c"),
                                ("cams_xgb_direct", "CAMS+ML hybrid", "#d62728")]:
        d = lb[lb.model == model].sort_values("horizon")
        if len(d):
            ax.plot(d.horizon, d.csi, "-o", color=color, label=label)
    ax.set_xlabel("horizon (h)"); ax.set_ylabel("episode CSI")
    ax.set_ylim(0, 0.55); ax.legend()
    ax.set_title("Local detection collapses with horizon; the CAMS hybrid holds")
    fig.tight_layout()
    fig.savefig(out or FIGURES / "horizon_decay.png", dpi=200)
    plt.close(fig)


def coverage_width_figure(out=None):
    """Conformal coverage-width trade-off: hybrid base vs local base."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cf = pd.read_csv(RESULTS / "conformal_results.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for base, color in [("local", "#2ca02c"), ("hybrid", "#d62728")]:
        d = cf[cf.base == base]
        if len(d):
            ax.scatter(d.width, d.cov_ep, c=color, s=80, edgecolor="k", linewidth=0.4, label=f"{base} base")
    ax.axhline(0.90, color="green", ls=":", lw=1.0)
    ax.set_xlabel("interval width (ug/m3)"); ax.set_ylabel("episode coverage")
    ax.legend(); ax.set_title("A better base forecast lifts coverage at lower width")
    fig.tight_layout()
    fig.savefig(out or FIGURES / "coverage_width.png", dpi=200)
    plt.close(fig)


def cost_loss_figure(out=None):
    """Cost-loss value by model at three cost-loss ratios."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cl = pd.read_csv(RESULTS / "cost_loss_values.csv").set_index("model")
    ratios = [0.1, 0.2, 0.5]
    cols = ["V_r_0.1", "V_r_0.2", "V_r_0.5"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in cl.index:
        ax.plot(ratios, cl.loc[model, cols].to_numpy("float64"), "-o", label=model)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("cost-loss ratio r = C/L"); ax.set_ylabel("value (1 = perfect, 0 = climatology)")
    ax.legend(fontsize=8); ax.set_title("Only the hybrid keeps positive value at high r")
    fig.tight_layout()
    fig.savefig(out or FIGURES / "cost_loss.png", dpi=200)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    horizon_decay_figure()
    coverage_width_figure()
    cost_loss_figure()
    print(f"Regenerated figures into {FIGURES}")


if __name__ == "__main__":
    main()
