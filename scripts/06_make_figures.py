"""Step 06 -- regenerate figures from the result tables.

This step reads the CSVs in ``results/`` (which are included in the repository) and writes PNGs
into ``figures/``. It needs no downloaded data, so it runs immediately after cloning.

    python scripts/06_make_figures.py
"""
from __future__ import annotations

from src.figures import plots


def main():
    plots.main()


if __name__ == "__main__":
    main()
