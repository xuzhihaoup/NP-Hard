#!/usr/bin/env python3
"""Render eight pairwise-distinct seven-clue real-CIM solutions."""

from pathlib import Path

import render_clue_sweep_cim_gif as base


root = Path(__file__).resolve().parents[1]
base.SOURCE = (
    root
    / "outputs"
    / "n8-distinct-seven-clue-packed-1000-real-20261216"
)
base.GIF = (
    root
    / "outputs"
    / "n8-inference-gifs-20261215"
    / "n8-eight-distinct-seven-clue-real-cim.gif"
)


if __name__ == "__main__":
    raise SystemExit(base.main())
