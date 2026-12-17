#!/usr/bin/env python3
"""Render diverse legal 0..7 clue real-CIM results."""

from pathlib import Path

import render_clue_sweep_cim_gif as base


root = Path(__file__).resolve().parents[1]
base.SOURCE = (
    root
    / "outputs"
    / "n8-diverse-clues0to7-packed-1000-real-20261216"
)
base.GIF = (
    root
    / "outputs"
    / "n8-inference-gifs-20261215"
    / "n8-diverse-clues-0-to-7-distinct-real-cim.gif"
)


if __name__ == "__main__":
    raise SystemExit(base.main())
