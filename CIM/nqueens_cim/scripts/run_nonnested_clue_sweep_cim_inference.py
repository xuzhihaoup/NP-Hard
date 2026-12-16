#!/usr/bin/env python3
"""Run the 0..7 clue experiment with deliberately non-nested clue subsets."""

from pathlib import Path

import run_clue_sweep_cim_inference as base


base.OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "n8-clues0to7-nonnested-packed-1000-real-20261215"
)
base.RUN_PREFIX = "nq8_clues0to7_nonnested_20261215"
base.SCHEDULE_NAME = "non-nested-v1"
base.CLUE_ORDINALS_BY_COUNT = (
    (),
    (0,),
    (2, 5),
    (0, 4, 7),
    (1, 2, 5, 6),
    (0, 2, 3, 6, 7),
    (1, 2, 3, 4, 5, 7),
    (0, 2, 3, 4, 5, 6, 7),
)


if __name__ == "__main__":
    raise SystemExit(base.main())
