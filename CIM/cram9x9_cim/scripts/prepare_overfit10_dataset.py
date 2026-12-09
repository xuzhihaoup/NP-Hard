#!/usr/bin/env python3
"""Select a deterministic ten-puzzle in-sample dataset for overfit diagnostics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    WORKSPACE_ROOT / "data" / "frm" / "continuation" / "train-s012-unique.npz"
)
DEFAULT_COUNT = 10
DEFAULT_SEED = 20261208
DEFAULT_MINIMUM_CLUES = 33
PRESERVED_FIELDS = (
    "solutions",
    "clue_mask",
    "ratings",
    "source_file_index",
    "source_row_index",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def select_rows(
    source: Path,
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    minimum_clues: int = DEFAULT_MINIMUM_CLUES,
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Return a deterministic sample without replacement and its source indices."""

    if count < 1:
        raise ValueError("count must be positive")
    if not 0 <= minimum_clues <= 81:
        raise ValueError("minimum_clues must be in [0,81]")
    if not source.is_file():
        raise ValueError(f"source dataset is unavailable: {source}")

    with np.load(source, allow_pickle=False) as payload:
        missing = [name for name in PRESERVED_FIELDS if name not in payload]
        if missing:
            raise ValueError(f"source dataset omits required fields: {missing}")
        arrays = {name: np.asarray(payload[name]) for name in PRESERVED_FIELDS}

    solutions = arrays["solutions"]
    clue_mask = arrays["clue_mask"]
    rows = len(solutions)
    if solutions.ndim != 2 or solutions.shape[1:] != (81,):
        raise ValueError("solutions must have shape (N,81)")
    if clue_mask.shape != solutions.shape:
        raise ValueError("clue_mask must match solutions")
    for name in ("ratings", "source_file_index", "source_row_index"):
        if arrays[name].shape != (rows,):
            raise ValueError(f"{name} must have shape (N,)")
    if not np.isin(clue_mask, (0, 1)).all():
        raise ValueError("clue_mask must contain only 0/1 values")

    clue_counts = np.asarray(clue_mask, dtype=bool).sum(axis=1)
    eligible = np.flatnonzero(clue_counts >= minimum_clues)
    if len(eligible) < count:
        raise ValueError(
            f"only {len(eligible)} rows have at least {minimum_clues} clues; "
            f"cannot select {count}"
        )
    selected = np.asarray(
        np.random.default_rng(seed).choice(eligible, size=count, replace=False),
        dtype=np.int64,
    )
    subset = {name: np.asarray(values[selected]).copy() for name, values in arrays.items()}
    subset["source_dataset_index"] = selected.copy()
    return subset, selected, int(len(eligible))


def prepare_dataset(
    source: Path,
    output: Path,
    manifest_path: Path,
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    minimum_clues: int = DEFAULT_MINIMUM_CLUES,
) -> dict[str, Any]:
    """Write the sampled NPZ and a hash-bound JSON manifest."""

    source = source.resolve()
    output = output.resolve()
    manifest_path = manifest_path.resolve()
    if output == manifest_path:
        raise ValueError("output dataset and manifest must be different files")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite an existing dataset or manifest")

    subset, selected, eligible_rows = select_rows(
        source,
        count=count,
        seed=seed,
        minimum_clues=minimum_clues,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez_compressed(handle, **subset)

    clue_counts = np.asarray(subset["clue_mask"], dtype=bool).sum(axis=1)
    with np.load(source, allow_pickle=False) as payload:
        source_rows = int(len(payload["solutions"]))
    manifest: dict[str, Any] = {
        "schema": "cram9x9-overfit10-dataset-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "uniform sample without replacement from rows satisfying the minimum "
            "clue count"
        ),
        "seed": int(seed),
        "requested_rows": int(count),
        "minimum_clues": int(minimum_clues),
        "eligible_rows": eligible_rows,
        "selected_source_dataset_indices": selected.tolist(),
        "selected_clue_counts": clue_counts.astype(np.int64).tolist(),
        "source": {
            "path": str(source),
            "sha256": _sha256_file(source),
            "rows": source_rows,
        },
        "output": {
            "path": str(output),
            "sha256": _sha256_file(output),
            "rows": int(len(selected)),
        },
        "array_sha256": {
            name: _sha256_array(values) for name, values in subset.items()
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--minimum-clues", type=int, default=DEFAULT_MINIMUM_CLUES
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        manifest = prepare_dataset(
            args.input,
            args.output,
            args.manifest,
            count=args.count,
            seed=args.seed,
            minimum_clues=args.minimum_clues,
        )
    except (ValueError, FileExistsError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
