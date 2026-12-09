#!/usr/bin/env python3
"""Merge disjoint 9x9 training shards with stable solution-level de-duplication."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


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


def merge_datasets(paths: list[Path]) -> dict[str, np.ndarray]:
    """Return a stable union, keeping the first occurrence of each solution."""

    rows: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
    seen: set[bytes] = set()
    for source_id, path in enumerate(paths):
        with np.load(path) as payload:
            if "solutions" not in payload or "clue_mask" not in payload:
                raise ValueError(f"{path} omits solutions or clue_mask")
            solutions = np.asarray(payload["solutions"], dtype=np.int64)
            clue_mask = np.asarray(payload["clue_mask"], dtype=np.uint8)
            ratings = (
                np.asarray(payload["ratings"], dtype=np.int64)
                if "ratings" in payload
                else np.zeros(len(solutions), dtype=np.int64)
            )
        if solutions.ndim != 2 or solutions.shape[1:] != (81,):
            raise ValueError(f"{path} solutions must have shape (N,81)")
        if clue_mask.shape != solutions.shape or ratings.shape != (len(solutions),):
            raise ValueError(f"{path} metadata shapes do not match solutions")
        normalized = solutions.copy()
        if normalized.size and normalized.min() >= 1 and normalized.max() <= 9:
            normalized -= 1
        if np.any((normalized < 0) | (normalized > 8)):
            raise ValueError(f"{path} contains digits outside 0..8 or 1..9")
        for row_id, solution in enumerate(normalized):
            key = np.ascontiguousarray(solution, dtype=np.uint8).tobytes()
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                (
                    solution.copy(),
                    clue_mask[row_id].copy(),
                    int(ratings[row_id]),
                    source_id,
                    row_id,
                )
            )
    if not rows:
        raise ValueError("no training rows were found")
    return {
        "solutions": np.stack([row[0] for row in rows]).astype(np.int64) + 1,
        "clue_mask": np.stack([row[1] for row in rows]).astype(np.uint8),
        "ratings": np.asarray([row[2] for row in rows], dtype=np.int64),
        "source_file_index": np.asarray([row[3] for row in rows], dtype=np.int64),
        "source_row_index": np.asarray([row[4] for row in rows], dtype=np.int64),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    paths = [path.resolve() for path in args.input]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    if args.output.exists() or args.manifest.exists():
        raise SystemExit("refusing to overwrite an existing dataset or manifest")
    merged = merge_datasets(paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **merged)
    source_rows = []
    for path in paths:
        with np.load(path) as payload:
            source_rows.append(int(len(payload["solutions"])))
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "stable solution-level union; keep first occurrence",
        "sources": [
            {"path": str(path), "sha256": _sha256_file(path), "rows": rows}
            for path, rows in zip(paths, source_rows, strict=True)
        ],
        "source_rows_total": int(sum(source_rows)),
        "unique_rows": int(len(merged["solutions"])),
        "duplicates_removed": int(sum(source_rows) - len(merged["solutions"])),
        "output": str(args.output.resolve()),
        "output_sha256": _sha256_file(args.output),
        "solutions_sha256": _sha256_array(merged["solutions"]),
        "source_file_index_sha256": _sha256_array(merged["source_file_index"]),
        "source_row_index_sha256": _sha256_array(merged["source_row_index"]),
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
