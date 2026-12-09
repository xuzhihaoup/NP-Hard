#!/usr/bin/env python3
"""Generate a complete labelled N-Queens positive dataset and manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from nqueens_cim.problem import enumerate_solutions, is_valid_board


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else output.with_suffix(".manifest.json")
    )
    if output.exists() or manifest_path.exists():
        raise SystemExit("refusing to overwrite an existing dataset or manifest")
    solutions = enumerate_solutions(args.n)
    if len(solutions) == 0:
        raise SystemExit(f"N={args.n} has no complete N-Queens solutions")
    if not all(is_valid_board(board, args.n) for board in solutions):
        raise RuntimeError("the deterministic generator produced an invalid board")
    if len(np.unique(solutions, axis=0)) != len(solutions):
        raise RuntimeError("the deterministic generator produced duplicate boards")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        n=np.asarray(args.n, dtype=np.int64),
        solutions=solutions,
    )
    source = Path(__file__).resolve().parents[1] / "src" / "nqueens_cim" / "problem.py"
    payload = {
        "schema": "nqueens-complete-labelled-solutions-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n": int(args.n),
        "bits_per_board": int(args.n * args.n),
        "solutions": int(len(solutions)),
        "solution_distribution": "uniform-over-all-labelled-solutions",
        "includes_rotations_and_reflections_as_distinct_labelled_boards": True,
        "solutions_sha256": _sha256_array(solutions),
        "dataset": str(output),
        "dataset_sha256": _sha256_file(output),
        "generator": str(source),
        "generator_sha256": _sha256_file(source),
    }
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
