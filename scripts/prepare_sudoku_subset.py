"""Stream only selected official Sudoku-Extreme splits with bounded memory.

The split membership and expected hashes come from a pinned Prefrontal-AI/CRAM
checkout. The source CSV files are still downloaded in full, but are never
materialized as millions of Python strings at once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def content_sha256(solutions: np.ndarray, clues: np.ndarray, ratings: np.ndarray) -> str:
    arrays = (
        np.ascontiguousarray(solutions, np.int64),
        np.ascontiguousarray(clues, np.uint8),
        np.ascontiguousarray(ratings, np.int64),
    )
    return hashlib.sha256(b"".join(array.tobytes() for array in arrays)).hexdigest()


def download(manifest: dict, source: str, out: Path) -> Path:
    # httpx rejects the nonstandard `socks://` spelling in some desktop proxy
    # environments. Removing only that unsupported setting leaves HTTP(S)
    # proxy settings untouched and matches a direct curl download.
    for key in ("ALL_PROXY", "all_proxy"):
        if os.environ.get(key, "").startswith("socks://"):
            print(f"ignoring unsupported {key}={os.environ[key]!r}", flush=True)
            os.environ.pop(key)
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            manifest["dataset"],
            f"{source}.csv",
            repo_type="dataset",
            revision=manifest["revision"],
            local_dir=out / "sudoku-extreme",
        )
    )


def stream_source(csv_path: Path, source: str, targets: dict[str, dict], expected_rows: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    filled: dict[str, np.ndarray] = {}
    wanted: dict[int, list[tuple[str, int]]] = {}
    for name, spec in targets.items():
        rows = spec["rows"]
        result[name] = (
            np.empty((len(rows), 81), dtype=np.uint8),
            np.empty((len(rows), 81), dtype=bool),
            np.empty(len(rows), dtype=np.int64),
        )
        filled[name] = np.zeros(len(rows), dtype=bool)
        for position, row_index in enumerate(rows):
            wanted.setdefault(int(row_index), []).append((name, position))

    count = 0
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header != ["source", "question", "answer", "rating"]:
            raise ValueError(f"Unexpected CSV header in {csv_path}: {header}")
        for row_index, row in enumerate(reader):
            count = row_index + 1
            destinations = wanted.get(row_index)
            if destinations:
                _, question, answer, rating = row
                solution = np.frombuffer(answer.encode(), dtype=np.uint8) - ord("0")
                clue = np.frombuffer(question.encode(), dtype=np.uint8) != ord(".")
                if solution.shape != (81,) or clue.shape != (81,):
                    raise ValueError(f"Malformed board at {source}.csv row {row_index}")
                for name, position in destinations:
                    solutions, clues, ratings = result[name]
                    solutions[position] = solution
                    clues[position] = clue
                    ratings[position] = int(rating)
                    filled[name][position] = True
            if count % 500_000 == 0:
                print(f"{source}.csv: streamed {count:,}/{expected_rows:,} rows", flush=True)
    if count != expected_rows:
        raise ValueError(f"{source}.csv has {count:,} rows, expected {expected_rows:,}")
    for name, mask in filled.items():
        if not mask.all():
            raise ValueError(f"Missing {int((~mask).sum())} requested rows for {name}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--splits", type=int, nargs="+", default=[0])
    parser.add_argument("--skip-dev", action="store_true")
    args = parser.parse_args()

    manifest_path = args.upstream / "scripts/sudoku_extreme_splits.json"
    manifest = json.loads(manifest_path.read_text())
    requested = [f"frm/split/train-s{split_index}.npz" for split_index in args.splits]
    if not args.skip_dev:
        requested.append("frm/dev10k/dev.npz")
    targets = {name: manifest["files"][name] for name in requested}

    for source in ("train", "test"):
        source_targets = {name: spec for name, spec in targets.items() if spec["csv"] == source}
        if not source_targets:
            continue
        csv_path = download(manifest, source, args.out)
        extracted = stream_source(
            csv_path,
            source,
            source_targets,
            int(manifest[f"{source}_csv_rows"]),
        )
        for name, arrays in extracted.items():
            spec = source_targets[name]
            digest = content_sha256(*arrays)
            if digest != spec["content_sha256"]:
                raise ValueError(f"Hash mismatch for {name}: {digest}")
            destination = args.out / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            dtypes = spec["dtypes"]
            np.savez(
                destination,
                solutions=arrays[0].astype(dtypes["solutions"]),
                clue_mask=arrays[1].astype(dtypes["clue_mask"]),
                ratings=arrays[2].astype(dtypes["ratings"]),
            )
            print(f"wrote {destination} ({len(arrays[0]):,} rows, sha256 {digest})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

