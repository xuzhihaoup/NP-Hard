from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_overfit10_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_overfit10_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_source(path: Path, rows: int = 24) -> dict[str, np.ndarray]:
    base = np.tile(np.arange(1, 10, dtype=np.int64), 9)
    solutions = np.stack([np.roll(base, index) for index in range(rows)])
    clue_mask = np.zeros_like(solutions, dtype=np.uint8)
    for index in range(rows):
        clue_mask[index, : 30 + index] = 1
    arrays = {
        "solutions": solutions,
        "clue_mask": clue_mask,
        "ratings": np.arange(rows, dtype=np.int64) + 100,
        "source_file_index": np.arange(rows, dtype=np.int64) % 3,
        "source_row_index": np.arange(rows, dtype=np.int64) + 1000,
    }
    np.savez_compressed(path, **arrays)
    return arrays


def test_selection_is_deterministic_without_replacement(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    arrays = _write_source(source)

    first, first_indices, eligible = MODULE.select_rows(
        source, count=10, seed=20261208, minimum_clues=33
    )
    second, second_indices, second_eligible = MODULE.select_rows(
        source, count=10, seed=20261208, minimum_clues=33
    )

    assert eligible == second_eligible == 21
    assert np.array_equal(first_indices, second_indices)
    assert len(np.unique(first_indices)) == 10
    assert np.all(first_indices >= 3)
    assert np.array_equal(first["source_dataset_index"], first_indices)
    for name in MODULE.PRESERVED_FIELDS:
        assert np.array_equal(first[name], arrays[name][first_indices])
        assert np.array_equal(first[name], second[name])


def test_prepare_writes_hash_bound_manifest_and_preserves_fields(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.npz"
    _write_source(source)
    output = tmp_path / "overfit10.npz"
    manifest_path = tmp_path / "overfit10_manifest.json"

    manifest = MODULE.prepare_dataset(
        source,
        output,
        manifest_path,
        count=10,
        seed=20261208,
        minimum_clues=33,
    )

    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stored == manifest
    assert manifest["schema"] == "cram9x9-overfit10-dataset-v1"
    assert manifest["source"]["sha256"] == MODULE._sha256_file(source)
    assert manifest["output"]["sha256"] == MODULE._sha256_file(output)
    assert len(manifest["selected_source_dataset_indices"]) == 10
    with np.load(output, allow_pickle=False) as payload:
        assert set(payload.files) == {
            *MODULE.PRESERVED_FIELDS,
            "source_dataset_index",
        }
        selected = np.asarray(payload["source_dataset_index"])
        assert selected.tolist() == manifest["selected_source_dataset_indices"]
        for name in payload.files:
            assert manifest["array_sha256"][name] == MODULE._sha256_array(
                payload[name]
            )


def test_selection_rejects_insufficient_eligible_rows(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    _write_source(source, rows=10)

    with pytest.raises(ValueError, match="cannot select 10"):
        MODULE.select_rows(source, count=10, minimum_clues=33)


def test_prepare_refuses_to_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    _write_source(source)
    output = tmp_path / "overfit10.npz"
    manifest_path = tmp_path / "overfit10_manifest.json"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        MODULE.prepare_dataset(source, output, manifest_path)
