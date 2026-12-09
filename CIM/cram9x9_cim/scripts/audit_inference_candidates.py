#!/usr/bin/env python3
"""Deterministically audit truth ranking and cell accuracy in inference results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cram9x9_cim.energy import CRAM9x9


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _board(value: str | list[int]) -> np.ndarray:
    if isinstance(value, str):
        return np.fromiter((int(character) - 1 for character in value), dtype=np.int64)
    return np.asarray(value, dtype=np.int64).reshape(-1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    checkpoint = Path(results["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CRAM9x9()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    energy = model.to_categorical()

    records: list[dict[str, object]] = []
    selected_correct_total = 0
    teacher_correct_total = 0
    free_total = 0
    for record in results["records"]:
        truth = _board(record["dataset_solution"])
        prediction = _board(record["prediction"])
        candidates = np.asarray(
            record["diagnostics"]["candidate_boards"], dtype=np.int64
        )
        puzzle = str(record["puzzle"])
        free = np.fromiter((character == "." for character in puzzle), dtype=bool)
        truth_energy = float(energy.evaluate(truth))
        candidate_energies = np.asarray(energy.evaluate(candidates), dtype=np.float64)
        prediction_energy = float(energy.evaluate(prediction))
        if not np.isclose(
            prediction_energy,
            float(record["prediction_energy"]),
            rtol=0.0,
            atol=1e-9,
        ):
            raise SystemExit("recomputed prediction energy differs from results")
        labels = torch.as_tensor(truth[None, :], dtype=torch.long)
        with torch.no_grad():
            teacher = (-model.fields(model.one_hot(labels))).argmax(dim=-1)[0].numpy()
        selected_correct = int(np.sum(prediction[free] == truth[free]))
        teacher_correct = int(np.sum(teacher[free] == truth[free]))
        candidate_correct = np.sum(candidates[:, free] == truth[free], axis=1)
        selected_correct_total += selected_correct
        teacher_correct_total += teacher_correct
        free_total += int(free.sum())
        records.append(
            {
                "dataset_index": int(record["dataset_index"]),
                "free_cells": int(free.sum()),
                "unique_candidates": int(len(candidates)),
                "truth_energy": truth_energy,
                "selected_energy": prediction_energy,
                "candidate_energy_minimum": float(candidate_energies.min()),
                "candidate_energy_maximum": float(candidate_energies.max()),
                "truth_rank_after_appending_to_unique_candidates": int(
                    np.sum(candidate_energies < truth_energy) + 1
                ),
                "ranking_population": int(len(candidates) + 1),
                "selected_free_cells_correct": selected_correct,
                "teacher_forced_free_cells_correct": teacher_correct,
                "best_candidate_free_cells_correct": int(candidate_correct.max()),
            }
        )

    summary = {
        "schema": "cram9x9-inference-candidate-posthoc-audit-v1",
        "posthoc_only": True,
        "used_for_candidate_generation_or_selection": False,
        "results": str(args.results.resolve()),
        "results_sha256": _sha256_file(args.results),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "records": records,
        "totals": {
            "free_cells": free_total,
            "selected_free_cells_correct": selected_correct_total,
            "selected_free_cell_accuracy": selected_correct_total / free_total,
            "teacher_forced_free_cells_correct": teacher_correct_total,
            "teacher_forced_free_cell_accuracy": teacher_correct_total / free_total,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
