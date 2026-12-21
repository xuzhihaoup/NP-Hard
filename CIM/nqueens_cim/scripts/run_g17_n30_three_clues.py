"""One frozen G17 puzzle, one zero-perturbation Kaiwu sampling task."""
import argparse
import json
from pathlib import Path

import numpy as np

from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, normalize_spin_result
from cram4x4_cim.encoding import spins_to_binary
from nqueens_cim.encoding import (
    decode_multi_reference_spins, encode_binary_energy, maximum_zero_preserving_scale,
    multi_reference_alignment_mask, quantize_zero_preserving,
)
from nqueens_cim.inference import sha256_array, sha256_file
from nqueens_cim.multisize import DenseEnergy
from nqueens_cim.multisize_inference import condition
from nqueens_cim.multisize_training import load_model
from nqueens_cim.problem import conflict_counts, is_valid_board
from run_real_cim_inference import _atomic_json, _atomic_npz, _clear_proxy_environment_for_kaiwu


ROOT = Path(__file__).resolve().parents[1] / "outputs" / "multi-G17"
OUT = ROOT / "cim-n30-k3-case0220"
REFS = 4


def compile_case():
    checkpoint = ROOT / "validation/best.pt"
    puzzles = ROOT / "test/n30/puzzles.json"
    previous = json.loads((ROOT / "test/n30/best/results.json").read_text())
    protocol = previous["protocol"]
    if sha256_file(checkpoint) != protocol["checkpoint_sha256"] or sha256_file(puzzles) != protocol["puzzle_sha256"]:
        raise ValueError("G17 checkpoint or puzzle suite changed")
    model, config, step = load_model(checkpoint)
    if config.group != "G" or step != 150 or config.seed != 17:
        raise ValueError("expected G17 step 150")
    cases = json.loads(puzzles.read_text())["cases"]
    index = next(i for i, case in enumerate(cases) if len(case["clues"]) == 3)
    clues = cases[index]["clues"]
    if index != 220 or clues != [43, 541, 655]:
        raise ValueError("unexpected first three-clue case")
    full = model.energy(30)
    free, k, b, offset = condition(full.to_qubo().quadratic, full.unary, clues)
    pairs = np.column_stack(np.triu_indices(len(free), 1))
    reduced = DenseEnergy(b, k[tuple(pairs.T)], pairs, offset)
    encoded = encode_binary_energy(reduced, reference_spins=REFS, synchronization_penalty=1.984375)
    # 所有非零 K 共用一个强度。令每条逻辑边 -K/8 精确落在整数上，
    # 防止很多条边的舍入偏差累积，反向解码时掩盖原始负偏置。
    strength = float(full.pair_costs.max())
    safe = min(128., maximum_zero_preserving_scale(encoded.matrix))
    unit = int(np.floor(safe * strength / 8))
    if unit < 1:
        raise ValueError("insufficient integer range")
    scale = unit * 8 / strength
    matrix = quantize_zero_preserving(encoded.matrix, scale=scale).integer
    recovered_k = -8.0 * matrix[:-REFS, :-REFS] / scale
    recovered_b = -4.0 * matrix[:-REFS, -REFS:].sum(1) / scale - recovered_k.sum(1) / 2
    if not np.allclose(recovered_k, k, atol=1e-12, rtol=0):
        raise ValueError("pair weights changed")
    if not np.allclose(recovered_b - b, recovered_b[0] - b[0], atol=1e-10, rtol=0):
        raise ValueError("quantization introduces position bias")
    effective_bias = float(recovered_b.min())
    if not -strength < effective_bias < 0:
        raise ValueError("invalid placement reward")
    digest = sha256_array(matrix)
    plan = dict(checkpoint_sha256=sha256_file(checkpoint), step=step, n=30, index=index,
                clues=clues, puzzle_sha256=sha256_file(puzzles), logical=len(free), refs=REFS,
                spins=len(matrix), matrix_sha256=digest, scale=scale, safe_scale=safe,
                strength=strength, bias=float(full.unary[0]), effective_bias=effective_bias,
                integer_range=[int(matrix.min()), int(matrix.max())],
                task_name="nq30_g17_c3_0220_"+digest[:12], rows=2000,
                selection="first minimum integer energy over returned rows",
                unary_perturbation=0, pairwise_perturbation=0)
    return plan, matrix, full, free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run", "replay"))
    args = parser.parse_args()
    plan, matrix, full, free = compile_case()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, raw_file = OUT / "plan.json", OUT / "raw.npz"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise RuntimeError("existing task differs")
    if args.mode == "preflight":
        _atomic_json(manifest, plan)
        _atomic_npz(OUT / "input.npz", matrix=matrix, free=free)
        print(json.dumps(plan, indent=2))
        return
    if not manifest.exists():
        raise RuntimeError("run preflight first")
    if not raw_file.exists():
        if args.mode != "run":
            raise FileNotFoundError(raw_file)
        _clear_proxy_environment_for_kaiwu()
        backend = KaiwuBackend(checkpoint_dir=OUT / "kaiwu_checkpoints", poll_seconds=5,
                               timeout_seconds=1800, max_attempts=10)
        request = CIMRequest(matrix=matrix, task_name=plan["task_name"], sample_number=plan["rows"],
                             sort_solutions=False, max_spins=1000, task_mode="sampling",
                             requested_device_profile="spqc-1000")
        raw = normalize_spin_result(backend.solve(request), len(matrix))
        _atomic_npz(raw_file, spins=raw, record=np.array(json.dumps(backend.solve_records[-1])))
    with np.load(raw_file, allow_pickle=False) as archive:
        raw = archive["spins"]
        record = json.loads(archive["record"].item())
    if (record["matrix_sha256"] != plan["matrix_sha256"] or record["result_sha256"] != sha256_array(raw)
            or record["task_name"] != plan["task_name"] or raw.shape[1] != len(matrix)):
        raise RuntimeError("task evidence mismatch")
    spins = raw.astype(np.float64)
    scores = -((spins @ matrix) * spins).sum(1)
    selected = int(scores.argmin())
    aligned = multi_reference_alignment_mask(raw, REFS)
    ids = np.flatnonzero(aligned)
    boards = np.ones((len(ids), 900), dtype=np.int8)
    boards[:, free] = spins_to_binary(decode_multi_reference_spins(raw[aligned], REFS))
    # 先按整数能量确定输出，再用规则评价；不修复或按合法性重选。
    valid = np.array([is_valid_board(x, 30) for x in boards], dtype=bool)
    report = dict(plan=plan, backend=record, returned_rows=len(raw), aligned_rows=len(ids),
                  valid_rows=int(valid.sum()), selected_row=selected,
                  selected_integer_energy=int(scores[selected]),
                  min_energy_rows=int((scores == scores.min()).sum()),
                  selected_aligned=bool(aligned[selected]), selected_valid=False)
    if aligned[selected]:
        row = int(np.searchsorted(ids, selected))
        board = boards[row]
        report.update(selected_valid=bool(valid[row]), positions=np.flatnonzero(board).tolist(),
                      selected_float_energy=full.evaluate(board), conflicts=conflict_counts(board, 30),
                      clues_preserved=bool(board[plan["clues"]].all()))
    _atomic_json(OUT / "results.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("plan", "backend")}, indent=2))


if __name__ == "__main__":
    main()
