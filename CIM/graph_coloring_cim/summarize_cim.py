"""Offline certification of the stored hardware samples, independent of solver re-ranking."""

from pathlib import Path
import argparse
import json

import numpy as np

from real_cim import CASES, ROOT, Graph, digest, violations, write_json, save_npz


def check(folder):
    blob = json.loads((folder / "results.json").read_text())
    plan, rec, r = blob["plan"], blob["record"], blob["result"]
    local = json.loads((folder / "local.json").read_text())
    with np.load(folder / "input.npz", allow_pickle=False) as archive:
        m = archive["matrix"]
        g = Graph(plan["n"], archive["edges"])
    with np.load(folder / "raw.npz", allow_pickle=False) as archive:
        x = archive["spins"]
    if not (
        rec["source"] == "kaiwu.cim.CIMOptimizer.solve"
        and rec["matrix_sha256"]
        == plan["matrix_sha256"]
        == digest(m)
        == local["matrix_sha256"]
        and digest(g.edges) == plan["graph_sha256"]
        and rec["result_sha256"] == digest(x)
        and rec["task_name"] == plan["task_name"]
        and rec["submitted_spins"] == x.shape[1] == 2 * g.n + 4
        and len(x) == r["returned"]
        and np.all(np.abs(x) == 1)
    ):
        raise ValueError(f"metadata mismatch at {folder}")
    # 独立地仅按上三角计算整数能量，并使用 int64 累加，避免 int8 溢出。
    u, v = np.nonzero(np.triu(m, 1))
    scores = np.zeros(len(x), dtype=np.int64)
    for start in range(0, len(u), 256):
        i, j = u[start : start + 256], v[start : start + 256]
        scores -= 2 * ((x[:, i] * x[:, j]) * m[i, j]).sum(1, dtype=np.int64)
    j = int(scores.argmin())
    if j != r["selected_row"] or int(scores[j]) != r["integer_energy"]:
        raise ValueError("minimum score mismatch")
    same = (x[:, -4:] == x[:, [-1]]).all(1)
    bit = x[:, :-4] == x[:, [-1]]
    col = 2 * bit[:, ::2] + bit[:, 1::2]
    bad = (col == 3).sum(1)
    proper = same & (bad == 0)
    vals = [violations(plan["task"], g, colors) for colors in col[proper]]
    if (
        r["aligned"] != int(same.sum())
        or r["decoded"] != len(vals)
        or r["valid_rows"] != vals.count(0)
        or r["solved"] != bool(proper[j] and violations(plan["task"], g, col[j]) == 0)
        or (same[j] and r["colors"] != col[j].tolist())
    ):
        raise ValueError("colour verification failed")
    # 核验所有可解码行的整数能量，且直接检查导出解的每条约束。
    logical = plan["offset"] + scores / plan["scale"]
    if not np.allclose(logical[proper], vals, rtol=0, atol=1e-8):
        raise ValueError("integer energy differs from violated-edge count")
    if r["solved"]:
        ids=np.flatnonzero(proper)[np.asarray(vals)==0]
        if len(np.unique(col[ids],axis=0))!=r['unique_valid']:
            raise ValueError("distinct solution count mismatch")
        save_npz(folder/'valid_assignments.npz',row_ids=ids,colors=col[ids],edges=g.edges)
        write_json(
            folder / "solution.json",
            dict(
                n=g.n,
                task=plan["task"],
                colors=r["colors"],
                edges=g.edges.tolist(),
                selected_row=j,
                verified_violations=0,
                source_task=plan["task_name"],
                source_sha256=digest(x),
            ),
        )
    queue_record = folder / "queued.json"
    queued = queue_record.exists()
    if queued:
        info = json.loads(queue_record.read_text())
        if info["task_name"] != rec["task_name"] or info["matrix_sha256"] != digest(m):
            raise ValueError("queued task differs from retrieved task")
    for item in local["stats"].values():
        c = np.asarray(item["colors"])
        if item["solved"] != bool(
            np.all(c < 3) and violations(plan["task"], g, c) == 0
        ):
            raise ValueError("invalid baseline")
    aligned_e = plan["offset"] + scores[same] / plan["scale"]
    return dict(
        case=folder.name,
        task=plan["task"],
        n=g.n,
        degree=plan["degree"],
        spins=len(m),
        rows=len(x),
        aligned=int(same.sum()),
        decoded=len(vals),
        valid=r["valid_rows"],
        solved=r["solved"],
        unique_valid=r["unique_valid"],
        min_energy=r["energy"],
        median_energy=float(np.median(aligned_e)) if len(aligned_e) else None,
        invalid_bits11=r["invalid_codes"],
        edge_violations=r["violations"],
        best_decoded_violations=min(vals, default=None),
        decoded_violations_quantiles=np.percentile(vals, [10, 50, 90]).tolist()
        if vals
        else None,
        prequeued=queued,
        result_collector_seconds=rec["wall_seconds"],
        sdk_task=plan["task_name"],
        local_800=local["stats"]["100"]["energy"],
        local_3200=local["stats"]["400"]["energy"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cim-1000-v1")
    args = parser.parse_args()
    rows = []
    for task, n, d in CASES:
        folder = args.output / f"{task}-n{n}-d{d}"
        if (folder / "results.json").exists():
            rows.append(check(folder))
    report = dict(
        completed=len(rows),
        planned=len(CASES),
        solved=sum(x["solved"] for x in rows),
        total_rows=sum(x["rows"] for x in rows),
        valid_rows=sum(x["valid"] for x in rows),
        decoded_rows=sum(x["decoded"] for x in rows),
        aligned_rows=sum(x["aligned"] for x in rows),
        details=rows,
    )
    write_json(args.output / "verified.json", report)
    print({k: v for k, v in report.items() if k != "details"})


if __name__ == "__main__":
    main()
