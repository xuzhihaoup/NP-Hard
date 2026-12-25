"""冻结权重后生成独立测试图。校验规则与参考颜色不参与采样、重排或终止。"""

from collections import defaultdict
import hashlib
import json
from time import perf_counter

import numpy as np

from .graph import planted, rules, violations
from .model import project, unpack
from .encoding import BITS, extend, to_qubo, compile_int8
from .sampling import Sampler, energy, kernel


def graph_id(graph):
    return hashlib.sha256(
        graph.edges.astype("<i8").tobytes() + graph.n.to_bytes(4, "little")
    ).hexdigest()


def solve(graph, b, tables, seed, chains, sweeps):
    fields, ext, penalty = extend(graph, b, tables)
    rng = np.random.default_rng(seed)
    start = rng.integers(4, size=(chains, graph.n))
    temps = np.repeat([1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.1, 0.05], sweeps)
    # 温度按表的平均高低档差值缩放，所有类型使用一个比例；不改动权重。
    gaps = []
    for table in tables:
        s = np.sort(table.ravel())
        split = int(np.argmax(np.diff(s))) + 1
        gaps.append(s[split:].mean() - s[:split].mean())
    scale = float(np.mean(gaps)) or 1.0
    tick = perf_counter()
    _, best, _ = Sampler(graph).run(
        fields, ext, start, temps * scale, rng.integers(2**63)
    )
    energies = energy(graph, fields, ext, best)
    j = int(energies.argmin())
    elapsed = perf_counter() - tick
    return best, j, energies, penalty, elapsed, scale


def evaluate(args):
    if min(args.cases, args.chains, args.sweeps) < 1:
        raise ValueError("positive test budgets required")
    data = np.load(args.run / "model.npz")
    trial = json.loads((args.run / "metrics.json").read_text())["seed"]
    raw = unpack(data["theta"])
    gate = project(data["theta"])
    target = rules(args.task)
    if len(target) != len(gate[1]):
        raise ValueError("task/checkpoint relation count mismatch")
    true = np.eye(3)[target]
    # 零共现基线只看正相，检验这组数据是否足以区分学习算法。
    count = (unpack(data["positive"])[1] == 0).astype(float)
    summary = dict(
        gate_errors=int((gate[1] != true).sum()),
        count_errors=int((count != true).sum()),
        gate=gate[1].tolist(),
        groups={},
        chains=args.chains,
        sweeps=args.sweeps,
        task=args.task,
        remote_tasks_used=0,
        test_seed=args.test_seed,
    )
    output = args.output or args.run / "evaluation"
    if (output / "results.json").exists():
        raise FileExistsError("use a fresh --output to keep the existing evaluation")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    kernel()
    for n in args.sizes:
        for d in args.degrees:
            scores = defaultdict(list)
            for i in range(args.cases):
                seed = [args.test_seed, n, d, i]
                g, witness = planted(args.task, n, d, seed)
                assert violations(args.task, g, witness) == 0
                for mode, (b, tables) in [("raw", raw), ("gate", gate)]:
                    best, j, e, p, seconds, scale = solve(
                        g, b, tables, seed + [trial], args.chains, args.sweeps
                    )
                    valid = [
                        bool((x != 3).all() and violations(args.task, g, x) == 0)
                        for x in best
                    ]
                    bad = int((best[j] == 3).sum())
                    row = dict(
                        n=n,
                        degree=d,
                        case=i,
                        graph=graph_id(g),
                        mode=mode,
                        seed=seed,
                        trial=trial,
                        selected=j,
                        colors=best[j].tolist(),
                        energy=float(e[j]),
                        illegal=bad,
                        violations=None if bad else violations(args.task, g, best[j]),
                        solved=valid[j],
                        first=valid[0],
                        any_valid=any(valid),
                        seconds=seconds,
                        temperature_scale=scale,
                    )
                    if mode == "gate":
                        q = to_qubo(g, b, tables, p)
                        enc, matrix, factor = compile_int8(q)
                        bits = BITS[best[j]].ravel().astype(float)
                        spins = np.r_[bits * 2 - 1, np.ones(4)]
                        restored = enc.offset - spins @ matrix @ spins / factor
                        if not np.isclose(restored, e[j], rtol=0, atol=1e-8):
                            raise RuntimeError("matrix round-trip error")
                        row.update(spins=len(matrix), matrix_scale=factor)
                        if i == 0 and d == 4:
                            np.savez_compressed(
                                output / f"example-{n}.npz",
                                matrix=matrix,
                                scale=factor,
                                offset=enc.offset,
                                edges=g.edges,
                                n=n,
                            )
                    records.append(row)
                    scores[mode].append(row)
            for mode, rows in scores.items():
                summary["groups"][f"{n}-{d}-{mode}"] = dict(
                    total=len(rows),
                    solved=sum(r["solved"] for r in rows),
                    single=sum(r["first"] for r in rows),
                    any_valid=sum(r["any_valid"] for r in rows),
                    invalid=sum(r["illegal"] > 0 for r in rows),
                )
        print(args.task, args.run.name, n, flush=True)
    (output / "results.json").write_text(json.dumps(records))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
