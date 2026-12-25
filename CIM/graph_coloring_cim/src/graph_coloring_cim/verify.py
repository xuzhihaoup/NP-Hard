"""Recreate every held-out graph and check saved colours and energy against the original graph."""

import json
from collections import Counter
import numpy as np

from .model import project, unpack
from .experiment import graph_id
from .encoding import extend
from .graph import planted, violations, rules
from .sampling import energy


def verify(root):
    report = {}
    for task in ("standard", "typed"):
        seen = {}
        outputs = {}
        agg = {}
        for trial in (17, 29, 43):
            run = root / f"{task}-{trial}"
            weights = np.load(run / "model.npz")
            params = {
                "raw": unpack(weights["theta"]),
                "gate": project(weights["theta"]),
            }
            if not np.array_equal(params["gate"][1], np.eye(3)[rules(task)]):
                raise ValueError("gate does not match the evaluation rules")
            rows = json.loads((run / "evaluation/results.json").read_text())
            extra = json.loads((run / "long/results.json").read_text())
            for row in extra:
                if (row["n"], row["degree"]) != (250, 5):
                    raise ValueError("unexpected long trial")
                row["long"] = True
            rows.extend(extra)
            for r in rows:
                key = (r["n"], r["degree"], r["case"])
                n, d, i = key
                if key not in seen:
                    seen[key] = planted(task, n, d, [20261221, n, d, i])
                g, witness = seen[key]
                mode = r["mode"]
                long = r.get("long", False)
                tag = (key, mode, trial, long)
                if tag in outputs or r["trial"] != trial or r["graph"] != graph_id(g):
                    raise ValueError("duplicate or mismatched graph")
                x = np.array(r["colors"])
                legal = (
                    x.shape == (n,)
                    and (x >= 0).all()
                    and (x <= 2).all()
                    and violations(task, g, x) == 0
                )
                b, K = params[mode]
                f, ext, _ = extend(g, b, K)
                value, ref = energy(g, f, ext, np.stack([x, witness]))
                if (
                    legal != r["solved"]
                    or violations(task, g, witness) != 0
                    or abs(value - r["energy"]) > 1e-8
                ):
                    raise ValueError("wrong validity or energy")
                if mode == "gate" and (
                    ref != 0 or (value == 0) != legal or r["spins"] != 2 * n + 4
                ):
                    raise ValueError("inconsistent ground-state certificate")
                outputs[tag] = int(legal)
                if long:
                    previous = outputs[(key, mode, trial, False)]
                    agg.setdefault(f"{mode}/long", Counter()).update(
                        dict(
                            total=1,
                            solved=int(legal),
                            rescued=int(not previous and legal),
                            regressed=int(previous and not legal),
                        )
                    )
                    continue
                for name in (mode, f"{mode}/n{n}", f"{mode}/d{d}", f"{mode}/n{n}/d{d}"):
                    group = agg.setdefault(name, Counter())
                    group.update(
                        dict(
                            total=1,
                            solved=int(legal),
                            single=int(r["first"]),
                            any_valid=int(r["any_valid"]),
                            invalid=int(r["illegal"] > 0),
                            failures_below_witness=int(
                                not legal and value < ref - 1e-8
                            ),
                        )
                    )
        if len(outputs) != 1560 or len({graph_id(g) for g, _ in seen.values()}) != 240:
            raise ValueError("incomplete default experiment")
        report[task] = dict(groups=agg, distinct_graphs=len(seen))
        print(task, dict(agg["raw"]), dict(agg["gate"]))
    (root / "verified.json").write_text(json.dumps(report, indent=2))
