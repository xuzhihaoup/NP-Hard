"""Re-evaluate selected models on disjoint problems; same gate, sampler and budget for all."""

import json
import argparse
from pathlib import Path
import torch
from data import FAMILIES
from evaluate import load, test_family
from evaluation import examples
from model import predict


def fresh(root, task):
    selection = json.loads((root / "selection" / f"{task}.json").read_text())
    old = list(examples(task))
    new = list(examples(task, True))

    def identity(ex):
        if ex.graph is not None:
            return ex.inst.width, ex.graph.edges.tobytes()
        return ex.inst.width, ex.fixed.tobytes()

    assert not set(map(identity, old)) & set(map(identity, new))
    results = []
    for row in selection["selected"]:
        model, config = load(root / row["path"])
        assert config["task"] == task and config["seed"] == row["seed"]
        a, rho = map(float, model.scalars())
        records = test_family(
            new,
            lambda inst: predict(model, inst, config["features"]),
            a,
            rho,
            row["seed"],
            20,
            100,
        )
        results.append(
            dict(used=row, records=records, solved=sum(r["valid"] for r in records))
        )
    (root / "selection" / f"{task}-fresh.json").write_text(json.dumps(results))
    print(task, [r["solved"] for r in results], len(new), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=FAMILIES)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        fresh(args.root, args.task)
