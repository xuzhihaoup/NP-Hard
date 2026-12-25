"""Audit whether training needs task rules after construction of the positive data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
import signed_train as training
from graph_coloring_cim import graph
from nqueens_cim import problem


def blocked(*args, **kwargs):
    raise AssertionError("unexpected generation, file read or rule query")


def check(task):
    rows = list(training.data(task))
    target = training.BASE / f"{task}-calibrated-17"
    original, config = training.load_model(target)
    with TemporaryDirectory() as tmp:
        with (
            patch.object(training, "BASE", Path(tmp)),
            patch.object(training, "data", return_value=rows),
            patch.object(training, "examples", blocked),
            patch.object(training, "enumerate_solutions", blocked),
            patch.object(training.np, "load", blocked),
            patch.object(graph, "rules", blocked),
            patch.object(graph, "violations", blocked),
            patch.object(problem, "is_valid_board", blocked),
            patch.object(problem, "attack_pair_mask", blocked),
        ):
            training.run(**config)
        model, _ = training.load_model(Path(tmp) / target.name)
        for name, param in original.state_dict().items():
            torch.testing.assert_close(param, model.state_dict()[name], rtol=0, atol=0)
        if model.cuts != original.cuts:
            raise ValueError("calibration diverged")
        print(
            task,
            "retraining without rule access reproduced all parameters and thresholds",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=["queens", "graph", "sudoku"])
    check(cli.parse_args().task)
