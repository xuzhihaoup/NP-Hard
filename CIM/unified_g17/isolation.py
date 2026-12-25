"""Repeat training on materialized positive examples with data/validation functions disabled."""

from pathlib import Path
import argparse
import tempfile
from unittest.mock import patch

import torch
import relation_train
from data import positives


def repeat(root, task, seed):
    examples = list(positives(task))
    ref = root / f"{task}-balanced_bm-{seed}" / "final.pt"
    original = torch.load(ref, weights_only=True, map_location="cpu")

    def deny(*args, **kwargs):
        raise AssertionError("training accessed a generator or evaluator")

    def training_only(name):
        assert name == task
        return iter(examples)

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(relation_train, "positives", training_only),
        patch("graph_coloring_cim.graph.planted", deny),
        patch("graph_coloring_cim.graph.rules", deny),
        patch("graph_coloring_cim.graph.violations", deny),
        patch("cram_sudoku.data.sudoku_peer_mask", deny),
        patch("cram_sudoku.data.is_valid_solution", deny),
        patch("evaluation.examples", deny),
        patch("evaluation.target", deny),
        patch("numpy.load", deny),
        patch("torch.load", deny),
        patch("relation_train.warm_start", deny),
    ):
        # Loading saved state is deliberately disabled until the new fit is finished.
        relation_train.train(
            task, seed, original["step"], "balanced_bm", Path(tmp), "cpu"
        )
        new = (Path(tmp) / ref.parent.name / "final.pt").read_bytes()
    from io import BytesIO

    copy = torch.load(BytesIO(new), map_location="cpu", weights_only=True)
    assert set(original["model"]) == set(copy["model"])
    assert all(torch.equal(x, copy["model"][k]) for k, x in original["model"].items())
    print(
        task, seed, "identical parameters with rules and existing weights inaccessible"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("color", "sudoku"))
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--root", type=Path, default=Path("outputs/relations"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    repeat(args.root, args.task, args.seed)
