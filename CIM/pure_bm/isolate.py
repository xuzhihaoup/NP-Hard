"""Check seed-17 training with all data and rule entry points closed after input construction."""

import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import train
from graph_coloring_cim import graph


def closed(*args, **kwargs):
    raise AssertionError("unexpected generator, data or judge access")


def main():
    for kind, steps, chains, tag in [
        ("graph", 400, 8, ""),
        ("smooth", 1000, 64, "long-"),
    ]:
        data = train.examples(kind)
        original = train.load(kind, 17, tag)
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(train, "OUT", Path(work)),
        ):
            with (
                patch.object(train, "examples", return_value=data),
                patch.object(train, "planted", closed),
                patch.object(graph, "rules", closed),
                patch.object(graph, "violations", closed),
                patch.object(train.np, "load", closed),
            ):
                train.train(kind, 17, steps, chains, 5, 0.03, tag)
            replica = train.load(kind, 17, tag)
            for name, param in original.state_dict().items():
                torch.testing.assert_close(
                    param, replica.state_dict()[name], rtol=0, atol=0
                )
            print(kind, "weights identical")


if __name__ == "__main__":
    main()
