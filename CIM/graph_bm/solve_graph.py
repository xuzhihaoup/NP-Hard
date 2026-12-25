"""Apply a trained checkpoint to an unseen unweighted undirected graph."""

import argparse
import json
from pathlib import Path

import numpy as np
from inference import infer
from model import load_model, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, help="Path of trained energy JSON")
    parser.add_argument("adjacency", type=Path, help="N by N .npy or .npz")
    parser.add_argument("--key", help="Graph key when reading an .npz archive")
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--sweeps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--export", type=Path, help="Save exact offline CIM inputs as .npz"
    )
    args = parser.parse_args()
    theta = load_model(args.model)
    loaded = np.load(args.adjacency, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded as f:
            if args.key is None:
                parser.error("--key is required with an .npz file")
            a = validate(f[args.key])
    else:
        a = validate(loaded)
    x, e = infer(a, theta, args.seed, args.chains, args.sweeps)
    result = dict(
        nodes=len(a), energy=e, ones=int(x.sum()), selected=np.flatnonzero(x).tolist()
    )
    if args.export:
        from export_cim import compile_graph

        matrix, scale, offset, refs = compile_graph(a, theta)
        np.savez_compressed(
            args.export, matrix=matrix, scale=scale, offset=offset, refs=refs
        )
        result.update(physical_spins=len(matrix), references=refs)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
