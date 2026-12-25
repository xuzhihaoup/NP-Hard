"""Independent checks on frozen weights. Rule information is confined to scoring."""

import argparse
import json
import numpy as np
import torch

from train import OUT, load
from cases import judge, peers, puzzles
from search import low_energy, beam


def certificate(p, v, d):
    # Every legal board has unequal digits at all true peers. Non-peers
    # may contribute the maximum, even though this bound can be very loose.
    peer = peers(d)
    off = v[~np.eye(d, dtype=bool)]
    upper = 8 * (p[peer].sum() * off.max() + p[~peer].sum() * v.max())
    # Each invalid board has at least one peer pair with matching digits.
    lower = 8 * p[peer].min() * v.diagonal().min()
    if (p < 0).any() or (v < 0).any():
        raise ValueError("certificate requires nonnegative factors")
    return dict(
        legal_upper=float(upper),
        illegal_lower=float(lower),
        gap=float(lower - upper),
        peers=int(peer.sum()),
        max_other=float(p[~peer].max()),
        max_offdiag=float(off.max()),
    )


@torch.no_grad()
def run(seed, confirm):
    torch.set_num_threads(1)
    model = load("smooth", seed, "long-")
    mode = "confirm" if confirm else "development"
    report = {}
    for d in (4, 9, 16, 25, 36):
        p, v = (z.numpy() for z in model.factors(d))
        info = certificate(p, v, d)
        print(seed, d, info["legal_upper"], info["illegal_lower"], flush=True)
        report[d] = dict(certificate=info)
        if d > 16:
            continue
        results = []
        for num, given, answer in puzzles(d, confirm):
            x, cost, visits = low_energy(8 * p, v, given)
            good = x is not None and judge(x, given, d)
            result = dict(
                id=int(num),
                valid=good,
                matched=bool(np.array_equal(x, answer)),
                energy=cost,
                visited=visits,
                solution=x.tolist() if x is not None else None,
            )
            if confirm:
                y, value = beam(8 * p, v, given, 128)
                result.update(
                    beam_valid=judge(y, given, d),
                    beam_energy=value,
                    beam_solution=y.tolist(),
                )
            results.append(result)
        report[d].update(cases=results)
        print(
            mode,
            seed,
            d,
            sum(r["valid"] for r in results),
            len(results),
            "max visits",
            max(r["visited"] for r in results),
            flush=True,
        )
        (OUT / f"long-smooth-{seed}" / f"{mode}.json").write_text(
            json.dumps(report, indent=1)
        )
    (OUT / f"long-smooth-{seed}" / f"{mode}.json").write_text(
        json.dumps(report, indent=1)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--confirm", action="store_true")
    run(**vars(cli.parse_args()))
