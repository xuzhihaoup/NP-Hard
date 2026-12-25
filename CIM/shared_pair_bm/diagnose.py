"""Inspect all answers, not just sampled successes, on small training instances."""

import json
import numpy as np

from experiment import truth, expand, load, check_triples
from structures import SEEDS, OUT, TRIPLES, incidence


def main():
    output = {}
    for seed in SEEDS:
        model = load(OUT / "empirical-pool" / f"exact1-{seed}" / "model.pt")
        audit = []
        example = None
        with np.load(TRIPLES / f"seed-{seed}" / "positives.npz") as ds:
            for j in range(128):
                n = ds[f"exact1_{j}"].shape[1]
                t = ds[f"h{j}"]
                poly = expand(model, incidence(n, t, True))
                r = truth(poly, "exact1", t)
                audit.append(r)
                if not r["any"] and example is None:
                    c, b, w = poly
                    x = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)
                    e = c + x @ b + 0.5 * ((x @ w) * x).sum(1)
                    ok = check_triples("exact1", t, x) == 0
                    example = dict(
                        index=j,
                        triples=t.tolist(),
                        best_valid=x[np.argmin(np.where(ok, e, np.inf))]
                        .astype(int)
                        .tolist(),
                        invalid=x[e.argmin()].astype(int).tolist(),
                        valid_energy=r["lowest_valid"],
                        invalid_energy=r["lowest_invalid"],
                    )
        counts = {k: sum(r[k] for r in audit) for k in ("equal", "pure", "any")}
        output[seed] = dict(counts=counts, example=example, cases=audit)
        print(seed, counts, example)
    (OUT / "empirical-pool" / "train-counterexamples.json").write_text(
        json.dumps(output, indent=2)
    )


if __name__ == "__main__":
    main()
