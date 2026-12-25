"""Local full-batch BM training on small graph solutions."""

import argparse
import json
from time import perf_counter

import numpy as np
from instances import TASKS, SEEDS, exact_labels, train_graphs, states
from model import OUT, FEATURES, statistics, fit_adam, codebook, FullBM


def train(seed):
    root = OUT / f"seed-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    label_rng = np.random.default_rng([415, seed])
    control_rng = np.random.default_rng([487, seed])
    bank = []
    graphs = []
    for a in train_graphs(seed):
        labels, _ = exact_labels(a, label_rng)
        graphs.append((a, labels))
        bank.append(statistics(a, states(len(a))))
    np.savez_compressed(
        root / "train.npz",
        **{
            f"{n}_adj": np.stack([a for a, _ in graphs if len(a) == n])
            for n in sorted({len(a) for a, _ in graphs})
        },
        **{
            f"{n}_{t}": np.stack([y[t] for a, y in graphs if len(a) == n])
            for t in TASKS
            for n in sorted({len(a) for a, _ in graphs})
        },
    )
    candidates = codebook()
    logz = None
    for task in TASKS:
        for control in [False, True]:
            obs = [
                statistics(a, control_rng.permutation(y[task]) if control else y[task])[
                    0
                ]
                for a, y in graphs
            ]
            bm = FullBM(bank, obs)
            if logz is None:
                logz = bm.normalizers(candidates)
            # The shared feature bank depends only on adjacency. Each task gets its own fit.
            losses = candidates @ bm.pos + logz
            index = losses.argmin()
            theta = candidates[index]
            exact, g = bm.phase(theta)
            np.testing.assert_allclose(losses[index], exact, atol=1e-10)
            info = dict(
                task=task,
                seed=seed,
                graphs=len(graphs),
                features=list(FEATURES),
                temperature=1,
                permuted_labels=control,
                positive_moments=bm.pos.tolist(),
            )
            record = dict(
                **info,
                theta=theta.tolist(),
                nll=exact,
                search_size=len(candidates),
                runner_up_gap=float(np.partition(losses, 1)[1] - exact),
                negative_moments=(bm.pos - g).tolist(),
            )
            dest = root / task
            dest.mkdir(exist_ok=True)
            name = "shuffle" if control else "integer"
            (dest / f"{name}.json").write_text(json.dumps(record, indent=2))
            print(seed, task, name, theta, round(exact, 6), flush=True)
            if not control:
                continuous, history = fit_adam(bm)
                (dest / "continuous.json").write_text(
                    json.dumps(
                        dict(
                            **info,
                            theta=continuous.tolist(),
                            nll=history[-1]["nll"],
                            optimizer="Adam",
                            steps=1000,
                            lr=0.08,
                            history=history,
                        ),
                        indent=2,
                    )
                )
                print(
                    seed,
                    task,
                    "continuous",
                    continuous.round(4),
                    round(history[-1]["nll"], 6),
                    flush=True,
                )
    print("finished", seed, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    for seed in p.parse_args().seeds:
        train(seed)
