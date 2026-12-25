"""Independent exact maximum likelihood fits; positive data are arrays of solutions."""

import json
import argparse
import numpy as np
from energy import OUT, Exact, features, fit_continuous, grid
from data import TASKS, SEEDS, states, train_inputs


def train(seed):
    root = OUT / f"seed-{seed}"
    root.mkdir(exist_ok=True, parents=True)
    archive = {}
    hist = []
    pos = {task: [] for task in TASKS}
    controls = {task: [] for task in TASKS}
    control_rng = np.random.default_rng([3701, seed])
    for j, (n, t, labels) in enumerate(train_inputs(seed)):
        archive[f"h{j}"] = t
        x = states(n)
        f = features(n, t, x)
        hist.append(np.unique(f, axis=0, return_counts=True))
        for task in TASKS:
            y = labels[task]
            archive[f"{task}_{j}"] = y
            pos[task].append(features(n, t, y).mean(0))
            controls[task].append(
                features(n, t, y[:, control_rng.permutation(n)]).mean(0)
            )
    np.savez_compressed(root / "positives.npz", **archive)
    bm = Exact(hist)
    all_codes = grid(True)
    norms = bm.normalizers(all_codes)
    for task in TASKS:
        folder = root / task
        folder.mkdir(exist_ok=True)
        for ext, tag in ((False, "A"), (True, "B")):
            mask = (all_codes[:, 2] == 0) if not ext else np.ones(len(all_codes), bool)
            codes = all_codes[mask]
            for control, observations in ((False, pos[task]), (True, controls[task])):
                target = np.mean(observations, axis=0)
                loss = codes @ target + norms[mask]
                k = int(loss.argmin())
                theta = codes[k]
                z, neg = bm.phase(theta)
                np.testing.assert_allclose(loss[k], target @ theta + z, atol=1e-10)
                cfg = dict(
                    task=task,
                    seed=seed,
                    variant=tag,
                    graphs=len(hist),
                    temperature=1,
                    features=["active_incidences", "coactive_pairs", "active_bits"],
                    shuffled=control,
                    positive_moments=target.tolist(),
                )
                info = dict(
                    **cfg,
                    theta=theta.tolist(),
                    nll=loss[k],
                    negative_moments=neg.tolist(),
                    candidates=len(codes),
                    runner_up_gap=float(np.partition(loss, 1)[1] - loss[k]),
                )
                key = tag + ("_shuffle" if control else "")
                (folder / f"{key}.json").write_text(json.dumps(info, indent=2))
                print(seed, task, key, theta, round(loss[k], 6), flush=True)
                if not control:
                    w, history = fit_continuous(bm, target, ext)
                    record = dict(
                        **cfg, theta=w.tolist(), history=history, nll=history[-1]["nll"]
                    )
                    (folder / f"{tag}_adam.json").write_text(
                        json.dumps(record, indent=2)
                    )
                    print(seed, task, tag + "_adam", w.round(5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    for seed in p.parse_args().seeds:
        train(seed)
