"""Positive-only diagnostic. Never used to initialize or supervise the BM experiments."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch

from data import FAMILIES, positives
from model import Gate, describe


def dataset(family):
    # Pair description is visible even if both bits were never simultaneously on.
    # Pool all observations with exactly the same input (including reversed port).
    observations = {}
    for _, inst, samples in positives(family):
        x, y = describe(inst, "full")
        s = samples.astype(np.float32)
        coactive = (s.T @ s)[np.triu_indices(inst.width, 1)] > 0
        for u, v, hit in zip(x, y, coactive, strict=True):
            a, b = u.tobytes(), v.tobytes()
            key = a + b if a <= b else b + a
            observations[key] = observations.get(key, False) or bool(hit)
    xy = np.frombuffer(b"".join(observations), dtype=np.float32).reshape(-1, 64).copy()
    occurred = np.asarray(list(observations.values()))
    return torch.from_numpy(xy), np.flatnonzero(occurred), np.flatnonzero(~occurred)


def train_probe(root, task, batches, seed, steps=1200):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Gate()
    opt = torch.optim.Adam(net.net.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    path = root / f"{task}-full-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    labels = torch.arange(512).ge(256).float().repeat(len(batches))
    for _ in range(steps):
        mini = []
        for x, on, off in batches.values():
            ids = np.r_[rng.choice(on, 256), rng.choice(off, 256)]
            mini.append(x[ids])
        u, v = torch.cat(mini).chunk(2, dim=1)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            net.logits(u, v), labels
        )
        loss.backward()
        opt.step()
        scheduler.step()
    scores = {}
    with torch.no_grad():
        for name, (x, on, off) in batches.items():
            u, v = x.chunk(2, dim=1)
            pred = net.logits(u, v) > 0
            scores[name] = dict(
                n_zero=len(off),
                n_seen=len(on),
                fp=int(pred[on].sum()),
                fn=int((~pred[off]).sum()),
            )
    conf = dict(
        seed=seed, task=task, features="full", steps=steps, protocol="positive_only"
    )
    torch.save(dict(state=net.state_dict(), config=conf, step=steps), path / "final.pt")
    (path / "probe.json").write_text(json.dumps(scores, indent=2))
    print(path.name, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=FAMILIES)
    p.add_argument("--output", type=Path, default=Path("outputs/probe"))
    args = p.parse_args()
    torch.set_num_threads(1)
    batches = {args.task: dataset(args.task)}
    for seed in (17, 29, 43):
        train_probe(args.output, args.task, batches, seed)
