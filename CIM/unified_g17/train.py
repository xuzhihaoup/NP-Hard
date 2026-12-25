"""Unified G17 training. Only instance fields and positive binary states enter the loss."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from data import FAMILIES, positives
from model import FEATURES, Gate, describe, fit_counts, save_counts
from sampler import kernel, sample


def moments(states, ij):
    x = states.astype(np.float32)
    return (x.T @ x)[ij] / len(x), float(x.sum() / len(x))


class Batch:
    def __init__(self, instance, positive, mode, chains, seed, device, counts=None):
        self.n = instance.width
        if (
            positive.ndim != 2
            or positive.shape[1] != self.n
            or not np.isin(positive, (0, 1)).all()
        ):
            raise ValueError("invalid positive states")
        self.ij = np.triu_indices(self.n, 1)
        self.x, self.back = (
            torch.as_tensor(z, device=device) for z in describe(instance, mode, counts)
        )
        self.pos, self.pos_count = moments(positive, self.ij)
        self.rng = np.random.default_rng(seed)
        self.state = self.rng.integers(2, size=(chains, self.n), dtype=np.uint8)
        self.uses = 0

    def stats(self, gate, a, rho, keep):
        w = np.zeros((self.n, self.n), dtype=np.uint8)
        w[self.ij] = gate
        w += w.T
        temps = np.ones((100 if not self.uses else 5) + keep)
        self.state, _, neg = sample(
            w, a, np.full(self.n, -a * rho), self.state, temps, keep, self.rng
        )
        self.uses += 1
        pair, count = moments(neg, self.ij)
        return self.pos - pair, self.pos_count - count, count


def groups_for(task, mode, seed, chains, device, counts=None):
    if task not in FAMILIES:
        raise ValueError("choose one task")
    blocks = defaultdict(list)
    for idx, (group, inst, pos) in enumerate(positives(task)):
        sub_seed = [seed, FAMILIES.index(task), idx]
        blocks[group].append(Batch(inst, pos, mode, chains, sub_seed, device, counts))
    return [(task, items, 1 / len(blocks)) for items in blocks.values()]


def train(
    root,
    task,
    mode,
    seed,
    device,
    steps,
    chains,
    keep,
    lr,
    l1,
    cosine=False,
    pair_norm=False,
):
    path = root / f"{task}-{mode}-{seed}"
    if (path / "final.pt").exists():
        raise FileExistsError(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    counts = fit_counts(positives(task)) if mode == "evidence" else None
    if counts is not None:
        save_counts(path / "counts.npz", counts)
    model = Gate(counts).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    groups = groups_for(task, mode, seed, chains, device, counts)
    config = dict(
        task=task,
        features=mode,
        seed=seed,
        steps=steps,
        chains=chains,
        keep=keep,
        lr=lr,
        l1=l1,
        device=str(device),
        cosine=cosine,
        pair_norm=pair_norm,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        if cosine
        else None
    )
    history = []
    start = time.monotonic()
    for step in range(steps):
        # Run every deterministic size group on each step. Rotate through graph instances.
        batch = [
            (name, items[step % len(items)], weight) for name, items, weight in groups
        ]
        x, y = (
            torch.cat([getattr(obj, key) for _, obj, _ in batch])
            for key in ("x", "back")
        )
        optimizer.zero_grad(set_to_none=True)
        gate = model(x, y)
        a, rho = model.scalars()
        strength, ratio = float(a.detach()), float(rho.detach())
        gates = gate.detach().cpu().numpy().astype(np.uint8)
        delta = np.empty(len(gates), np.float32)
        reg = np.empty_like(delta)
        singles = 0.0
        at = 0
        logs = defaultdict(list)
        for name, obj, weight in batch:
            # Diagnostic only. Rescale the entire instance contribution, including its
            # regularizer, by the ratio of the number of vertices to unordered pairs.
            if pair_norm:
                weight *= obj.n / len(obj.pos)
            j = at + len(obj.pos)
            g = gates[at:j]
            diff, db, count = obj.stats(g, strength, ratio, keep)
            delta[at:j] = weight * diff / obj.n
            reg[at:j] = l1 * weight / len(diff)
            singles += weight * db / obj.n
            logs[name].append(
                [
                    float(g.mean()),
                    count / obj.n,
                    obj.pos_count / obj.n,
                    float(np.mean(np.abs(diff))),
                ]
            )
            at = j
        k = gate * a
        loss = (
            k @ torch.as_tensor(delta, device=device)
            - a * rho * singles
            + k.abs() @ torch.as_tensor(reg, device=device)
        )
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=True
        )
        optimizer.step()
        if schedule is not None:
            schedule.step()
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
            row = dict(
                step=step + 1,
                A_before=strength,
                rho_before=ratio,
                grad_norm=float(grad),
                metrics={
                    f: dict(
                        zip(
                            (
                                "edge_fraction",
                                "negative_rate",
                                "positive_rate",
                                "moment_mae",
                            ),
                            np.mean(items, axis=0).tolist(),
                        )
                    )
                    for f, items in logs.items()
                },
            )
            history.append(row)
        if (step + 1) % 100 == 0 or step + 1 == steps:
            tag = "final" if step + 1 == steps else str(step + 1)
            torch.save(
                dict(state=model.state_dict(), config=config, step=step + 1),
                path / f"{tag}.pt",
            )
            (path / "history.json").write_text(
                json.dumps(dict(config=config, history=history), indent=2)
            )
            print(
                path.name,
                step + 1,
                round(time.monotonic() - start, 2),
                {f: round(v["edge_fraction"], 4) for f, v in row["metrics"].items()},
                flush=True,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("outputs/first"))
    p.add_argument(
        "--task",
        choices=FAMILIES,
        required=True,
        help="one independent fit with a fresh optimizer",
    )
    p.add_argument("--features", nargs="+", choices=FEATURES, default=["full"])
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--chains", type=int, default=16)
    p.add_argument("--keep", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--l1", type=float, default=0.01)
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--pair-norm", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = p.parse_args()
    if min(args.chains, args.keep, args.steps) < 1:
        p.error("positive budgets required")
    torch.set_num_threads(1)
    kernel()
    for seed in args.seeds:
        for mode in args.features:
            train(
                args.output,
                args.task,
                mode,
                seed,
                args.device,
                args.steps,
                args.chains,
                args.keep,
                args.lr,
                args.l1,
                args.cosine,
                args.pair_norm,
            )


if __name__ == "__main__":
    main()
