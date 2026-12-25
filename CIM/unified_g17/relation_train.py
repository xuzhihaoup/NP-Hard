"""Single-task positive/negative-phase training with factorized gates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import FAMILIES, positives
from relations import RelationGate, VALUES, layout
from sampler import sample, kernel
from train import moments
from support_fit import warm_start, contrast_inputs, frequency_loss


class Problem:
    def __init__(self, instance, positive, rng, chains, absolute=True):
        self.geom = layout(instance, absolute)
        self.n = instance.width
        self.pos, self.ones = moments(positive, self.geom.ij)
        self.rng = rng
        self.tail = rng.integers(2, size=(chains, self.n), dtype=np.uint8)
        self.uses = 0

    def negative(self, gate, a, rho, keep):
        w = np.zeros((self.n, self.n), np.uint8)
        w[self.geom.ij] = gate
        w += w.T
        temp = np.ones((100 if self.uses == 0 else 5) + keep)
        self.tail, _, neg = sample(
            w, a, np.full(self.n, -a * rho), self.tail, temp, keep, self.rng
        )
        self.uses += 1
        return moments(neg, self.geom.ij)


def prepare(task, seed, chains, divisor=1, absolute=True):
    if divisor < 1:
        raise ValueError("positive divisor required")
    # Retain a prefix in each group. A group can have many different instances
    # (graphs), or many assignments on a single instance (boards).
    groups = defaultdict(list)
    for i, (key, instance, positive) in enumerate(positives(task)):
        groups[key].append((i, instance, positive))
    result = []
    for entries in groups.values():
        sub = []
        for i, instance, x in entries[: max(1, len(entries) // divisor)]:
            if len(entries) == 1:
                x = x[: max(1, len(x) // divisor)]
            rng = np.random.default_rng([seed, FAMILIES.index(task), i])
            sub.append(Problem(instance, x, rng, chains, absolute))
        result.append(sub)
    return result


def train(
    task,
    seed,
    steps,
    mode,
    root,
    device,
    lr=0.003,
    chains=16,
    keep=5,
    divisor=1,
    absolute=True,
):
    dest = root / f"{task}-{mode}-{seed}"
    if (dest / "final.pt").exists():
        raise FileExistsError(dest)
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    groups = prepare(task, seed, chains, divisor, absolute)
    model = RelationGate(absolute).to(device)
    if mode in ("balanced", "balanced_bm"):
        inputs = contrast_inputs(groups, device)
    if mode == "warm":
        status = warm_start(model, groups, steps, device)
        (dest / "warm.json").write_text(json.dumps(status, indent=2))
        torch.save(
            dict(
                model=model.state_dict(),
                config=dict(task=task, seed=seed, mode="support", absolute=absolute),
                step=steps,
            ),
            dest / "warm.pt",
        )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    config = dict(
        task=task,
        mode=mode,
        seed=seed,
        steps=steps,
        chains=chains,
        keep=keep,
        lr=lr,
        divisor=divisor,
        params=sum(p.numel() for p in model.parameters()),
        device=device,
        absolute=absolute,
    )
    saved = {}
    log = []
    start = time.monotonic()
    for step in range(steps):
        batch = [g[step % len(g)] for g in groups]
        key = tuple(id(p) for p in batch)
        if key not in saved:
            contexts = np.concatenate([p.geom.context for p in batch])
            starts = np.cumsum([0] + [len(p.geom.context) * VALUES for p in batch])
            index = np.concatenate(
                [p.geom.index + int(offset) for p, offset in zip(batch, starts)]
            )
            saved[key] = (
                torch.as_tensor(contexts, device=device),
                torch.as_tensor(index, device=device, dtype=torch.long),
            )
        opt.zero_grad(set_to_none=True)
        logits = model(*saved[key])
        prob = logits.sigmoid()
        gate = (logits > 0).float() + (prob - prob.detach())
        active = gate.detach().cpu().numpy().astype(np.uint8)
        a, rho = model.scalars()
        strength, ratio = float(a.detach()), float(rho.detach())
        pos, neg, reg = np.empty((3, len(active)), np.float32)
        offset = 0
        db = 0.0
        stats = []
        for obj in batch:
            stop = offset + len(obj.pos)
            part = slice(offset, stop)
            bits = active[part]
            pair, count = obj.negative(bits, strength, ratio, keep)
            pos[part] = obj.pos / obj.n
            neg[part] = pair / obj.n
            reg[part] = 0.01 / len(obj.pos)
            db += (obj.ones - count) / obj.n
            stats.append(
                [
                    bits.mean(),
                    count / obj.n,
                    obj.ones / obj.n,
                    obj.pos @ bits / obj.n,
                    np.mean(abs(obj.pos - pair)),
                ]
            )
            offset = stop
        pos, neg, reg = (torch.as_tensor(v, device=device) for v in (pos, neg, reg))
        # Baseline: identical G17 surrogate. Contrast variant: only change the
        # gradient of the gate, keeping the BM update for A and rho.
        if mode in ("bm", "warm"):
            k = a * gate
            loss = (k @ (pos - neg) + k.abs() @ reg - a * rho * db) / len(batch)
        elif mode in ("balanced", "balanced_bm"):
            k = a * (gate if mode == "balanced_bm" else gate.detach())
            bm = (k @ (pos - neg) + k.abs() @ reg - a * rho * db) / len(batch)
            # The factor here normalizes the auxiliary term to the number of
            # positive pair activations per bit, just as in the minibatch loss.
            loss = bm + pos.sum() / len(batch) * frequency_loss(model, inputs)
        elif mode in ("contrast", "ratio4", "ratio16"):
            k = a * gate.detach()
            bm = (k @ (pos - neg) + k.abs() @ reg - a * rho * db) / len(batch)
            # Logistic density-ratio fitting: remove high coactivation in negatives.
            weight = {"contrast": 1.0, "ratio4": 4.0, "ratio16": 16.0}[mode]
            loss = bm + (
                weight * (pos @ F.softplus(logits)) + neg @ F.softplus(-logits)
            ) / len(batch)
        elif mode in ("normalized", "shuffle", "regularized"):
            # A pair-level discriminator using continuous frequencies only. Preserve
            # the total mass of the negative pairs as the chain occupancy changes.
            # Shuffling the active bits is equivalent in expectation to spreading
            # the co-activations uniformly among all pairs of that instance.
            counts = [len(obj.pos) for obj in batch]
            noise = []
            for pos_i, neg_i in zip(pos.split(counts), neg.split(counts), strict=True):
                if mode == "normalized":
                    noise.append(neg_i * (pos_i.sum() / neg_i.sum().clamp_min(1e-8)))
                else:
                    noise.append(pos_i.mean().expand_as(pos_i))
            anchor = torch.cat(noise)
            # Keep the original BM surrogate for scalars. Regularized variant
            # sends both terms to the relation head.
            k = a * (gate if mode == "regularized" else gate.detach())
            bm = (k @ (pos - neg) + k.abs() @ reg - a * rho * db) / len(batch)
            loss = bm + (
                4 * (pos @ F.softplus(logits)) + anchor @ F.softplus(-logits)
            ) / len(batch)
        else:
            raise ValueError(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step == 0 or (step + 1) % 10 == 0 or step == steps - 1:
            values = np.mean(stats, axis=0).tolist()
            log.append(
                dict(
                    step=step + 1,
                    A_before=strength,
                    rho_before=ratio,
                    **dict(
                        zip(
                            [
                                "density",
                                "negative_rate",
                                "positive_rate",
                                "positive_conflicts_per_bit",
                                "moment_mae",
                            ],
                            values,
                        )
                    ),
                )
            )
        if (step + 1) % 200 == 0 or step == steps - 1:
            tag = "final" if step == steps - 1 else str(step + 1)
            torch.save(
                dict(model=model.state_dict(), config=config, step=step + 1),
                dest / f"{tag}.pt",
            )
            (dest / "history.json").write_text(
                json.dumps(dict(config=config, history=log), indent=2)
            )
    print(dest.name, round(time.monotonic() - start, 1), log[-1], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--task", choices=FAMILIES, required=True)
    cli.add_argument("--seeds", type=int, nargs="+", default=[17])
    cli.add_argument("--steps", type=int, default=1200)
    cli.add_argument("--divisor", type=int, default=1)
    cli.add_argument("--omit-position", action="store_true")
    cli.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "bm",
            "contrast",
            "ratio4",
            "ratio16",
            "warm",
            "normalized",
            "shuffle",
            "regularized",
            "balanced",
            "balanced_bm",
        ),
        default=["bm", "contrast"],
    )
    cli.add_argument("--output", type=Path, default=Path("outputs/relations"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("positive steps required")
    torch.set_num_threads(1)
    kernel()
    for seed in args.seeds:
        for mode in args.modes:
            train(
                args.task,
                seed,
                args.steps,
                mode,
                args.output,
                args.device,
                divisor=args.divisor,
                absolute=not args.omit_position,
            )
