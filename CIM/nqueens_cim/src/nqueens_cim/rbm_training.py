"""S5 RBM 解析正相与本地持久分块 Gibbs 训练。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch

from .gibbs_sampling import _bit_lag1_correlations, _lag1_ess
from .rbm import (
    ENCODINGS,
    VARIANTS,
    S5RBM,
    decode,
    float_params,
    free_energy,
    positives,
    sample_bits,
    surrogate,
)
from .training import _atomic_json, _atomic_torch_save


@dataclass(frozen=True)
class Config:
    sizes: tuple[int, ...] = (6, 7, 8, 9)
    channels: int = 4
    seed: int = 17
    steps: int = 200
    lr: float = 0.003
    l1: float = 0.0
    chains: int = 15
    samples: int = 2000
    burn_in: int = 1000
    adaptation: int = 100
    save_every: int = 50
    variant: str = "plain"
    encoding: str = "binary"

    def __post_init__(self):
        if self.variant not in VARIANTS or self.encoding not in ENCODINGS:
            raise ValueError("unknown RBM variant or column encoding")
        if (
            not self.sizes
            or len(set(self.sizes)) != len(self.sizes)
            or any(n < 4 or n > 12 for n in self.sizes)
        ):
            raise ValueError("training needs distinct enumerable board sizes 4..12")
        if (
            min(self.channels, self.steps, self.chains, self.samples, self.save_every)
            < 1
        ):
            raise ValueError("invalid training budget")
        if min(self.seed, self.burn_in, self.adaptation) < 0:
            raise ValueError("invalid seed or warmup")
        if (
            not math.isfinite(self.lr)
            or self.lr <= 0
            or not math.isfinite(self.l1)
            or self.l1 < 0
        ):
            raise ValueError("invalid learning rate or L1")


class PersistentBatch:
    """每个尺寸保存一组可见链尾。下一步从该状态采 h，再采 v。"""

    def __init__(self, n, config):
        self.n = n
        self.config = config
        self.data = positives(n, config.encoding)
        self.rng = np.random.default_rng([config.seed, n, 0])
        self.v = self.rng.integers(2, size=(config.chains, self.data.shape[1])).astype(
            float
        )

    def sample(self, params, step):
        w, b, c = float_params(params)
        cfg = self.config
        warmup = cfg.burn_in if step == 0 else cfg.adaptation
        v = self.v
        visible = np.empty((cfg.samples, cfg.chains, len(b)))
        hidden = np.empty((cfg.samples, cfg.chains, len(c)))
        for sweep in range(warmup + cfg.samples):
            h = sample_bits(v @ w + c, self.rng)
            v = sample_bits(h @ w.T + b, self.rng)
            if sweep >= warmup:
                visible[sweep - warmup] = v
                hidden[sweep - warmup] = h
        self.v = v
        return visible, hidden

    def term(self, model, step):
        params = model(self.n)
        samples, hidden = self.sample(params, step)
        v = torch.from_numpy(samples.reshape(-1, samples.shape[-1]))
        h = torch.from_numpy(hidden.reshape(-1, hidden.shape[-1]))
        loss, (dw, db, dc) = surrogate(params, self.data, v, self.config.l1)
        with torch.no_grad():
            w, b, c = params
            rho = _bit_lag1_correlations(samples)
            prob = torch.sigmoid(-(v @ w + c))
            # 实际联合样本与按 v 重算的条件交叉矩均记录，训练采用后者。
            metrics = {
                "samples": len(v),
                "W_mae": dw.abs().mean().item(),
                "B_mae": db.abs().mean().item(),
                "C_mae": dc.abs().mean().item(),
                "sampled_vs_conditional_W_mae": (v.T @ (h - prob) / len(v))
                .abs()
                .mean()
                .item(),
                "hidden_activation": h.mean().item(),
                "hidden_saturation": ((prob < 0.01) | (prob > 0.99))
                .double()
                .mean()
                .item(),
                "visible_lag1": float(rho.mean()),
                "visible_ess_ar1": float(_lag1_ess(self.config.samples, rho).sum()),
                "negative_out_of_range": float(
                    (decode(v.numpy(), self.n, self.config.encoding) >= self.n)
                    .any(1)
                    .mean()
                ),
                "bit_activation": v.reshape(-1, self.n, (self.n - 1).bit_length())
                .mean((0, 1))
                .tolist(),
                "negative_joint_energy": (v @ b + ((v @ w + c) * h).sum(1))
                .mean()
                .item(),
                "positive_free_energy": free_energy(self.data, w, b, c).mean().item(),
            }
        return loss, metrics


@torch.no_grad()
def pseudolikelihood(data, params):
    """只作监控。逐位翻转比较可见自由能，分块控制中间矩阵大小。"""
    w, b, c = params
    total = 0.0
    for x in data.split(256):
        field = x @ w + c
        diff = 1 - 2 * x
        flipped = field[:, None, :] + diff[:, :, None] * w
        cost = diff * b + torch.nn.functional.softplus(-field).sum(-1, keepdim=True)
        cost -= torch.nn.functional.softplus(-flipped).sum(-1)
        total += torch.nn.functional.softplus(-cost).sum().item()
    return total / data.numel()


SCHEMA = "nqueens-binary-rbm-s5-v1"


def load_model(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("expected S5 binary RBM")
    config = Config(**saved["config"])
    model = S5RBM(config.channels, config.variant, config.encoding)
    model.load_state_dict(saved["model"])
    return model.eval(), config, saved["completed_steps"]


def train(
    config: Config,
    output: Path,
    *,
    resume=False,
    limit=None,
    logger=None,
    checkpoint_every=1,
):
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    if resume != latest.is_file() or (not resume and any(output.glob("*.pt"))):
        raise ValueError(
            "use --resume with an existing run, or choose a fresh directory"
        )
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    torch.manual_seed(config.seed)
    model = S5RBM(config.channels, config.variant, config.encoding)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    batches = {n: PersistentBatch(n, config) for n in config.sizes}
    history = []
    if resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["schema"] != SCHEMA or Config(**saved["config"]) != config:
            raise ValueError("checkpoint and requested run differ")
        history = saved["history"]
        if len(history) != saved["completed_steps"]:
            raise ValueError("inconsistent history")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for n, batch in batches.items():
            batch.v = saved["tails"][n].numpy()
            batch.rng.bit_generator.state = saved["rng"][n]
        torch.set_rng_state(saved["torch_rng"])

    def save():
        payload = dict(
            schema=SCHEMA, completed_steps=len(history), config=asdict(config)
        )
        snapshot = dict(**payload, model=model.state_dict())
        if history and (
            len(history) % config.save_every == 0 or len(history) == config.steps
        ):
            _atomic_torch_save(snapshot, output / f"step_{len(history):04d}.pt")
        if len(history) == config.steps:
            _atomic_torch_save(snapshot, output / "model.pt")
        _atomic_torch_save(
            dict(
                **snapshot,
                optimizer=optimizer.state_dict(),
                history=history,
                tails={n: torch.from_numpy(batch.v) for n, batch in batches.items()},
                rng={n: batch.rng.bit_generator.state for n, batch in batches.items()},
                torch_rng=torch.get_rng_state(),
            ),
            latest,
        )
        _atomic_json(
            dict(
                **payload,
                complete=len(history) == config.steps,
                history=history,
                remote_tasks_used=0,
            ),
            output / "metrics.json",
        )

    if not resume or len(history) == config.steps:
        save()
    stop = config.steps if limit is None else min(config.steps, len(history) + limit)
    for step in range(len(history), stop):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        terms, metrics = [], {}
        for n, batch in batches.items():
            term, metrics[f"n{n}"] = batch.term(model, step)
            terms.append(term)
        proxy = torch.stack(terms).mean()
        proxy.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=True
        )
        optimizer.step()
        for n, batch in batches.items():
            with torch.no_grad():
                params = model(n)
                pl = pseudolikelihood(batch.data, params)
                if not math.isfinite(pl):
                    raise FloatingPointError(
                        f"nonfinite pseudolikelihood at step {step + 1}, N={n}"
                    )
                metrics[f"n{n}"]["pl_nll_after_update"] = pl
        record = dict(
            step=step + 1,
            sizes=metrics,
            gradient_norm=float(norm),
            surrogate=proxy.item(),
            seconds=time.perf_counter() - start,
        )
        history.append(record)
        # 长训练可减少重写完整历史的次数，独立评估快照和本次调用末步始终保存。
        if (
            len(history) in (1, stop)
            or len(history) % checkpoint_every == 0
            or len(history) % config.save_every == 0
        ):
            save()
        if logger:
            logger(record)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == stop:
            status = " ".join(
                f"{k} PL={v['pl_nll_after_update']:.5f}" for k, v in metrics.items()
            )
            print(
                f"{step + 1}/{config.steps} {status} {record['seconds']:.3f}s",
                flush=True,
            )
    return history
