"""联合训练共享耦合网络。每个尺寸独立维护 Gibbs 链，每轮只更新一次参数。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch

from .multisize import DenseEnergy, SharedBM, bm_surrogate, geometry, moments
from .multisize_gibbs import MultisizeSampler
from .problem import enumerate_solutions
from .training import _atomic_json, _atomic_torch_save, binary_pseudolikelihood_nll


@dataclass(frozen=True)
class Config:
    group: str = "A"
    seed: int = 17
    steps: int = 200
    lr: float = 0.003
    l1: float | None = None
    chains: int = 15
    samples: int = 2000
    burn_in: int = 1000
    adaptation: int = 100
    save_every: int = 50

    def __post_init__(self):
        if self.group not in ("A", "B", "C", "D", "E", "G"):
            raise ValueError("unknown experiment group")
        if min(self.steps, self.chains, self.samples, self.save_every) < 1:
            raise ValueError("steps, chains, samples and save_every must be positive")
        if min(self.seed, self.burn_in, self.adaptation) < 0:
            raise ValueError("negative seed or warmup")
        # G 组只用 BM 正负相。旧 checkpoint 显式保存的 L1 仍按原值读取。
        if self.l1 is None:
            object.__setattr__(self, "l1", 0.0 if self.group == "G" else 0.01)
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.l1) or self.l1 < 0:
            raise ValueError("invalid learning rate or L1 weight")
        if self.group == "D":
            object.__setattr__(self, "l1", 0.0)

    @property
    def feature(self):
        return {"C": "offset", "E": "unbounded"}.get(self.group, "primitive")

    @property
    def sizes(self):
        return (8,) if self.group == "B" else (6, 7, 8, 9)

    def build_model(self) -> SharedBM:
        return SharedBM(self.feature, gated=self.group == "G")


class SizeBatch:
    """一个尺寸的正相缓存和持久链。单尺寸对照将四组独立链一起向量化。"""

    def __init__(self, n: int, config: Config):
        self.n = n
        self.grid = geometry(n, config.feature)
        self.positive = enumerate_solutions(n)
        self.pos_pair, self.pos_unary = moments(self.positive, self.grid.pairs)
        self.rng = np.random.default_rng([config.seed, n, 0])
        self.sampler = MultisizeSampler(
            chains=config.chains * (4 if config.group == "B" else 1),
            initial_burn_in_sweeps=config.burn_in,
            adaptation_sweeps=config.adaptation,
            samples_per_chain=config.samples,
        )

    def term(self, model: SharedBM, step: int, l1: float):
        k, b = model(self.n)
        energy = DenseEnergy(b.detach().numpy(), k.detach().numpy(), self.grid.pairs)
        batch = self.sampler.sample(
            energy, perturbations=self.sampler.chains, temperature=1.0, rng=self.rng, step=step
        )
        neg_pair, neg_unary = moments(batch.states, self.grid.pairs)
        pair_diff = self.pos_pair - neg_pair
        unary_diff = self.pos_unary - neg_unary
        term = bm_surrogate(k, b, pair_diff, unary_diff, l1)
        chain_states = batch.states.reshape(-1, self.sampler.chains, self.n**2)
        fields = batch.states @ energy.to_qubo().quadratic + energy.unary
        # 每 sweep 保留一次，前后两个状态的不同位恰好等于本 sweep 发生翻转的位。
        change = (chain_states[1:] != chain_states[:-1]).mean() if len(chain_states) > 1 else None
        info = batch.diagnostics
        metrics = {
            "samples": len(batch.states),
            "negative_mean_queen_count": info["mean_queen_count"],
            "negative_mean_energy_before_update": info["mean_energy"],
            "empty_rate": info["all_zero_retained_rate"],
            "unique_states": info["unique_retained_states"],
            "bit_lag1": info["mean_bit_lag1_correlation"],
            "bit_ess": info["bit_lag1_ess_total"],
            "queen_lag1": info["mean_queen_count_lag1_correlation"],
            "queen_ess": info["queen_count_lag1_ess_total"],
            "bit_change_rate": float(change) if change is not None else None,
            "bias_gradient_before_normalization": unary_diff.sum().item(),
            "pair_mae": pair_diff.abs().mean().item(),
            "unary_mae": unary_diff.abs().mean().item(),
            "mean_abs_K": k.detach().abs().mean().item(),
            "max_abs_K": k.detach().abs().max().item(),
            "max_abs_field": float(np.max(np.abs(fields))),
            "single_site_visits": (
                info["warmup_sweeps_executed"] * self.sampler.chains + len(batch.states)
            )
            * self.n**2,
        }
        return term, metrics


SCHEMA = "nqueens-shared-bm-v1"


def load_model(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("expected a shared BM checkpoint")
    config = Config(**saved["config"])
    model = config.build_model()
    model.load_state_dict(saved["model"])
    return model.eval(), config, saved["completed_steps"]


def train(config: Config, output: Path, *, resume=False, limit=None, logger=None):
    """latest.pt 是恢复依据，完整更新后才提交四组链和 RNG 的状态。"""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    if resume != latest.exists():
        raise ValueError("resume requires latest.pt, use a fresh directory for a new run")
    torch.manual_seed(config.seed)
    model = config.build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    batches = {n: SizeBatch(n, config) for n in config.sizes}
    history = []
    if resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["schema"] != SCHEMA or saved["config"] != asdict(config):
            raise ValueError("resume configuration differs from checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        if len(history) != saved["completed_steps"]:
            raise ValueError("incomplete history")
        for n, batch in batches.items():
            batch.sampler.load_state_dict(saved["chains"][n])
            batch.rng.bit_generator.state = saved["rng"][n]
        torch.set_rng_state(saved["torch_rng"])
    elif any(output.glob("*.pt")):
        raise ValueError("output already contains model artifacts")

    def save():
        snapshot = dict(
            schema=SCHEMA,
            config=asdict(config),
            model=model.state_dict(),
            completed_steps=len(history),
        )
        if history and (len(history) % config.save_every == 0 or len(history) == config.steps):
            _atomic_torch_save(snapshot, output / f"step_{len(history):04d}.pt")
        if len(history) == config.steps:
            _atomic_torch_save(snapshot, output / "model.pt")
        _atomic_torch_save(
            dict(
                **snapshot,
                optimizer=optimizer.state_dict(),
                history=history,
                chains={n: batch.sampler.state_dict() for n, batch in batches.items()},
                rng={n: batch.rng.bit_generator.state for n, batch in batches.items()},
                torch_rng=torch.get_rng_state(),
            ),
            latest,
        )
        _atomic_json(
            dict(
                config=asdict(config),
                completed_steps=len(history),
                complete=len(history) == config.steps,
                history=history,
            ),
            output / "metrics.json",
        )

    if not resume:
        save()
    stop = config.steps if limit is None else min(config.steps, len(history) + limit)
    for step in range(len(history), stop):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        terms, per_size = [], {}
        for n, batch in batches.items():
            term, metrics = batch.term(model, step, config.l1)
            terms.append(term)
            per_size[f"n{n}"] = metrics
        surrogate = torch.stack(terms).mean()
        surrogate.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        hidden_norm = float(model.net[0].weight.grad.norm())
        optimizer.step()
        for n, batch in batches.items():
            after = model.energy(n)
            metrics = per_size[f"n{n}"]
            metrics["positive_mean_energy_after_update"] = float(
                after.evaluate(batch.positive).mean()
            )
            metrics["pseudolikelihood_nll"] = binary_pseudolikelihood_nll(after, batch.positive)
            if model.gated:
                metrics["active_edge_fraction"] = float((after.pair_costs > 0).mean())
        record = dict(
            step=step + 1,
            grad_norm=float(norm),
            hidden_grad_norm=hidden_norm,
            bias=float(after.unary[0]),
            surrogate=surrogate.item(),
            sizes=per_size,
            seconds=time.perf_counter() - start,
        )
        if model.gated:
            strength, ratio = model.gate_parameters()
            record["strength"] = strength.item()
            record["reward_ratio"] = ratio.item()
        history.append(record)
        save()
        if logger:
            logger(record)
        summary = " ".join(
            f"{n} Q={v['negative_mean_queen_count']:.2f} PL={v['pseudolikelihood_nll']:.4f}"
            for n, v in per_size.items()
        )
        print(f"{step + 1}/{config.steps}  {summary}  {record['seconds']:.2f}s", flush=True)
    return history
