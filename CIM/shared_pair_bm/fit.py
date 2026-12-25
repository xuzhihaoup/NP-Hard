"""Same signed, gated BM and same PCD training for every dataset."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import numpy as np
import torch

from structures import OUT, TASKS, batches
from signed_train import (
    SignedBM,
    Batch,
    Graph,
    Sampler,
    moments,
    unary_moments,
    cut,
    ste,
)

WARMUP = 1000
STEPS = 1200


class SizeBatch(Batch):
    """Share one forward and Gibbs call by packing disjoint graphs of a common size."""

    def __init__(self, n, examples, chains, seed, shuffle=False):
        self.n = n
        self.d = 2
        width = examples[0][0].n
        if any(s.n != width for s, y in examples):
            raise ValueError("a batch must have equal-size instances")
        self.rng = np.random.default_rng([seed, n])
        self.x = self.rng.integers(2, size=(chains, width * len(examples)))
        control = np.random.default_rng([3029, seed, n])
        self.inputs = examples[0][0].features
        if examples[0][0].counts is None:
            self.inp, lookup = torch.unique(
                torch.cat([s.features for s, _ in examples]), dim=0, return_inverse=True
            )
            self.inputs = self.inp
            self.nt = len(self.inp)
        else:
            assert all(torch.equal(s.features, self.inputs) for s, _ in examples)
            hist, lookup = torch.unique(
                torch.cat([s.counts for s, _ in examples]), dim=0, return_inverse=True
            )
            self.nt = len(hist)
            self.inp = (self.inputs, hist)
        self.pos_b = torch.zeros(2, dtype=torch.double)
        self.pos_k = torch.zeros((self.nt, 2, 2), dtype=torch.double)
        graphs = []
        start = 0
        for j, (s, y) in enumerate(examples):
            if shuffle:
                y = y[:, control.permutation(width)]
            ids = lookup[start + s.group].numpy()
            start += len(s.features if s.counts is None else s.counts)
            e = np.column_stack((s.pairs, ids))
            local = Graph(width, e)
            # Average over solutions inside each instance before combining instances.
            self.pos_b += unary_moments(y, 2)
            self.pos_k += moments(local, y, 2, self.nt)
            e[:, :2] += j * width
            graphs.append(e)
        self.graph = Graph(width * len(examples), np.vstack(graphs))
        self.sampler = Sampler(self.graph)
        # Batch.step divides by self.graph.n, hence equal instance and per-bit weight.


class GatedTable(SignedBM):
    """One relation gate and two learned diagonal entries. Mixed states set the zero."""

    def __init__(self):
        super().__init__("queens", 8)
        self.strength = torch.nn.Parameter(torch.zeros(2, dtype=torch.double))

    def amplitudes(self, hard):
        z = self.m * self.strength.sigmoid()
        return ste(z, z.round()) if hard else z

    def forward(self, d, inp, hard):
        unit = self.unit()
        gate = self.gates(inp, hard)[:, 1, 1]
        table = torch.diag(self.amplitudes(hard))
        return unit * self.bias_codes(d, hard), unit * gate[:, None, None] * table


class CenteredGate(SignedBM):
    """Learn a shared center for each model. Dropping the x-independent term
    in (x_i - center)(x_j - center) leaves one extra learned linear coefficient.
    At zero center the model is exactly the original queens parameterization.
    """

    def __init__(self):
        super().__init__("queens", 8)
        self.shift = torch.nn.Parameter(torch.zeros((), dtype=torch.double))

    def coefficient(self, hard):
        z = self.m * self.shift.tanh()
        return ste(z, z.round()) if hard else z

    def forward(self, d, inp, hard):
        unit = self.unit()
        g = self.gates(inp, hard)[:, 1, 1]
        a = self.coefficient(hard)
        table = torch.stack((a * 0, a, a, self.m + 2 * a)).reshape(2, 2)
        return unit * self.bias_codes(d, hard), unit * g[:, None, None] * table


def soft_integer(value, temperature):
    """Interpolate adjacent integer codes by tempering their odds.

    At temperature 1 this is the identity. Below 1 the derivative at each
    integer is zero. Avoid evaluating logit(0) even on a masked branch.
    """
    if not 0 < temperature <= 1:
        raise ValueError("code temperature must be in (0, 1]")
    if temperature == 1:
        return value
    lo = value.floor()
    fraction = value - lo
    interior = (fraction > 0) & (fraction < 1)
    p = torch.where(interior, fraction, 0.5)
    return lo + torch.where(
        interior, (p.logit() / temperature).sigmoid(), fraction.detach()
    )


class AnnealedGate(CenteredGate):
    """Temperature applies to the parameter codes, never to the PCD chains."""

    def __init__(self):
        super().__init__()
        self.register_buffer("temperature", torch.ones((), dtype=torch.double))

    def bias_codes(self, d, hard):
        b = super().bias_codes(d, False)
        return b.round() if hard else soft_integer(b, self.temperature.item())

    def coefficient(self, hard):
        a = super().coefficient(False)
        return a.round() if hard else soft_integer(a, self.temperature.item())

    def gates(self, inp, hard):
        # Only integer export uses the sign. Training differentiates sigmoid
        # at the current temperature, with no straight-through estimator.
        z = self.edge(inp).flatten()
        g = (z > 0).to(z) if hard else (z / self.temperature.item()).sigmoid()
        return torch.nn.functional.pad(g[:, None], (3, 0)).reshape(-1, 2, 2)


class Pool(torch.nn.Module):
    """Sum each MLP response once per observation without selecting any category."""

    def __init__(self, net):
        super().__init__()
        self.base = net

    def forward(self, d, inp, hard):
        if not isinstance(inp, tuple):
            return self.base(d, inp, hard)
        tokens, counts = inp
        b, t = self.base(d, tokens, hard)
        return b, (counts @ t.flatten(1)).reshape(-1, d, d)


def make_model(variant):
    variant = variant.removesuffix("-pool")
    if variant == "strict":
        return SignedBM("queens", 8)
    if variant == "full":
        return SignedBM("queens_full", 8)
    if variant == "table":
        return GatedTable()
    if variant in ("annealed", "continuation"):
        return AnnealedGate()
    if variant in ("centered", "empirical", "stable", "continuous"):
        return CenteredGate()
    if variant in ("sparse", "spin", "spin-sparse"):
        # Initialization-only controls. No task-specific parameters or fixed gates.
        net = CenteredGate()
        with torch.no_grad():
            if "sparse" in variant:
                net.edge[-1].bias.fill_(float(np.log(0.01 / 0.99)))
            if "spin" in variant:
                net.shift.fill_(float(np.arctanh(-0.5)))
        return net
    raise ValueError(variant)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(saved["variant"])
    model.load_state_dict(saved["model"])
    model.cuts = saved["threshold"]
    return model.eval()


@dataclass(frozen=True)
class Schedule:
    lr: float = 0.01
    chains: int = 64
    sweeps: int = 5
    clip: float | None = None


class HardSnapshots:
    """Keep an actual checkpoint of the modal joint discrete readout.

    Only evaluate training tokens. The continuous common scale is not part of
    the normalized discrete energy used for inference.
    """

    def __init__(self, inputs):
        self.inputs = torch.unique(torch.cat(inputs), dim=0)
        self.counts = Counter()
        self.latest = {}
        self.history = []

    @torch.no_grad()
    def observe(self, net, step):
        gates = net.gates(self.inputs, True)[:, 1, 1]
        codes = torch.cat(
            (net.bias_codes(2, True), net.coefficient(True).view(1), gates)
        )
        key = tuple(codes.long().tolist())
        self.counts[key] += 1
        self.latest[key] = (step, deepcopy(net.state_dict()))
        self.history.append(dict(step=step, codes=key))

    def select(self):
        key = max(self.counts, key=lambda k: (self.counts[k], self.latest[k][0]))
        step, state = self.latest[key]
        return step, state, self.counts[key]


def fit(
    task,
    seed,
    variant="strict",
    shuffle=False,
    *,
    dest=None,
    pcd_seed=None,
    schedule=None,
):
    stable = variant == "stable-pool"
    smooth = variant in ("continuous-pool", "annealed-pool", "continuation-pool")
    default = Schedule(lr=0.002) if stable or smooth else Schedule()
    if schedule is None:
        schedule = default
    if pcd_seed is None:
        pcd_seed = seed
    legacy_path = dest is None and not stable
    if dest is None:
        if pcd_seed != seed or schedule != default:
            raise ValueError("use a separate destination for a modified run")
        dest = OUT / (variant + ("-shuffle" if shuffle else "")) / f"{task}-{seed}"
    config = dict(
        task=task,
        seed=seed,
        variant=variant,
        shuffle=shuffle,
        pcd_seed=pcd_seed,
        schedule=asdict(schedule),
    )
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "model.pt").exists():
        saved = torch.load(dest / "model.pt", map_location="cpu", weights_only=True)
        legacy = (
            legacy_path
            and "config" not in saved
            and all(
                saved.get(key) == config[key] for key in ("seed", "shuffle", "variant")
            )
        )
        if not legacy and saved.get("config") != config:
            raise ValueError(f"different training settings in {dest}")
        print("existing", dest, flush=True)
        return
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = make_model(variant)
    groups = [
        SizeBatch(n, items, schedule.chains, pcd_seed, shuffle)
        for n, items in batches(task, seed, variant.endswith("-pool"))
    ]
    empirical = stable or smooth or variant == "empirical-pool"
    if empirical:
        # A shared rule for initialization only. The center remains trainable.
        p0 = np.mean([float(g.pos_b[1]) / g.graph.n for g in groups])
        with torch.no_grad():
            net.shift.fill_(float(np.arctanh(-np.clip(p0, 0.0, 1.0 - 1e-9))))
    shared = Pool(net)
    snapshots = HardSnapshots([g.inputs for g in groups]) if stable else None
    opt = torch.optim.Adam(net.parameters(), lr=schedule.lr, weight_decay=0)
    history = []
    for step in range(1, STEPS + 1):
        if isinstance(net, AnnealedGate):
            # Reuse the original 1000 + 200 schedule for continuation.
            length = STEPS - WARMUP if variant == "continuation-pool" else STEPS
            net.temperature.fill_(min(1.0, (STEPS + 1 - step) / length))
        if not smooth and step == WARMUP + 1:
            # Same largest-training-size, largest-gap rule as SignedBM.calibrate().
            with torch.no_grad():
                scores = net.gates(groups[-1].inputs, False)
                net.cuts = cut(
                    scores.numpy() if variant == "full" else scores[:, 1, 1].numpy()
                )
        if step == WARMUP + 1 and (not smooth or variant == "continuation-pool"):
            for p in opt.param_groups:
                p["lr"] = schedule.lr / 10
        hard = not smooth and step > WARMUP
        opt.zero_grad(set_to_none=True)
        terms = [
            g.step(shared, hard, 50 if step == 1 else schedule.sweeps)[0]
            for g in groups
        ]
        proxy = torch.stack(terms).mean()
        if not torch.isfinite(proxy):
            raise FloatingPointError("bad update")
        proxy.backward()
        if schedule.clip is not None:
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), schedule.clip, error_if_nonfinite=True
            )
        opt.step()
        if hard and snapshots is not None:
            snapshots.observe(net, step)
        if step in (1, WARMUP + 1, STEPS) or step % 50 == 0:
            with torch.no_grad():
                history.append(
                    dict(
                        step=step,
                        unit=net.unit().item(),
                        bias=net.bias_codes(2, True).tolist(),
                        threshold=net.cuts,
                        proxy_before=proxy.item(),
                    )
                )
                if empirical:
                    history[-1].update(
                        initial_center=float(p0),
                        coefficient=float(net.coefficient(True)),
                    )
                if isinstance(net, AnnealedGate):
                    history[-1]["temperature"] = net.temperature.item()
            (dest / "history.json").write_text(json.dumps(history, indent=1))
        if step == STEPS or (step == WARMUP and not smooth):
            checkpoint = dict(
                model=net.state_dict(),
                variant=variant,
                threshold=net.cuts,
                step=step,
                seed=seed,
                shuffle=shuffle,
                config=config,
            )
            if hard and snapshots is not None:
                torch.save(checkpoint, dest / "last.pt")
                chosen, state, count = snapshots.select()
                checkpoint.update(step=chosen, model=state, mode_count=count)
                (dest / "selection.json").write_text(
                    json.dumps(
                        dict(
                            selected=chosen,
                            count=count,
                            inputs=snapshots.inputs.tolist(),
                            history=snapshots.history,
                        ),
                        indent=1,
                    )
                )
                print(
                    dest.name, "selected step", chosen, "frequency", count, flush=True
                )
            torch.save(checkpoint, dest / ("model.pt" if step == STEPS else "soft.pt"))
    print(dest.name, "last step", history[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--variant", default="strict")
    fit(**vars(p.parse_args()))
