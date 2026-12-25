"""Integer interval check of the exported N-Queens energy on all sizes >= 6.

Certifies the mathematical function with the saved dyadic weights, not an
implementation of floating-point arithmetic, sampling, or hardware behavior.
"""

import json
from concurrent.futures import ProcessPoolExecutor
import argparse
import torch
from scope_audit import ROOT, endpoint
from fit import RoleGate

# Every stored integer interval [l,h] means [l / S, h / S]. Python integer
# arithmetic cannot overflow. Never truncate a checkpoint coefficient.
S = 1 << 128
HALF = S // 2


def dyadic(x):
    a, b = float(x).as_integer_ratio()
    if S % b:
        raise ValueError("increase interval precision to represent this coefficient")
    return a * (S // b)


def sigmoid_lower(x):
    # For x/S > -2^24, (1+x/(S*2^24))^(2^24) <= exp(x/S).
    # Every square is rounded down. Zero is always a valid lower bound.
    z = max(0, S + (x >> 24))
    for _ in range(24):
        z = z * z // S
    return (S * z) // (S + z)


def silu(lo, hi):
    # sigmoid is increasing; the product with x need not be.
    left = sigmoid_lower(lo)
    right = S - sigmoid_lower(-hi)
    return lo * (left if lo >= 0 else right) // S, -(
        (-hi * (right if hi >= 0 else left)) // S
    )


def tanh(lo, hi):
    return 2 * sigmoid_lower(2 * lo) - S, S - 2 * sigmoid_lower(-2 * hi)


def parse_layer(module):
    if not isinstance(module, torch.nn.Linear):
        raise TypeError("expected a linear layer")
    return [
        (dyadic(b), tuple(map(dyadic, row)))
        for b, row in zip(module.bias.tolist(), module.weight.tolist(), strict=True)
    ]


def linear(layer, box):
    result = []
    for b, row in layer:
        lo = hi = 0
        for w, (lower, upper) in zip(row, box, strict=True):
            if w < 0:
                lower, upper = upper, lower
            lo += w * lower
            hi += w * upper
        result.append((b + lo // S, b - ((-hi) // S)))
    return result


def forward(layers, box, activation):
    for layer in layers[:-1]:
        box = [activation(*interval) for interval in linear(layer, box)]
    return linear(layers[-1], box)[0]


def exclude_other_directions(layers):
    # After reducing by gcd, every non-attack direction has two positive
    # coordinates, of which at least one is >= 2. Include the limit at 1.
    two_thirds = 2 * S // 3
    stack = [[(HALF, S), (two_thirds, S)], [(two_thirds, S), (HALF, S)]]
    count = 0
    worst = None
    while stack:
        box = stack.pop()
        _, hi = forward(layers, box, silu)
        count += 1
        if hi < 0:
            worst = hi if worst is None else max(worst, hi)
            continue
        if count > 20000:
            raise ValueError("could not certify sign within subdivision budget")
        j = max((0, 1), key=lambda k: box[k][1] - box[k][0])
        lo, hi = box[j]
        mid = (lo + hi) // 2
        if lo == mid:
            raise ValueError("unresolved interval")
        for segment in [(lo, mid), (mid, hi)]:
            child = box.copy()
            child[j] = segment
            stack.append(child)
    return count, worst


def certificate(path):
    net = endpoint(path)
    if not isinstance(net, RoleGate) or net.m != 8:
        raise TypeError("unexpected model")
    if len(net.edge) != 5 or not all(
        isinstance(net.edge[i], torch.nn.SiLU) for i in (1, 3)
    ):
        raise TypeError("unexpected pair network")
    layers = [parse_layer(layer) for layer in net.edge[::2]]
    axes = [
        forward(layers, [(x, x), (y, y)], silu)[0]
        for x, y in [(0, HALF), (HALF, 0), (HALF, HALF)]
    ]
    if min(axes) <= 0:
        raise ValueError(f"positive gates not certified for {path}")
    count, worst = exclude_other_directions(layers)
    if len(net.unary_net) != 3 or not isinstance(net.unary_net[1], torch.nn.Tanh):
        raise TypeError("unexpected unary network")
    unary = [parse_layer(layer) for layer in net.unary_net[::2]]
    z0 = forward(unary, [(-S, -S)], tanh)
    z1 = forward(unary, [(S, S)], tanh)
    # After subtracting the mean the two inputs to tanh are +/- (z0-z1)/2.
    half = (z0[0] - z1[1]) // 2
    u0 = 2 * tanh(half, half)[0]
    q = dyadic(net.shift.item())
    a_lo, a_hi = tanh(q, q)
    if u0 <= 3 * HALF or 8 * a_lo < -5 * S or a_hi > 0:
        raise ValueError(f"unary bounds not certified for {path}")
    # Decimal displays are informational only. All sign tests used integers.
    return dict(
        name=path.parent.name,
        boxes=count,
        positive_lower=min(axes) / S,
        negative_upper=worst / S,
        bias0_lower=u0 / S,
        a_range=[8 * a_lo / S, 8 * a_hi / S],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(1)
    paths = sorted(ROOT.glob("queens-*/model.pt"))
    if not paths:
        raise FileNotFoundError("no models")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(certificate, paths))
    (ROOT / "certificates.json").write_text(json.dumps(rows, indent=1))
    print(
        "models",
        len(rows),
        "boxes",
        sum(r["boxes"] for r in rows),
        "positive lower",
        min(r["positive_lower"] for r in rows),
        "negative upper",
        max(r["negative_upper"] for r in rows),
    )


if __name__ == "__main__":
    main()
