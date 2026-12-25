"""Replay the N-Queens seed anomaly, separating network and Gibbs generators.

Runs locally, with frozen training settings. Never writes the training checkpoints.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from structures import SEEDS, OUT, board, batches
from fit import SizeBatch, Pool, make_model, cut, load
from experiment import expand, infer
from nqueens_cim.problem import attack_pair_mask

DEST = OUT / "seed29-audit"
RUN = OUT / "empirical-pool"


def direction_scores(model):
    geo = board(9)
    raw = torch.round(geo.features / (1 - geo.features)).long()
    p = model.gates(geo.features, False)[:, 1, 1].detach().numpy()
    table = {
        tuple(pair): float(prob) for pair, prob in zip(raw.tolist(), p, strict=True)
    }
    axes = [table.pop(d) for d in ((0, 1), (1, 0), (1, 1))]
    return dict(
        row=axes[0], column=axes[1], diagonal=axes[2], max_other=max(table.values())
    )


def audit(net, n):
    c, b, w = expand(net, board(n))
    attack = attack_pair_mask(n)
    i, j = np.triu_indices(n * n, 1)
    same_row = i // n == j // n
    same_col = i % n == j % n
    diag = np.abs(i // n - j // n) == np.abs(i % n - j % n)
    np.testing.assert_array_equal(attack[i, j], same_row | same_col | diag)
    keep = w[i, j] > 0
    expected = attack[i, j]
    return dict(
        n=n,
        missing_row=int((same_row & ~keep).sum()),
        missing_column=int((same_col & ~keep).sum()),
        missing_diagonal=int((diag & ~keep).sum()),
        extra=int((~expected & keep).sum()),
        relation_exact=bool(np.array_equal(w, 8 * attack)),
        b_range=[float(b.min()), float(b.max())],
        constant=float(c),
    )


def replay(init_seed, chain_seed, ablate=False):
    torch.set_num_threads(1)
    torch.manual_seed(init_seed)
    net = make_model("empirical-pool")
    groups = [
        SizeBatch(n, examples, 64, chain_seed)
        for n, examples in batches("queens", init_seed, True)
    ]
    p0 = np.mean([float(g.pos_b[1]) / g.graph.n for g in groups])
    with torch.no_grad():
        net.shift.fill_(float(np.arctanh(-p0)))
    model = Pool(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0)
    hist = []
    captures = []

    def watch(module, args, logits):
        if torch.is_grad_enabled():
            if ablate and step == 596:
                # Post-hoc counterfactual only. Mask the direction with the
                # largest observed logit gradient in this one update.
                coords = torch.round(args[0] / (1 - args[0])).long()
                keep = ((coords[:, 0] != 1) | (coords[:, 1] != 2)).reshape(-1, 1)
                logits.register_hook(lambda grad: grad * keep)
            logits.retain_grad()
            captures.append((args[0], logits))

    trace = net.edge.register_forward_hook(watch)
    for step in range(1, 1201):
        if step == 1001:
            with torch.no_grad():
                net.cuts = cut(net.gates(groups[-1].inputs, False)[:, 1, 1].numpy())
            for group in opt.param_groups:
                group["lr"] = 0.001
        hard = step > 1000
        opt.zero_grad(set_to_none=True)
        captures.clear()
        terms = [g.step(model, hard, 50 if step == 1 else 5)[0] for g in groups]
        proxy = torch.stack(terms).mean()
        proxy.backward()
        opt.step()
        if step == 1 or step % 10 == 0 or step == 1001 or 580 <= step <= 615:
            with torch.no_grad():
                stats = direction_scores(net)
                contributions = {}
                for features, z in captures:
                    for coord, g in zip(
                        torch.round(features / (1 - features)).int().tolist(),
                        z.grad.flatten().tolist(),
                        strict=True,
                    ):
                        direction = ",".join(map(str, coord))
                        contributions[direction] = contributions.get(direction, 0.0) + g
                stats["grad_logit"] = contributions
                # Audit chain tails after the update has been used; never drive it.
                y = groups[-1].x
                u, v, _ = groups[-1].graph.edges.T
                mask = np.abs(u // 9 - v // 9) == np.abs(u % 9 - v % 9)
                nbad = float((y[:, u[mask]] * y[:, v[mask]]).sum(1).mean())
                hist.append(dict(step=step, **stats, mean_diagonal_pairs=nbad))
        if not ablate and init_seed == chain_seed and step in (1000, 1200):
            path = (
                RUN
                / f"queens-{init_seed}"
                / ("soft.pt" if step == 1000 else "model.pt")
            )
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert all(
                torch.equal(ck["model"][k], w) for k, w in net.state_dict().items()
            )
            assert net.cuts == ck["threshold"]
    trace.remove()
    tests = []
    poly = expand(net, board(30))
    with np.load(OUT / "fresh.npz") as z:
        for i in range(10):
            clues = z[f"q30_{i}"].tolist()
            y, _ = infer(poly, clues, 4800000 + 3000 + i, chains=20, per_stage=100)
            assert y[clues].all()
            attacks = int(y @ attack_pair_mask(30).astype(int) @ y) // 2
            tests.append(
                dict(
                    index=i,
                    queens=int(y.sum()),
                    attacks=attacks,
                    valid=bool(y.sum() == 30 and attacks == 0),
                )
            )
    result = dict(
        init_seed=init_seed,
        pcd_seed=chain_seed,
        threshold=net.cuts,
        tests=tests,
        ablate=ablate,
        a=net.coefficient(True).item(),
        audit=audit(net, 30),
        history=hist,
    )
    DEST.mkdir(exist_ok=True)
    path = DEST / (
        "counterfactual.json" if ablate else f"init-{init_seed}-pcd-{chain_seed}.json"
    )
    path.write_text(json.dumps(result, indent=1))
    print(
        init_seed,
        chain_seed,
        net.cuts,
        hist[-1]["diagonal"],
        result["audit"]["relation_exact"],
        sum(t["valid"] for t in tests),
        flush=True,
    )


def review():
    outcomes = []
    cases = json.loads((RUN / "fresh-large.json").read_text())
    for seed in SEEDS:
        path = RUN / f"queens-{seed}"
        net = load(path / "model.pt")
        audit_rows = []
        for row in cases:
            if row["task"] != "queens" or row["seed"] != seed:
                continue
            xy = [divmod(v, 30) for v in row["selected"]]
            assert set(row["clues"]).issubset(row["selected"])
            audit_rows.append(
                dict(
                    index=row["index"],
                    queens=len(xy),
                    rows=len(set(r for r, c in xy)),
                    columns=len(set(c for r, c in xy)),
                    energy=row["energy"],
                    diagonal_pairs=sum(
                        abs(i - k) == abs(j - col2)
                        for (i, j), (k, col2) in combinations(xy, 2)
                    ),
                )
            )
        outcomes.append(
            dict(
                seed=seed,
                before=direction_scores(load(path / "soft.pt")),
                after=direction_scores(net),
                threshold=net.cuts,
                boards=audit_rows,
                relations=[audit(net, n) for n in (6, 7, 8, 9, 12, 16, 20, 30)],
            )
        )
    DEST.mkdir(exist_ok=True)
    (DEST / "archived.json").write_text(json.dumps(outcomes, indent=1))


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False})
    navy, red, teal, gray = "#17304b", "#bf4333", "#008278", "#50637a"
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.074, right=0.975, bottom=0.16, top=0.73, wspace=0.24)
    fig.text(
        0.04,
        0.902,
        "30 皇后    /    种子 29 在离散化前已经丢失了对角线排斥",
        fontsize=18,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.04,
        0.813,
        "对角线方向 (1, 1) 的软门控响应。左图比较原始三个种子，右图放大种子 29 的突变区间。",
        color=gray,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce5ef")
        ax.set_axisbelow(True)
        ax.set_xlabel("训练步数", color=gray)
        ax.tick_params(length=0, pad=6, colors=gray)
    for seed, col in ((17, teal), (43, "#5483bd"), (29, red)):
        run = json.loads((DEST / f"init-{seed}-pcd-{seed}.json").read_text())
        t = np.array([x["step"] for x in run["history"]])
        y = np.array([x["diagonal"] for x in run["history"]])
        a.plot(t, y, lw=1.8, c=col, label=str(seed))
        if seed == 29:
            z = (t >= 590) & (t <= 610)
            b.semilogy(t[z], y[z], "-o", color=col, ms=4)
    a.set_xlim(0, 1200)
    a.set_ylim(-0.03, 1.06)
    a.set_xticks(range(0, 1201, 200))
    a.axvline(1000, ls="--", color=gray)
    a.text(990, 0.15, "开始离散化", ha="right", color=gray)
    a.legend(loc="center left", ncol=3, frameon=False, columnspacing=1)
    b.set_xticks([590, 595, 600, 605, 610])
    b.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
    b.annotate(
        "第 600 步，约 0.000032",
        xy=(600, y[t == 600][0]),
        xytext=(591, 1e-7),
        arrowprops=dict(arrowstyle="->", color=gray),
        color=navy,
    )
    fig.savefig(DEST / "gate.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs=2, metavar=("INIT", "PCD"))
    p.add_argument("--counterfactual", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    if args.plot:
        figure()
    elif args.counterfactual:
        replay(29, 29, True)
    elif args.seeds:
        replay(*args.seeds)
    else:
        review()
