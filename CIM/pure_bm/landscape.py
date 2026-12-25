"""Build a self-contained 3D slice of the frozen binary BM, from actual archived states."""

import argparse
import json
from pathlib import Path
import networkx as nx
import numpy as np
import torch

from bit_bm import ROOT, load, occupancy, sudoku_layout
from bit_eval import clues
from bit_search import RepulsiveSearch, indices
from bit_device_review import costs, decode, read
from bit_device import ROOT as DEVICE
from cases import CONFIRM, judge

HERE = Path(__file__).resolve().parent


def mask(x):
    return sum(1 << i for i in np.flatnonzero(x).tolist())


def plateau(model, start, fixed):
    """Whole component under conflict-free, one-for-one exchanges (no ground labels)."""
    chosen, avail, _ = model._start(fixed)
    root = mask(start) ^ chosen
    assert not root & ~avail
    ids = {root: 0}
    states = [root]
    graph = nx.Graph()
    graph.add_node(0)
    for n, current in enumerate(states):
        for i in indices(avail ^ current):
            lost = model.adj[i] & current
            if not lost:
                raise ValueError("this component has a downhill exit")
            if lost.bit_count() != 1:
                continue
            nxt = (current ^ lost) | (1 << i)
            if nxt not in ids:
                ids[nxt] = len(states)
                states.append(nxt)
            graph.add_edge(n, ids[nxt])
    pos = nx.spring_layout(graph, seed=21, iterations=250)
    xy = np.array([pos[i] for i in range(len(states))])
    xy = (xy - xy.min(0)) / np.maximum(1e-12, np.ptp(xy, axis=0))
    return dict(
        positions=xy.round(5).tolist(),
        edges=list(graph.edges()),
        changes=[list(indices(x ^ root)) for x in states],
    )


def route(graph, start, goal):
    """Construct one conflict-free single-bit route using the known endpoints, for display only.

    Add an endpoint bit only after removing every conflicting old bit. Try a series
    of increasingly loose energy ceilings. The path is not a hardware trajectory.
    """
    src, dst = mask(start), mask(goal)
    for floor in range(src.bit_count(), -1, -1):
        seen = set()

        def go(x):
            if x == dst:
                return []
            if x in seen or len(seen) > 100000:
                return None
            seen.add(x)
            candidates = []
            for i in indices(dst & ~x):
                lost = graph.adj[i] & x
                if lost.bit_count() <= x.bit_count() - floor:
                    candidates.append((lost.bit_count(), i, lost))
            for d, i, lost in sorted(candidates):
                suffix = go(x ^ lost ^ (1 << i))
                if suffix is not None:
                    return [*indices(lost), i, *suffix]
                if d == 0:
                    break
            return None

        seq = go(src)
        if seq is not None:
            assert len(set(seq)) == len(seq) == (src ^ dst).bit_count()
            return seq
    raise RuntimeError("failed to connect endpoints")


def make_axes(start, goal, fixed, path, adj, seed):
    """Split path by rows. Extend each end by walks on other bits from that group."""
    rng = np.random.default_rng(seed)
    groups = [int(i // 81 >= 4) for i in range(len(start))]
    steps = []
    core = []
    for group in (0, 1):
        seq = [i for i in path if groups[i] == group]
        free = [
            i
            for i in range(len(start))
            if fixed[i] < 0 and groups[i] == group and i not in seq
        ]
        size = min(max(8, len(path) // 5), int(sum(start[free])) // 2 + 2)

        def flank(origin, remove_first):
            a = origin.copy()
            border = []
            # Extend the view with a short non-repeating walk. A bit insertion
            # and the removal of its neighbors are shown as individual steps.
            while len(border) < size:
                available = sum(1 << i for i in free)
                live = mask(a)
                options = [
                    i for i in free if not a[i] and not (adj[i] & live & ~available)
                ]
                if options:
                    m = min((adj[i] & live).bit_count() for i in options)
                    chosen = int(
                        rng.choice(
                            [i for i in options if (adj[i] & live).bit_count() == m]
                        )
                    )
                    drops = list(indices(adj[chosen] & live))
                    rng.shuffle(drops)
                    pos = int(rng.integers(0, len(drops) + 1))
                    if remove_first:
                        pos = len(drops)
                    changes = drops[:pos] + [chosen] + drops[pos:]
                else:
                    on = [i for i in free if a[i]]
                    if not on:
                        break
                    changes = [int(rng.choice(on))]
                for i in changes[: size - len(border)]:
                    a[i] ^= 1
                    free.remove(i)
                    border.append(i)
            return border

        # Use deletion-first order for the two foreground walks so the
        # initial camera can see the path. No heights or bit states are edited.
        left = flank(start, group == 0)
        right = flank(goal, group == 1)
        core.append(len(left))
        steps.append(left[::-1] + seq + right)
    x, y = core
    init = start.copy()
    init[steps[0][:x] + steps[1][:y]] ^= 1
    coords = [[x, y]]
    for idx in path:
        if groups[idx]:
            y += 1
        else:
            x += 1
        coords.append([x, y])
    assert len(set(steps[0] + steps[1])) == len(steps[0] + steps[1])
    return steps, init, coords


def all_states(steps, init):
    def axis(seq):
        changes = np.zeros((len(seq) + 1, len(init)), np.uint8)
        changes[np.arange(len(seq)) + 1, seq] = 1
        return np.bitwise_xor.accumulate(changes, axis=0)

    return init[None, None, :] ^ axis(steps[0])[None, :, :] ^ axis(steps[1])[:, None, :]


def score(poly, unit, states):
    flat = states.reshape(-1, len(poly.b))
    energy = np.concatenate(
        [poly.score(flat[i : i + 128]) / unit for i in range(0, len(flat), 128)]
    )
    np.testing.assert_allclose(energy, np.rint(energy), atol=1e-7, rtol=0)
    return np.rint(energy).astype(int).reshape(states.shape[:-1])


def case(number, source, poly, unit, search, data, hardware, gibbs):
    j = int(np.flatnonzero(data["indices"] == number).item())
    given, answer = data["given"][j], data["answers"][j]
    fixed = clues(given, 9)
    goal = occupancy(answer, 9)[0]
    meta = {}
    if source == "Gibbs":
        record = next(r for r in gibbs if r["index"] == number)
        assert not record["valid"] and record["multi"] == 0
        start = clues(np.array(record["solution"]), 9).clip(0, 1).astype(np.uint8)
    else:
        plan, m, spins = hardware
        block = next(b for b in plan["blocks"] if b["name"] == f"test-{number}")
        region = slice(block["start"], block["stop"])
        raw = spins[:, region]
        ev = costs(raw, m[region, region])
        pick = int(ev.argmin())
        start = decode(raw[[pick]], given)[0][0].astype(np.uint8)
        meta = dict(
            row=pick,
            raw_energy=int(ev[pick]),
            scale=block["scale"],
            offset=block["offset"],
        )
        assert ev[pick] / block["scale"] + block["offset"] == -158
    assert judge(answer, given, 9) and start.sum() == 79 and goal.sum() == 81
    np.testing.assert_array_equal(
        score(poly, unit, np.stack([start, goal])), [-158, -162]
    )
    assert np.isclose(search.lower_bound / unit, -162)
    moves = route(search, start, goal)
    level = plateau(search, start, fixed)
    members = np.tile(start, (len(level["changes"]), 1))
    for row, idx in zip(members, level["changes"], strict=True):
        row[idx] ^= 1
    np.testing.assert_array_equal(score(poly, unit, members), -158)
    for i, j in level["edges"]:
        assert np.count_nonzero(members[i] ^ members[j]) == 2
    steps, init, coords = make_axes(start, goal, fixed, moves, search.adj, number)
    states = all_states(steps, init)
    assert np.all(states[:, :, fixed >= 0] == fixed[fixed >= 0])
    assert np.all(np.sum(states[1:] ^ states[:-1], axis=2) == 1)
    assert np.all(np.sum(states[:, 1:] ^ states[:, :-1], axis=2) == 1)
    e = score(poly, unit, states)
    seq = np.array([states[y, x] for x, y in coords])
    np.testing.assert_array_equal(seq[0], start)
    np.testing.assert_array_equal(seq[-1], goal)
    np.testing.assert_array_equal(np.where(seq[1:] ^ seq[:-1])[1], moves)
    np.testing.assert_array_equal(
        (seq[:, search.poly.pairs[:, 0]] * seq[:, search.poly.pairs[:, 1]]).sum(1), 0
    )
    assert e.min() == -162
    heights = [int(e[y, x]) for x, y in coords]
    peak = max(heights)
    if number == 238790:
        assert len(level["changes"]) == 30 and peak == -154
    assert len(moves) % 2 == 0
    one = states.sum(axis=2, dtype=int)
    assert np.all((e + 2 * one) % 8 == 0)
    possible = states.any((0, 1)) | members.any(0)
    i, j = poly.pairs.T
    relevant = possible[i] & possible[j]
    edges = poly.pairs[relevant]
    # The foreground and highlighted conflicts refer to the same learned K.
    assert np.allclose(poly.costs / unit, 8) and np.allclose(poly.b / unit, -2)
    np.testing.assert_array_equal(
        np.sum(states[:, :, edges[:, 0]] * states[:, :, edges[:, 1]], axis=-1),
        (e + 2 * one) // 8,
    )
    if source == "CIM":
        # Verify the displayed slice against the actual submitted block too.
        grid = states.reshape(-1, 729)[:, fixed < 0].astype(int)
        signs = np.column_stack((2 * grid - 1, np.ones(len(grid), int)))
        ev = costs(signs, m[region, region]) / block["scale"] + block["offset"]
        np.testing.assert_array_equal(ev, e.ravel())
    out = dict(
        number=number,
        source=source,
        meta=meta,
        given=given.tolist(),
        active=np.flatnonzero(init).tolist(),
        axes=steps,
        coords=coords,
        moves=moves,
        edges=edges.tolist(),
        energy=e.tolist(),
        heights=heights,
        plateau=level,
        different=int(np.any((start ^ goal).reshape(81, 9), axis=1).sum()),
    )
    print(
        number,
        source,
        "states",
        e.shape,
        "range",
        int(e.min()),
        int(e.max()),
        "path",
        len(moves),
        peak,
        "platform",
        len(level["changes"]),
        "start/end",
        coords[0],
        coords[-1],
        flush=True,
    )
    return out


def generate():
    torch.set_num_threads(1)
    plan, m = read()
    with np.load(DEVICE / "optimization/raw.npz") as z:
        hardware = plan, m, z["spins"]
    gibbs = json.loads((ROOT / "sudoku-17/local-80x3200.json").read_text())["cases"]
    model = load(ROOT / "long-sudoku-17")
    net1 = load(ROOT / "sudoku-17")
    # The displayed normalized model agrees with both training horizons.
    unit = torch.nn.functional.softplus(model.log_unit).item()
    for a, b in zip(model(), net1(), strict=True):
        np.testing.assert_array_equal(
            (a / unit).detach().numpy(),
            (b / torch.nn.functional.softplus(net1.log_unit)).detach().numpy(),
        )
    poly = model.build(sudoku_layout(9))
    search = RepulsiveSearch(poly)
    with np.load(CONFIRM) as data:
        return [
            case(number, source, poly, unit, search, data, hardware, gibbs)
            for number, source in [(238790, "Gibbs"), (76478, "CIM"), (407015, "CIM")]
        ]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data-only", action="store_true")
    args = cli.parse_args()
    entries = generate()
    payload = json.dumps(entries, separators=(",", ":"))
    dest = ROOT / "landscape"
    dest.mkdir(exist_ok=True)
    (dest / "slices.json").write_text(payload)
    if not args.data_only:
        template = (HERE / "landscape.template.html").read_text()
        (HERE / "sudoku_landscape.html").write_text(
            template.replace("__DATA__", payload)
        )


if __name__ == "__main__":
    main()
