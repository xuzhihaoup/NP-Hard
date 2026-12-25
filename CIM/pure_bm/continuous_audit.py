"""Offline validation of all local continuous model runs and their diagnostic plots."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from bit_bm import occupancy, sudoku_layout
from continuous_eval import (
    DEST,
    CONFIRM,
    FRESH,
    model_dir,
    load_poly,
    describe,
    summarize,
)
from multilevel_eval import DEST as OLD, fingerprint
from train import examples


def outcome(data, mode):
    return np.asarray(
        [r[mode]["valid"] if mode else r["valid"] for r in data["cases"]], bool
    )


def validate_rows(report, source):
    rows = report["cases"]
    with np.load(source) as ds:
        ids, given, ans = ds["indices"], ds["given"], ds["answers"]
    assert len(rows) == len(ids)
    np.testing.assert_array_equal(ids, [r["index"] for r in rows])
    assert report["config"]["dataset"] == fingerprint(source)
    assert summarize(rows) == report["summary"]
    for r, g, a in zip(rows, given, ans, strict=True):
        for mode in ("float", "int8"):
            y = r[mode]
            x = np.zeros(729, dtype=np.int64)
            x[y["active"]] = 1
            assert all(y[k] == v for k, v in describe(x, g).items())
            assert np.array_equal(y["solution"], a) == y["matched"]
            assert abs(y["float_gap"] - (y["float_energy"] - r["answer_float"])) < 1e-8
            assert (
                abs(y["int8_gap"] * r["scale"] - (y["int8_raw"] - r["answer_raw"]))
                < 1e-7
            )


def verify_model(root, layout, seen):
    model, p, unit = load_poly(root)
    k = model()[1].detach().numpy() / unit
    hist = json.loads((root / "history.json").read_text())
    np.testing.assert_allclose(k, hist[-1]["group_weights_after"])
    invalid = seen[layout.ids] & (k[layout.ids] > 0)
    return dict(
        unit=unit,
        bias=float(p.b[0] / unit),
        supported_positive_groups=int((k[seen] > 0).sum()),
        extra_edges=int(invalid.sum()),
        supported_max=float(k[seen].max()),
        never_joint_min=float(k[~seen].min()),
        never_joint_max=float(k[~seen].max()),
        curve=[
            dict(
                step=r["step"],
                positive_supported=int(
                    (np.array(r["group_weights_after"])[seen] > 0).sum()
                ),
                missing_never_joint=int(
                    (np.array(r["group_weights_after"])[~seen] == 0).sum()
                ),
            )
            for r in hist
        ],
    )


def example_terms(root, layout, seen):
    model, p, unit = load_poly(root)
    k = model()[1].detach().numpy()
    support = seen[layout.ids][k[layout.ids] > 0]
    i, j = p.pairs.T
    with np.load(CONFIRM) as z:
        ans = occupancy(z["answers"][z["indices"] == 238790], 9)[0]
    rows = json.loads((DEST / root.name / "confirm100-80x3200.json").read_text())[
        "cases"
    ]
    row = next(r for r in rows if r["index"] == 238790)
    terms = {}
    for mode in ("answer", "float", "int8"):
        x = np.zeros(729, dtype=int)
        if mode == "answer":
            x[:] = ans
        else:
            x[row[mode]["active"]] = 1
        edges = p.costs * x[i] * x[j] / unit
        bias = float(p.b @ x / unit)
        energy = float(p.score(x)[0] / unit)
        np.testing.assert_allclose(energy, bias + edges.sum())
        np.testing.assert_allclose(
            energy,
            row["answer_float"] if mode == "answer" else row[mode]["float_energy"],
        )
        terms[mode] = dict(
            active=int(x.sum()),
            bias=bias,
            observed_pair_cost=float(edges[support].sum()),
            never_joint_cost=float(edges[~support].sum()),
            energy=energy,
        )
    return terms


def main():
    layout = sudoku_layout(9)
    _, moments = layout.statistics(occupancy(examples("smooth")[1], 9))
    seen = moments.numpy() > 0
    result = dict(observed_groups=int(seen.sum()), models={}, comparison={}, example={})
    for seed in (17, 29, 43):
        long = json.loads((model_dir(3000, seed) / "history.json").read_text())
        for steps in (400, 1000, 3000):
            root = model_dir(steps, seed)
            short = json.loads((root / "history.json").read_text())
            assert short == long[: len(short)]
            model = verify_model(root, layout, seen)
            result["models"][root.name] = model
            daily = json.loads(
                (DEST / root.name / "confirm100-20x800.json").read_text()
            )
            validate_rows(daily, CONFIRM)
            assert daily["audit"]["extra"] == model["extra_edges"]
            model["small"] = daily["summary"]
    for steps in (400, 1000):
        root = model_dir(steps, 17)
        result["example"][str(steps)] = example_terms(root, layout, seen)
        for source in (CONFIRM, FRESH):
            for budget in ("20x800", "80x3200"):
                fname = f"{source.stem}-{budget}.json"
                baseline = json.loads((OLD / "ml4-1000-sudoku-17" / fname).read_text())
                path = DEST / root.name / fname
                data = json.loads(path.read_text())
                assert data["config"]["checkpoint"] == fingerprint(root / "model.pt")
                validate_rows(data, source)
                for k in (
                    "dataset",
                    "sweeps",
                    "chains",
                    "seed_offset",
                    "temperature_units",
                ):
                    assert data["config"][k] == baseline["config"][k]
                assert [r["index"] for r in baseline["cases"]] == [
                    r["index"] for r in data["cases"]
                ]
                base = outcome(baseline, None)
                assert base.sum() == baseline["solved"]
                rows = data["cases"]

                def reversed_order(a, b):
                    return sum(
                        any(
                            r[m][a + "_gap"] > 1e-8 and r[m][b + "_gap"] < -1e-8
                            for m in ("float", "int8")
                        )
                        for r in rows
                    )

                entry = dict(
                    baseline=int(base.sum()),
                    **data["summary"],
                    worse_after_rounding=reversed_order("float", "int8"),
                    better_after_rounding=reversed_order("int8", "float"),
                )
                for m in ("float", "int8"):
                    y = outcome(data, m)
                    entry[m].update(
                        newly_solved=int((y & ~base).sum()),
                        lost=int((~y & base).sum()),
                        missing_histogram=dict(Counter(r[m]["missing"] for r in rows)),
                    )
                result["comparison"][f"{steps}-{source.stem}-{budget}"] = entry
                print(
                    steps,
                    fname,
                    entry["baseline"],
                    entry["float"]["solved"],
                    entry["int8"]["solved"],
                )
    (DEST / "audit.json").write_text(json.dumps(result, indent=2))
    plot(result)


def plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink, gray, teal, red, blue = "#18344C", "#506681", "#007F73", "#C15726", "#3274AD"
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": gray,
            "xtick.color": ink,
            "ytick.color": gray,
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, trace) = plt.subplots(
        2, 1, figsize=(11.5, 8.4), gridspec_kw=dict(height_ratios=[1.45, 1])
    )
    fig.subplots_adjust(top=0.84, bottom=0.10, hspace=0.54, left=0.1, right=0.96)
    fig.text(
        0.06, 0.93, "连续权重 BM    /    训练步数与解题率", fontsize=21, weight="bold"
    )
    fig.text(
        0.06,
        0.886,
        "9 × 9 数独   ·   另 1,000 道题   ·   训练种子 17   ·   本地单比特退火，完整合法终盘计为成功",
        color=gray,
    )
    for a in (ax, trace):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=5)
        a.grid(axis="y", color="#DFE7EF", lw=0.9)
        a.set_axisbelow(True)
    ys = []
    for name, color, budget in [
        ("20 链 × 800 次扫描", "#ABC4DA", "20x800"),
        ("80 链 × 3,200 次扫描", teal, "80x3200"),
    ]:
        early, late = [
            data["comparison"][f"{n}-independent1000-{budget}"] for n in (400, 1000)
        ]
        values = (
            np.array(
                [
                    late["baseline"],
                    late["float"]["solved"],
                    late["int8"]["solved"],
                    early["float"]["solved"],
                    early["int8"]["solved"],
                ]
            )
            / 10
        )
        bars = ax.bar(
            np.arange(5) + (-0.17 if not ys else 0.17),
            values,
            width=0.29,
            color=color,
            label=name,
        )
        ax.bar_label(bars, labels=[f"{z:.1f}%" for z in values], padding=3, fontsize=11)
        ys.extend(values.tolist())
    ax.set_xticks(
        range(5),
        [
            "多档离散\n1,000 步",
            "连续浮点\n1,000 步",
            "连续转 int8\n1,000 步",
            "连续浮点\n400 步",
            "连续转 int8\n400 步",
        ],
    )
    ymax = np.ceil(max(ys) / 10) * 10 + 10
    ax.set_ylim(0, ymax)
    ax.set_yticks(
        np.arange(0, ymax + 1, 10), [f"{int(i)}%" for i in np.arange(0, ymax + 1, 10)]
    )
    ax.legend(frameon=False, loc="upper left", ncol=2)
    trace.set_title(
        "在训练终盘中共同出现过、却被模型赋予排斥代价的关系组数",
        loc="left",
        pad=15,
        fontsize=13,
    )
    curve = data["models"][model_dir(3000, 17).name]["curve"]
    x = np.array([h["step"] for h in curve])
    y = np.array([h["positive_supported"] for h in curve])
    mask = x >= 200
    trace.step(x[mask], y[mask], where="post", color=blue, linewidth=2)
    for step in (400, 1000, 3000):
        v = y[x == step][0]
        trace.scatter([step], [v], s=35, color=red, zorder=4)
        trace.annotate(
            f"{step:,} 步  ·  {v} 组",
            (step, v),
            xytext={400: (0, 25), 1000: (0, 35), 3000: (-6, -23)}[step],
            textcoords="offset points",
            ha="center" if step < 3000 else "right",
            color=red,
        )
    trace.set_xlim(180, 3060)
    trace.set_ylim(-2, max(y[mask]) + 12)
    trace.set_xlabel("训练步数（从第 200 步起展示，每 50 步记录一次）")
    fig.savefig(DEST / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
