"""Summarize training sweeps and confirm discrete parameters across independent fits."""

import json
import torch
from signed_audit import Frozen, BASE, audit
from signed_eval import digest
from signed_device import SEEDS, SPINS, read


def check():
    torch.set_num_threads(1)
    summary = {}
    for task in SPINS:
        base = BASE / f"{task}-calibrated-17"
        reference = json.loads((base / "anneal.json").read_text())
        digest0 = reference["normalized_energy_sha256"]
        fits = []
        for seed in SEEDS:
            root = BASE / f"{task}-calibrated-{seed}"
            model = Frozen(root)
            if digest(model) != digest0:
                raise ValueError("different deployment on held-out sizes")
            if not audit(model)["all_certified"]:
                raise ValueError(
                    "frozen factors differ from the expected learned relations"
                )
            unit = model.unit
            pre = torch.load(
                root / "before_ste.pt", weights_only=True, map_location="cpu"
            )
            model.net.load_state_dict(pre["model"])
            same = digest(model) == digest0
            phases = json.loads((root / "history.json").read_text())
            fits.append(
                dict(
                    seed=seed,
                    step1000_equal=same,
                    unit=unit,
                    thresholds=pre["cuts"],
                    bias_before_rounding=phases[-1]["bias_real"],
                    bias_codes=phases[-1]["bias_codes"],
                )
            )
        _, manifest, _ = read(task)
        item = dict(
            fits=fits,
            normalized_energy_sha256=digest0,
            matrix_sha256=manifest["matrix_sha256"],
        )
        for key in (
            ["anneal", "bound"]
            if task == "sudoku"
            else ["anneal", "extended"]
            if task == "graph"
            else ["anneal"]
        ):
            rec = json.loads((base / (key + ".json")).read_text())
            if rec["normalized_energy_sha256"] != digest0:
                raise ValueError("incompatible evaluation")
            item[key] = rec["scores"]
            for size, (solved, total) in rec["scores"].items():
                group = [r for r in rec["cases"] if r["size"] == int(size)]
                if solved != sum(r["valid"] for r in group) or total != len(group):
                    raise ValueError("inconsistent counts")
        summary[task] = item
        print(
            task,
            "identical final energy",
            len(fits),
            "identical before STE",
            sum(t["step1000_equal"] for t in fits),
        )
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    check()
