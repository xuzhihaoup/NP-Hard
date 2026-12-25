"""Render evaluation counts from archived arrays, never pick the best seed."""

import csv
import json
from collections import defaultdict
from structures import OUT, TASKS, SEEDS


def main():
    stats = []
    for name in ("evaluation", "paired", "fresh", "fresh-large"):
        for path in sorted(OUT.glob(f"*/{name}.json")):
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                data = data["rows"]
            groups = defaultdict(list)
            inputs = set()
            for row in data:
                key = (row["task"], row["size"], row["seed"])
                assert (*key, row["index"]) not in inputs
                inputs.add((*key, row["index"]))
                groups[key].append(row)
            for (task, size, seed), rows in groups.items():
                assert len(rows) == 10
                stats.append(
                    dict(
                        split=name,
                        variant=path.parent.name,
                        task=task,
                        size=size,
                        seed=seed,
                        n=len(rows),
                        full_set=sum(r["equal"] for r in rows) if size == 18 else None,
                        all_minima_valid=sum(r["pure"] for r in rows)
                        if size == 18
                        else None,
                        some_minimum_valid=sum(r["any"] for r in rows)
                        if size == 18
                        else None,
                        solved=sum(r["valid"] for r in rows) if size != 18 else None,
                    )
                )
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    for key in ("paired", "fresh", "fresh-large"):
        for tag in sorted({r["variant"] for r in stats if r["split"] == key}):
            print(
                key,
                tag,
                [
                    [
                        next(
                            r["solved"]
                            for r in stats
                            if r["variant"] == tag
                            and r["split"] == key
                            and r["task"] == t
                            and r["size"] in [30, 960]
                            and r["seed"] == s
                        )
                        for s in SEEDS
                    ]
                    for t in TASKS
                ],
            )


if __name__ == "__main__":
    main()
