"""Fixed stress cases for U14b. No fitting, real inputs or aircraft access."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

from tianshu.paths import RUNS
from tianshu.u14 import _one, audit, guarded_batches

# Six existing trials with tight command, response, clearance and time budgets.
PROBES = (
    "mid225autoP7",
    "y150autoP0",
    "y30autoP0",
    "late210autoP0",
    "mid135autoP4",
    "late270autoP0",
)
# Uniform, correctly modelled mass increases in grams per plane.
# Buoyancy deficits in N are not known to the controller.
VARIANTS = {
    "m5": (5, 0.0),
    "m10": (10, 0.0),
    "m20": (20, 0.0),
    "m30": (30, 0.0),
    "b05": (0, 0.5),
    "b1": (0, 1.0),
    "b2": (0, 2.0),
    "mix": (10, 1.0),
}


def batches():
    lookup = {cfg["name"]: cfg for _, configs in guarded_batches() for cfg in configs}
    for tag, (g, loss) in VARIANTS.items():
        configs = []
        for base in PROBES:
            src = lookup["u14b" + base]
            configs.append(
                src
                | dict(
                    name="u14s" + tag + base,
                    per=src["per"] - g / 1000,
                    lift_loss_N=loss,
                )
            )
        yield "s" + tag, configs


def execute(workers=1, audit_only=False):
    if not __debug__ or workers < 1:
        raise ValueError("Enable assertions and set a positive process count")
    data = list(batches())
    RUNS.mkdir(parents=True, exist_ok=True)
    if not audit_only:
        todo = [cfg for _, group in data for cfg in group]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for cfg, result in zip(todo, pool.map(_one, todo)):
                if result["spec"] != cfg:
                    raise ValueError("Unexpected trial")
    totals = []
    for key, configs in data:
        rows = audit(key, configs)
        for name, row in zip(PROBES, rows):
            g, loss = VARIANTS[key[1:]]
            row.update(baseline="u14b" + name, extra_per_aircraft_g=g, lift_loss_N=loss)
        totals.extend(rows)
        print(
            key, "passed", sum(x["overall"] for x in rows), "/", len(rows), flush=True
        )
    with (RUNS / "u14_sensitivity.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(totals[0]))
        writer.writeheader()
        writer.writerows(totals)
    return all(x["overall"] for x in totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if execute(args.workers, args.audit_only) else 1)
