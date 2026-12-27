"""Paired U14c lower-ballast trials. No controller, payload or gate retuning."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from tianshu.cases import test
from tianshu.paths import RUNS
from tianshu.protocol14 import CHANGES, LIGHT_TRIM_KG
from tianshu.sensitivity import batches as sensitivity_batches
from tianshu.u14 import _one, audit, guarded_batches


def extra_trials():
    # Unseen combinations use off-grid directions, new seeds and variable starts.
    # Fix the same input distribution in both variants before running either.
    for tag, grams, loss in (("paired", 10, 1.0), ("severe", 30, 2.0)):
        yield (
            tag,
            [
                test(
                    "cusp",
                    3.0,
                    i % 8,
                    tag + str(i),
                    azimuth=7.5 + 30 * i,
                    side_start=(0.7, 2.35, 4.0, 5.4)[i % 4],
                    **CHANGES,
                )
                | dict(
                    seed=3101 + i,
                    angle=(170 + 65 * i) % 360,
                    settle=2.3,
                    per=0.293 - grams / 1000,
                    lift_loss_N=loss,
                )
                for i in range(12)
            ],
        )


def batches():
    for group, items in [*guarded_batches(), *sensitivity_batches()]:
        yield (
            "c" + group,
            [
                c | dict(name="u14c" + c["name"][3:], trim_kg=LIGHT_TRIM_KG)
                for c in items
            ],
        )
    for group, items in extra_trials():
        for letter, delta in [("b", {}), ("c", dict(trim_kg=LIGHT_TRIM_KG))]:
            yield (
                letter + group,
                [c | delta | dict(name="u14" + letter + c["name"]) for c in items],
            )


def execute(workers=1, audit_only=False):
    from tianshu.audit8 import write

    if not __debug__ or workers < 1:
        raise ValueError("Use a positive number of processes and enable assertions")
    data = list(batches())
    todo = [c for _, group in data for c in group]
    if len(todo) != 156 or len({c["name"] for c in todo}) != len(todo):
        raise ValueError("Expected 156 different trim trials")
    RUNS.mkdir(parents=True, exist_ok=True)
    if not audit_only:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (cfg, result) in enumerate(zip(todo, pool.map(_one, todo)), 1):
                if result["spec"] != cfg:
                    raise ValueError("Unexpected trial")
                if i % 6 == 0:
                    print("Simulated", i, "/", len(todo), flush=True)
    combined = []
    for group, settings in data:
        rows = audit(group, settings)
        for row, cfg in zip(rows, settings):
            row.update(
                trim_g=1000 * cfg.get("trim_kg", 0.30),
                extra_per_aircraft_g=round((0.293 - cfg["per"]) * 1000),
                lift_loss_N=cfg.get("lift_loss_N", 0),
            )
        combined.extend(rows)
        print(
            "Audited",
            group,
            sum(r["overall"] for r in rows),
            "/",
            len(rows),
            flush=True,
        )
    write("u14_trim_study", combined)
    return all(x["overall"] for x in combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit-only", action="store_true")
    options = parser.parse_args()
    raise SystemExit(0 if execute(options.workers, options.audit_only) else 1)
