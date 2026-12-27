"""Run the model-only U14 transfer candidate, retaining all failed cases.

Output names are unique across candidate groups and never overwrite U13.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor

from tianshu.cases import suite13, test
from tianshu.paths import RUNS
from tianshu.protocol14 import CHANGES


def batches():
    for group in ("cusp", "angles13", "limits13"):
        yield (
            group,
            [cfg | CHANGES | {"name": "u14" + cfg["name"]} for cfg in suite13(group)],
        )
    # New directions halfway between the fitted azimuths, different marker
    # noise seeds, and unpaired post-installation challenge orientations.
    yield (
        "midpoint",
        [
            test("cusp", 3.0, i % 8, "u14mid" + str(a), azimuth=a, **CHANGES)
            | {"seed": 901 + i, "angle": (15 + 75 * i) % 360}
            for i, a in enumerate(range(15, 360, 30))
        ],
    )
    # Same four-second pulse but less recovery before placement.
    yield (
        "late",
        [
            test(
                "cusp", 3.0, 0, "u14late" + str(a), azimuth=a, side_start=5.5, **CHANGES
            )
            for a in range(0, 360, 30)
        ],
    )


def guarded_batches():
    for tag, configs in batches():
        yield (
            "b" + tag,
            [
                cfg | dict(name=cfg["name"].replace("u14", "u14b", 1), settle=2.3)
                for cfg in configs
            ],
        )


def _one(cfg):
    from tianshu.repair import run

    run(cfg)
    return json.loads((RUNS / (cfg["name"] + ".json")).read_text(encoding="utf8"))


def _save(name, data):
    (RUNS / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
    )


def audit(tag, configs):
    from tianshu.audit8 import get, write
    from tianshu.eyes import scan
    from tianshu.review12 import stats
    from tianshu.review13 import monitor
    from tianshu.score10 import score

    key = "u14" + tag
    records = [get(c["name"]) for c in configs]
    if configs != [r["spec"] for r in records]:
        raise ValueError("Trace settings do not match U14")
    _save(key + "_inputs", configs)
    _save(key + "_results", records)
    rows, motors = score([key])
    roles = []
    totals = []
    for row, r in zip(rows, records):
        name = r["name"]
        timing = stats(name, roles)
        clip = monitor(name)["clipped"]
        lo = r["min_z"]
        totals.append(
            dict(
                group=tag,
                case=name,
                seed=r["spec"]["seed"],
                deg=r["spec"].get("azimuth", 180 if r["spec"]["side"] < 0 else 0),
                status=r["status"],
                kg=r["kg"],
                duration_s=row["duration"],
                slip_mm=row["slip_mm"],
                gap_mm=r["gap_mm_min"],
                collision_N=r["collision_N"],
                joint_ratio=r["torque_ratio"],
                speed_dps=r["speed_dps"],
                cmd_pct=row["cmd_reserve_pct"],
                resp_pct=row["actual_reserve_pct"],
                line_vertical_min_N=lo,
                peak_line_N=r["peak_line"],
                tilt_deg=r["tilt_deg"],
                minsep_m=r["minsep"],
                line_angle_deg=r["line_deg"],
                sync_max_N=r["synchronizer_peak_N"],
                sync_travel_mm=r["synchronizer_travel_mm"],
                pulse_Ns=row["impulse_Ns"],
                side_s=r["side_duration"],
                lock=row["interlock_test"],
                impact=row["impact_test"],
                vision=row["vision"],
                verified=row["verified"],
                mechanics=row["mechanics"],
                strict=row["strict_pass"],
                clipped=clip,
                transfer_Ns=timing["transfer_Ns"],
                moment_Nm=timing["max_moment_change_Nm"],
            )
        )
    scan([r["case"] for r in totals], key + "_eyes")
    eyes = get(key + "_eyes")
    if eyes["cases"] != len(totals) or eyes["combinations"] != 17 * eyes["states"]:
        raise ValueError("Incomplete connection screen")
    for row in totals:
        row["eye_ok"] = row["case"] not in eyes["bad_cases"]
        row["overall"] = bool(
            row["strict"] and row["eye_ok"] and row["gap_mm"] > 0 and not row["clipped"]
        )
    write(key + "_score", totals)
    write(key + "_motors", motors)
    write(key + "_roles", roles)
    return totals


def run_suite(workers, groups=None, audit_only=False):
    if not __debug__:
        raise RuntimeError("Audit requires Python assertions")
    selected = {
        k: v
        for k, v in [*batches(), *guarded_batches()]
        if groups is None or k in groups
    }
    if not selected or (groups and set(groups) != set(selected)) or workers < 1:
        raise ValueError("Unknown batch or non-positive worker count")
    RUNS.mkdir(exist_ok=True, parents=True)
    rows = []
    if not audit_only:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for tag, configs in selected.items():
                print("Simulating", tag, len(configs), flush=True)
                for cfg, data in zip(configs, pool.map(_one, configs)):
                    if cfg != data["spec"]:
                        raise ValueError("Configuration mismatch")
    for name, configs in selected.items():
        result = audit(name, configs)
        print(
            name,
            "overall",
            sum(x["overall"] for x in result),
            "/",
            len(configs),
            flush=True,
        )
        rows += result
    if groups is None:
        with (RUNS / "u14_summary.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return all(x["overall"] for x in rows)
