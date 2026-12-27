"""Compact U14 data. Verify the simulation archive independently of live files."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from tianshu.evidence import CAP, G, number
from tianshu.paths import INPUTS, RESULTS, RUNS
from tianshu.protocol14 import selection
from tianshu.sensitivity import batches as stress
from tianshu.trim_study import batches as trim
from tianshu.u14 import batches, guarded_batches
from tianshu.verify import close, indexed, read, require, table

TRANSFER = ("u14_summary", "u14_sensitivity", "u14_trim_study")
CYCLES = ("cyclesall", "cyclesltall", "cycleswltall")
FILES = tuple(k + ".csv" for k in (*TRANSFER, *CYCLES, "u14_load_bounds", "rotors")) + (
    "screens.json",
    "settings.json",
)
MAIN_GROUPS = {"cusp": 16, "angles13": 10, "limits13": 10, "midpoint": 12, "late": 12}
STRESS = {k: 6 for k in ("sm5", "sm10", "sm20", "sm30", "sb05", "sb1", "sb2", "smix")}
FLIGHT_GROUPS = {
    "nominal": 2,
    "directions": 12,
    "delay44": 12,
    "delay": 5,
    "recovery": 6,
    "line": 2,
    "load": 1,
    "buoyancy": 1,
    "negative": 2,
    "loss": 6,
}


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cycle_suites():
    for name, light, wide in zip(CYCLES, (False, True, True), (False, False, True)):
        yield name, selection("all", light, wide)


def _repair_suites():
    return [*batches(), *guarded_batches(), *stress(), *trim()]


def freeze():
    """Write a new snapshot only to runs. Reference files are never modified."""
    out = RUNS / "u14_compact"
    out.mkdir(exist_ok=True, parents=True)
    for fname in FILES:
        if fname not in ("rotors.csv", "screens.json", "settings.json"):
            shutil.copyfile(RUNS / fname, out / fname)
    definitions = {}
    screens = {}
    motors = []
    for tag, batch in _repair_suites():
        key = "u14" + tag
        require(read(RUNS / (key + "_inputs.json")) == batch, tag + " inputs")
        definitions[tag] = batch
        screens[tag] = read(RUNS / (key + "_eyes.json"))
        motors.extend(table(RUNS / (key + "_motors.csv")))
    for name, items in _cycle_suites():
        specs = [asdict(cfg) for _, cfg in items]
        previous = read(RUNS / (name + "_inputs.json"))
        # The first archived cycles predate the optional trim and slot keys.
        require(
            [{"trim_kg": 0.30, "slot_mm": 90} | s for s in previous] == specs,
            name + " input mismatch",
        )
        definitions[name] = [dict(group=k, **asdict(c)) for k, c in items]
        for key in FLIGHT_GROUPS:
            screens[name + "_" + key] = read(RUNS / (name + "_" + key + "_eyes.json"))
    with (out / "rotors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(motors[0]))
        writer.writeheader()
        writer.writerows(motors)
    for name, obj in [("settings", definitions), ("screens", screens)]:
        (out / (name + ".json")).write_text(
            json.dumps(
                obj,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf8",
        )
    for filename in FILES:
        path = out / filename
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    (out / "sha256.json").write_bytes(
        json.dumps({n: digest(out / n) for n in FILES}, indent=2).encode()
    )
    return verify_candidate(out)


def _eye(check, names):
    bad = set(check["bad_cases"])
    require(check["cases"] == len(names) and bad <= names, "Missing or stray seat data")
    require(
        check["states"] > 0 and check["combinations"] == 17 * check["states"],
        "Seat count",
    )
    require(set(check["slack_samples"]) <= bad, "Missing slack flag")
    require(
        bool(bad) == bool(check["new_fail"] or check["slack_samples"]),
        "Inconsistent seat defects",
    )
    if not bad:
        lo, hi = map(number, check["pitch_deg"])
        s0, s1 = map(number, check["stroke_mm"])
        require(
            68 <= lo <= hi <= 112
            and 0 < s0 <= s1 < 10.5
            and number(check["branch_min_N"][0]) > 0,
            "Seat excursion in clean group",
        )
    return bad


def _repair(row, cfg, motors, bad, kg):
    n = row["case"]
    require(
        cfg["name"] == n and cfg["cap"] == CAP and int(row["seed"]) == cfg["seed"],
        n + " settings",
    )
    close(row["deg"], cfg.get("azimuth", 180 if cfg["side"] < 0 else 0), n + " bearing")
    delta = 6 * (0.293 - cfg["per"]) + cfg.get("trim_kg", 0.3) - 0.3
    require(abs(number(row["kg"]) - (kg + 0.015 + delta)) < 1e-6, n + " incorrect mass")
    if "trim_g" in row:
        close(row["trim_g"], 1000 * cfg.get("trim_kg", 0.30), n + " trim")
    if "lift_loss_N" in row:
        close(
            row["lift_loss_N"],
            cfg["lift_loss_N"] if "lift_loss_N" in cfg else 0,
            n + " lift",
        )
        close(
            row["extra_per_aircraft_g"], 1000 * (0.293 - cfg["per"]), n + " mass offset"
        )
    for prefix, key in (("C", "cmd_pct"), ("T", "resp_pct")):
        v = [number(a[prefix + str(i)]) for a in motors.values() for i in range(1, 5)]
        require(min(v) >= 0, n + " negative peak")
        for motor in motors.values():
            peaks = [number(motor[prefix + str(i)]) for i in range(1, 5)]
            collective = number(motor["cmd_N" if prefix == "C" else "actual_N"])
            require(
                max(peaks) - 1e-9 <= collective <= sum(peaks) + 1e-9,
                n + " collective inconsistent",
            )
        close(row[key], 100 * (1 - 4 * max(v) / CAP), n + " rotor peak")
    require((row["eye_ok"] == "True") == (n not in bad), n + " seat")
    accepted = (
        row["strict"] == "True"
        and row["clipped"] == "False"
        and n not in bad
        and number(row["gap_mm"]) > 0
    )
    if accepted:
        require(
            all(
                [
                    row["status"] == "finished",
                    row["lock"] == row["impact"] == "pass",
                    row["vision"] == row["verified"] == row["mechanics"] == "True",
                    min(number(row["cmd_pct"]), number(row["resp_pct"])) >= 10,
                    number(row["collision_N"]) < 0.05,
                    number(row["slip_mm"]) <= 1,
                    number(row["joint_ratio"]) <= 1,
                    number(row["line_vertical_min_N"]) >= 1,
                    number(row["minsep_m"]) >= 0.706,
                    number(row["speed_dps"]) <= 36,
                    number(row["tilt_deg"]) <= 5,
                    number(row["line_angle_deg"]) <= 35,
                    number(row["kg"]) <= 29,
                    number(row["duration_s"]) <= 30,
                    abs(number(row["side_s"]) - 4.0) <= 2.1 * cfg["dt"],
                ]
            ),
            n + " unearned transfer pass",
        )
        close(row["pulse_Ns"], 1.5, n + " verification impulse")
    require(row["overall"] == str(accepted), n + " transfer outcome")


def _flight(row, cfg, bad, kg):
    n = row["case"]
    require(n == cfg["name"] and row["group"] == cfg["group"], "Incorrect cycle row")
    require(
        abs(number(row["kg"]) - (kg + 0.015 + cfg["extra_kg"] + cfg["trim_kg"] - 0.30))
        < 1.0e-6,
        n + " cycle mass",
    )
    for key, peak in (("cmd_pct", "max_cmd_rotor_N"), ("resp_pct", "max_resp_rotor_N")):
        close(
            row[key],
            100 * (1 - 4 * number(row[peak]) / (CAP * cfg["cap_factor"])),
            n + " margin",
        )
    slot = (
        min(
            number(row[k])
            for k in ("rope_gap_mm", "collar_gap_mm", "other_racks_lower_mm")
        )
        > 0
    )
    require(
        row["cable_clearance"] == str(slot)
        and row["eye_ok"] == str("cycle" + n not in bad),
        n + " contact audit",
    )
    require(row["cycle_ok"] == str(not row["failed"]), n + " missing failure")
    ok = not row["failed"] and slot and "cycle" + n not in bad
    if ok:
        require(
            all(
                [
                    not cfg["fail"],
                    row["stop"] == "complete",
                    row["docked"] == "True",
                    number(row["t_end_s"]) == 22,
                    number(row["touchdown_mm_s"]) <= 50,
                    number(row["kg"]) <= 29,
                    number(row["separation_m"]) >= 0.706,
                    number(row["min_vertical_N"]) >= 1,
                    min(number(row["cmd_pct"]), number(row["resp_pct"])) >= 10,
                    number(row["base_tilt_deg"]) <= 5,
                    number(row["body_tilt_deg"]) <= 15,
                    number(row["line_deg"]) <= 35,
                    number(row["z_error_mm"]) <= 20,
                    number(row["xy_mm"]) <= 100,
                    number(row["end_rotor_N"]) < 0.001,
                    row["fallback"] == str(cfg["dropout_s"] > 0.15),
                ]
            ),
            n + " unearned landing pass",
        )
    require(str(ok) == row["overall"], n + " cycle outcome")


def _peak_certificate(active, floor):
    """Find a matching lower bound without using the optimiser or NumPy.

    Weight the force and moment balance by an affine function zero on two
    anchors. For l <= T_i <= h, sum a_i(T_i-l) <= (h-l) sum max(a_i,0).
    The bound is exact when the archived feasible peak attains it.
    """
    best = floor
    for (x, y, _), (u, v, _) in combinations(active, 2):
        for sign in (1, -1):
            a = [sign * ((u - x) * (j - y) - (v - y) * (i - x)) for i, j, _ in active]
            pos = sum(max(s, 0.0) for s in a)
            if pos > 1e-9:
                best = max(
                    best,
                    floor + sum(s * (p[2] - floor) for s, p in zip(a, active)) / pos,
                )
    return best


def _bounds(rows, kg):
    anchors = read(INPUTS / "anchors.json")
    require(len(anchors) == 6, "Six anchor points required")
    items = {r["item"]: number(r["total_g"]) for r in table(INPUTS / "mass.csv")}
    unit = (
        sum(items[k] for k in ("机身含电池", "机端含主绳", "机端关节附加预留"))
        * G
        / 6000
    )
    reference = next(r for r in rows if r["path"] == "normal")
    base_roll = number(reference["roll_Nm"])
    base_pitch = number(reference["pitch_Nm"])
    for row in rows:
        floor = number(row["floor_N"])
        lost = int(row["failed_unit"])
        tag = "Static " + row["path"] + " " + str(lost) + " "
        active = []
        for i, (x, y) in enumerate(anchors, 1):
            t = row[f"line_{i}_N"]
            if i == lost:
                require(t == "", tag + "failed unit still pulling")
            else:
                require(number(t) >= floor - 1e-8, tag + "line floor")
                active.append((number(x), number(y), number(t)))
        roll = sum(y * t for _, y, t in active)
        pitch = -sum(x * t for x, _, t in active)
        close(roll, number(row["roll_Nm"]), tag + "roll")
        close(pitch, number(row["pitch_Nm"]), tag + "pitch")
        dx, dy = anchors[lost - 1] if row["path"] == "held_at_anchor" else (0.0, 0.0)
        close(roll, base_roll + unit * dy, tag + "load path roll")
        close(pitch, base_pitch - unit * dx, tag + "load path pitch")
        peak = max(t for _, _, t in active)
        close(peak, _peak_certificate(active, floor), tag + "peak certificate")
        n = len(active)
        maximum = unit + peak
        total = n * unit + sum(t for _, _, t in active)
        gross = kg + 0.015 + number(row["trim_g"]) / 1000 - 0.300
        expected = (gross - 1.184 * 0.90 * 2.5**3) * G
        if row["path"] == "external_capture":
            expected -= unit
        require(abs(expected - total) < 1.0e-5, tag + "weight and buoyancy")
        for key, value in {
            "total_required_N": total,
            "total_surplus_at_90pct_N": 0.90 * CAP * n - total,
            "mean_collective_N": total / n,
            "maximum_collective_N": maximum,
            "minimum_rating_at_10pct_N": maximum / 0.90,
            "tight_unit_surplus_at_90pct_N": 0.90 * CAP - maximum,
        }.items():
            close(number(row[key]), value, tag + key)


def verify_candidate(folder: Path | None = None, kg=28.76382098):
    folder = folder if folder is not None else RESULTS / "u14"
    manifest = read(folder / "sha256.json")
    require(set(manifest) == set(FILES), "Incomplete U14 snapshot")
    for fname in FILES:
        require(digest(folder / fname) == manifest[fname], "Changed U14 file " + fname)
    settings = read(folder / "settings.json")
    eyes = read(folder / "screens.json")
    motors = indexed(folder / "rotors.csv", "aircraft")
    groups = {
        prefix + k: v for prefix in ("", "b", "cb") for k, v in MAIN_GROUPS.items()
    }
    groups.update({prefix + k: v for prefix in ("", "c") for k, v in STRESS.items()})
    groups.update({p + k: 12 for p in ("b", "c") for k in ("paired", "severe")})
    require(set(settings) == set(groups) | set(CYCLES), "U14 suite coverage")
    for tag, items in _repair_suites():
        require(settings[tag] == items, tag + " protocol mismatch")
    for tag, items in _cycle_suites():
        require(
            settings[tag] == [dict(group=g, **asdict(t)) for g, t in items],
            tag + " protocol mismatch",
        )
    require(
        set(eyes) == set(groups) | {x + "_" + g for x in CYCLES for g in FLIGHT_GROUPS},
        "Missing eye summary",
    )
    repair = [r for name in TRANSFER for r in table(folder / (name + ".csv"))]
    require(
        Counter(x["group"] for x in repair) == groups
        and len(repair) == len(motors) == 324,
        "Missing repair cases",
    )
    require({r["case"] for r in repair} == motors.keys(), "Missing or repeated cases")
    for key in groups:
        subset = [r for r in repair if r["group"] == key]
        require(len(subset) == len(settings[key]), "Case count")
        bad = _eye(eyes[key], {r["case"] for r in subset})
        for r, cfg in zip(subset, settings[key]):
            _repair(r, cfg, motors[r["case"]], bad, kg)
    cycles = {}
    for name in CYCLES:
        batch = table(folder / (name + ".csv"))
        require(
            Counter(r["group"] for r in batch) == FLIGHT_GROUPS
            and len(batch) == len(settings[name]) == 49,
            "Missing cycle group",
        )
        require(len({r["case"] for r in batch}) == 49, "Duplicate cycle")
        exclusions = {
            g: _eye(
                eyes[name + "_" + g],
                {"cycle" + r["case"] for r in batch if r["group"] == g},
            )
            for g in FLIGHT_GROUPS
        }
        for row, cfg in zip(batch, settings[name]):
            _flight(row, cfg, exclusions[row["group"]], kg)
        cycles[name] = batch
    pairs = table(folder / "u14_load_bounds.csv")
    expected = {
        (trim, path, i, level)
        for trim in (150, 300)
        for path in ("normal", "external_capture", "held_at_anchor")
        for i in ([0] if path == "normal" else range(1, 7))
        for level in (0, 1)
    }
    require(
        len(pairs) == len(expected)
        and {
            (
                number(r["trim_g"]),
                r["path"],
                int(r["failed_unit"]),
                number(r["floor_N"]),
            )
            for r in pairs
        }
        == expected,
        "Missing force bounds",
    )
    _bounds(pairs, kg)
    wide = cycles["cycleswltall"]

    def counts(items):
        return (sum(r["overall"] == "True" for r in items), len(items))

    return dict(
        fixed=counts([r for r in repair if r["group"] in MAIN_GROUPS]),
        guarded=counts(
            [r for r in repair if r["group"] in {"b" + k for k in MAIN_GROUPS}]
        ),
        light=counts([r for r in repair if r["group"].startswith("cb")]),
        stress=counts([r for r in repair if r["group"] in STRESS]),
        light_stress=counts(
            [r for r in repair if r["group"] in {"c" + k for k in STRESS}]
        ),
        **{
            g: counts([r for r in repair if r["group"] == g])
            for g in ("bpaired", "cpaired", "bsevere", "csevere")
        },
        **{k: counts(v) for k, v in cycles.items()},
        operations=counts([r for r in wide if r["group"] not in ("negative", "loss")]),
        loss=counts([r for r in wide if r["group"] == "loss"]),
        unsettled=counts([r for r in wide if r["case"].endswith("unsettled")]),
        weaker=counts([r for r in wide if r["case"].endswith("weaker")]),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Create a local snapshot from complete new runs",
    )
    print(
        json.dumps(
            freeze() if parser.parse_args().freeze else verify_candidate(), indent=2
        )
    )
