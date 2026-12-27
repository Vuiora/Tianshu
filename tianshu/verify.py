"""Cross-check published text artifacts. No simulator or network access required."""

import csv
import json
import math
from collections import defaultdict

from tianshu.paths import INPUTS, RESULTS
from tianshu.runner import read_card, suites


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(value, reference, field):
    require(
        math.isclose(float(value), float(reference), rel_tol=1e-10, abs_tol=1e-9),
        f"{field}: {value} != {reference}",
    )


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def indexed(path, key):
    rows = defaultdict(dict)
    for row in table(path):
        case = rows[row["case"]]
        number = int(row[key])
        require(
            number not in case, f"Duplicate aircraft in {path.name} for {row['case']}"
        )
        case[number] = row
    for name, aircraft in rows.items():
        require(set(aircraft) == set(range(1, 7)), f"{name}: expected six aircraft")
    return rows


def check_trial(version, spec, data, row, motors, roles, faults, kg):
    name = spec["name"]
    require(
        data["name"] == name and data["spec"] == spec, f"{name}: result configuration"
    )
    require(data["status"] == row["status"] == row["result"], f"{name}: status")
    cap = spec["cap"]
    require(cap == 23.444, f"{name}: thrust input")
    # Match the simulator's mass check to one milligram. The ledger uses
    # rounded component masses, while the world recomputes seat inertia.
    require(abs(float(row["kg"]) - kg) < 1e-6, name + " mass ledger")
    for field, expected in (
        ("cap", cap),
        ("seed", spec["seed"]),
        ("side_N", spec["side"]),
        ("slip_mm", data["slip_mm"]),
        ("kg", data["kg"]),
    ):
        close(row[field], expected, name + " " + field)
    command, response = (
        max(float(m[f"{prefix}{i}"]) for m in motors.values() for i in range(1, 5))
        for prefix in ("C", "T")
    )
    for prefix, delta, field, metric in (
        ("cmd", command, "cmd_N", "cmd_reserve_pct"),
        ("resp", response, "rotor_eq_N", "actual_reserve_pct"),
    ):
        close(4 * delta, data[field], name + " " + field)
        reserve = 100 * (1 - 4 * delta / cap)
        close(row[metric], reserve, name + " " + metric)
        if row[prefix + "_pct"]:
            close(row[prefix + "_pct"], reserve, name + " " + prefix)
    total = max(float(m["cmd_N"]) for m in motors.values())
    close(row["cmd_N"], total, name + " collective")
    close(
        sum(float(r["accept_Ns"]) for r in roles.values()),
        sum(float(r["shed_Ns"]) for r in roles.values()),
        name + " transfer",
    )
    command_ok = data["cmd_min"] >= 0 and max(command * 4, total) <= 0.9 * cap
    reserve_ok = max(4 * response, data["peak_N"]) <= 0.9 * cap
    require(
        data["reserve_ok"] == reserve_ok and data["mass_ok"] == (kg <= 29),
        name + " budget",
    )
    verified = all(
        row[k] == "True" for k in ("locked", "mechanics", "vision", "pulse_ok")
    )
    if verified:
        require(
            data["status"] == "finished" and data["slip_mm"] <= 1, name + " completion"
        )
        close(row["impulse_Ns"], spec["challenge"] * spec["pulse"], name + " impulse")
    within = verified and reserve_ok and kg <= 29
    strict = (
        within and command_ok and row["interlock_test"] == row["impact_test"] == "pass"
    )
    clear = name not in faults
    passed = strict and clear and bool(row["gap"]) and float(row["gap"]) > 0
    if version == 13:
        clipped = data["cmd_min"] < 0 or command > cap / 4
        require(row["clipped"] == str(clipped), name + " clipping")
        passed = passed and not clipped
    for key, expected in (
        ("command_ok", command_ok),
        ("reserve", reserve_ok),
        ("verified", verified),
        ("within_budget", within),
        ("strict_pass", strict),
        ("eye_screen", clear),
        ("overall", passed),
    ):
        require(row[key] == str(expected), f"{name}: inconsistent {key}")
    return passed


def verify_suite(version, folder, kg):
    card = read_card(folder, version)
    motors = indexed(
        folder / ("rotors13.csv" if version == 13 else "rotors.csv"), "aircraft"
    )
    roles = indexed(folder / f"roles{version}.csv", "unit")
    eyes = read(folder / f"eyes{version}.json")
    faults = set(eyes["bad_cases"])
    require(
        eyes["cases"] == len(card) and faults <= card.keys(), "Unknown seat results"
    )
    require(eyes["combinations"] == 17 * eyes["states"], "Seat screening counts")
    require(
        card.keys() == motors.keys() == roles.keys(), "Inconsistent aircraft records"
    )
    seen = set()
    counts = {}
    for tag, configs in suites(version).items():
        require(read(folder / f"{tag}_inputs.json") == configs, f"{tag}: inputs")
        records = read(folder / f"{tag}_results.json")
        require(len(records) == len(configs), f"{tag}: wrong case count")
        passed = 0
        for spec, data in zip(configs, records):
            name = spec["name"]
            require(name not in seen, f"Repeated case {name}")
            seen.add(name)
            passed += check_trial(
                version, spec, data, card[name], motors[name], roles[name], faults, kg
            )
        counts[tag] = (passed, len(configs))
    require(seen == card.keys(), "Scorecard and case list differ")
    group_key = "law" if version == 13 else "mode"
    groups = table(folder / f"groups{version}.csv")
    expected = list(card.values())[: 64 if version == 13 else 48]
    require(len(groups) * 8 == len(expected), "Group count")
    for i, group in enumerate(groups):
        batch = expected[i * 8 : i * 8 + 8]
        require(
            all(
                r[group_key] == group[group_key] and r["side_N"] == group["side"]
                for r in batch
            ),
            f"Incorrect paired group {i}",
        )
        require(
            sum(r["overall"] == "True" for r in batch) == int(group["passed"]),
            f"Group {i} passes",
        )
        for k in ("cmd_pct", "resp_pct", "gap"):
            close(group["min_" + k], min(float(r[k]) for r in batch), k)
        if version == 13:
            close(
                group["mean_switches"],
                sum(int(r["switches"]) for r in batch) / 8,
                "switch count",
            )
    return counts


def verify():
    kg = sum(float(r["total_g"]) for r in table(INPUTS / "mass.csv")) / 1000
    print(f"Mass ledger: {kg:.6f} kg including part")
    for version in (12, 13):
        counts = verify_suite(version, RESULTS / f"u{version}", kg)
        count = sum(n for _, n in counts.values())
        totals = ", ".join(f"{name} {p}/{n}" for name, (p, n) in counts.items())
        print(f"U{version}: {count} records consistent. Simulation passes: {totals}")
    from tianshu.candidate import verify_candidate

    counts = verify_candidate(kg=kg)
    print("U14: 324 repair, 147 vertical-cycle and 52 static records consistent.")
    print(
        "U14c: "
        + ", ".join(
            f"{key} {counts[key][0]}/{counts[key][1]}"
            for key in (
                "light",
                "light_stress",
                "cpaired",
                "csevere",
                "operations",
                "unsettled",
                "loss",
                "weaker",
            )
        )
    )
