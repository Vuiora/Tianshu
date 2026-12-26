"""Generate new physics traces in runs/ without modifying the published data."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tianshu.cases import TAGS, suite12, suite13
from tianshu.paths import RESULTS, RUNS


def suites(version):
    generate = {12: suite12, 13: suite13}[version]
    return {tag: generate(tag) for tag in TAGS[version]}


def case_index():
    return {
        cfg["name"]: (version, cfg)
        for version in TAGS
        for batch in suites(version).values()
        for cfg in batch
    }


def read_card(directory: Path, version):
    filename = {12: "scorecard.csv", 13: "scorecard13.csv"}[version]
    with (directory / filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        result = {row["case"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate scorecard case")
        return result


def simulate(cfg):
    # A worker owns its MuJoCo world. Do not use threads for shared model globals.
    from tianshu.repair import run

    run(cfg)
    return json.loads((RUNS / (cfg["name"] + ".json")).read_text(encoding="utf-8"))


def run_one(name):
    from tianshu.audit8 import get
    from tianshu.audit9 import examine
    from tianshu.eyes import scan
    from tianshu.review12 import stats
    from tianshu.review13 import monitor, slip_alert

    version, cfg = case_index()[name]
    record = simulate(cfg)
    check = examine(record, [])
    stats(name, [])
    clipped = False
    if version == 13:
        clipped = monitor(name)["clipped"]
        print("Slip monitor:", slip_alert(name))
    scan([name], name + "_eyes")
    eye_ok = name not in get(name + "_eyes")["bad_cases"]
    passed = bool(
        check["strict_pass"] and eye_ok and record["gap_mm_min"] > 0 and not clipped
    )
    ref = read_card(RESULTS / f"u{version}", version)[name]
    print(
        f"{name}: overall={passed}, reference={ref['overall']}, "
        f"command reserve={check['cmd_reserve_pct']:.3f}%, "
        f"response reserve={check['actual_reserve_pct']:.3f}%"
    )
    return str(passed) == ref["overall"]


def compare(version):
    reference = read_card(RESULTS / f"u{version}", version)
    fresh = read_card(RUNS, version)
    if fresh.keys() != reference.keys():
        raise ValueError("Case names differ from the reference release")
    changed = [n for n in fresh if fresh[n]["overall"] != reference[n]["overall"]]
    print(
        f"U{version}: {len(fresh) - len(changed)}/{len(fresh)} overall verdicts match"
    )
    for key in ["cmd_reserve_pct", "actual_reserve_pct", "slip_mm"]:
        diff = max(abs(float(fresh[n][key]) - float(reference[n][key])) for n in fresh)
        print(f"  max absolute difference in {key}: {diff:.6g}")
    if changed:
        print("Verdicts changed:", ", ".join(changed))
    return not changed


def reproduce(version, workers):
    from tianshu import review12, review13

    RUNS.mkdir(exist_ok=True)
    batches = suites(version)
    jobs = [cfg for batch in batches.values() for cfg in batch]
    print(f"U{version}: {len(jobs)} simulations, {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = {r["name"]: r for r in pool.map(simulate, jobs)}
    for tag, batch in batches.items():
        for suffix, data in (
            ("inputs", batch),
            ("results", [results[c["name"]] for c in batch]),
        ):
            path = RUNS / f"{tag}_{suffix}.json"
            path.write_text(
                json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
            )
    print("Auditing full-resolution traces...", flush=True)
    {12: review12, 13: review13}[version].main()
    return compare(version)
