"""Independent replay of captive vertical cycles. No hardware access."""

from __future__ import annotations

import contextlib
import csv
import io
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from tianshu import eyes
from tianshu.liftoff import DURATION, HEIGHT, HOLD, STEP, run
from tianshu.paths import RUNS
from tianshu.protocol14 import Trial, selection
from tianshu.protocol14 import cases as cases


def audit(cfg, r):
    from tianshu.clearance import inspect

    z = r["trace"]
    c = r["cmd"]
    y = r["act"]
    p = r["supports"]
    dt = float(r["dt"])
    cap = float(r["cap"])
    stride = round(STEP / dt)
    # Check channels at their own rates. An early stop is kept as a failure.
    if (
        dt != cfg.dt
        or not np.isfinite(cap)
        or abs(cap - 23.444 * cfg.cap_factor) > 1e-12
        or len(z) < 2
        or abs(r["kg"] - 28.47882097 - cfg.trim_kg - cfg.extra_kg) > 1e-6
        or z.shape != (len(c), 24)
        or p.shape != (len(c), 10)
        or not np.allclose(z[:, 0], np.arange(len(z)) * STEP, atol=1.0e-10, rtol=0)
        or y.shape[1:] != (6, 4)
        or c.shape[1:] != (6, 4)
        or len(y[::stride]) != len(c)
        or r["qpos"].shape != (len(c), 49)
        or r["bearing"].shape != (len(y[:: round(0.005 / dt)]), 6, 6)
        or any(
            not np.isfinite(r[key]).all()
            for key in (
                "kg",
                "trace",
                "cmd",
                "act",
                "supports",
                "qpos",
                "bearing",
                "release_at",
            )
        )
    ):
        raise ValueError("Invalid aircraft, cradle or motor data")
    sent = np.clip(c, 0, cap / 4).repeat(stride, 0)[: len(y)]
    if cfg.fail:
        sent[round(7.5 / dt) :, cfg.fail - 1, :] = 0.0
    prev = np.concatenate([np.zeros((1, 6, 4)), y[:-1]])
    if (
        abs(y - prev - dt / 0.055 * (sent - prev)).max() > 1.0e-10
        or abs(c.max((1, 2)) - z[:, 18]).max() > 1.0e-10
        or abs(y[::stride].max((1, 2)) - z[:, 19]).max() > 1.0e-10
    ):
        raise ValueError("Motor replay failed")
    t = z[:, 0]
    started = (t >= 0.06) & (t < 0.18)
    airborne = p.max(1) < 0.01
    first = np.flatnonzero(airborne & (t > 2))
    coast = (t >= HOLD + 0.15) & (t < 7.50)
    motion = (t >= 3.0) & (t <= 10.0)
    landing = np.flatnonzero((p[:, :4].max(1) > 0.01) & (t > 8))
    last = t > DURATION - 0.5
    docked = bool(
        last.any()
        and (p[last] > 0.05).all()
        and np.all(z[last, 16:18] == [4, 6])
        and abs(z[last, 6]).max() < 0.005
        and abs(z[last, 3]).max() < 0.003
        and z[last, 23].max() < 0.020
        and y[-1].max() < 0.001
        and c[-1].max() < 0.001
        and r["release_at"] > 0
    )
    touchdown = abs(z[landing[0] - 1, 6]) if len(landing) else None
    height_error = max(abs(z[:, 3] - z[:, 7]))
    xy = np.linalg.norm(z[:, 1:3], axis=1).max()
    angles = np.degrees(np.arccos(np.clip(z[:, 10:13].min(0), -1, 1)))
    ok_start = bool(
        started.any() and (p[started] > 0.05).all() and c[started].max() == 0.0
    )
    ok_hover = bool(
        len(first) > 0
        and coast.any()
        and t[-1] >= 10.0
        and np.max(abs(z[coast, 3] - HEIGHT)) <= 0.01
        and airborne[motion].all()
    )
    clear = bool(
        len(first) > 0
        and len(landing) > 0
        and airborne[np.flatnonzero(t >= 3.0)[0] : landing[0]].all()
    )
    min_res = 100 * (1 - c.max() * 4 / cap)
    actual = 100 * (1 - y.max() * 4 / cap)
    fail = []
    cable = inspect(cfg, r["qpos"])
    gates = dict(
        complete=str(r["stop"]) == "complete" and len(y) == round(DURATION / dt),
        initial=ok_start,
        hover=ok_hover,
        no_contact=clear,
        return_to_pads=docked,
        touchdown=touchdown is not None and touchdown <= 0.05,
        mass=r["kg"] <= 29,
        margin=min(min_res, actual) >= 10.0 and c.min() >= 0,
        envelope=height_error <= 0.02 and xy <= 0.10 and z[:, 23].max() <= 0.15,
        angle=angles[0] <= 5 and angles[1] <= 15 and angles[2] <= 35,
        taut=z[:, 13].min() >= 1.0,
        separation=z[:, 15].min() >= 0.706,
        fallback=bool(z[:, 21].max()) == (cfg.dropout_s > 0.15),
        cable_clearance=cable["rack_ok"],
    )
    for k, v in gates.items():
        if not v:
            fail.append(k)
    return dict(
        case=cfg.name,
        stop=str(r["stop"]),
        kg=float(r["kg"]),
        t_end_s=len(y) * dt,
        liftoff_s=float(t[first[0]]) if len(first) else None,
        height_m=float(z[:, 3].max()),
        z_error_mm=float(1000 * height_error),
        xy_mm=float(xy * 1000),
        base_tilt_deg=float(angles[0]),
        body_tilt_deg=float(angles[1]),
        line_deg=float(angles[2]),
        separation_m=float(z[:, 15].min()),
        min_vertical_N=float(z[:, 13].min()),
        max_line_N=float(z[:, 14].max()),
        cmd_pct=float(min_res),
        resp_pct=float(actual),
        rope_gap_mm=cable["rope_gap_mm"],
        collar_gap_mm=cable["collar_gap_mm"],
        rope_time_s=cable["rope_time_s"],
        rope_unit=cable["rope_unit"],
        cable_clearance=cable["rack_ok"],
        other_racks_lower_mm=cable["other_racks_lower_mm"],
        max_cmd_rotor_N=float(c.max()),
        max_resp_rotor_N=float(y.max()),
        max_age_ms=float(z[:, 20].max() * 1000),
        fallback=bool(z[:, 21].max()),
        motor_down_s=float(r["release_at"]),
        docked=docked,
        contact_s=float(t[landing[0]]) if len(landing) else None,
        touchdown_mm_s=float(touchdown * 1000) if touchdown is not None else None,
        end_rotor_N=float(y[-1].max()),
        cycle_ok=not fail,
        failed="|".join(fail),
    )


def _worker(args):
    group, cfg = args
    r = run(cfg)
    row = audit(cfg, r)
    name = "cycle" + cfg.name
    np.savez(RUNS / (name + "_flex.npz"), bearing=r["bearing"])
    np.savez_compressed(
        RUNS / (name + ".npz"), **{k: v for k, v in r.items() if k != "bearing"}
    )
    return dict(group=group, **row)


def _recheck(args):
    group, cfg = args
    name = "cycle" + cfg.name
    with (
        np.load(RUNS / (name + ".npz"), allow_pickle=False) as main,
        np.load(RUNS / (name + "_flex.npz"), allow_pickle=False) as flex,
    ):
        record = {k: main[k] for k in main.files}
        record["bearing"] = flex["bearing"]
    return dict(group=group, **audit(cfg, record))


def execute(
    scenario, workers, as_json=False, light=False, wide=False, audit_only=False
):
    selected = selection(scenario, light, wide)
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = "cycles" + ("w" if wide else "") + ("lt" if light else "") + scenario
    inputs = RUNS / (tag + "_inputs.json")
    if audit_only:
        saved = json.loads(inputs.read_text(encoding="utf8"))
        if [Trial(**item) for item in saved] != [c for _, c in selected]:
            raise ValueError("Stored cycle inputs differ from this suite")
    else:
        inputs.write_text(
            json.dumps([asdict(c) for _, c in selected], indent=2), encoding="utf8"
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(_recheck if audit_only else _worker, selected):
            rows.append(row)
            if not as_json:
                print(row["case"], "cycle", row["cycle_ok"], row["failed"], flush=True)
    # Isolate loss cases so their failed eyes do not contaminate nominal extrema.
    for group in sorted({x["group"] for x in rows}):
        batch = [r for r in rows if r["group"] == group]
        fname = tag + "_" + group + "_eyes"
        with contextlib.redirect_stdout(io.StringIO()):
            eyes.scan(["cycle" + r["case"] for r in batch], fname)
        e = json.loads((RUNS / (fname + ".json")).read_text(encoding="utf8"))
        if e["cases"] != len(batch) or e["combinations"] != e["states"] * 17:
            raise ValueError("Incomplete cradle eye audit")
        for r in batch:
            r["eye_ok"] = "cycle" + r["case"] not in e["bad_cases"]
            r["overall"] = r["cycle_ok"] and r["eye_ok"]
    with (RUNS / (tag + ".csv")).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            "All checks",
            sum(r["overall"] for r in rows),
            "/",
            len(rows),
            RUNS / (tag + ".csv"),
        )
    return all(r["overall"] for r in rows)
