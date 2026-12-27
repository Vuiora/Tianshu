"""Independent inspection of stored outputs. No model control or device access."""

import csv
import json

import numpy as np

from tianshu.camera7 import observe
from tianshu.paths import RUNS as D


def get(tag):
    return json.loads((D / (tag + ".json")).read_text(encoding="utf-8-sig"))


def write(tag, rows):
    with (D / (tag + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def trace(tag):
    return np.genfromtxt(
        D / (tag + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf8"
    )


def check(r):
    n = r["name"]
    s = r["spec"]
    dt = s["dt"]
    summary = dict(
        case=n,
        deg=s.get("angle", 0),
        seed=s["seed"],
        result=r["status"],
        body_g=1470 - 1000 * s["per"],
        extra_g=s["add"] * 1000,
        module_g=250,
        kg=r.get("kg"),
        cap=s["cap"],
        duration=None,
        vision=False,
        release=False,
        locked=False,
        impulse_Ns=0,
        pulse_ok=False,
        mechanics=False,
        verified=False,
        within_budget=False,
        xy_mm=None,
        v_mm_s=None,
        max_deg=None,
        rail_min_N=None,
        slip_mm=r.get("slip_mm"),
        lock_deflection_mm=r.get("drift_lock_mm"),
        peak_lock_N=r.get("wall_max"),
        peak_seat_N=r.get("peak_seat"),
        peak_UAV_N=r.get("peak_N"),
        joint_ratio=r.get("torque_ratio"),
        required_N=r.get("capacity_required_N"),
        reserve=r.get("reserve_ok"),
        mass=r.get("mass_ok"),
        stress_MPa=None,
        ratio=None,
    )
    if r["status"] == "vision_reject":
        assert s.get("hide") and not (D / (n + ".csv")).exists()
        return summary
    assert (
        abs(
            r["kg"]
            - (
                30.4218209701
                - 6 * s["per"]
                + s["add"]
                + s.get("synchronizer", {}).get("kg", 0.0)
                - (0.300 - s.get("trim_kg", 0.300))
                - (0.02819529 if s["kind"] == "thin" else 0)
            )
        )
        < 1e-6
    )
    assert r["mass_ok"] == (r["kg"] <= 29)
    assert r["reserve_ok"] == (max(r["rotor_eq_N"], r["peak_N"]) <= 0.90 * s["cap"])
    t = trace(n)
    ev = dict(r["events"])
    assert np.all(np.diff(t["t"]) > 0)
    assert max(t["T" + str(i)].max() for i in range(1, 7)) <= r["peak_N"] + 1.0e-6
    assert max(t["rotor_N"]) * 4 <= r["rotor_eq_N"] + 1e-6
    f = r["wall_max"]
    L = s["height"] * 1e3 + 1
    stress = np.hypot(12 * f * L / (2.9 * 16), np.sqrt(3) * 1.5 * f / (2.9 * 4))
    summary.update(
        release="release" in ev,
        stress_MPa=stress,
        ratio=(180 / stress if stress > 0 else None),
    )
    if "engage" in ev:
        k = np.load(D / (n + "_engage.npz"))["a"]
        end = k[-round(0.5 / dt) :]
        locked = (
            r["latch"]
            and s.get("mode", "lock") == "lock"
            and r["drift_lock_mm"] < 0.35
            and (abs(end[:, 11:13].sum(1) - 0.25 * 9.80665) <= 0.25).all()
            and end[:, 11:13].min() >= 1
            and abs(end[-1, 5] - 33.0) < 0.35
            and end[-1, 6:10].min() > 0
            and end[-1, 6:10].max() < 2.31
            and end[-1, 10] == 1
        )
        if locked:
            start = int(np.argmax(k[:, 10] > 0))
            assert start >= round(0.06 / dt)
            # Distances stored in millimetres, reactions in N.
            assert k[start - round(0.06 / dt) : start, 1:5].min() > 0.18
        summary["locked"] = bool(locked)
    if "verify" not in ev:
        assert not s.get("jam") or "release" not in ev
        return summary
    a = np.load(D / (n + "_impact.npz"))["a"]
    push = a[:, 7:10]
    active = np.linalg.norm(push, axis=1) > 1e-7
    angle = np.deg2rad(s.get("angle", 0))
    impulse = push.sum(axis=0) * dt
    direction = 1.5 * np.array([np.cos(angle), np.sin(angle), 0])
    pulse = (
        abs(active.sum() * dt - 0.3) < 1e-7
        and np.linalg.norm(impulse - direction) < 1e-7
        and np.allclose(np.linalg.norm(push[active], axis=1), 5.0)
    )
    xy = np.linalg.norm(a[:, 1:3] - np.array(r["dst"][:2]), axis=1).max() * 1000
    z = abs(a[:, 3] - r["dst"][2]).max() * 1000
    vel = np.linalg.norm(a[:, 4:7], axis=1).max() * 1000
    summary.update(
        impulse_Ns=np.linalg.norm(impulse),
        pulse_ok=bool(pulse),
        xy_mm=xy,
        v_mm_s=vel,
        max_deg=a[:, -1].max(),
        rail_min_N=a[:, 10].min(),
    )
    if r["status"] != "finished":
        return summary
    assert abs(len(a) * dt - 2) < 1.0e-8
    summary["duration"] = ev["verify"] + 2
    v = np.load(D / (n + "_verification.npz"))["samples"]
    assert len(v) == 400
    pts = np.array(
        [
            observe(p[None] * 1000, 7800031 + 79 * s["seed"] + j)[0]
            for j, p in enumerate(v[-180::20, 1:4])
        ]
    )
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) >= 5:
        e = np.median(pts, axis=0) - np.array(r["measured"][1]) * 1000
        summary["vision"] = bool(np.linalg.norm(e[:2]) <= 2 and abs(e[2]) <= 1)
    stages = [
        "align",
        "grip",
        "lift",
        "move",
        "lower",
        "seat",
        "engage",
        "release",
        "withdraw",
        "verify",
    ]
    h = t[t["stage"] == "move"]
    c = t[t["stage"] == "verify"]
    ok = all(
        [
            list(ev) == stages,
            xy <= 2,
            z <= 1,
            vel < 5,
            a[:, -1].max() < 3,
            a[:, 11].max() < 0.05,
            a[:, 10].min() > 2,
            h["oz"].min() > r["src"][2] + 0.008,
            h["start_N"].max() < 0.05,
            np.ptp(t["oy"]) > 0.070,
            t["grip_N"].max() > 12,
            (c["oz"] - c["tz"]).min() > 0.043,
            r["collision_N"] < 0.05,
            r["minsep"] >= 0.706,
            r["tilt_deg"] <= 5,
            r["line_deg"] <= 35,
            r["min_z"] >= 1,
            r["torque_ratio"] <= 1,
            r["speed_dps"] <= 36,
            r["slip_mm"] <= 1,
        ]
    )
    summary["mechanics"] = ok
    summary["verified"] = all([summary["locked"], ok, summary["vision"], pulse])
    summary["within_budget"] = all([summary["verified"], r["mass_ok"], r["reserve_ok"]])
    return summary
