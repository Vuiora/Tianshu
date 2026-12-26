"""Replay the 24 rotor channels. Check released parts at the physics step."""

import numpy as np

from tianshu import sense9
from tianshu.audit8 import D, check
from tianshu.paths import load_input

A = np.asarray(load_input("anchors.json"))
B = np.stack([np.ones(6), A[:, 1], -A[:, 0]])


def examine(r, matrix):
    n = r["name"]
    s = r["spec"]
    dt = s["dt"]
    cap = s["cap"]
    assert cap == 23.444 and s["kind"] == "L80"
    a = check(r)
    a.update(
        cmd_N=None,
        max_cmd_rotor_N=None,
        max_rotor_N=None,
        cmd_reserve_pct=None,
        actual_reserve_pct=None,
        collective_pct=None,
        required_strict_N=None,
        command_ok=False,
        force_error=None,
        local_error=None,
        interlock_test=None,
        impact_test=None,
        strict_pass=False,
        peak_time=None,
        cmd_time=None,
        correction=None,
    )
    if r["status"] == "vision_reject":
        return a
    m = np.load(D / (n + "_motors.npz"))
    y = m["act"]
    adj = m["adj"]
    raw = m["raw"]
    ctrl = int(m["ctrl"])
    assert (
        y.shape[1:] == (6, 4) and len(y[::ctrl]) == len(adj) and adj.shape == raw.shape
    )
    assert abs(ctrl * dt - 0.002) < 1e-8 and float(m["dt"]) == dt
    if a["duration"] is not None:
        assert abs(len(y) * dt - a["duration"]) < 1e-7
    issued = np.clip(adj, 0, cap / 4).repeat(ctrl, axis=0)[: len(y)]
    assert np.array_equal(y[0], issued[0])
    err = np.max(abs(y[1:] - y[:-1] - (issued[1:] - y[:-1]) * min(1, dt / 0.055)))
    delta = adj - raw
    # Preserve total collective & nominal moments at six anchors; no change to mixer moments.
    ef = abs(delta.sum(2) @ B.T).max()
    el = np.ptp(delta, axis=2).max()
    assert err < 1e-10 and ef < 1e-9 and el < 1e-10
    assert (
        abs(y.max() * 4 - r["rotor_eq_N"]) < 1e-9
        and abs(y.sum(2).max() - r["peak_N"]) < 1e-9
    )
    assert abs(adj.max() * 4 - r["cmd_N"]) < 1e-9
    for i in range(6):
        row = dict(
            case=n,
            aircraft=i + 1,
            cmd_N=adj[:, i].sum(1).max(),
            actual_N=y[:, i].sum(1).max(),
        )
        for j in range(4):
            row["C" + str(j + 1)] = adj[:, i, j].max()
            row["T" + str(j + 1)] = y[:, i, j].max()
        matrix.append(row)
    a.update(
        cmd_N=adj.sum(2).max(),
        max_cmd_rotor_N=adj.max(),
        max_rotor_N=y.max(),
        cmd_reserve_pct=100 * (1 - 4 * adj.max() / cap),
        actual_reserve_pct=100 * (1 - 4 * y.max() / cap),
        collective_pct=100 * (1 - r["peak_N"] / cap),
        required_strict_N=max(y.max(), adj.max()) * 4 / 0.9,
        command_ok=bool(
            adj.min() >= 0
            and adj.max() <= 0.9 * cap / 4
            and adj.sum(2).max() <= 0.9 * cap
        ),
        force_error=ef,
        local_error=el,
        peak_time=r["peak_time"],
        cmd_time=r["cmd_time"],
        correction=r["correction_N"],
    )
    if "release" in dict(r["events"]) and s.get("mode", "lock") == "lock":
        a["interlock_test"] = sense9.release(
            np.load(D / (n + "_engage.npz"))["a"], dt, dict(r["events"])["release"]
        )
    if a["duration"] is not None:
        a["impact_test"] = sense9.impact(
            np.load(D / (n + "_impact.npz"))["a"], dt, r["dst"], s["angle"]
        )
    a["strict_pass"] = all(
        [
            a["within_budget"],
            a["command_ok"],
            a["interlock_test"] == "pass",
            a["impact_test"] == "pass",
        ]
    )
    return a
