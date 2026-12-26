"""Fail closed on invalid evidence. Offline gate. Every time in seconds."""

import numpy as np

G = 0.25 * 9.80665
LIMIT = 23.444 * 0.90


def continuous(t, dt):
    return len(t) > 1 and np.isfinite(t).all() and np.max(abs(np.diff(t) - dt)) < 1e-8


def release(k, dt, when, err=0):
    # t,4 side forces, lift+4 positions mm, latch,left,right
    if (
        k.ndim != 2
        or k.shape[1] != 13
        or not np.isfinite(k).all()
        or not continuous(k[:, 0], dt)
        or abs(k[-1, 0] + dt - when) > 1e-8
    ):
        return "data"
    n = round(0.5 / dt)
    w = round(0.060 / dt)
    s = int(np.argmax(k[:, 10] > 0))
    if len(k) < n or s <= w or np.any(k[:s, 10] != 0) or np.any(k[s:, 10] != 1):
        return "latch"
    q = k[:, 5:10]
    if abs(q[0]).max() > 0.35 or abs(q[s:] - q[s - 1]).max() >= 0.35:
        return "stroke"
    pre = k[s - w : s]
    if pre[:, 1:5].min() <= 0.18:
        return "contact"
    if abs(np.diff(q[s - w - 1 : s], axis=0)).max() / dt >= 0.8:
        return "velocity"
    if (
        abs(q[s - w :, 0] - 33).max() >= 0.30
        or q[s - w :, 1:].min() <= 0
        or q[s - w :, 1:].max() >= 2.31
    ):
        return "travel"
    rail = k[-n:, 11:13]
    if rail.min() - err < 1 or abs(rail.sum(1) - G).max() + 2 * err > 0.25:
        return "rail"
    return "pass"


def impact(a, dt, dst, deg):
    if (
        a.ndim != 2
        or a.shape[1] != 22
        or len(a) != round(2 / dt)
        or not np.isfinite(a).all()
        or not continuous(a[:, 0], dt)
        or abs(a[0, 0]) > 1e-8
    ):
        return "data"
    force = np.zeros_like(a[:, 7:10])
    r = np.deg2rad(deg)
    force[round(0.3 / dt) : round(0.6 / dt), :2] = 5 * np.array([np.cos(r), np.sin(r)])
    if abs(force - a[:, 7:10]).max() > 1e-7:
        return "pulse"
    if np.linalg.norm(a[:, 4:7], axis=1).max() >= 0.005:
        return "speed"
    if a[:, 10].min() <= 2 or a[:, 11].max() >= 0.05:
        return "support"
    if (
        np.linalg.norm(a[:, 1:3] - dst[:2], axis=1).max() > 0.002
        or abs(a[:, 3] - dst[2]).max() > 0.001
        or a[:, -1].max() >= 3
    ):
        return "pose"
    return "pass"


def power(f, dt, end):
    if (
        not continuous(f[:, 0], dt)
        or not np.isfinite(f).all()
        or abs(f[0, 0]) > 1e-8
        or abs(f[-1, 0] + dt - end) > 1e-8
    ):
        return "data"
    if f[:, 4].min() < 0.706:
        return "separation"
    if f[:, 2].max() > LIMIT:
        return "aircraft"
    if f[:, 1].max() > LIMIT / 4:
        return "rotor"
    return "pass"
