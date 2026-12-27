"""Offline vertical qualification exercise on an assumed launch fixture.

This module has no I/O with any real or virtual flight controller. It
applies internal cable loads, buoyancy, and per-rotor lag to seven free
bodies. The rigidly parked arm and secured payload have no repair dynamics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict

import mujoco as mj
import numpy as np

from tianshu import world as w
from tianshu.alloc7 import choose
from tianshu.cradle import DAMP, UNIT, K, make_world
from tianshu.evidence import CAP
from tianshu.protocol14 import Trial
from tianshu.protocol14 import standard_trials as standard_trials
from tianshu.repair import FM, B, P, smooth

HEIGHT = 0.25
START = 2.2
HOLD = 6.2
DOWN = 13.2
END = 18.2
DURATION = 22.0
STEP = 0.002


def _profile(u, duration, a, b):
    x = min(max(u / duration, 0), 1)
    dz = b - a
    return (
        a + dz * smooth(x),
        dz * 30 * x * x * (1 - x) ** 2 / duration,
        dz * 60 * x * (1 - x) * (1 - 2 * x) / duration**2,
    )


def reference(t):
    if t < DOWN:
        return _profile(t - START, HOLD - START, 0.0, HEIGHT)
    return _profile(t - DOWN, END - DOWN, HEIGHT, -0.003)


def _vector(deg):
    a = np.deg2rad(deg)
    return np.array([np.cos(a), np.sin(a), 0.0])


def _mixer(x, v, omega, rot, bias, pos, r, vel, pull, need, deck_mass, ref):
    z, vz, az = ref
    dz = x[2] - z
    dh = v[2] - vz
    request = np.r_[
        need + deck_mass * az - 210 * dz - 70 * dh,
        bias - 470 * np.array([rot[2, 1], -rot[2, 0]]) - 130 * omega[:2],
    ]
    share = choose(B, P, FM, request, 1.0)
    delta = pos - w.A - [0.0, 0.0, 0.95 + z]
    horiz = -18 * delta[:, :2] - 8 * vel[:, :2] - 26 * x[:2] - 20.25 * v[:2]
    thrust = UNIT * (w.G + az) + share - 32 * delta[:, 2] - 10 * (vel[:, 2] - vz)
    thrust += (horiz * horiz).sum(1) / (2 * np.maximum(thrust, 10))
    tilt = np.clip(horiz / np.maximum(thrust[:, None], 10), -0.27, 0.27) - r[:, :2, 2]
    moment = (
        3.0 * np.column_stack([-tilt[:, 1], tilt[:, 0], -r[:, 1, 0]])
        - 0.48 * vel[:, 3:]
    )
    local = np.einsum("nji,nj->ni", r, pull)
    moment[:, :2] += 0.08 * np.c_[local[:, 1], -local[:, 0]]
    raw = np.c_[thrust, moment] @ w.mix.T
    env = 4 * raw.max(1)
    if env.max() > 20.82:
        alt = choose(B, P, FM, B @ env, 1.0)
        blend = min(1.0, (env.max() - 20.82) / max(env.max() - alt.max(), 1.0e-10))
        raw += ((alt - env) * blend / 4)[:, None]
    return raw


def run(cfg: Trial):
    if (
        not cfg.name.isascii()
        or not cfg.name.isalnum()
        or cfg.dt not in (0.0005, 0.00025)
        or not 0 < cfg.cap_factor <= 1
        or not 0 <= cfg.fail <= 6
        or not isinstance(cfg.fail, int)
        or cfg.force_N < 0
        or not 0 <= cfg.lift_loss_N < w.buoy
        or not 0 <= cfg.lag_ms <= 200
        or not 0 <= cfg.dropout_s <= 2
        or not all(np.isfinite(v) for k, v in asdict(cfg).items() if k != "name")
    ):
        raise ValueError("Invalid test settings")
    dt = cfg.dt
    stride = round(STEP / dt)
    errors = cfg.line_error_mm * np.array([1, -1, 1, -1, 1, -1])
    m, d, L, need = make_world(
        dt=dt,
        extra_kg=cfg.extra_kg,
        line_offsets_mm=errors,
        trim_kg=cfg.trim_kg,
        slot_mm=cfg.slot_mm,
    )
    ids = np.array([m.body("u" + str(i)).id for i in range(6)])
    bi = m.body("base").id
    si = np.array([[m.site(f"s{i}_{j}").id for j in range(2)] for i in range(6)])
    ii = m.body_dofadr[ids, None] + np.arange(6)
    deck_mass = m.body_mass.sum() - 6 * UNIT
    pad_index = np.full(m.ngeom, -1, dtype=int)
    for i in range(4):
        pad_index[m.geom(f"foot{i}").id] = i
    for i in range(6):
        pad_index[m.geom(f"hull{i}").id] = i + 4
    inverse = np.linalg.inv(w.mix)
    delay = round(cfg.lag_ms / 1000 / STEP)
    queue = deque(maxlen=delay + 1)
    cap = CAP * cfg.cap_factor
    motor = np.zeros((6, 4))
    cmd = motor.copy()
    raw = motor.copy()
    pre = motor.copy()
    impulse = cfg.force_N * _vector(cfg.direction)
    buoyancy = np.array([0.0, 0.0, w.buoy - cfg.lift_loss_N])
    steps = round(DURATION / dt)
    release_at = None
    contact_since = None
    loss_start = 7.5
    loss_seen = False
    first_fault = None
    return_at = None
    stable_since = None
    support_log = []
    gr = np.zeros(6)
    timeline = []
    force_rows = []
    commands = []
    actual = []
    half_steps = round(0.005 / dt)
    trace = []
    stop = None
    counts = np.zeros(10, dtype=int)
    for k in range(steps):
        t = k * dt
        mj.mj_step1(m, d)
        x = d.xpos[bi]
        vel = d.qvel[:3]
        rot = d.xmat[bi].reshape(3, 3)
        pos = d.xpos[ids]
        r = d.xmat[ids].reshape(6, 3, 3)
        pt = d.site_xpos[si[:, 0]]
        tip = d.site_xpos[si[:, 1]]
        axis = (tip - pt) / d.ten_length[:, None]
        tension = np.maximum(0.0, (d.ten_length - L) * K + DAMP * d.ten_velocity)
        pull = axis * tension[:, None]
        d.xfrc_applied[:] = 0.0
        disturbance = impulse if 6.7 <= t < 10.7 else np.zeros(3)
        d.xfrc_applied[bi, :3] = (
            buoyancy - 4 * vel * abs(vel) + pull.sum(0) + disturbance
        )
        d.xfrc_applied[bi, 3:] = (
            np.cross(x - rot[:, 2] * 1.625 - d.xipos[bi], buoyancy)
            - 2 * (rot @ d.qvel[3:6])
            + np.cross(pt - d.xipos[bi], pull).sum(0)
            + np.cross(x - d.xipos[bi], disturbance)
        )
        counts[:] = 0
        if d.ncon:
            contacts = pad_index[d.contact.geom].max(axis=1)
            if np.min(contacts) < 0:
                raise RuntimeError("Unexpected cradle contact")
            np.add.at(counts, contacts, 1)
        if k % stride == 0:
            ref = reference(t)
            dropped = loss_start <= t < loss_start + cfg.dropout_s
            if not dropped:
                queue.append(
                    (
                        t,
                        x.copy(),
                        vel.copy(),
                        d.qvel[3:6].copy(),
                        rot.copy(),
                        d.qfrc_bias[3:5].copy(),
                    )
                )
            epoch, *deck = queue[0]
            age = t - epoch
            if age > 0.150 + 1.0e-8:
                loss_seen = True
                if first_fault is None:
                    first_fault = t
            # The stale-data branch relies on the current local simulated IMU
            # and position states as a separate fallback. No telemetry is sent.
            if loss_seen:
                deck = [
                    x.copy(),
                    vel.copy(),
                    d.qvel[3:6].copy(),
                    rot.copy(),
                    d.qfrc_bias[3:5].copy(),
                ]
                # Reach the landing apron only after lateral motion settles.
                # This assumes a completely independent local estimate when
                # the shared observation is lost. Never use a future sample.
                quiet = (
                    np.linalg.norm(x[:2]) < 0.012 and np.linalg.norm(vel[:2]) < 0.020
                )
                if quiet and stable_since is None:
                    stable_since = t
                if not quiet:
                    stable_since = None
                if (
                    return_at is None
                    and stable_since is not None
                    and t - stable_since >= 0.25
                ):
                    return_at = t
                if not cfg.recover:
                    return_at = first_fault
                ref = (
                    _profile(t - return_at, 5.0, HEIGHT, -0.003)
                    if return_at is not None
                    else (HEIGHT, 0.0, 0.0)
                )
            descending = (not loss_seen and t >= DOWN) or (
                loss_seen and return_at is not None
            )
            if descending and counts[:4].min() > 0 and abs(vel[2]) < 0.025:
                if contact_since is None:
                    contact_since = t
                if t - contact_since >= 0.15 and release_at is None:
                    release_at = t
            elif release_at is None:
                contact_since = None
            idle = smooth((t - 0.20) / (START - 0.20))
            if release_at is not None:
                idle = 1.0 - smooth((t - release_at) / 2.0)
            pre = _mixer(*deck, pos, r, d.qvel[ii], pull, need, deck_mass, ref)
            raw = pre * idle
            cmd = np.clip(raw, 0, cap / 4)
            commands.append(raw.copy())
        if cfg.fail and t >= loss_start:
            cmd[cfg.fail - 1] = 0.0
        motor += min(1.0, dt / 0.055) * (cmd - motor)
        actual.append(motor.copy())
        wrench = motor @ inverse.T
        d.xfrc_applied[ids, :3] = r[:, :, 2] * wrench[:, 0, None] - pull
        d.xfrc_applied[ids, 3:] = np.einsum("nij,nj->ni", r, wrench[:, 1:]) - np.cross(
            tip - d.xipos[ids], pull
        )
        if k % half_steps == 0:
            local = np.einsum("nji,nj->ni", r, -pull)
            force_rows.append(np.c_[local, -r[:, 2, :] * w.G])
        if k % stride == 0:
            separation = np.linalg.norm(pos[:, None] - pos[None, :], axis=2)
            np.fill_diagonal(separation, np.inf)
            trace.append(
                [
                    t,
                    *x,
                    *vel,
                    *ref,
                    rot[2, 2],
                    r[:, 2, 2].min(),
                    axis[:, 2].min(),
                    pull[:, 2].min(),
                    tension.max(),
                    separation.min(),
                    np.count_nonzero(counts[:4]),
                    np.count_nonzero(counts[4:]),
                    raw.max(),
                    motor.max(),
                    age,
                    int(loss_seen),
                    idle,
                    np.linalg.norm((pos - w.A)[:, :2], axis=1).max(),
                ]
            )
            timeline.append(d.qpos.copy())
        mj.mj_step2(m, d)
        if k % stride == 0:
            loads = np.zeros(10)
            for j in range(d.ncon):
                mj.mj_contactForce(m, d, j, gr)
                loads[contacts[j]] += gr[0]
            support_log.append(loads)
        if (
            rot[2, 2] < 0.99
            or r[:, 2, 2].min() < 0.72
            or x[2] < -0.05
            or x[2] > 0.45
            or np.linalg.norm(x[:2]) > 0.30
            or not np.isfinite(d.qpos).all()
            or np.any(d.warning.number)
        ):
            stop = "state_limit"
            break
    return dict(
        trace=np.array(trace),
        qpos=np.array(timeline),
        cmd=np.array(commands),
        supports=np.array(support_log),
        act=np.array(actual),
        bearing=np.array(force_rows),
        dt=dt,
        kg=m.body_mass.sum(),
        release_at=release_at if release_at is not None else -1.0,
        stop=stop or "complete",
        cap=cap,
    )
