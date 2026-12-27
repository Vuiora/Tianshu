"""U12/U13 laboratory simulation and opt-in U14 variants. No flight interface."""

import csv
import json
import math

import mujoco as mj
import numpy as np

from tianshu import world as w
from tianshu.alloc7 import choose, maps
from tianshu.camera7 import observe
from tianshu.coupling import Ring
from tianshu.mass7 import renew, saving
from tianshu.passive import install
from tianshu.paths import RUNS as D
from tianshu.paths import load_input
from tianshu.roles import Exchange
from tianshu.socket8 import Socket, mount
from tianshu.synergy import Cusp

G = w.G
g0 = 0.25 * G
A = w.A
B = np.stack([np.ones(6), A[:, 1], -A[:, 0]])
P = np.linalg.pinv(B)
FM = maps(B)
Kport = np.array([300000.0] * 3 + [6800.0] * 3)
Cport = np.array([1050.0] * 3 + [38.0] * 3)
initial = load_input("initial.json")
# The calibrated 25 x 6 response matrix was stored column-major. Preserve
# its reduction order when restoring the coefficients from plain JSON.
port = np.asarray(initial["port"], dtype=np.float64, order="F")
lim = np.array([2.2, 3.5, 3.5, 1.2, 1, 0.45])
origin = np.array([0.04, 0.0006713, 0.461])
orient = np.array([[0.0, 1, 0], [-1.0, 0, 0], [0, 0, 1]])


def sensor(src, dst, seed, blocked=False):
    # Three optical tracks, deliberately shuffled. Match to feed bay, vacant socket and reference marker.
    targets = np.array([src, dst, src + [0.08, 0.0, 0.0]]) * 1000
    targets = targets[np.random.default_rng(seed).permutation(3)]
    if blocked:
        targets[targets[:, 1] > 40] = np.nan
    v = np.array([observe(targets, seed * 100 + j) for j in range(9)])
    out = []
    for p in [origin, origin + [0, 0.074, 0]]:
        tracks = []
        for a in v.transpose(1, 0, 2):
            z = a[np.isfinite(a).all(axis=1)]
            if len(z) >= 5 and np.linalg.norm(np.median(z, axis=0) - p * 1000) < 6:
                tracks.append(np.median(z, axis=0) / 1000.0)
        if len(tracks) != 1:
            return None
        out.append(tracks[0])
    return out


def model(src, dst, per, kind, dt, cfg):
    save = saving(kind)
    w.U = 1.5346181818 - per
    w.mass = w.fixed[2] / G + 16.65 + 4.000492 + 3 * w.U
    root = w.build(
        np.arange(6), np.zeros((6, 3)), 0.30, 0.22116 + cfg.get("add", 0.0), []
    )
    renew(root, kind)
    # Accessory package on platform central mounting plane, not on wrist.
    part = root.find(".//body[@name='base']/inertial")
    II = np.fromstring(part.get("fullinertia"), sep=" ")
    II[:3] -= cfg.get("add", 0.0) * np.array([1.15**2, 0.0, 1.15**2])
    part.set("fullinertia", w.s(II))
    if cfg.get("trim_delta_kg_m") or "trim_kg" in cfg:
        from tianshu.transfer import retrim

        retrim(part, cfg.get("trim_delta_kg_m", 0.0), cfg.get("trim_kg", 0.300))
    install(root, force=10, gap_mm=0.35, mu=0.6, lip=True)
    if "synchronizer" in cfg:
        from tianshu.transfer import mount_link

        mount_link(root, cfg["synchronizer"]["kg"])
    wb = root.find("worldbody")
    ob = wb.find("body[@name='object']")
    ob.set("pos", w.s(src))
    # Two elevated edge rails per station. Leave the 30 mm palm a vertical exit slot.
    for a in list(wb.findall("geom")):
        if a.get("contype") == "1":
            wb.remove(a)
    for k, p in enumerate([src, dst]):
        for i, sg in enumerate([-1, 1]):
            w.E.SubElement(
                wb,
                "geom",
                type="box",
                size=".002 .014 .006",
                name="pad%d%d" % (k, i),
                pos=w.s(p + [sg * 0.0195, 0.0, -0.026]),
                contype="1",
                conaffinity="1",
                friction=".6 .004 .0001",
                solref=".005 1",
                solimp=".99 .999 .001",
            )
    # Enable solid wrist/palm vs rails, without internal link-link contacts.
    for b in ["tcp0", "j5", "j4"]:
        for gg in root.find(".//body[@name='" + b + "']").findall("geom"):
            gg.attrib.update(contype="2", conaffinity="1")
    # Six elastic coordinates interposed at the existing arm mount.
    parent = root.find(".//body[@name='j0']/..")
    child = parent.find("body[@name='j0']")
    parent.remove(child)
    armport = w.E.SubElement(parent, "body", name="elastic")
    part.set("mass", str(float(part.get("mass")) - 0.001))
    w.E.SubElement(
        armport, "inertial", mass=".001", pos="0 0 0", diaginertia="1e-7 1e-7 1e-7"
    )
    for ix in range(6):
        w.E.SubElement(
            armport,
            "joint",
            type="slide" if ix < 3 else "hinge",
            axis=w.s(np.eye(3)[ix % 3]),
            damping=str(Cport[ix]),
            stiffness=str(Kport[ix]),
            armature=".10" if ix < 3 else ".01",
        )
    armport.append(child)
    mount(wb, dst, cfg)
    m = mj.MjModel.from_xml_string(w.E.tostring(root, encoding="unicode"))
    m.opt.timestep = dt
    assert (
        m.ntendon == 6
        and abs(
            m.body_mass.sum()
            - 0.036
            - (
                30.591186351
                - 6 * per
                - save
                + cfg.get("add", 0.0)
                + cfg.get("synchronizer", {}).get("kg", 0.0)
                - (0.300 - cfg.get("trim_kg", 0.300))
            )
        )
        < 1e-6
    )
    d = mj.MjData(m)
    q = np.asarray(initial["q_deg"])
    d.qpos[13:19] = np.deg2rad(q * [1, 1, 1, -1, 1, -1] + [0, 75, -180, 0, 0, 0])
    assert m.jnt_qposadr[m.body_jntadr[m.body("j0").id]] == 13
    d.qpos[7:13] = cfg.get("flex", 1.0) * np.asarray(initial["Q"])
    mj.mj_forward(m, d)
    return m, d


def smooth(x):
    z = max(0.0, min(1.0, x))
    return z * z * z * (10 - 15 * z + 6 * z * z)


def run(cfg):
    if not cfg["name"].isascii() or not cfg["name"].isalnum():
        raise ValueError("Case names must be ASCII alphanumeric.")
    D.mkdir(parents=True, exist_ok=True)
    name = cfg["name"]
    seed = cfg.get("seed", 23)
    dt = cfg.get("dt", 0.0005)
    cap = cfg.get("cap", 31.0)
    rng = np.random.default_rng(seed)
    src = origin + rng.uniform(-0.00055, 0.00055, 3)
    dst = origin + [0, 0.074, 0] + rng.uniform(-0.0007, 0.0007, 3)
    centers = sensor(src, dst, seed, cfg.get("hide", False))
    axis_angle = math.radians(cfg.get("azimuth", 0))
    side_vector = cfg.get("side", 2.0) * np.array(
        [math.cos(axis_angle), math.sin(axis_angle)]
    )
    if centers is None:
        z = dict(name=name, status="vision_reject", spec=cfg)
        (D / (name + ".json")).write_text(json.dumps(z, indent=2))
        return z
    a, b = centers
    m, d = model(src, dst, cfg.get("per", 0), cfg.get("kind", "L80"), dt, cfg)
    sock = Socket(m, cfg)
    air = m.body_mass.sum() - sock.mass
    # Only the sensitivity suite injects an unobserved buoyancy bias.
    # The controller still starts with the original buoyancy estimate.
    lift_loss = cfg.get("lift_loss_N", 0.0)
    if not 0 <= lift_loss < w.buoy:
        raise ValueError("Invalid simulated buoyancy deficit")
    actual_buoyancy = w.buoy - lift_loss
    m.opt.impratio = cfg.get("imp", 5.0)
    if cfg.get("soft", True):
        for sign in (0, 1):
            pad = m.geom("pad1" + str(sign)).id
            m.geom_priority[pad] = 2
            m.geom_solref[pad, 0] = 0.01
            m.geom_solimp[pad, :3] = [0.8, 0.85, 0.001]
    ids = np.array([m.body("u" + str(i)).id for i in range(6)])
    bi = m.body("base").id
    tcp = m.body("tcp0").id
    oi = m.body("object").id
    oa = m.jnt_dofadr[m.body_jntadr[oi]]
    ii = m.jnt_dofadr[m.body_jntadr[ids]][:, None] + np.arange(6)
    gi = m.geom_bodyid
    pads = [m.geom("pad%d%d" % (i, j)).id for i in range(2) for j in range(2)]
    si = np.array([[m.site("s%d_%d" % (i, j)).id for j in range(2)] for i in range(6)])
    need = (air - w.U * 6 - 0.25 - 16.65) * G
    L = 0.87 - P @ np.r_[need, d.qfrc_bias[3:5]] / 950
    assert L.shape == (6,)
    J = np.zeros((6, m.nv))
    identity6 = np.eye(6)
    inv = np.linalg.inv(w.mix)
    motor = np.zeros((6, 4))
    cmd = motor.copy()
    lateral = np.zeros(2)
    lp = rp = 0.0
    raw_ok = 0.0
    force = 950 * (0.87 - L)
    clash_at = None
    peak_seat = 0
    peak_line = 0
    seat_raw = []
    debug = []
    gr = np.zeros(6)
    src_load = seat = hand = 0
    filt = 0.0
    stage = "align"
    entered = 0.0
    events = []
    rows = []
    done = "timeout"
    goal = d.qpos[13:19].copy()
    vgoal = np.zeros(6)
    lift = cfg.get("lift", 0.016)
    shift = b - a
    shift[2] = 0
    path = 0.0
    dz = 0.0
    zservo = 0.0
    hold = 0
    rel0 = None
    slip = 0
    press = []
    stable = []
    peak = peakrot = maxtau = rate = 0.0
    mind = 1e3
    maxang = 0
    tiltmax = 0
    minsep = 10
    clash = 0
    force_dt = round(0.005 / dt)
    ctrl = round(0.002 / dt)

    def switch(label):
        nonlocal stage, entered, hold
        events.append([label, round(t, 5)])
        stage = label
        entered = t
        hold = 0.0

    bias = diff = 0.0
    move = cfg.get("move", 4.5)
    # U14b keeps the moving reference until measured lateral loading has
    # subsided. The 30 s trial deadline and impact dwell remain unchanged.
    settle = cfg.get("settle", 0.0)
    return_by = move
    quiet_since = None
    vlim = np.array([0.44, 0.45, 0.48, 0.37, 0.47, 0.38])
    hit_steps = round(cfg.get("pulse", 0.3) / dt)
    theta = np.deg2rad(cfg.get("angle", 0.0))
    impulse = 0.0
    log = []
    impact = []
    start = None
    peakwall = 0.0
    wall_clash = 0.0
    touches = []
    fq = d.qpos[7:13].copy()
    Q = fq.copy()
    hist = []
    deflog = []
    loadlog = []
    mount = m.body("elastic").id
    lat = round(cfg.get("delay_ms", 25) / 5)
    sigma = cfg.get("err_mm", 0.05)
    noise = (
        np.random.default_rng(65000 + seed).normal(size=(6100, 6)) * [sigma * 0.001] * 1
    )
    noise[:, 3:] *= 1.5
    checks = [
        i
        for i in range(m.ngeom)
        if gi[i] in [tcp, m.body("j5").id, m.body("j4").id]
        or m.body_parentid[gi[i]] == tcp
    ]
    gap_min = 0.05
    bearing = []
    clash_info = None
    side_duration = 0.0
    ring = Ring(cfg)
    sync = None
    if "synchronizer" in cfg:
        from tianshu.transfer import Coupler

        sync = Coupler(**cfg["synchronizer"])
    side_start = cfg.get("side_start", 0.4)
    side_end = side_start + 4.0
    wave = []
    exchange = (Cusp if cfg.get("law") else Exchange)(cfg, ctrl * dt)
    requests = []
    realized = []
    ff = np.zeros(2)
    for k in range(round(30 / dt) + 1):
        t = k * dt
        u = t - entered
        mj.mj_step1(m, d)
        x = d.xpos[bi]
        v = d.qvel[:3]
        rot = d.xmat[bi].reshape(3, 3)
        tcp_pos = d.xpos[tcp]
        tcp_R = d.xmat[tcp].reshape(3, 3)
        obj = d.xpos[oi]
        rel = tcp_R.T @ (obj - tcp_pos)
        if k % force_dt == 0:
            if k % round(0.05 / dt) == 0:
                obs = observe(obj[None] * 1000, seed * 11111 + k)[0] / 1000
            if stage == "move" and settle:
                if np.linalg.norm(lateral) > 0.45:
                    return_by = max(return_by, u + settle + cfg["fade"])
                stable_now = (
                    u >= return_by
                    and np.linalg.norm(obs[:2] - b[:2]) < 0.0025
                    and np.linalg.norm(v[:2]) < 0.012
                )
                if stable_now:
                    if quiet_since is None:
                        quiet_since = u
                else:
                    quiet_since = None
            if k == 0:
                switch("align")
            if stage == "align" and u >= 1.2 and np.linalg.norm(tcp_pos - a) < 0.0015:
                switch("grip")
            elif stage == "grip" and u >= 1.0 and hand > 12:
                switch("lift")
            elif (
                stage == "lift"
                and u >= 2.0
                and obs[2] - a[2] > 0.010
                and src_load < 0.05
            ):
                rel0 = rel.copy()
                switch("move")
            elif (
                stage == "move"
                and u >= move + 0.6
                and (
                    not settle or (quiet_since is not None and u - quiet_since >= 0.15)
                )
                and np.linalg.norm(obs[:2] - b[:2]) < 0.0025
            ):
                switch("lower")
            elif stage == "lower" and filt > (0.09 if cfg.get("T2") else 0.3):
                zservo = dz
                switch("seat")
            elif stage == "seat":
                hold = (
                    hold + 0.005
                    if raw_ok >= 0.50 and np.linalg.norm(obs[:2] - b[:2]) < 0.002
                    else 0
                )
                if hold > 0:
                    if sock.mode == "bare":
                        switch("release")
                    else:
                        start = t
                        switch("engage")
            elif stage == "engage":
                if sock.seated(d) and raw_ok >= 0.50 and u > 0.77:
                    switch("release")
                elif u >= cfg.get("lock_timeout", 2.0):
                    done = "interlock"
                    break
            elif stage == "unload" and u > 0.4 and abs(filt - g0) < 0.25:
                switch("release")
            elif (
                stage == "release"
                and u >= 0.7
                and hand < 0.05
                and raw_ok > 0.11
                and d.qpos[19:21].max() <= 0.002
            ):
                switch("withdraw")
            elif stage == "withdraw" and u >= 2.8 and tcp_pos[2] < b[2] - 0.044:
                switch("verify")
            elif stage == "verify" and u >= 2.0:
                done = "finished"
                break
            age = t - entered if settle else u
            if age > max(
                7.0, move + 1.5, return_by + 1.0 if stage == "move" and settle else 0.0
            ):
                done = "timeout_" + stage
                break
            u = t - entered
            if stage == "lift":
                dz = lift * smooth(u / 1.7)
            if stage == "move":
                path = smooth(u / move)
            if stage == "lower":
                if cfg.get("T2"):
                    dz = (
                        lift
                        - (lift - 0.0018) * smooth(u / cfg.get("down", 2.05))
                        - 0.0017 * max(0, u - cfg.get("down", 2.05))
                    )
                else:
                    dz = lift - (lift + 0.005) * smooth(u / 2.8)
            if stage in ["seat", "unload", "engage"]:
                sp = g0 - (
                    1.1 * (1 - smooth(u / 0.52))
                    if cfg.get("T2") and stage == "seat"
                    else 0
                )
                zservo = np.clip(
                    zservo
                    + np.clip(
                        (filt - sp) * (0.000035 if cfg.get("T2") else 0.000020),
                        -0.000018,
                        0.000018,
                    ),
                    -0.006,
                    0.004,
                )
                dz = zservo
            if stage == "withdraw":
                dz = zservo - (zservo + 0.050) * smooth(u / 2.7)
            des = a + (b - a) * path + [0, 0, dz]
            # During transport, follow observed platform motion along the rail.
            # Fade to the fixed socket before placing the part. No knowledge
            # of the true external load, its direction or removal time is used.
            if stage == "move" and cfg.get("follow"):
                gain = (
                    cfg["follow"]
                    * smooth(u / 0.3)
                    * smooth((return_by - u) / cfg["fade"])
                )
                local = des - shift * path
                drift_now = x - shift * path + rot @ local - local
                des[1] += gain * drift_now[1]
            if stage == "move":
                des[0] += (
                    cfg.get("path_gain", 0.0)
                    * lateral[0]
                    * smooth((path - 0.12) / 0.23)
                    * smooth((0.93 - path) / 0.24)
                )
            if stage == "align":
                des = origin + (a - origin) * smooth(u / 0.85)
            mj.mj_jacBody(m, d, J[:3], J[3:], tcp)
            j = J[:, 12:18]
            rr = orient @ tcp_R.T
            err = np.r_[
                des - tcp_pos,
                0.5
                * np.array(
                    [rr[2, 1] - rr[1, 2], rr[0, 2] - rr[2, 0], rr[1, 0] - rr[0, 1]]
                ),
            ]
            if stage == "move" and cfg.get("gap_check", True):
                for gi0 in checks:
                    for gi1 in sock.wall:
                        gap_min = min(
                            gap_min, mj.mj_geomDistance(m, d, gi0, gi1, 0.05, None)
                        )
            bend = d.qpos[7:13].copy()
            hist.append(bend)
            measured = hist[max(0, len(hist) - 1 - lat)] + noise[len(hist) - 1]
            fq += (
                cfg.get("filter", 0.30)
                if stage not in ("seat", "engage", "release", "withdraw", "verify")
                else cfg.get("contact_filter", 0.30)
            ) * (measured - fq)
            residual = bend - fq * cfg.get("compensate", 1.0)
            loc = rot.T @ (tcp_pos - x)
            tipbend = bend[:3] + np.cross(bend[3:], loc)
            left = residual[:3] + np.cross(residual[3:], loc)
            # Remove true displacement from pose estimate, replace by delayed/noisy measurement.
            err[:3] += rot @ left
            err[3:] += rot @ residual[3:]
            deflog.append([t, *Q, *bend, *tipbend, *left])
            if cfg.get("balance", 0):
                if stage in ("seat", "engage"):
                    bias = np.clip(bias + cfg["balance"] * diff * 0.005, -0.018, 0.018)
                elif stage in ("verify", "withdraw"):
                    bias *= 0.99
                err[4] += bias
            corr = np.linalg.solve(j.T @ j + identity6 * 0.000008, j.T @ err)
            vdes = np.clip(
                (d.qpos[13:19] + corr - goal) * cfg.get("gain", 32), -vlim, vlim
            )
            acc = 0.013 if cfg.get("T2") else 0.025
            vgoal += np.clip(vdes - vgoal, -acc, acc)
            goal += 0.005 * vgoal
            drift = 0 if rel0 is None else np.linalg.norm(rel - rel0) * 1000
            if stage in ("move", "lower"):
                slip = max(slip, drift)
            if stage == "seat":
                press.append([t, seat - g0, filt - g0])
            if stage == "verify":
                stable.append(
                    [
                        t,
                        *obj,
                        np.linalg.norm(d.qvel[oa : oa + 3]),
                        hand,
                        seat,
                        math.degrees(
                            math.acos(
                                np.clip(
                                    (d.xmat[oi].reshape(3, 3).trace() - 1) / 2, -1, 1
                                )
                            )
                        ),
                    ]
                )
            rows.append(
                [
                    t,
                    stage,
                    *obj,
                    *tcp_pos,
                    *x,
                    hand,
                    src_load,
                    seat,
                    filt,
                    drift,
                    *motor.sum(1),
                    motor.max(),
                    np.linalg.norm(obj[:2] - dst[:2]) * 1000,
                    abs(obj[2] - dst[2]) * 1000,
                ]
            )
        d.qfrc_applied[:] = 0
        d.xfrc_applied[:] = 0
        # Same transverse load as the U6 grip interval, applied during transfer.
        if stage == "move" and side_start < u < side_end:
            d.xfrc_applied[oi, :2] = side_vector
        sock.drive(d, t, -1 if start is None else t - start, dt)
        if stage == "verify":
            if sock.mode != "bare" and not sock.seated(d):
                done = "unlocked"
                break
            if round(0.3 / dt) <= round(u / dt) < round(0.3 / dt) + hit_steps:
                push = cfg.get("challenge", 5.0) * np.array(
                    [math.cos(theta), math.sin(theta), 0]
                )
                d.xfrc_applied[oi, :3] = push
                d.xfrc_applied[oi, 3:] = np.cross(
                    [0, 0, cfg.get("offset_mm", 0) * 0.001], push
                )
                impulse += np.linalg.norm(push) * dt
        supported = stage in ("lift", "move", "lower", "seat", "unload")
        comp = (g0 * smooth(u / 0.4) if stage == "lift" else g0) if supported else 0.0
        if stage in ("seat", "unload"):
            comp = g0 * (1 - smooth(u / (0.52 if cfg.get("T2") else 0.35)))
        tau = (
            d.qfrc_bias[12:18]
            - J[:2, 12:18].T @ lateral
            + J[2, 12:18] * comp
            + 160 * (goal - d.qpos[13:19])
            + 3.8 * (vgoal - d.qvel[12:18])
        )
        if k % force_dt == 0:
            debug.append(
                [
                    t,
                    *tau / lim,
                    *np.degrees(d.qvel[12:18]),
                    *lateral,
                    lp,
                    rp,
                    *d.qpos[19:21] * 1000,
                    *force,
                ]
            )
        d.qfrc_applied[12:18] = np.clip(tau, -lim, lim)
        d.qfrc_applied[6:12] = Kport * Q + d.qfrc_bias[6:12]
        opening = (
            1
            if stage in ("align", "withdraw", "verify")
            else 1 - smooth(u / 0.35)
            if stage == "grip"
            else smooth(u / 0.35)
            if stage == "release"
            else 0
        )
        d.qfrc_applied[18:20] = -11.6 * opening
        if sync:
            reaction = sync.force(d.qpos[19] - d.qpos[20], d.qvel[18] - d.qvel[19])
            d.qfrc_applied[18] -= reaction
            d.qfrc_applied[19] += reaction
        # Buoyancy, drag and six internal spring-damper cables about the mobile base.
        d.xfrc_applied[bi, :3] = [
            0.12 if 5 < t < 7 else 0,
            0,
            actual_buoyancy,
        ] - 4 * v * np.abs(v)
        d.xfrc_applied[bi, 3:] = (
            np.cross(x - rot[:, 2] * 1.625 - d.xipos[bi], [0, 0, actual_buoyancy])
            - 2 * d.qvel[3:6]
        )
        pt = d.site_xpos[si[:, 0]]
        tip = d.site_xpos[si[:, 1]]
        axis = (tip - pt) / d.ten_length[:, None]
        force = np.maximum(0, (d.ten_length - L) * 950 + 40 * d.ten_velocity)
        pull = axis * force[:, None]
        d.xfrc_applied[bi, :3] += pull.sum(0)
        d.xfrc_applied[bi, 3:] += np.cross(pt - d.xipos[bi], pull).sum(0)
        if k % ctrl == 0:
            rhs = np.r_[
                need + comp - 210 * x[2] - 70 * v[2],
                d.qfrc_bias[3:5]
                - np.array([rot[2, 1], -rot[2, 0]]) * 470
                - 130 * d.qvel[3:5]
                + comp * np.array([tcp_pos[1], -tcp_pos[0]]),
            ]
            share = choose(B, P, FM, rhs, cfg.get("alpha", 1.0))
            vel = d.qvel[ii]
            r = d.xmat[ids].reshape(6, 3, 3)
            delta = d.xpos[ids] - A - [0, 0, 0.95] - shift * path
            deck = x - shift * path
            phase = min(1.0, max(0.0, u / move)) if stage == "move" else 0.0
            vref = shift * (30 * phase**2 * (1 - phase) ** 2 / move)
            aref = shift * (60 * phase * (1 - phase) * (1 - 2 * phase) / (move**2))
            holdxy = cfg.get("spread", 0.15) * A[:, :2] * min(t / 2, 1.0)
            horiz = (
                -18 * delta[:, :2]
                - 8 * vel[:, :2]
                - 26 * deck[:2]
                - 12.25 * v[:2]
                + holdxy
                + 18
                * np.clip(0.87 * holdxy / np.maximum(share[:, None], 1), -0.15, 0.15)
            )
            ff += ctrl * dt / (cfg.get("lag", 0.0) + ctrl * dt) * (lateral - ff)
            horiz -= (
                cfg.get("lean", 0.80) * ff * (1 / 6 + 18 * 0.87 / max(need + comp, 10))
            )
            horiz += 20.25 * vref[:2] + 5.1 * aref[:2]
            ux = vel[:, 0] - vref[0]
            common = v[0] - vref[0]
            if cfg.get("anchor", False):
                omega = rot @ d.qvel[3:6]
                ux = (
                    common + omega[1] * (pt[:, 2] - x[2]) - omega[2] * (pt[:, 1] - x[1])
                )
            extra, pair = ring.step(ux, common)
            horiz[:, 0] += extra + pair
            wave.append(
                [t, deck[0], common, *ux, *extra, *pair, *force, *d.ten_velocity]
            )
            thrust = w.U * G + share - 32 * delta[:, 2] - 10 * vel[:, 2]
            thrust += (horiz * horiz).sum(1) / (2 * thrust)
            tilt = (
                np.clip(horiz / np.maximum(thrust[:, None], 10), -0.27, 0.27)
                - r[:, :2, 2]
            )
            moment = (
                np.column_stack([-tilt[:, 1], tilt[:, 0], -r[:, 1, 0]])
                * cfg.get("kp", 2.5)
                - cfg.get("kd", 0.48) * vel[:, 3:]
            )
            line = np.einsum("nji,nj->ni", r, pull)
            moment[:, :2] += 0.08 * np.c_[line[:, 1], -line[:, 0]]
            if cfg.get("law"):
                moment *= 1.0 - cfg.get("soften", 0.0) * exchange.applied
            raw = np.c_[thrust, moment] @ w.mix.T
            env = 4 * raw.max(1)
            adjusted = raw
            if cfg.get("redistribute", False) and env.max() > cfg.get("target", 20.99):
                opt = choose(B, P, FM, B @ env, 1.0)
                blend = min(
                    1.0,
                    (env.max() - cfg.get("target", 20.99))
                    / max(env.max() - opt.max(), 1e-10),
                )
                adjusted = raw + ((opt - env) * blend * 0.25)[:, None]
            # Apply the same collective change to both reference and balanced
            # commands. This preserves differential rotor moments on each craft,
            # but deliberately relaxes platform moment tracking. Log this separately.
            reference = raw
            shift_N = exchange.step(t, force, 4 * motor.max(1), 4 * adjusted.max(1))
            raw = raw + shift_N[:, None] / 4
            adjusted = adjusted + shift_N[:, None] / 4
            requests.append((t, raw, adjusted, reference))
            cmd = np.clip(adjusted, 0, cap / 4)
            minsep = min(
                minsep,
                np.linalg.norm(
                    d.xpos[ids] - np.roll(d.xpos[ids], 1, axis=0), axis=1
                ).min(),
            )
        motor += min(1, dt / 0.055) * (cmd - motor) if k else cmd
        realized.append(motor.copy())
        wr = motor @ inv.T
        r = d.xmat[ids].reshape(6, 3, 3)
        d.xfrc_applied[ids, :3] = r[:, :, 2] * wr[:, 0, None] - pull
        d.xfrc_applied[ids, 3:] = np.einsum("nij,nj->ni", r, wr[:, 1:]) - np.cross(
            tip - d.xipos[ids], pull
        )
        peak = max(peak, wr[:, 0].max())
        peakrot = max(peakrot, motor.max() * 4)
        maxtau = max(maxtau, (abs(tau) / lim).max())
        rate = max(rate, abs(d.qvel[12:18]).max())
        mind = min(mind, pull[:, 2].min())
        maxang = max(maxang, 1 - axis[:, 2].min())
        tiltmax = max(tiltmax, 1 - rot[2, 2])
        if k % force_dt == 0:
            rlocal = np.einsum("nji,nj->ni", r, -pull)
            glocal = -r[:, 2, :] * G
            bearing.append(np.c_[rlocal, glocal])
        if stage == "move" and side_start < u < side_end:
            side_duration += dt
        mj.mj_step2(m, d)
        if k % force_dt == 0:
            mj.mj_rnePostConstraint(m, d)
            M, F = -d.cfrc_int[mount].reshape(2, 3)
            W = rot.T @ F
            V = rot.T @ (M + np.cross(d.subtree_com[bi] - x, F))
            cable = pull @ rot
            loadlog.append((t, stage, cable, W, V, loc))
            qs = port[0] + np.concatenate([cable.ravel(), W, V]) @ port[1:]
            Q += 0.1 * (cfg.get("flex", 1.0) * qs - Q)
        src_load = seat = hand = lp = rp = 0.0
        sock.contact[:] = 0
        for h in range(d.ncon):
            con = d.contact[h]
            i, jj = con.geom
            mj.mj_contactForce(m, d, h, gr)
            if oi in gi[con.geom]:
                z = abs((con.frame.reshape(3, 3).T @ gr[:3])[2])
                if i in pads[:2] or jj in pads[:2]:
                    src_load += z
                elif i in pads[2:] or jj in pads[2:]:
                    seat += z
                    if pads[2] in (i, jj):
                        lp += z
                    else:
                        rp += z
                elif i in sock.wall or jj in sock.wall:
                    sock.contact[sock.wall[i if i in sock.wall else jj]] += gr[0]
                else:
                    hand += gr[0]
            elif i in sock.wall or jj in sock.wall:
                if gr[0] > wall_clash:
                    clash_info = [
                        t,
                        stage,
                        m.geom(i).name,
                        m.geom(jj).name,
                        m.body(gi[i]).name,
                        m.body(gi[jj]).name,
                    ]
                wall_clash = max(wall_clash, gr[0])
                clash = max(clash, gr[0])
            elif i in pads or jj in pads:
                if gr[0] > clash:
                    clash_at = [t, int(i), int(jj)]
                clash = max(clash, gr[0])
        if stage == "engage":
            touches.append(
                [t, *sock.contact, *d.qpos[sock.q] * 1000, int(sock.latched), lp, rp]
            )
        peakwall = max(peakwall, max(sock.contact))
        if start is not None and k % force_dt == 0:
            log.append(
                [
                    t,
                    *d.qpos[sock.q] * 1000,
                    *sock.contact,
                    seat,
                    hand,
                    int(sock.latched),
                ]
            )
        if stage == "verify":
            impact.append(
                [
                    u,
                    *d.xpos[oi],
                    *d.qvel[oa : oa + 3],
                    *d.xfrc_applied[oi, :3],
                    seat,
                    hand,
                    *sock.contact,
                    *d.qpos[sock.q] * 1000,
                    math.degrees(
                        math.acos(
                            np.clip((d.xmat[oi].reshape(3, 3).trace() - 1) / 2, -1, 1)
                        )
                    ),
                ]
            )
        if stage == "move":
            lateral += dt / (0.015 + dt) * (-d.qfrc_constraint[oa : oa + 2] - lateral)
        else:
            lateral *= 0.85
        raw_ok = raw_ok + dt if abs(seat - g0) <= 0.25 and min(lp, rp) >= 1.0 else 0.0
        if stage in ("seat", "engage"):
            seat_raw.append([seat, lp, rp])
        peak_seat = max(peak_seat, seat)
        peak_line = max(peak_line, force.max())
        filt += dt / (0.025 + dt) * (seat - filt)
        diff += dt / (0.025 + dt) * (lp - rp - diff)
        if tiltmax > 1 - math.cos(math.radians(5)) or abs(x[2]) > 0.25 or obj[2] < 0.4:
            done = "out_of_bounds"
            break
    with (D / (name + ".csv")).open("w", newline="") as f:
        wrt = csv.writer(f)
        wrt.writerow(
            "t stage ox oy oz tx ty tz bx by bz grip_N start_N seat_N filtered_N drift_mm T1 T2 T3 T4 T5 T6 rotor_N xy_mm z_mm".split()
        )
        wrt.writerows(rows)
    z = dict(
        name=name,
        clash_at=clash_at,
        peak_seat=peak_seat,
        peak_line=peak_line,
        spec=cfg,
        status=done,
        last=stage,
        events=events,
        kg=air,
        peak_N=peak,
        rotor_eq_N=peakrot,
        capacity_required_N=peakrot / 0.9,
        torque_ratio=maxtau,
        speed_dps=np.degrees(rate),
        slip_mm=slip,
        collision_N=clash,
        min_z=mind,
        line_deg=np.degrees(np.arccos(1 - maxang)),
        tilt_deg=np.degrees(np.arccos(1 - tiltmax)),
        minsep=minsep,
        src=src,
        dst=dst,
        measured=[a, b],
        accepted=False,
    )
    np.savetxt(
        D / (name + "_debug.csv"),
        debug,
        delimiter=",",
        header="time,ratio1,ratio2,ratio3,ratio4,ratio5,ratio6,speed1,speed2,speed3,speed4,speed5,speed6,fx,fy,left,right,jaw1,jaw2,c1,c2,c3,c4,c5,c6",
        comments="",
    )
    if sync:
        z.update(
            synchronizer_peak_N=float(sync.peak),
            synchronizer_travel_mm=float(sync.travel * 1000),
        )
    if settle:
        z.update(return_by_s=return_by)
    if seat_raw:
        np.savez_compressed(
            D / (name + "_seat.npz"), contact_N=np.array(seat_raw), dt=dt
        )
        sr = np.array(seat_raw)[-round(0.5 / dt) :]
        z.update(pair_min=sr[:, 1:].min(), seat_range=[sr[:, 0].min(), sr[:, 0].max()])
    if press:
        last = np.array(press)[-100:]
        z.update(
            press_raw=[last[:, 1].min(), last[:, 1].max()],
            press_filter=[last[:, 2].min(), last[:, 2].max()],
        )
    z.update(
        wall_clash=wall_clash,
        wall_max=peakwall,
        latch=sock.latched,
        drift_lock_mm=sock.stroke * 1e3,
        impulse=impulse,
        carriage_kg=sock.mass,
    )
    if touches:
        np.savez_compressed(D / (name + "_engage.npz"), a=np.array(touches))
    if log:
        np.savetxt(
            D / (name + "_lock.csv"),
            log,
            delimiter=",",
            header="time,rise_mm,xplus,xminus,yplus,yminus,Nxp,Nxm,Nyp,Nym,seat,hand,latched",
            comments="",
        )
    if impact:
        ar = np.array(impact)
        np.savez_compressed(D / (name + "_impact.npz"), a=ar, dt=dt)
        z.update(
            raw_v=np.linalg.norm(ar[:, 4:7], axis=1).max() * 1e3,
            raw_xy=np.linalg.norm(ar[:, 1:3] - dst[:2], axis=1).max() * 1e3,
            raw_z=abs(ar[:, 3] - dst[2]).max() * 1e3,
            raw_deg=ar[:, -1].max(),
            raw_seat_min=ar[:, 10].min(),
        )
    if stable:
        s = np.array(stable)
        np.savez_compressed(D / (name + "_verification.npz"), samples=s)
        xy = np.linalg.norm(s[:, 1:3] - dst[:2], axis=1).max() * 1000
        ve = s[:, 4].max()
        errz = abs(s[:, 3] - dst[2]).max() * 1000
        z.update(
            xy_mm=xy,
            z_mm=errz,
            speed_mm_s=ve * 1000,
            deg=s[:, 7].max(),
            hand_N=s[:, 5].max(),
            seat_min=s[:, 6].min(),
            accepted=done == "finished"
            and xy <= 2
            and errz <= 1
            and ve < 0.005
            and s[:, 7].max() < 3
            and s[:, 5].max() < 0.05
            and s[:, 6].min() > 2
            and clash < 0.05,
        )
    raw = np.stack([v[1] for v in requests])
    adj = np.stack([v[2] for v in requests])
    act = np.array(realized)
    np.savez_compressed(
        D / (name + "_motors.npz"),
        ref=np.stack([v[3] for v in requests]),
        raw=raw,
        adj=adj,
        act=act,
        dt=dt,
        ctrl=ctrl,
    )
    z.update(
        pre_N=raw.max() * 4,
        cmd_N=adj.max() * 4,
        cmd_min=adj.min(),
        peak_time=np.unravel_index(act.argmax(), act.shape)[0] * dt,
        cmd_time=np.unravel_index(adj.argmax(), adj.shape)[0] * ctrl * dt,
        correction_N=abs(adj - raw).max() * 4,
    )
    np.savez(
        D / (name + "_frame.npz"),
        **{
            k: np.array(v)
            for k, v in zip(["t", "stage", "pull", "F", "M", "tip"], zip(*loadlog))
        },
    )
    np.savez(D / (name + "_flex.npz"), deflog=deflog, bearing=bearing)
    fl = np.array(deflog)
    np.save(D / (name + "_wave.npy"), np.array(wave))
    np.save(D / (name + "_roles.npy"), np.array(exchange.log))
    if cfg.get("law"):
        np.save(D / (name + "_mac.npy"), np.array(exchange.mac))
    z.update(
        flex_xy=np.linalg.norm(fl[:, 13:15], axis=1).max() * 1000,
        residual_xy=np.linalg.norm(fl[:, 16:18], axis=1).max() * 1000,
        gap_mm_min=gap_min * 1000,
        contact_pair=clash_info,
        side_duration=side_duration,
    )
    z["task_ok"] = bool(
        z["accepted"]
        and maxtau <= 1
        and np.degrees(rate) <= 36
        and slip <= 1
        and mind >= 1
        and z["line_deg"] <= 35
        and z["tilt_deg"] <= 5
        and minsep >= 0.706
    )
    z["reserve_ok"] = bool(peakrot <= 0.90 * cap)
    z["mass_ok"] = bool(air <= 29)
    (D / (name + ".json")).write_text(
        json.dumps(z, default=lambda a: a.tolist(), indent=2)
    )
    print(
        name,
        done,
        stage,
        round(t, 3),
        round(peak, 2),
        round(peakrot, 2),
        round(maxtau, 3),
        round(np.degrees(rate), 2),
        round(clash, 2),
        round(slip, 3),
        z["accepted"],
        flush=True,
    )
    return z
