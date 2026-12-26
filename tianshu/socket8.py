"""External slotted guide and four cross slides. SI units. No object constraint."""

from xml.etree import ElementTree as E

import numpy as np


def vec(x):
    return " ".join(map(str, x))


def mount(w, dst, cfg):
    # X and Y shoes land on separate corner strips outside the palm/rail volume.
    body = E.SubElement(
        w, "body", name="carrier", pos=vec(dst - [0, 0, cfg.get("stroke", 0.033)])
    )
    E.SubElement(
        body,
        "joint",
        name="rise",
        type="slide",
        axis="0 0 1",
        damping="3",
        armature=str(cfg.get("gear", 0)),
    )
    E.SubElement(
        body, "inertial", mass=".012", diaginertia="8e-6 8e-6 12e-6", pos="0 0 -.01"
    )
    gap = cfg.get("gap_mm", 1.1) * 0.001
    for i in range(4):
        outward = np.zeros(3)
        outward[i // 2] = 1 if i % 2 == 0 else -1
        v = E.SubElement(
            body, "body", name="lock" + str(i), pos=vec(outward * (0.022 + gap))
        )
        E.SubElement(
            v,
            "joint",
            name="shoe" + str(i),
            type="slide",
            axis=vec(-outward),
            damping=".3",
            armature=str(cfg.get("gear", 0)),
        )
        E.SubElement(
            v, "inertial", mass=".006", diaginertia="2e-6 2e-6 2e-6", pos="0 0 0"
        )
        for sg in [-1, 1]:
            pos = np.zeros(3)
            pos[1 - i // 2] = sg * (0.0165 if i < 2 else cfg.get("corner", 0.0185))
            half = np.array([0.002, 0.002, cfg.get("height", 0.015) * 0.5])
            half[1 - i // 2] = 0.00175 if i < 2 else 0.00145
            E.SubElement(
                v,
                "geom",
                name="stop%d_%d" % (i, sg),
                type="box",
                pos=vec(pos),
                size=vec(half),
                contype="4",
                conaffinity="3",
                priority="3",
                friction=".045 .001 .0001",
                condim="3",
                solref=cfg.get("solref", ".002 1"),
                solimp=cfg.get("padimp", ".97 .995 .0002"),
            )


class Socket:
    def __init__(self, m, cfg):
        self.m = m
        self.cfg = cfg
        self.wall = {
            m.geom("stop%d_%d" % (i, j)).id: i for i in range(4) for j in [-1, 1]
        }
        self.j = np.array(
            [m.joint(x).id for x in ["rise", "shoe0", "shoe1", "shoe2", "shoe3"]]
        )
        self.q = m.jnt_qposadr[self.j]
        self.v = m.jnt_dofadr[self.j]
        self.mass = m.body_mass[m.jnt_bodyid[self.j]].sum()
        self.gap = cfg.get("gap_mm", 1.1) * 0.001
        self.contact = np.zeros(4)
        self.command = np.zeros(5)
        self.stop = None
        self.since = 0.0
        self.hold = 0.0
        self.mode = cfg.get("mode", "lock")
        self.peak = 0
        self.stroke = 0
        self.peak_force = 0.0
        self.latched = False

    def drive(self, d, t, age, dt):
        # Lift by a finite actuator. Four followers close under bounded spring pressure.
        # On engagement a detent retains the measured shoe positions elastically.
        q = d.qpos[self.q]
        v = d.qvel[self.v]
        if self.stop is not None:
            self.stroke = max(self.stroke, float(abs(q - self.stop).max()))
            return
        p = min(max(age / 0.35, 0.0), 1.0)
        rise = (
            self.cfg.get("stroke", 0.033) * (p * p * (3 - 2 * p))
            if self.mode != "bare"
            else 0.0
        )
        self.command[0] = np.clip(
            0.036 * 9.80665 + 900 * (rise - q[0]) - 7 * v[0], -2.0, 2.0
        )
        if (
            age > 0.45
            and self.mode == "lock"
            and abs(q[0] - self.cfg.get("stroke", 0.033)) < 0.0003
        ):
            self.command[1:] = np.clip(
                min((age - 0.45) / 0.14, 1.0) * self.cfg.get("preload", 0.65)
                - self.cfg.get("sliding", 65) * v[1:],
                -1.0,
                1.0,
            )
            if self.cfg.get("jam", False):
                self.command[1] = 0
            ok = (
                (self.contact > 0.18).all()
                and (q[1:] > 0).all()
                and (q[1:] < 2.1 * self.gap).all()
                and np.max(abs(v)) < 0.0008
            )
            self.since = self.since + dt if ok else 0.0
        else:
            self.command[1:] = -5000 * q[1:] - 5 * v[1:]
        d.qfrc_applied[self.v] = self.command
        if self.since >= 0.06 or (age > 0.55 and self.mode == "guide"):
            # Passive catches. Deactivate actuator on the following step. Force limited by acceptance checks.
            K = self.cfg.get("stiffness", 95000.0)
            self.latched = True
            self.stop = q.copy()
            self.m.jnt_stiffness[self.j] = K
            self.m.dof_damping[self.v] = self.cfg.get("damp", 42.0)
            self.m.qpos_spring[self.q] = q + self.command / K
        self.peak_force = max(self.peak_force, max(abs(self.command)))

    def seated(self, d):
        return self.latched and max(abs(d.qpos[self.q] - self.stop)) < 0.00035
