"""Six free aircraft and a passive service platform resting on fixed test pads.

This is a separate captive-facility model. There is no support force in
flight. Only the contact faces of assumed external launch cradles are
represented. The assembly has no aircraft or communication interface.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from tianshu import world as w
from tianshu.alloc7 import choose
from tianshu.mass7 import renew
from tianshu.passive import install
from tianshu.repair import FM, B, P, initial
from tianshu.transfer import CHANGES, mount_link, retrim

K = 950.0
DAMP = 40.0
UNIT = 1.5346181818 - 0.293


def _park(arm):
    """Hold the six axes at the U13 service pose, jaws open, without power claims."""
    q = np.deg2rad(
        np.array(initial["q_deg"]) * [1, 1, 1, -1, 1, -1] + [0, 75, -180, 0, 0, 0]
    )
    for i, angle in enumerate(q):
        body = arm.find(f".//body[@name='j{i}']")
        joint = body.find("joint")
        axis = np.fromstring(joint.get("axis"), sep=" ")
        if body.get("quat") or body.get("euler") or joint.get("pos"):
            raise ValueError("Arm geometry changed")
        quat = np.empty(4)
        mj.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), angle)
        body.set("quat", w.s(quat))
        body.remove(joint)
    for jaw in arm.findall(".//body[@name='tcp0']/body"):
        jaw.remove(jaw.find("joint"))


def _geometry(sync_kg, trim_delta, ballast, trim_kg):
    old = w.U, w.mass
    try:
        w.U = UNIT
        w.mass = w.fixed[2] / w.G + 16.65 + 4.000492 + 3 * UNIT
        root = w.build(np.arange(6), np.zeros((6, 3)), 0.30, 0.22116 + 0.10, [])
    finally:
        w.U, w.mass = old
    renew(root, "L80")
    wb = root.find("worldbody")
    base = wb.find("body[@name='base']")
    inertial = base.find("inertial")
    tensor = np.fromstring(inertial.get("fullinertia"), sep=" ")
    tensor[:3] -= 0.1 * np.array([1.15**2, 0.0, 1.15**2])
    inertial.set("fullinertia", w.s(tensor))
    retrim(inertial, trim_delta, trim_kg)
    install(root, force=10, gap_mm=0.35, mu=0.6, lip=True)
    mount_link(root, sync_kg)
    _park(base)
    # Same 250 g article, on a stowage point instead of between the jaws.
    # There are no external repair rails or overhead supports in this trial.
    article = wb.find("body[@name='object']")
    wb.remove(article)
    article.remove(article.find("freejoint"))
    article.set("pos", ".16 0 .021")
    base.append(article)
    if ballast:
        mass = ET.SubElement(base, "body", name="uncertain_load")
        ET.SubElement(
            mass,
            "inertial",
            pos="0 0 0",
            mass=str(ballast),
            diaginertia=".0001 .0001 .0001",
        )
    for geom in list(wb.findall("geom")):
        if geom.get("type") != "plane":
            wb.remove(geom)
    for geom in base.iter("geom"):
        geom.attrib.update(contype="0", conaffinity="0")
    return root


def _contact(root, points, slot_mm):
    wb = root.find("worldbody")
    contact = dict(
        contype="8",
        conaffinity="16",
        friction=".5 .002 .0001",
        solref=".005 1",
        solimp=".92 .98 .0005",
        rgba=".4 .7 .8 1",
    )

    def support(name, pos, half):
        ET.SubElement(
            wb,
            "geom",
            type="box",
            name=name,
            pos=w.s(pos),
            size=w.s(half),
            contype="16",
            conaffinity="8",
            solref=".005 1",
            solimp=".92 .98 .0005",
        )

    deck = wb.find("body[@name='base']")
    for i, (x, y) in enumerate(
        [(1.37, 1.37), (-1.37, 1.37), (-1.37, -1.37), (1.37, -1.37)]
    ):
        # Frame corners sit on raised stools, outside the balloon footprint.
        ET.SubElement(
            deck,
            "geom",
            type="sphere",
            name=f"foot{i}",
            pos=w.s([x, y, -2.74]),
            size=".018",
            **contact,
        )
        support(f"stand{i}", [x, y, -2.783], [0.10, 0.10, 0.025])
    for i, p in enumerate(points):
        body = wb.find(f"body[@name='u{i}']")
        body.set("pos", w.s(p))
        hull = body.find("geom[@type='box']")
        hull.attrib.update(name=f"hull{i}", **contact)
        # Two side strips leave a central opening for the line.
        for j, sign in enumerate([-1, 1]):
            offset = slot_mm * 0.0005 + 0.020
            support(
                f"rack{i}_{j}", p + [sign * offset, 0, -0.050], [0.020, 0.11, 0.010]
            )


def make_world(
    dt=0.0005,
    trim_delta=CHANGES["trim_delta_kg_m"],
    extra_kg=0.0,
    preload=3.0,
    line_offsets_mm=None,
    trim_kg=0.3,
    slot_mm=90,
):
    """Return a new contact model, initial state, and independently set cable lengths."""
    if extra_kg < 0 or not 1 <= preload <= 4 or slot_mm not in (90, 130):
        raise ValueError("Invalid load or pretension")
    root = _geometry(CHANGES["synchronizer"]["kg"], trim_delta, extra_kg, trim_kg)

    def compile_world():
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        model.opt.timestep = dt
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        return model, data

    m, d = compile_world()
    if (
        m.nv != 42
        or m.ntendon != 6
        or abs(m.body_mass.sum() - 28.47882097 - extra_kg - trim_kg) > 1e-6
    ):
        raise ValueError(f"Mass/DOF mismatch {m.body_mass.sum()}, {m.nv}")
    need = d.qfrc_bias[2] - w.buoy
    centers = choose(B, P, FM, np.r_[need, d.qfrc_bias[3:5]], 1.0)
    neutral = 0.87 - centers / K
    points = w.A + np.c_[np.zeros((6, 2)), neutral + preload / K + 0.08]
    _contact(root, points, slot_mm)
    m, d = compile_world()
    if line_offsets_mm is not None:
        neutral = neutral + np.asarray(line_offsets_mm) * 0.001
    return m, d, neutral, need
