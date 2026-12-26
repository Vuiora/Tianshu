"""Reduced six-aircraft model built from analytic primitives."""

from xml.etree import ElementTree as E

import numpy as np

from tianshu.paths import INPUTS, load_input


def s(a):
    return " ".join(map(str, a))


G = 9.80665
U = 1.5346181818
maxF = 0.597662729 * G
fixed = np.array(load_input("fixed.json"))
mass = fixed[2] / G + 14.0625 * 1.184 + 4.000492 + 3 * U
buoy = 1.184 * 14.0625 * G
need = mass * G - buoy
A = np.c_[load_input("anchors.json"), np.full(6, -0.19)]
rot = np.array([[0.159, 0.159], [-0.159, 0.159], [-0.159, -0.159], [0.159, -0.159]])
mix = np.linalg.inv(
    np.array([np.ones(4), rot[:, 1], -rot[:, 0], np.array([1, -1, 1, -1]) * 0.018])
)
blue = ".13 .37 .54 1"
black = ".075 .12 .18 1"
red = "1 .35 .12 1"
teal = ".08 .85 .69 1"
white = ".82 .91 .96 1"


def build(stations, offset, trim, add, hooks, save=0.0):
    # U2 body calibration, replace its bottom corner weights, add centered upper hardware.
    base0 = mass - 3 * U - 2.719313
    base = base0 + trim - 3.2 + add
    cg0 = np.array([-fixed[4] / G / base0, fixed[3] / G / base0, -1.36])
    cg = (base0 * cg0 + (trim - 3.2) * np.array([0, 0, -2.74])) / base

    def parallel(v):
        return (v @ v) * np.eye(3) - np.outer(v, v)

    # The corner mass difference is symmetric because the X first moment stays fixed.
    II = np.diag([24.0, 24.0, 26.0]) + base0 * parallel(cg0) - base * parallel(cg)
    II += (trim - 3.2) * np.diag([1.37**2 + 2.74**2] * 2 + [2 * 1.37**2])
    II += add * np.diag([1.15**2, 0, 1.15**2])
    if save:
        centre = np.array([0.0, 0.0, -1.625])
        II += base * parallel(cg) - save * (
            parallel(centre) + np.eye(3) * 5 / 18 * 2.5**2
        )
        cg = (base * cg - save * centre) / (base - save)
        base -= save
        II -= base * parallel(cg)
    assert np.linalg.eigvalsh(II).min() > 0 and trim * 1.37 >= 0.395
    root = E.fromstring(
        """<mujoco><compiler angle="radian"/><option timestep=".002" gravity="0 0 -9.80665" integrator="implicitfast" jacobian="dense" cone="elliptic" iterations="40"/><visual><global offwidth="1280" offheight="720"/><quality offsamples="2" shadowsize="1024"/><map znear=".0003" zfar="20"/><headlight ambient=".46 .46 .46"/></visual><default><geom contype="0" conaffinity="0" density="0"/></default><asset><texture name="tile" type="2d" builtin="checker" rgb1=".12 .17 .23" rgb2=".14 .2 .26" width="256" height="256"/><material name="floor" texture="tile" texrepeat="12 12"/></asset><worldbody><light pos="1 -3 5" dir="-.2 .4 -1"/><geom type="plane" pos="0 0 -3.25" size="12 12 .1" material="floor"/></worldbody><tendon/></mujoco>"""
    )
    w = root.find("worldbody")

    def box(b, pos, size, c, **kw):
        return E.SubElement(
            b, "geom", type="box", pos=s(pos), size=s(size), rgba=c, **kw
        )

    def ball(b, pos, r, c):
        E.SubElement(b, "geom", type="sphere", pos=s(pos), size=str(r), rgba=c)

    def rod(b, a, z, r, c):
        E.SubElement(b, "geom", type="capsule", fromto=s([*a, *z]), size=str(r), rgba=c)

    def free(name, pos, m, inertia, cg):
        b = E.SubElement(w, "body", name=name, pos=s(pos))
        E.SubElement(b, "freejoint")
        E.SubElement(b, "inertial", mass=str(m), diaginertia=s(inertia), pos=s(cg))
        return b

    deck = free("base", [0, 0, 0], base, [24, 24, 26], cg)
    inertia = deck.find("inertial")
    del inertia.attrib["diaginertia"]
    inertia.set("fullinertia", s([*np.diag(II), II[0, 1], II[0, 2], II[1, 2]]))
    box(deck, [0, 0, -1.625], [1.25] * 3, ".29 .61 .79 .84")
    for a in [-1, 1]:
        for b in [-1, 1]:
            rod(
                deck, [a * 1.37, b * 1.37, -2.74], [a * 1.37, b * 1.37, 0], 0.018, black
            )
            for z in [-2.74, 0]:
                rod(
                    deck,
                    [a * 1.37, b * 1.37, z],
                    [-a * 1.37, b * 1.37, z],
                    0.018,
                    black,
                )
                rod(
                    deck,
                    [a * 1.37, b * 1.37, z],
                    [a * 1.37, -b * 1.37, z],
                    0.018,
                    black,
                )
            rod(deck, [0, 0, 0], [a * 1.37, b * 1.37, 0], 0.024, blue)
            rod(
                deck,
                [a * 1.37, b * 1.37, 0],
                [-a * 1.37, b * 1.37, -2.74],
                0.009,
                white,
            )
    box(deck, [0, 0, -0.02], [0.31, 0.31, 0.02], blue)

    def cable(i, a, top, pt, c):
        t = E.SubElement(
            root.find("tendon"), "spatial", name="line" + str(i), width=".008", rgba=c
        )
        for k, (b, r) in enumerate([(deck, a), (top, pt)]):
            name = f"s{i}_{k}"
            E.SubElement(b, "site", name=name, pos=s(r), size=".013", rgba=c)
            E.SubElement(t, "site", site=name)
        ball(deck, a, 0.038, c)

    for i, a in enumerate(A[stations]):
        u = free(
            "u" + str(i),
            a + offset[i] + [0, 0, 0.95],
            U,
            [0.028, 0.028, 0.048],
            [0, 0, 0],
        )
        cable(i, a, u, [0, 0, -0.08], teal)
        rod(deck, a, [np.sign(a[0]) * 1.37, a[1], 0], 0.025, black)
        box(u, [0, 0, 0], [0.086, 0.074, 0.04], black)
        box(u, [0, 0, 0.055], [0.065, 0.043, 0.016], red)
        for x, y in rot:
            rod(u, [0, 0, 0], [x, y, 0], 0.015, red if x > 0 else white)
            E.SubElement(
                u,
                "geom",
                type="cylinder",
                size=".026 .022",
                pos=s([x, y, 0.015]),
                rgba=black,
            )
            E.SubElement(
                u,
                "geom",
                type="cylinder",
                size=".124 .002",
                pos=s([x, y, 0.04]),
                rgba=".29 .87 .92 .45",
            )
    for i, a in enumerate(hooks):
        cable(len(stations) + i, a, w, a + [0, 0, 1.65], red)
        box(w, a + [0, 0, 1.69], [0.13, 0.085, 0.04], black)
        ball(w, a + [0, 0, 1.65], 0.045, red)
        rod(deck, a, [0, a[1] * 1.1, 0], 0.017, white)
    rod(w, [0, -1.55, 1.74], [0, 1.55, 1.74], 0.035, blue)
    for q in E.parse(INPUTS / "arm.xml").getroot():
        deck.append(q)
    for j, m in enumerate(
        [0.4582195, 1.13401681, 0.58225241, 0.31989364, 0.12493063, 0.1]
    ):
        b = deck.find(f".//joint[@name='arm0_{j}']/..")
        b.set("name", "j" + str(j))
        b.find("joint").attrib.update(damping="0.4", armature=".013")
        nxt = b.find("body")
        cg = np.fromstring(nxt.get("pos"), sep=" ") * 0.5
        E.SubElement(
            b,
            "inertial",
            mass=str(m if j != 5 else 0.08),
            pos=s(cg),
            diaginertia=s([m * 0.002] * 3),
        )
    tcp = deck.find(".//body[@name='tcp0']")
    contact = dict(
        contype="1",
        conaffinity="1",
        solref=".005 1",
        solimp=".99 .999 .001",
        friction="0.6 .004 .0001",
    )
    for q in list(tcp.findall("geom"))[:4]:
        tcp.remove(q)
    box(tcp, [0, 0, -0.034], [0.042, 0.015, 0.006], black)
    for sign in [-1, 1]:
        b = E.SubElement(tcp, "body", pos=s([sign * 0.032, 0, 0]))
        E.SubElement(
            b,
            "joint",
            type="slide",
            axis=s([-sign, 0, 0]),
            range="0 .017",
            damping="12",
        )
        box(b, [0, 0, 0], [0.004, 0.012, 0.018], white, mass=".01", **contact)
    obj = free("object", [0.04, 0.0006713, 0.461], 0.25, [0.000067] * 3, [0, 0, 0])
    box(obj, [0, 0, 0], [0.02] * 3, "1 .67 .12 1", **contact)
    for y in [-0.018, 0.018]:
        box(w, [0.04 + y, 0.0006713, 0.435], [0.002, 0.014, 0.006], blue, **contact)
    return root
