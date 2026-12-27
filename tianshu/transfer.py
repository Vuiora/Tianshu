"""U14 research variant. Geometry, trim and timing changes are opt-in only."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np

from tianshu.protocol14 import CHANGES as CHANGES
from tianshu.protocol14 import SYNC as SYNC
from tianshu.world import s

CORNER = 1.37
TRIM_KG = 0.300
BASE_MOMENT = -0.395  # kg m, original four bottom weights


def corner_masses(delta, kg=TRIM_KG):
    """Return kg per corner at -X and +X. Each side is symmetric about Y."""
    moment = BASE_MOMENT + delta
    if not 0 < kg <= TRIM_KG or not abs(moment) <= kg * CORNER:
        raise ValueError("Negative corner mass")
    return (kg - moment / CORNER) / 4, (kg + moment / CORNER) / 4


def retrim(part, delta, kg=TRIM_KG):
    """Change first moment by transferring existing bottom weights left to right.

    Restore the inertia at the origin, change the xz product and optionally
    remove identical point masses at all four corners. Re-centre at the new CG.
    """

    def parallel(r):
        return (r @ r) * np.eye(3) - np.outer(r, r)

    corner_masses(delta, kg)
    m = float(part.get("mass"))
    c = np.fromstring(part.get("pos"), sep=" ")
    xx, yy, zz, xy, xz, yz = np.fromstring(part.get("fullinertia"), sep=" ")
    inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    remove = TRIM_KG - kg
    if remove:
        new_mass = m - remove
        if new_mass <= 0:
            raise ValueError("Invalid platform mass")
        cg = (m * c + np.array([delta, 0.0, 2.74 * remove])) / new_mass
        tensor = inertia + m * parallel(c) - new_mass * parallel(cg)
        tensor -= remove * np.diag([CORNER**2 + 2.74**2] * 2 + [2 * CORNER**2])
        part.set("mass", str(new_mass))
    else:
        cg = c + np.array([delta / m, 0.0, 0.0])
        tensor = inertia + m * (parallel(c) - parallel(cg))
    tensor[0, 2] += 2.74 * delta
    tensor[2, 0] += 2.74 * delta
    moments = np.linalg.eigvalsh(tensor)
    if not (0 < moments[0] and moments[2] < moments[0] + moments[1]):
        raise ValueError("Invalid inertia after trim")
    part.set("pos", s(cg))
    part.set(
        "fullinertia", s([*np.diag(tensor), tensor[0, 1], tensor[0, 2], tensor[1, 2]])
    )


class Coupler:
    """Passive opposed jaw synchronizer with finite effort and play.

    Each axis points inwards. Equal slider coordinates keep the centre fixed.
    This element acts on the two sliders only. It never acts on the object.
    """

    def __init__(self, kg, stiffness, damping, play, limit):
        if not (kg > 0 and stiffness > 0 and damping >= 0 and play >= 0 and limit > 0):
            raise ValueError("Invalid synchronizer")
        self.travel = self.peak = 0.0
        self.stiffness, self.damping, self.play, self.limit = (
            stiffness,
            damping,
            play,
            limit,
        )

    def force(self, d, v):
        self.travel = max(self.travel, abs(d))
        stretch = max(abs(d) - self.play, 0.0)
        if not stretch:
            return 0.0
        u = (
            self.stiffness * stretch if d > 0 else -self.stiffness * stretch
        ) + self.damping * v
        effort = max(-self.limit, min(self.limit, u))
        self.peak = max(self.peak, abs(effort))
        return effort


def mount_link(root, kg):
    # Inertial proxy at the palm. No new geometry is assumed to obstruct
    # the slot. Packaging and the real collision envelope still need CAD.
    tcp = root.find(".//body[@name='tcp0']")
    if tcp.find("inertial") is not None or not kg > 0:
        raise ValueError("Synchronizer mass would be double counted")
    diagonal = [
        kg * (a * a + b * b) / 12
        for a, b in ((0.024, 0.008), (0.05, 0.008), (0.05, 0.024))
    ]
    ET.SubElement(
        tcp, "inertial", mass=str(kg), pos="0 0 -.034", diaginertia=s(diagonal)
    )
