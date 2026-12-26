import csv

import numpy as np

from tianshu.paths import INPUTS as R


def data(file):
    with (R / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def saving(kind):
    if kind == "base":
        return 0.0
    return -float(
        next(
            r
            for r in data("redistribution.csv")
            if r["correct_xy"] == "1"
            and r["version"] == "L80"
            and r["frame"] == ("as_U6" if kind == "L80" else "light_frame")
        )["delta_m_kg"]
    )


def renew(root, kind):
    if kind == "base":
        return
    a = root.find(".//body[@name='base']/inertial")
    m = float(a.get("mass"))
    c = np.fromstring(a.get("pos"), sep=" ")
    xx, yy, zz, xy, xz, yz = np.fromstring(a.get("fullinertia"), sep=" ")

    def shift(p):
        return (p @ p) * np.eye(3) - np.outer(p, p)

    inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) + m * shift(c)
    r = next(r for r in data("trade.csv") if r["name"] == "L80")
    delta = np.array([float(r["cad_delta_" + i + "_kgm"]) for i in "xyz"])
    delta[2] += 2.785 * saving("L80")
    # Second moments approximated by concentrated seat masses at component centroids and old eyes.
    for file, sign, key in [("seats.csv", 1, "cg"), ("original.csv", -1, "")]:
        for q in data(file):
            v = np.array([float(q[key + i + "_mm"]) for i in "xyz"]) / 1000 - [
                0,
                0,
                2.785,
            ]
            inertia += sign * float(q["seat_g"]) / 1000 * shift(v)
    inertia -= 0.04116 * np.diag([1.15**2, 0, 1.15**2])
    below = saving(kind) - saving("L80")
    delta[2] += below * 2.74
    inertia -= below * np.diag([2.74**2 + 1.37**2] * 2 + [2 * 1.37**2])
    n = m - saving(kind)
    new = (m * c + delta) / n
    inertia -= n * shift(new)
    assert np.linalg.eigvalsh(inertia).min() > 0
    a.set("mass", str(n))
    a.set("pos", " ".join(map(str, new)))
    a.set(
        "fullinertia",
        " ".join(
            map(str, [*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2]])
        ),
    )
