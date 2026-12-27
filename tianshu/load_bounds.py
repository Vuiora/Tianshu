"""Model-only level-platform force and moment bounds. No flight interface.

A failed aircraft cannot hang below its own lifting line at the original
position during a loss. The two post-capture load paths here are hypothetical
*static* cases, not descriptions of the transient or a real safety device.
"""

from __future__ import annotations

import csv
from itertools import combinations, product

import numpy as np

from tianshu.evidence import CAP
from tianshu.paths import RUNS


def minimum_peak(anchors, wrench, floor=0.0):
    """Minimise maximum cable force subject to exact heave, roll and pitch.

    At a vertex with n lines there are n+1 unknowns, three equalities and
    n-2 active bounds t_i=floor or t_i=h. Check all vertices, including
    degenerate ones, and independently recheck non-negativity and residual.
    """
    xy = np.array(anchors, dtype=float)
    b = np.array(wrench, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or b.shape != (3,)
        or len(xy) < 3
        or not (
            floor >= 0
            and np.isfinite(floor)
            and np.isfinite(xy).all()
            and np.isfinite(b).all()
        )
    ):
        raise ValueError("Invalid support geometry or target")
    n = len(xy)
    B = np.stack((np.ones(n), xy[:, 1], -xy[:, 0]))
    if np.linalg.matrix_rank(B) < 3:
        raise ValueError("Insufficient anchor rank")
    base = np.zeros((n + 1, n + 1))
    base[:3, :n] = B
    rhs = np.zeros(n + 1)
    rhs[:3] = b
    best = None
    for at in combinations(range(n), n - 2):
        for high in product((0, 1), repeat=n - 2):
            if not any(high):
                continue
            mat = base.copy()
            for k, (idx, h) in enumerate(zip(at, high), 3):
                mat[k, idx] = 1
                mat[k, n] = -h
                rhs[k] = 0 if h else floor
            try:
                x = np.linalg.solve(mat, rhs)
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(x).all() or np.max(abs(mat @ x - rhs)) > 1e-8:
                continue
            if x[:-1].min() < floor - 1e-8 or x[:-1].max() > x[-1] + 1e-8:
                continue
            if best is None or best.max() > x[-1]:
                best = x[:-1]
    if best is None:
        raise ValueError("No feasible tension-only static solution")
    return best


def rows(trim_kg=0.300):
    from tianshu import world
    from tianshu.cradle import UNIT, make_world

    m, d, _, load = make_world(trim_kg=trim_kg)
    anchor = world.A[:, :2]
    weight = UNIT * world.G
    ref = np.r_[load, d.qfrc_bias[3:5]]
    if abs(load + 6 * weight - (m.body_mass.sum() * world.G - world.buoy)) > 1e-7:
        raise ValueError("Parked aircraft and platform masses disagree")
    for path, losses in (
        ("normal", [0]),
        ("held_at_anchor", range(1, 7)),
        ("external_capture", range(1, 7)),
    ):
        for index in losses:
            active = np.arange(len(anchor)) != (index - 1)
            target = ref.copy()
            if path == "held_at_anchor":
                x, y = anchor[index - 1]
                target += weight * np.array((1.0, y, -x))
            for floor in [0.0, 1.0]:
                line = minimum_peak(anchor[active], target, floor)
                loads = np.zeros(6)
                loads[active] = line
                if (
                    np.max(
                        abs(
                            np.stack((np.ones(6), anchor[:, 1], -anchor[:, 0])) @ loads
                            - target
                        )
                    )
                    > 1e-8
                ):
                    raise ValueError("Moment residual")
                demand = weight + line.max()
                total = target[0] + sum(active) * weight
                yield dict(
                    trim_g=trim_kg * 1000,
                    path=path,
                    failed_unit=index,
                    floor_N=floor,
                    total_required_N=total,
                    total_surplus_at_90pct_N=0.90 * CAP * sum(active) - total,
                    mean_collective_N=total / sum(active),
                    maximum_collective_N=demand,
                    minimum_rating_at_10pct_N=demand / 0.90,
                    tight_unit_surplus_at_90pct_N=0.90 * CAP - demand,
                    roll_Nm=target[1],
                    pitch_Nm=target[2],
                    **{
                        f"line_{j + 1}_N": v if active[j] else ""
                        for j, v in enumerate(loads)
                    },
                )


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    data = [*rows(), *rows(0.150)]
    out = RUNS / "u14_load_bounds.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(out)
    for trim, path in product(
        (300, 150), ("normal", "held_at_anchor", "external_capture")
    ):
        group = [
            r
            for r in data
            if r["path"] == path and r["floor_N"] == 1 and r["trim_g"] == trim
        ]
        ratings = [r["minimum_rating_at_10pct_N"] for r in group]
        lo, hi = min(ratings), max(ratings)
        print(
            f"{trim} g {path}: required maximum unit rating with 10% reserve, {lo:.3f} to {hi:.3f} N"
        )


if __name__ == "__main__":
    main()
