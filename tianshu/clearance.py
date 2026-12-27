"""Offline 2 ms picture-by-picture support and cable exclusion screen.

Motion between saved poses, the flight facility and the hardware attachment
envelope are unknown. Distances are to the assumed contact strips only.
"""

from __future__ import annotations

import numpy as np


def rotate(q, v):
    xyz = q[..., 1:]
    cross = 2 * np.cross(xyz, v)
    return v + q[..., :1] * cross + np.cross(xyz, cross)


def segment_box_distance(start, end, half):
    """Minimum Euclidean distance between a segment and a centred box.

    Squared distance to a closed box is convex along the segment. Bisect its
    monotone derivative. Include the endpoints. The remaining parameter
    interval is 2**-29 or shorter, giving a nanometre-scale rounding error
    for metre-long lines. Report a lower bound, including grazing contact.
    """
    a = np.asarray(start, dtype=float)
    b = np.asarray(end, dtype=float)
    half = np.asarray(half, dtype=float)
    if (
        a.shape != b.shape
        or a.shape[-1:] != (3,)
        or half.shape != (3,)
        or not (half > 0).all()
        or not all(np.isfinite(v).all() for v in (a, b, half))
    ):
        raise ValueError("Invalid segment or box")
    delta = b - a
    low = np.zeros(a.shape[:-1])
    high = np.ones_like(low)
    for _ in range(29):
        mid = (low + high) * 0.5
        p = a + mid[..., None] * delta
        # Signed distance to the Euclidean projection, axis by axis.
        slope = np.sum((p - np.clip(p, -half, half)) * delta, axis=-1)
        left = slope >= 0
        high = np.where(left, mid, high)
        low = np.where(left, low, mid)
    mid = (low + high) * 0.5
    closest = a + mid[..., None] * delta
    distance = np.linalg.norm(np.maximum(np.abs(closest) - half, 0.0), axis=-1)
    return np.maximum(
        0.0, distance - (high - low) * 0.5 * np.linalg.norm(delta, axis=-1)
    )


def _closest(first, last, centres, half):
    # Each line uses its own two support faces. Skip samples whose box
    # lower bound already exceeds a known upper bound on the minimum.
    a = first - centres
    b = last - centres
    bound = np.maximum(np.maximum(np.minimum(a, b), -np.maximum(a, b)) - half, 0.0)
    lower = np.linalg.norm(bound, axis=-1)
    upper = np.linalg.norm(np.maximum(abs(b) - half, 0.0), axis=-1).min()
    keep = lower <= upper + 1.0e-10
    ij = np.argwhere(keep)
    distances = segment_box_distance(a[keep], b[keep], half)
    idx = distances.argmin()
    k, i = ij[idx]
    return float(distances[idx]), int(k), int(i) + 1


def inspect(cfg, qpos):
    from tianshu import world as w
    from tianshu.cradle import make_world

    model, data, _, _ = make_world(
        dt=cfg.dt, extra_kg=cfg.extra_kg, trim_kg=cfg.trim_kg, slot_mm=cfg.slot_mm
    )
    poses = np.asarray(qpos, dtype=float).reshape(-1, 7, 7)
    if (
        len(poses) < 2
        or not np.isfinite(poses).all()
        or np.max(np.abs(np.linalg.norm(poses[:, :, 3:], axis=-1) - 1)) > 1.0e-7
        or not np.allclose(poses[0].ravel(), data.qpos, atol=1.0e-10, rtol=0)
    ):
        raise ValueError("Invalid rigid body history")
    points = data.qpos.reshape(7, 7)[1:, :3]
    a = poses[:, 0:1, :3] + rotate(poses[:, 0:1, 3:], w.A)
    u = poses[:, 1:, :3]
    quat = poses[:, 1:, 3:]
    b = u + rotate(quat, np.array([0.0, 0.0, -0.08]))
    # The attachment site has no rigid collider. Conservatively bound the
    # unknown connection from the hull underside to the tip by a 13 mm
    # radius capsule. No physical clearance can be inferred without CAD.
    belly = u + rotate(quat, np.array([0.0, 0.0, -0.04]))
    line_radius = float(model.tendon_width[0])
    collar_radius = float(model.site("s0_1").size[0])
    if not np.allclose(model.tendon_width, line_radius):
        raise ValueError("Different cable radii")
    distances = []
    sleeves = []
    for j in range(2):
        ids = [model.geom(f"rack{i}_{j}").id for i in range(6)]
        centres = data.geom_xpos[ids]
        half = model.geom_size[ids[0]]
        distances.append(_closest(a, b, centres, half))
        sleeves.append(_closest(b, belly, centres, half))
    line, k, i = min(distances)
    collar, ck, ci = min(sleeves)
    line_gap = (line - line_radius) * 1000
    collar_gap = (collar - collar_radius) * 1000
    # Every other rack is more than a metre away in the nominal geometry.
    # Horizontal segment-to-own-centre bounds imply separation from all
    # other strips, since the horizontal norm is convex along the line.
    other = np.linalg.norm(points[:, None, :2] - points[None, :, :2], axis=-1)
    np.fill_diagonal(other, np.inf)
    drift = max(
        np.linalg.norm(v[:, :, :2] - points[:, :2], axis=-1).max()
        for v in (a, b, belly)
    )
    footprint = np.hypot(cfg.slot_mm * 0.0005 + 2 * half[0], half[1])
    other_gap = 1000 * (
        other.min() - drift - footprint - max(line_radius, collar_radius)
    )
    return dict(
        slot_mm=cfg.slot_mm,
        rope_gap_mm=line_gap,
        rope_time_s=0.002 * k,
        rope_unit=i,
        collar_gap_mm=collar_gap,
        collar_time_s=0.002 * ck,
        collar_unit=ci,
        other_racks_lower_mm=float(other_gap),
        rack_ok=bool(min(line_gap, collar_gap, other_gap) > 0),
    )
