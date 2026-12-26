"""Offline U7 stereo landmark observation. All lengths in mm, world +z up.
Only _expose sees truth. solve() receives image coordinates alone.
"""

import numpy as np

# Candidate fixed downward rectified pair, pixel x right and pixel y opposite world y.
ORIGIN = np.array([40.0, 0.0, 881.0])
F = 710.0
BASE = 62.0
PP = np.array([640.0, 360.0])
OFFSET = np.array([[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0]])
EYES = np.array([-BASE / 2, BASE / 2])[:, None, None]
PATTERN = np.stack(
    (OFFSET[:, 0] - EYES, -OFFSET[:, 1] + 0 * EYES), axis=-1
)  # 2 x 1 x 4 x 2


def _expose(
    points,
    seed,
    noise=1.0,
    loss=0.025,
    bad=0.004,
    hide=0.003,
    datum_error=0.0,
    cal=1.0,
    frame=0,
):
    rng = np.random.default_rng(seed)
    n = len(points)
    # A pose/calibration error is shared by the entire frame. Socket/part datum
    # height is nominally 20 mm above the desired reference centre.
    center = ORIGIN + rng.normal(size=3) * [0.18, 0.18, 0.25] * cal
    pitch, roll, yaw = rng.normal(size=3) * np.deg2rad(0.035) * cal
    fx = F * (1 + rng.normal() * 0.00045 * cal)
    b = BASE + rng.normal() * 0.035 * cal
    pp = PP + rng.normal(size=2) * 0.10 * cal
    if frame:
        rng = np.random.default_rng([int(seed), frame, 971])
    dx = points[:, 0, None] + OFFSET[:, 0] - center[0]
    dy = points[:, 1, None] + OFFSET[:, 1] - center[1]
    dz = (
        center[2]
        - points[:, 2, None]
        - 20.0
        - np.broadcast_to(datum_error, (n,))[:, None]
        + np.zeros_like(dx)
    )
    # Small-angle rotation of the rectified rig.
    x = dx + yaw * dy + pitch * dz
    y = -dy + yaw * dx + roll * dz
    z = dz - pitch * dx + roll * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        im = (
            np.stack([fx * (x - EYES * b / BASE) / z, fx * y / z + 0 * EYES], axis=-1)
            + pp
        )
    im += rng.normal(size=(2, n, 1, 2)) * (0.075 * noise)
    im += rng.normal(size=im.shape) * (0.18 * noise)
    im = np.round(im * 16) / 16
    faulty = rng.random(im.shape[:-1]) < bad
    im[faulty] += rng.choice([-1.0, 1.0], size=(faulty.sum(), 2)) * rng.uniform(
        3, 9, (faulty.sum(), 2)
    )
    valid = (
        ((im >= 4) & (im < [1276, 716])).all(-1)
        & (z > 0)
        & (rng.random(im.shape[:-1]) >= loss)
    )
    valid[:, rng.random(n) < hide, :] = False
    im[~valid] = np.nan
    return im


def solve(im):
    """Fit common pixel/mm scale and two intercepts using paired landmarks."""
    pair = np.isfinite(im).all(axis=(0, 3))
    pair &= np.abs(im[0, :, :, 1] - im[1, :, :, 1]) <= 1.25
    k = pair.sum(axis=1)
    w = pair[None, :, :, None]
    den = 2 * np.maximum(k, 1)[:, None]

    def mean(v):
        return np.where(w, v, 0.0).sum((0, 2)) / den

    u = im - PP
    uu = mean(u)
    hh = mean(PATTERN)
    a = np.where(w, PATTERN - hh[:, None, :], 0.0)
    b = np.where(w, u - uu[:, None, :], 0.0)
    scale = (a * b).sum((0, 2, 3)) / np.maximum((a * a).sum((0, 2, 3)), 1e-12)
    center = uu - hh * scale[:, None]
    residual = np.linalg.norm(b - a * scale[:, None, None], axis=-1).max(axis=(0, 2))
    valid = (k >= 3) & (scale >= F / 700) & (scale <= F / 200) & (residual < 1.15)
    s = np.where(valid, scale, np.nan)
    return ORIGIN + np.stack(
        (center[:, 0] / s, -center[:, 1] / s, -F / s - 20.0), axis=1
    )


def observe(points_mm, seed):
    """Nx3 world-mm centres in, Nx3 measured centres out. NaN row means reject.
    Rows follow input landmark tracks; no semantic labels are inferred here.
    """
    p = np.asarray(points_mm, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("points_mm must be Nx3")
    if len(p) == 0:
        return np.empty((0, 3))
    ok = np.isfinite(p).all(axis=1)
    q = solve(_expose(np.where(ok[:, None], p, np.nan), seed))
    return q


def observe_burst(points_mm, seed):
    """Optional stationary 5-frame median, same calibration. Require 3 valid views."""
    p = np.asarray(points_mm, dtype=float)
    first = observe(p, seed)
    if not len(p):
        return first
    p = np.where(np.isfinite(p).all(axis=1)[:, None], p, np.nan)
    frames = np.stack([first] + [solve(_expose(p, seed, frame=i)) for i in range(1, 5)])
    kept = np.isfinite(frames[:, :, 0]).sum(0) >= 3
    out = np.full_like(first, np.nan)
    if kept.any():
        out[kept] = np.nanmedian(frames[:, kept], axis=0)
    return out
