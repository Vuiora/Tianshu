"""Six-coordinate static equilibrium at given main-rope force. N, mm, radians."""

import numpy as np

C = np.array([0.0, -5.26528925, 17.1108317])  # STEP volume centroid 01..07 except 06
IDENTITY3 = np.eye(3)
Y = IDENTITY3[1]
q4 = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / np.sqrt(2)
ear = np.c_[26 * q4, np.full(4, 26.0)]
K = 3.0
scale = np.array([1.0, 1.0, 1.0, 26.0, 26.0, 26.0])


def norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def dot(x, y):
    return np.sum(x * y, axis=-1)


def outer(a, b):
    return a[..., None] * b[..., None, :]


def rot(w):
    a = norm(w)[:, None, None]
    S = skew(w)
    return (
        IDENTITY3
        + np.sinc(a / np.pi) * S
        + 0.5 * np.sinc(a / (2 * np.pi)) ** 2 * (S @ S)
    )


def skew(x):
    return np.cross(x[..., None, :], IDENTITY3).swapaxes(-1, -2)


J = np.concatenate([np.broadcast_to(IDENTITY3, (4, 3, 3)), -skew(ear)], axis=2)


def dims(depth):
    anchors = np.c_[225.0 * q4, np.full(4, 125.0 - depth)]
    return anchors, norm(anchors - ear)


def model(x, R, F, W, anchors, L, full=False, cg=C, line=None):
    # R maps yoke coordinates to the initial jig. Evaluate forces in yoke axes.
    pos = (anchors - x[:, None, :]) @ R
    v = pos - ear
    D = norm(v)
    e = np.maximum(0, D - L)
    f = ((F if line is None else F - x)[:, None, :] @ R)[:, 0]
    w = (W[:, None, :] @ R)[:, 0]
    # 06 is free about y. The measured 0..90 degree CAD range is audited separately.
    in_plane = f * [1, 0, 1]
    q = np.maximum(norm(in_plane), 1e-10)
    arm = 17 * in_plane / q[:, None]
    E = 0.5 * K * dot(e, e) - dot(x, W) - dot(w, cg)
    if line is None:
        E -= dot(x, F) + 17 * q
    else:
        rope = f - arm
        length = norm(rope)
        axis = rope / length[:, None]
        extension = np.maximum(length - line, 0.0)
        f = (0.65 * extension)[:, None] * axis
        E += 0.5 * 0.65 * extension**2
    if not full:
        return E
    d = v / D[..., None]
    t = K * e
    b = d * t[..., None]
    residual = np.column_stack(
        [b.sum(1) + f + w, np.cross(ear, b).sum(1) + np.cross(cg, w) + np.cross(arm, f)]
    )
    k = (t / D)[..., None, None] * IDENTITY3 + ((e > 0) * K - t / D)[
        ..., None, None
    ] * outer(d, d)
    G = (J.transpose(0, 2, 1) @ k @ J).sum(1)
    # Geometric stiffness under rotation; eliminate the massless eye's pitch DOF.
    A = ear.T @ b + outer(cg, w) + outer(arm, f)
    G[:, 3:, 3:] += A.trace(axis1=1, axis2=2)[:, None, None] * IDENTITY3 - 0.5 * (
        A + A.transpose(0, 2, 1)
    )
    da = np.cross(Y, arm)
    rot_f = np.column_stack([np.zeros_like(arm), np.cross(da, f)])
    aa = dot(arm, f)
    if line is not None:
        extJ = np.concatenate(
            [np.broadcast_to(IDENTITY3, (len(R), 3, 3)), -skew(arm)], axis=-1
        )
        a = 0.65 * extension / length
        Kl = a[:, None, None] * IDENTITY3 + (0.65 * (extension > 0) - a)[
            :, None, None
        ] * outer(axis, axis)
        mat = extJ.transpose(0, 2, 1) @ Kl
        G += mat @ extJ
        rot_f -= (mat @ da[..., None])[..., 0]
        aa += dot(da, (Kl @ da[..., None])[..., 0])
    G -= outer(rot_f, rot_f) / np.maximum(aa, 1e-10)[:, None, None]
    return E, residual, G, t, b, f, w, arm, pos, D


def step(x, R, u, a):
    dx = (R @ u[:, :3, None])[:, :, 0]
    return x + dx * a[:, None], R @ rot(u[:, 3:] * a[:, None])


def solve(F, W, depth=50.0, err=None, guess=None, cg=C, limit=90, line=None):
    F = np.atleast_2d(F)
    n = len(F)
    W = np.broadcast_to(W, (n, 3))
    anchors, L = dims(depth)
    if err is not None:
        L = L + err
    L = np.broadcast_to(L, (n, 4))
    if guess is None:
        x = ((F if line is None else 0) + W) * [0.18, 0.18, 1.4]
        R = np.broadcast_to(IDENTITY3, (n, 3, 3)).copy()
    else:
        x, R = [a.copy() for a in guess]
    active = np.arange(n)
    it = np.zeros(n, dtype=int)
    for _ in range(limit):
        if not len(active):
            break
        i = active
        E, r, G, *_ = model(x[i], R[i], F[i], W[i], anchors, L[i], True, cg, line)
        r = r / scale
        G = G / outer(scale, scale)
        lam = np.linalg.eigvalsh(G)[:, 0]
        go = (norm(r) > 2.0e-8) | (lam < -1e-8)
        active = i = i[go]
        if not len(i):
            break
        it[i] += 1
        E, r, G, lam = E[go], r[go], G[go], lam[go]
        shift = np.where(lam < 0, -lam + 0.005, np.maximum(0.0, 0.00001 - lam))
        u = np.linalg.solve(G + shift[:, None, None] * np.eye(6), r[..., None])[..., 0]
        a = np.minimum(1.0, 6.0 / np.maximum(norm(u), 1e-12))
        descent = dot(u, r)
        u = u / scale
        test = np.arange(len(i))
        for _ in range(24):
            j = i[test]
            xx, rr = step(x[j], R[j], u[test], a[test])
            trial = model(xx, rr, F[j], W[j], anchors, L[j], cg=cg, line=line)
            fail = trial > E[test] - 1.0e-4 * a[test] * descent[test] + 2.0e-12
            ok = j[~fail]
            x[ok] = xx[~fail]
            R[ok] = rr[~fail]
            test = test[fail]
            if not len(test):
                break
            a[test] *= 0.5
    E, r, G, t, b, f, w, arm, pos, D = model(x, R, F, W, anchors, L, True, cg, line)
    tilt = np.rad2deg(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    pitch = np.rad2deg(np.arctan2(-f[:, 2], f[:, 0]))
    lateral = np.rad2deg(np.arcsin(f[:, 1] / np.maximum(norm(f), 1e-10)))
    mineig = np.linalg.eigvalsh(G / outer(scale, scale))[:, 0]
    return dict(
        x=x,
        R=R,
        F=(R @ f[..., None])[..., 0],
        W=W,
        t=t,
        b=b,
        f=f,
        w=w,
        arm=arm,
        pos=pos,
        tilt=tilt,
        pitch=pitch,
        side=lateral,
        ferr=norm(r[:, :3]),
        merr=norm(r[:, 3:]),
        mineig=mineig,
        it=it,
        E=E,
    )
