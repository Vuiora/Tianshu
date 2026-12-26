"""Check 4-way suspension under logged local rope and gravity directions."""

import itertools

from tianshu import eq9 as eq
from tianshu.audit8 import D, json, np, write

eq.K = 0.643


def scan(names, out="eyes"):
    rows = []
    stats = []
    slack = {}
    for n in names:
        b = np.load(D / (n + "_flex.npz"))["bearing"]
        f = b[:, :, :3]
        g = b[:, :, 3:]
        norm = np.linalg.norm(f, axis=2)
        assert (
            np.isfinite(norm).all()
            and np.max(abs(np.linalg.norm(g, axis=2) - 9.80665)) < 1e-6
        )
        # Zero load has no bearing direction. Reject the case, but continue
        # screening each taut line so other faults remain visible.
        taut = norm > 0
        if not taut.all():
            slack[n] = int((~taut).sum())
        unit = np.divide(
            f, norm[:, :, None], out=np.zeros_like(f), where=taut[:, :, None]
        )
        tilt = np.degrees(np.arccos(np.clip(-g[:, :, 2] / 9.80665, -1, 1)))
        slope = np.degrees(np.arccos(np.clip(-unit[:, :, 2], -1, 1)))
        stats.append(
            dict(
                case=n,
                peak_N=norm.max(),
                max_body_deg=tilt.max(),
                max_line_body_deg=slope[taut].max() if taut.any() else None,
            )
        )
        features = [
            norm,
            slope,
            tilt,
            unit[:, :, 0],
            unit[:, :, 1],
            f[:, :, 0],
            f[:, :, 1],
        ]
        for i in range(6):
            valid = np.flatnonzero(taut[:, i])
            if not len(valid):
                continue
            indices = set()
            for m in features:
                indices.update(
                    [int(valid[m[valid, i].argmax()]), int(valid[m[valid, i].argmin()])]
                )
            for k in sorted(indices):
                rows.append((n, i + 1, k * 0.005, f[k, i], g[k, i]))
    # Independent +/-1 mm for each of four branches plus exact trim.
    err = np.array([[0] * 4] + list(itertools.product([-1, 1], repeat=4)))
    load = np.repeat(np.array([r[3] for r in rows]).reshape(-1, 3), 17, 0)
    grav = (
        np.repeat(np.array([r[4] for r in rows]).reshape(-1, 3), 17, 0) * 0.0431683355
    )
    e = np.tile(err, (len(rows), 1))
    res = []
    for k in range(0, len(e), 512):
        sl = slice(k, k + 512)
        q = eq.solve(load[sl], grav[sl], err=e[sl])
        for j, p in enumerate(q["pitch"]):
            ix = j + k
            n, i, t, _, _ = rows[ix // 17]
            hi = q["t"][j].max()
            lo = q["t"][j].min()
            ok = q["ferr"][j] < 1.0e-6 and q["merr"][j] < 1.0e-5 and q["mineig"][j] > 0
            res.append(
                dict(
                    case=n,
                    craft=i,
                    time=t,
                    tolerance=" ".join(map(str, e[ix])),
                    pitch_deg=p,
                    side_deg=q["side"][j],
                    stroke_mm=hi / 0.818,
                    branch_max_N=hi,
                    branch_min_N=lo,
                    stable=ok,
                    old_ok=0 <= p <= 90,
                    new_ok=68 <= p <= 112 and lo > 0 and hi / 0.818 < 10.5 and ok,
                )
            )
    if res:
        write(out, res)
    write(out + "_craft", stats)
    report = dict(
        cases=len(names),
        states=len(rows),
        combinations=len(res),
        old_angle_fail=sum(not x["old_ok"] for x in res),
        new_fail=sum(not x["new_ok"] for x in res),
        slack_samples=slack,
        bad_cases=sorted(set(slack) | {x["case"] for x in res if not x["new_ok"]}),
    )
    for key in ["pitch_deg", "side_deg", "stroke_mm", "branch_max_N", "branch_min_N"]:
        report[key] = (
            [min(a[key] for a in res), max(a[key] for a in res)] if res else None
        )
    for key in ("peak_N", "max_body_deg", "max_line_body_deg"):
        report[key] = max((a[key] for a in stats if a[key] is not None), default=None)
    (D / (out + ".json")).write_text(json.dumps(report, indent=2))
    print(report)
