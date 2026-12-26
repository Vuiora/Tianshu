"""Evaluate U13 with unchanged full-cycle requirements and recompute macro state."""

from tianshu.review12 import D, get, log, metrics, np, scan, score, stats, write


def slip_alert(n):
    # Shadow monitor only. Uses the previously filtered force sample, never the true slip as input.
    dbg = np.genfromtxt(D / (n + "_debug.csv"), delimiter=",", names=True)
    tr = np.genfromtxt(
        D / (n + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    k = tr["stage"] == "move"
    assert np.allclose(dbg["time"], tr["t"])
    fy = abs(dbg["fy"][k])
    slip = tr["drift_mm"][k]
    alarm = np.flatnonzero(fy > 0.45)
    breach = np.flatnonzero(slip > 1.0)
    return dict(
        fy_max=fy.max(),
        slip_warning=len(alarm) > 0,
        slip_fail=len(breach) > 0,
        warning_ms=5 * int(breach[0] - alarm[0])
        if len(alarm) and len(breach)
        else None,
    )


def monitor(n):
    cfg = get(n)["spec"]
    out = dict(
        law=cfg.get("law", "plain"),
        delay=cfg["network_ms"],
        macro_ms=cfg.get("order_ms", 0),
        azimuth=cfg.get("azimuth", 180 if cfg["side"] < 0 else 0),
        switches=0,
        active_ms=0,
        fold_entries=0,
        first_s=None,
        peak_risk=None,
        peak_act=None,
        clipped=False,
    )
    m = np.load(D / (n + "_motors.npz"))["adj"]
    out["clipped"] = bool(m.min() < 0 or m.max() > 23.444 / 4)
    if not cfg.get("law"):
        return out
    a = np.load(D / (n + "_mac.npy"))
    t, z, g, r, h, d = a[:, :6].T
    f = np.load(D / (n + "_wave.npy"))[:, 21:27]
    e = a[:, 12:18]
    assert np.max(abs(r - 1.0 - 0.15 * np.clip(np.std(f, axis=1) / 2, 0, 1))) < 1e-10
    assert np.max(abs(d - 2 * (r / 3) ** 1.5)) < 1e-10
    prior = np.r_[-1.0, z[:-1]]
    if cfg["law"] == "filtered":
        last = np.maximum.accumulate(np.where(abs(h) > d, np.arange(len(t)) + 1, 0))
        binary = np.r_[-1.0, np.sign(h)][last]
        new = prior + (binary - prior) * (1 - np.exp(-1 / 3))
    elif cfg["law"] == "relay":
        new = np.where(h > d, 1.0, np.where(h < -d, -1.0, prior))
    else:
        new = prior.copy()
        for _ in range(2):
            new += (h + r * new - new**3) / 6
    assert abs(z - new).max() < 1e-9
    assert abs(g - np.clip((z + 1.1) / 2, 0, 1)).max() < 1e-9
    delay = round(out["macro_ms"] / 2)
    assert np.array_equal(a[:, 18], np.r_[np.zeros(delay), g][: len(g)])
    assert cfg["soften"] == 0.32 and cfg["lead"] == 0.75
    x = log(n)[:, 31:37]
    assert abs(4 * m.max(2) - e - x).max() < 1e-9
    change = np.flatnonzero((prior > 0) != (z > 0))
    hitting = np.flatnonzero((h > d) & np.r_[True, (h <= d)[:-1]])
    out.update(
        switches=len(change),
        active_ms=2 * int((z > 0).sum()),
        fold_entries=len(hitting),
        first_s=t[change[0]] if len(change) else None,
        peak_risk=float(h.max()),
        peak_act=float(g.max()),
    )
    return out


def summarize(rows):
    result = []
    for i in range(0, 64, 8):
        chunk = rows[i : i + 8]
        for r, p in zip(chunk, rows[i % 16 : i % 16 + 8]):
            a, b = (get(x["case"])["spec"] for x in [r, p])
            assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} <= {
                "name",
                "law",
                "lead",
                "soften",
            }
        item = dict(
            law=chunk[0]["law"],
            side=chunk[0]["side_N"],
            passed=sum(r["overall"] for r in chunk),
            task=sum(r["verified"] for r in chunk),
            clipped=sum(r["clipped"] for r in chunk),
        )
        for key in ["cmd_pct", "resp_pct", "gap", "min_vertical_N"]:
            item["min_" + key] = min(r.get(key, -1) for r in chunk)
        for key in [
            "switches",
            "joint_ratio",
            "tilt_deg",
            "slip_mm",
            "xy_mm",
            "peak_transfer_N",
            "max_moment_change_Nm",
            "past_limit_ms",
        ]:
            item["max_" + key] = max(r[key] for r in chunk if r[key] is not None)
        for key in ["post_rms_mm", "load_peak_mm", "switches", "active_ms"]:
            item["mean_" + key] = np.mean([r[key] for r in chunk if key in r])
        result.append(item)
    write("groups13", result)


def main():
    tags = ["cusp", "relay", "filtered", "plain", "limits13", "angles13"]
    rows, mat = score(tags)
    assert len(rows) == 84
    craft = []
    for row in rows:
        n = row["case"]
        row.update(metrics(n))
        row.update(stats(n, craft))
        row.update(monitor(n))
        row.update(slip_alert(n))
    scan([r["case"] for r in rows], "eyes13")
    bad = set(get("eyes13")["bad_cases"])
    for row in rows:
        row["eye_screen"] = row["case"] not in bad
        row["overall"] = bool(
            row["strict_pass"]
            and row["eye_screen"]
            and row.get("gap", -1) > 0
            and not row["clipped"]
        )
    keys = dict.fromkeys(k for row in rows for k in row)
    write("scorecard13", [keys | row for row in rows])
    write("rotors13", mat)
    write("roles13", craft)
    summarize(rows)


if __name__ == "__main__":
    main()
