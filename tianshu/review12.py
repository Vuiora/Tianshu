"""Independent checks of the full simulated flight, including changes ahead of the mixer."""

from tianshu.audit8 import D, get, np, write
from tianshu.audit9 import B
from tianshu.eyes import scan
from tianshu.observe11 import metrics
from tianshu.score10 import score


def log(n):
    return np.load(D / (n + "_roles.npy"))


def stats(n, craft):
    sim = get(n)
    s = sim["spec"]
    a = log(n)
    t = a[:, 0]
    e = a[:, 1:7]
    flag = a[:, 13:19].astype(bool)
    offer = a[:, 19:25]
    req = a[:, 25:31]
    x = a[:, 31:37]
    act = a[:, 37:43]
    h = 0.002
    assert np.max(abs(np.diff(t) - h)) < 1e-9
    m = np.load(D / (n + "_motors.npz"))
    before = m["ref"]
    after = m["adj"]
    assert np.allclose(
        act[1:],
        m["act"][int(m["ctrl"]) - 1 :: int(m["ctrl"])][: len(t) - 1].max(2) * 4,
        atol=1.0e-10,
        rtol=0,
    )
    physical = e
    if s.get("law"):
        macro = np.load(D / (n + "_mac.npy"))
        assert np.array_equal(macro[:, 6:12], e)
        physical = macro[:, 12:18]
    assert abs((after.max(2) * 4 - physical) - x).max() < 1e-9
    assert abs(m["raw"] - before - x[:, :, None] / 4).max() < 1e-10
    residual = (after - before).sum(2) @ B.T
    assert (
        abs(residual - x @ B.T).max() < 1e-9
        and np.ptp(after - before, axis=2).max() < 1e-9
    )
    assert abs(residual[:, 0]).max() < 1e-9
    assert abs(x.sum(1)).max() < 1e-9
    if s["roles"] == "auto" and not s.get("network_ms"):
        assert (x - offer).max() < 1.0e-10 and (-x - req).max() < 1.0e-10
        assert (
            abs(np.maximum(x, 0).sum(1) - np.minimum(req.sum(1), offer.sum(1))).max()
            < 1e-10
        )
    if s["roles"] == "off":
        assert not x.any()
    f = np.load(D / (n + "_wave.npy"))[:, 21:27]
    for i in range(6):
        move = x[:, i]
        craft.append(
            dict(
                case=n,
                unit=i + 1,
                carry_ms=2 * int((move > 0.001).sum()),
                relief_ms=2 * int((move < -0.001).sum()),
                accept_Ns=h * move.clip(0).sum(),
                shed_Ns=h * (-move).clip(0).sum(),
                take_peak_N=move.max(),
                shed_peak_N=-move.min(),
                force_N=f[:, i].max(),
                alarm_ms=2 * int(flag[:, i].sum()),
            )
        )
    tr = x.clip(0).sum(1)
    k = tr.argmax()
    # Score the alert as a warning for approaching the guard (no credit for late detections).
    warn = flag.any(1)
    starts = np.flatnonzero(np.diff(np.r_[0, warn.astype(int), 0]) == 1)
    stops = np.flatnonzero(np.diff(np.r_[0, warn.astype(int), 0]) == -1)
    hit = e.max(1) >= s["cap"] * 0.9 - s["guard"]
    leads = []
    for b, end in zip(starts, stops):
        local = np.flatnonzero(hit[b:end])
        if len(local):
            leads.append(int(local[0]) * 2)
    high = np.flatnonzero(e.max(1) > s["cap"] * 0.9)
    early = None
    if len(high):
        early = 2 * int(high[0] - max(i for i in starts if i <= high[0]))
    return dict(
        mode=s["roles"],
        peak_transfer_N=tr[k],
        transfer_Ns=h * tr.sum(),
        at_s=t[k],
        peak_acceptor=int(x[k].argmax() + 1) if tr[k] > 0 else None,
        occupied_ms=2 * int((tr > 0.001).sum()),
        alarm_count=len(starts),
        unconfirmed=len(starts) - len(leads),
        first_lead_ms=leads[0] if leads else None,
        first_limit_lead_ms=early,
        max_moment_change_Nm=np.linalg.norm(residual[:, 1:], axis=1).max(),
        residual_N=abs(residual[:, 0]).max(),
        shortage_N=(req.sum(1) - offer.sum(1)).clip(0).max(),
        tilt_deg=sim["tilt_deg"],
        cable_deg=sim["line_deg"],
        min_vertical_N=sim["min_z"],
        past_limit_ms=2 * int((after.max((1, 2)) * 4 > s["cap"] * 0.9).sum()),
    )


def grouped(rows):
    groups = []
    for i in range(0, 48, 8):
        part = rows[i : i + 8]
        keys = "cmd_pct resp_pct gap min_vertical_N".split()
        more = "peak_transfer_N max_moment_change_Nm tilt_deg joint_ratio xy_mm drift max_cmd_rotor_N shortage_N residual_N".split()
        m = dict(
            mode=part[0]["mode"],
            side=part[0]["side_N"],
            passed=sum(bool(a["overall"]) for a in part),
            completed=sum(bool(a["verified"]) for a in part),
            mean_rms=np.mean([a["post_rms_mm"] for a in part]),
            mean_displacement=np.mean([a["load_peak_mm"] for a in part]),
        )
        for k in keys:
            m["min_" + k] = min(a[k] for a in part)
        for k in more:
            m["max_" + k] = max(a[k] for a in part)
        groups.append(m)
        for a, b in zip(part, rows[i % 16 : i % 16 + 8]):
            sa, sb = get(a["case"])["spec"], get(b["case"])["spec"]
            assert {k for k in sa.keys() | sb.keys() if sa.get(k) != sb.get(k)} <= {
                "roles",
                "name",
            }
            assert abs(a["kg"] - 28.763821) < 1.0e-6
    write("groups12", groups)


def interactions():
    # Compare command histories, not a sum of per-case maxima.
    out = []
    for suffix in ["P0", "N0"]:
        for var in ["rotors_N", "platform_mm"]:

            def signal(n, var=var, suffix=suffix):
                if var == "rotors_N":
                    return np.load(D / (n + suffix + "_motors.npz"))["adj"][2300:6300]
                return np.load(D / (n + suffix + "_wave.npy"))[2300:6300, 1] * 1000

            z = signal("off")
            a = signal("auto")
            single = np.stack([signal(f"s{j}auto") for j in range(6)])
            pred = z + (single - z).sum(0)

            def rms(x):
                return np.sqrt(np.mean(x * x))

            out.append(
                dict(
                    case=suffix,
                    signal=var,
                    baseline_rms=rms(z),
                    joint_change_rms=rms(a - z),
                    interaction_rms=rms(a - pred),
                    nonadd_pct=100 * rms(a - pred) / max(1e-12, rms(a - z)),
                    solo_best_peak=min(np.max(abs(v)) for v in single),
                    off_peak=np.max(abs(z)),
                    auto_peak=np.max(abs(a)),
                    linear_peak=np.max(abs(pred)),
                )
            )
    write("interactions", out)


def main():
    rows, mat = score(["auto", "off", "fixed", "solo", "stress", "angles"])
    assert len(rows) == 80
    craft = []
    for row in rows:
        n = row["case"]
        cfg = get(n)["spec"]
        row["azimuth_deg"] = cfg.get("azimuth", 0 if cfg["side"] > 0 else 180)
        row.update(metrics(n))
        row.update(stats(n, craft))
    scan([r["case"] for r in rows], "eyes12")
    bad = set(get("eyes12")["bad_cases"])
    for row in rows:
        row["eye_screen"] = row["case"] not in bad
        row["overall"] = bool(
            row["strict_pass"] and row["eye_screen"] and row.get("gap", -1) > 0
        )
    keys = dict.fromkeys(k for row in rows for k in row)
    write("scorecard", [keys | row for row in rows])
    write("rotors", mat)
    write("roles12", craft)
    grouped(rows)
    interactions()


if __name__ == "__main__":
    main()
