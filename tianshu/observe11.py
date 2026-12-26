from tianshu.audit8 import D, get, np


def metrics(n):
    z = get(n)
    if z["status"] == "vision_reject":
        return dict(case=n, status=z["status"])
    w = np.load(D / (n + "_wave.npy"))
    t = w[:, 0]
    dt = t[1] - t[0]
    assert np.max(abs(np.diff(t) - dt)) < 1e-9
    s = dict(z["events"]).get("move", 4.2) + 4.4
    i = round(s / dt)
    index = np.arange(len(t))
    on = (index >= i - round(4 / dt)) & (index < i)
    after = (index >= i) & (index < i + round(4 / dt))
    if after.sum() < 1999:
        return dict(case=n, status=z["status"])
    x = w[:, 1]
    u = w[:, 3:9]
    du = u - np.roll(u, -1, axis=1)
    pair = w[:, 15:21]
    extra = w[:, 9:15]
    loss = -(pair * u).sum(1)
    assert abs(pair.sum(1)).max() < 1e-9
    if z["spec"].get("delay", 0) == 0 and z["spec"].get("period", 1) == 1:
        assert loss.min() >= -1e-10

    def rms(x):
        return np.sqrt(np.mean(x * x)) * 1000

    # All metrics after disturbance use a fixed 4 s horizon, not controller-dependent stage endpoints.
    return dict(
        case=n,
        status=z["status"],
        cmd_pct=100 * (1 - z["cmd_N"] / 23.444),
        resp_pct=100 * (1 - z["rotor_eq_N"] / 23.444),
        task=z["task_ok"],
        gap=z["gap_mm_min"],
        clash=z["collision_N"],
        drift=z["slip_mm"],
        load_peak_mm=max(abs(x[on])) * 1000,
        post_rms_mm=rms(x[after]),
        recoil_mm=max(-np.sign(z["spec"]["side"]) * x[after]) * 1000,
        dv_rms_mm_s=rms(du[after]),
        v_rms_mm_s=rms(w[after, 2]),
        negative_ms=(loss < -1e-10).sum() * dt * 1000,
        edge_work_mJ=loss.sum() * dt * 1000,
        local_work_mJ=-np.sum(extra * u) * dt * 1000,
        line_damping_mJ=40 * np.sum(w[after, 27:33] ** 2) * dt * 1000,
        line_min_N=w[:, 21:27].min(),
    )
