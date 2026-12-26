"""Mechanical, sensing, thermal-proxy and motor checks on retained U10 logs."""

from tianshu.audit8 import D, get, np
from tianshu.audit9 import examine


def score(tags):
    rows = []
    matrix = []
    for tag in tags:
        tests = get(tag + "_results")
        assert get(tag + "_inputs") == [r["spec"] for r in tests]
        for r in tests:
            n = r["name"]
            s = r["spec"]
            assert get(n) == r
            z = examine(r, matrix)
            z.update(
                body_g=round(1466 - s["per"] * 1000),
                interface_g=68.6181818,
                side_N=s["side"],
                side_time=r.get("side_duration"),
                move_clear_mm=r.get("gap_mm_min"),
                clash_N=r.get("collision_N"),
                bend_xy_mm=r.get("flex_xy"),
                residual_mm=r.get("residual_xy"),
                stage_residual_mm=None,
                peak_response_case=None,
                tip_est_mm=None,
            )
            if "kg" in r:
                log = np.load(D / (n + "_flex.npz"))["deflog"]
                fr = np.load(D / (n + "_frame.npz"))
                if len(log) != len(fr["t"]):
                    log = log[: len(fr["t"])]
                assert np.allclose(log[:, 0], fr["t"])
                tip = log[:, 7:10] + np.cross(log[:, 10:13], fr["tip"])
                assert abs(log[:, 13:16] - tip).max() < 1e-9
                err = np.linalg.norm(log[:, 16:18], axis=1) * 1000
                assert abs(err.max() - r["residual_xy"]) < 1e-8
                during = np.isin(fr["stage"], ["seat", "engage", "release"])
                if during.any():
                    z["stage_residual_mm"] = err[during].max()
                if r["status"] == "finished":
                    assert abs(r["side_duration"] - 4.0) <= 2.1 * s["dt"]
                z["peak_response_case"] = r["peak_time"]
                z["tip_est_mm"] = np.linalg.norm(tip[:, :2], axis=1).max() * 1000
            rows.append(z)
        print(tag, sum(x["strict_pass"] for x in rows[-len(tests) :]), "/", len(tests))
    assert len(set(x["case"] for x in rows)) == len(rows)
    return rows, matrix
