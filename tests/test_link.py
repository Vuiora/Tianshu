import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tianshu.link import capture_report, load_profiles
from tianshu.paths import INPUTS
from tianshu.ws63 import check_capture, collect


class LinkProfileTests(unittest.TestCase):
    def test_ws63_profile_meets_recorded_budget(self):
        profile = load_profiles()["ws63_wifi"]
        self.assertTrue(profile.meets_rtt_budget(15))
        self.assertEqual(profile.loss_rate, 0.0)
        self.assertFalse(profile.safe_for_flight_control())

    def test_bad_profile_cannot_enable_control_or_pass(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for key, value in (
                ("flight_controller_bridge", "False"),
                ("matched", 299),
                ("p95_rtt_ms", -1),
                ("max_rtt_ms", float("inf")),
            ):
                doc = json.loads(
                    (INPUTS / "link_profiles.json").read_text(encoding="utf-8")
                )
                doc["profiles"]["ws63_wifi"][key] = value
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_profiles(path)


def fixture():
    sta = ["private boot text", "WF_STA_READY 0", "WF_PROBE 10000"]
    ap = ["WF_AP_READY", "WF_ACK 0 -93 64", "WF_NEUTRAL 0 0"]
    for n in range(1, 301):
        if n % 100 == 1:
            sta.append(f"WF_DURATION {n // 100} 3000000")
        sta.append(f"WF_RTT {n} {21000 if n > 290 else 4000}")
        ap.append(f"WF_ACK {n} {(37 * n + 7) % 201 - 100} 64")
        if n % 100 == 0:
            ap.append(f"WF_NEUTRAL {n} 0")
    sta.append("WF_DONE")
    return tuple(("\r\n".join(rows) + "\r\n").encode() for rows in (sta, ap))


class CaptureTests(unittest.TestCase):
    def test_fragmented_usb_to_summary(self):
        class Console(io.BytesIO):
            def read(self, size):
                return super().read(77)

        sta, ap = fixture()
        with patch("tianshu.ws63.time.sleep"):
            traces = collect({"COM7": Console(sta), "COM15": Console(ap)})
        self.assertNotIn(b"private", traces["COM7"])
        with TemporaryDirectory() as tmp:
            for port, data in traces.items():
                (Path(tmp) / f"{port}.log").write_bytes(data)
            report = capture_report(Path(tmp), with_replay=True)
        self.assertEqual(report["each_round_pass"], [True, True, False])
        self.assertTrue(report["pooled_pass"])
        self.assertTrue(report["offline_exchange"]["final_neutral"])
        self.assertEqual(report["offline_exchange"]["applied_event_count"], 300)
        self.assertEqual(report["neutral_after"], [100, 200, 300])

    def test_reject_incomplete_or_inconsistent_runs(self):
        sta, ap = fixture()
        for client, server in (
            (sta.replace(b"WF_DONE", b""), ap),
            (sta.replace(b"WF_RTT 10 ", b"WF_RTT 11 "), ap),
            (sta.replace(b"WF_RTT 1 4000", b"WF_RTT 1 0"), ap),
            (sta, ap.replace(b"WF_ACK 1 -56 64", b"WF_ACK 1 -56 24")),
            (sta, ap.replace(b"WF_ACK 1 -56 64", b"WF_ACK 1 0 64")),
            (sta, ap.replace(b"WF_NEUTRAL 300 0", b"WF_NEUTRAL 300 1")),
            (sta, ap + ap),
        ):
            with self.assertRaises(ValueError):
                check_capture(client, server)

    def test_timeout_does_not_use_stored_run(self):
        with self.assertRaises(TimeoutError):
            collect({}, timeout_s=0)


if __name__ == "__main__":
    unittest.main()
