import json
import unittest

from tianshu.link_replay import replay


class LinkReplayTests(unittest.TestCase):
    def test_tick_after_ack_and_silent_tail(self):
        result = replay((4_001,))
        self.assertEqual(result["first_application_us"], 6_000)
        self.assertEqual(result["applied_control_ticks"], 72)
        self.assertEqual(result["watchdog_expirations"], 1)
        self.assertTrue(result["final_neutral"])
        self.assertGreater(result["transfer_l1_Ns"], 0)
        self.assertLess(result["max_transfer_sum_error_N"], 1e-12)

    def test_timeout_clears_held_allocation(self):
        # First ACK at 4 ms, second request 24 ms, timeout 144 ms.
        result = replay((4_000, 0))
        self.assertEqual(result["applied_control_ticks"], 70)
        self.assertEqual(result["timeout_count"], 1)
        self.assertIsNone(result["p95_rtt_ms"])
        self.assertEqual(result["watchdog_expirations"], 0)
        self.assertTrue(result["final_neutral"])
        self.assertEqual(replay((0, 0))["transfer_l1_Ns"], 0)

    def test_expired_before_next_ack_and_recovery(self):
        result = replay((120_000, 120_000))
        self.assertEqual(result["applied_event_count"], 2)
        self.assertEqual(result["watchdog_expirations"], 2)
        self.assertEqual(result["applied_control_ticks"], 30)

    def test_three_rounds_with_unaligned_ack(self):
        result = replay((4_623,) * 300)
        self.assertEqual(result["applied_event_count"], 300)
        self.assertEqual(result["watchdog_expirations"], 3)
        self.assertIsNone(result["one_way_delay_ms"])
        self.assertFalse(result["flight_control_authorized"])
        json.dumps(result, allow_nan=False)

    def test_invalid_samples(self):
        for invalid in (-1, 120_001, True, 1.2):
            with self.assertRaises(ValueError):
                replay((invalid,))
