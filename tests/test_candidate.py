import csv
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tianshu.candidate import digest, verify_candidate
from tianshu.evidence import Sheet
from tianshu.load_bounds import minimum_peak
from tianshu.paths import INPUTS, RESULTS
from tianshu.readiness import balance, mass_budget, mass_ledger
from tianshu.transfer import corner_masses
from tianshu.verify import read, table


class CandidateTests(unittest.TestCase):
    def test_snapshot_includes_outliers_and_flight_failures(self):
        values = verify_candidate()
        self.assertEqual(values["fixed"], (50, 60))
        self.assertEqual(values["light"], (60, 60))
        self.assertEqual(values["stress"], (24, 48))
        self.assertEqual(values["light_stress"], (48, 48))
        self.assertEqual(values["csevere"], (0, 12))
        self.assertEqual(values["cpaired"], (12, 12))
        self.assertEqual(values["cyclesltall"], (29, 49))
        self.assertEqual(values["cycleswltall"], (41, 49))
        self.assertEqual(values["loss"], (0, 6))
        self.assertEqual(values["weaker"], (0, 1))
        self.assertEqual(values["unsettled"], (0, 1))

    def test_same_names_but_changed_protocol_is_detected(self):
        for tag, field, wrong in (
            ("cpaired", "lift_loss_N", 0),
            ("cycleswltall", "slot_mm", 90),
        ):
            with self.subTest(group=tag), tempfile.TemporaryDirectory() as name:
                folder = Path(name) / "check"
                shutil.copytree(RESULTS / "u14", folder)
                path = folder / "settings.json"
                specs = read(path)
                specs[tag][0][field] = wrong
                path.write_text(json.dumps(specs), encoding="utf8")
                manifest = folder / "sha256.json"
                manifest.write_text(
                    json.dumps(read(manifest) | {path.name: digest(path)}),
                    encoding="utf8",
                )
                with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                    verify_candidate(folder)

    def test_load_bounds_are_checked_even_if_total_force_is_unchanged(self):
        from tianshu.candidate import _bounds

        data = table(RESULTS / "u14" / "u14_load_bounds.csv")
        row = data[0]
        row["line_1_N"] = str(float(row["line_1_N"]) + 1.0)
        row["line_2_N"] = str(float(row["line_2_N"]) - 1.0)
        with self.assertRaisesRegex(ValueError, "roll"):
            _bounds(data, 28.76382098)

    def test_highest_tension_has_independent_lower_bound(self):
        from tianshu.candidate import _bounds

        data = table(RESULTS / "u14" / "u14_load_bounds.csv")
        row = data[0]
        # Opposite pairs have equal midpoints. This perturbation preserves
        # heave and both moments but no longer minimises the peak.
        for i in (1, 2, 4, 5):
            key = f"line_{i}_N"
            row[key] = str(float(row[key]) + (1 if i in (1, 4) else -1))
        with self.assertRaisesRegex(ValueError, "peak certificate"):
            _bounds(data, 28.76382098)

    def test_modified_csv_fails_even_after_refreshing_checksum(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "check"
            shutil.copytree(RESULTS / "u14", folder)
            path = folder / "cycleswltall.csv"
            items = table(path)
            items[0]["rope_gap_mm"] = "-0.001"
            with path.open("w", encoding="utf-8", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=list(items[0]))
                w.writeheader()
                w.writerows(items)
            with self.assertRaisesRegex(ValueError, "Changed U14 file"):
                verify_candidate(folder)
            manifest = folder / "sha256.json"
            data = read(manifest)
            data[path.name] = digest(path)
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "contact audit"):
                verify_candidate(folder)

    def test_static_gross_and_remaining_budget_are_separate(self):
        items = mass_ledger(INPUTS / "mass.csv")
        sheet = Sheet({("aircraft_mass", "F450-01"): 1200}, [], "dummy")
        b = mass_budget(sheet, items)
        self.assertAlmostEqual(b["remaining_g"], 6209.17902, places=4)
        self.assertAlmostEqual(b["unweighed_at_design_margin_g"], 344.17902, places=4)
        self.assertEqual(b["unweighed"], 5)
        fixed = list(balance(items, -0.135))
        self.assertAlmostEqual(fixed[1]["mass_kg"], 28.628821, places=5)
        self.assertLess(fixed[0]["reserved_surplus_N"], 0)
        self.assertLess(fixed[2]["full_surplus_N"], 0)

    def test_minimax_on_symmetric_square_and_no_compression(self):
        square = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        x = minimum_peak(square, [40, 0, 0], 1)
        np.testing.assert_allclose(x, 10.0, atol=1e-8)
        x = minimum_peak(square, [40, 0, 20], 1)
        self.assertAlmostEqual(x.max(), 15)
        with self.assertRaises(ValueError):
            minimum_peak(square, [40, 0, 45])
        with self.assertRaises(ValueError):
            minimum_peak(square, [2, 0, 0], 1)
        with self.assertRaises(ValueError):
            minimum_peak([[0, 0], [1, 1], [2, 2]], [1, 2, 3])

    def test_mass_moment_preserved(self):
        left, right = corner_masses(0.2, 0.15)
        self.assertGreater(right, 0)
        self.assertAlmostEqual((left + right) * 2, 0.15)
        self.assertAlmostEqual((right - left) * 2 * 1.37, -0.195)
        with self.assertRaises(ValueError):
            corner_masses(0.2, 0.14)

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco"), "Needs the physics package"
    )
    def test_mass_change_preserves_required_level_moments(self):
        from tianshu.cradle import make_world
        from tianshu.load_bounds import rows

        m1, d1, _, load1 = make_world()
        m2, d2, _, load2 = make_world(trim_kg=0.15, slot_mm=130)
        self.assertAlmostEqual(m1.body_mass.sum() - m2.body_mass.sum(), 0.15)
        self.assertAlmostEqual(load1 - load2, 0.15 * 9.80665)
        np.testing.assert_allclose(d1.qfrc_bias[3:5], d2.qfrc_bias[3:5], atol=1.0e-8)
        required = [
            r
            for r in rows(0.15)
            if r["floor_N"] == 1 and r["path"] == "external_capture"
        ]
        self.assertEqual(len(required), 6)
        self.assertTrue(
            all(
                r["total_surplus_at_90pct_N"] > 0
                and r["tight_unit_surplus_at_90pct_N"] < 0
                for r in required
            )
        )

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco"), "Needs the physics package"
    )
    def test_same_motion_narrow_and_wide_slot(self):
        from tianshu.clearance import inspect
        from tianshu.cradle import make_world
        from tianshu.liftoff import Trial

        for width, expect in ((90, False), (130, True)):
            _, d, _, _ = make_world(slot_mm=width)
            poses = np.repeat(d.qpos[None, :], 2, axis=0)
            poses[1, 7::7] += 0.045
            poses[1, 9::7] += 0.24
            poses[1, 0] += 0.045
            poses[1, 2] += 0.24
            result = inspect(Trial("fixture", slot_mm=width), poses)
            self.assertEqual(result["rack_ok"], expect)
            self.assertAlmostEqual(
                result["rope_gap_mm"], width * 0.5 - 45 - 8, places=4
            )
