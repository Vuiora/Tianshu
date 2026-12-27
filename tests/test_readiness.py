import unittest
from pathlib import Path

from tianshu.evidence import read_sheet
from tianshu.readiness import evaluate


class ReadinessTests(unittest.TestCase):
    def test_current_archive_is_conservatively_blocked(self):
        result = evaluate()
        self.assertEqual(result.status, "BLOCKED")
        self.assertEqual(result.stage, "L2_SIMULATION_ONLY")
        self.assertTrue(
            any(c.key == "off_axis" and not c.passed for c in result.checks)
        )
        self.assertTrue(
            any(c.key == "hardware_thrust" and not c.passed for c in result.checks)
        )

    def test_mass_and_axial_baseline_are_visible(self):
        result = evaluate()
        checks = {c.key: c for c in result.checks}
        self.assertTrue(checks["mass"].passed)
        self.assertTrue(checks["axial"].passed)

    def test_static_screen_separates_three_and_six_aircraft(self):
        result = evaluate()
        by_units = {
            (row["installed"], row["operating"]): row for row in result.static_screen
        }
        self.assertAlmostEqual(by_units[3, 3]["reserved_surplus_N"], -18.96885769)
        self.assertAlmostEqual(by_units[6, 6]["reserved_surplus_N"], 7.80159749)
        self.assertAlmostEqual(by_units[6, 5]["reserved_surplus_N"], -13.29800251)

    def test_blank_evidence_template_cannot_pass(self):
        sheet = read_sheet(Path("inputs/physical_evidence.template.csv"))
        self.assertFalse(sheet.entries)
        self.assertFalse(sheet.errors)


if __name__ == "__main__":
    unittest.main()
