"""All attachments in this file are temporary synthetic test fixtures."""

import csv
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tianshu.evidence import FIELDS, SPEC, G, measured_balance, read_sheet, template
from tianshu.paths import INPUTS
from tianshu.readiness import evaluate


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "review.csv"
        (self.root / "data").mkdir()
        (self.root / "data" / "test.txt").write_text(
            "Synthetic example only", encoding="utf8"
        )

    def row(self, category="aircraft_mass", item="F450-01", **extra):
        unit, desc = SPEC[category, item]
        row = dict(
            category=category,
            item=item,
            unit=unit,
            说明=desc,
            value="1150",
            uncertainty="2",
            instrument="example meter",
            date="2024-08-18",
            record="data/test.txt",
            operator="one",
            reviewer="two",
            reviewed="yes",
        )
        if category.startswith("hot"):
            row.update(
                start_V="12.1",
                hot_V="11.8",
                current_A="6",
                temp_C="55",
                duration_s="35",
                value="6.05",
                uncertainty=".05",
            )
        if unit == "pass":
            row.update(value="1", uncertainty="")
        return row | extra

    def save(self, *data):
        with self.path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(data)
        return read_sheet(self.path)

    def test_blank_template_is_current_and_has_63_slots(self):
        stream = io.StringIO()
        template(stream)
        expected = list(csv.reader(io.StringIO(stream.getvalue())))
        with (INPUTS / "physical_evidence.template.csv").open(
            encoding="utf-8-sig", newline=""
        ) as src:
            self.assertEqual(list(csv.reader(src)), expected)
        self.assertEqual(len(SPEC), 63)
        self.assertEqual(len(expected), 64)

    def test_no_extrapolation(self):
        sheet = self.save(*(self.row(item=f"F450-0{i}") for i in (1, 2, 3)))
        self.assertEqual(sheet.errors, [])
        self.assertEqual(len(sheet.entries), 3)
        self.assertEqual(sheet.group("aircraft_mass")["F450-01"], 1152)
        self.assertIsNone(measured_balance(sheet))
        result = evaluate(evidence=self.path)
        self.assertEqual(result.status, "BLOCKED")
        checks = {x.key: x for x in result.checks}
        self.assertIn("3/6", checks["measured_mass"].value)
        self.assertFalse(checks["measured_balance"].passed)

    def test_invalid_headers_repeated_unit_and_nonfinite_never_pass(self):
        self.path.write_bytes(b"")
        self.assertTrue(read_sheet(self.path).errors)
        self.assertTrue(self.save().errors)
        for rows in [
            (self.row(), self.row()),
            (self.row(unit="kg"),),
            (self.row(item="F450-01") | {"item": "F450-21"},),
            (self.row(value="nan"),),
            (self.row(uncertainty="inf"),),
            (self.row(value="1e308", uncertainty="9e307"),),
            (self.row(uncertainty="0"),),
            (self.row(reviewer="ONE"),),
            (self.row(date="2999-01-01"),),
            (self.row(reviewed="no"),),
        ]:
            with self.subTest(rows=rows):
                sheet = self.save(*rows)
                self.assertTrue(sheet.errors)
                self.assertFalse(sheet.entries)

    def test_attachments_local_independent_and_nonempty(self):
        (self.root / "data" / "empty").write_bytes(b"")
        for filename in [
            "review.csv",
            "./review.csv",
            "data/../review.csv",
            "data/empty",
            "no-such-record",
            "../other.txt",
            str(self.root / "data" / "test.txt"),
            "/test",
            "D:/test",
            "https://example.invalid/",
        ]:
            with self.subTest(filename=filename):
                self.assertTrue(self.save(self.row(record=filename)).errors)
        # Model file identity without requiring NTFS hardlink privileges.
        with patch.object(Path, "samefile", return_value=True):
            self.assertTrue(self.save(self.row()).errors)

    def test_force_readings_and_review_rows_are_not_interchangeable(self):
        for extra in [
            dict(hot_V=12),
            dict(hot_V="nan"),
            dict(current_A=-1),
            dict(duration_s=0),
        ]:
            self.assertTrue(self.save(self.row("hot_collective", **extra)).errors)
        self.assertTrue(
            self.save(self.row("structure_bench", "frame", value="0")).errors
        )
        self.assertTrue(
            self.save(self.row("flight_safety", "power", uncertainty=".01")).errors
        )

    def test_measurement_bounds_and_no_double_subtraction(self):
        rows = []
        for category, item in SPEC:
            extra = {
                "balloon_mass": dict(value="12000"),
                "balloon_net_lift": dict(value="45", uncertainty="1"),
                "platform_mass": dict(value="9000"),
                "interface_mass": dict(value="68"),
                "hot_collective": dict(value="24.55"),
            }.get(category, {})
            if category == "hot_collective" and item == "F450-01":
                extra = dict(value="23.55")
            rows.append(self.row(category, item, **extra))
        sheet = self.save(*rows)
        self.assertFalse(sheet.errors)
        self.assertEqual(len(sheet.entries), 63)
        gross, need, left = measured_balance(sheet)
        outside = (9002 + 6 * (1152 + 70)) / 1000
        self.assertAlmostEqual(gross, 12.002 + outside)
        self.assertAlmostEqual(need, outside * G - 44)
        self.assertAlmostEqual(left, 0.9 * (23.5 + 5 * 24) - need)
        self.assertTrue(math.isfinite(left))
        # Even a fully filled test table cannot suppress model failures.
        self.assertEqual(evaluate(evidence=self.path).status, "BLOCKED")
        rows[0]["reviewed"] = "no"
        self.assertIsNone(measured_balance(self.save(*rows)))

    def test_incomplete_model_fails_closed(self):
        result = evaluate(root=self.root)
        self.assertFalse(result.static_screen)
        self.assertEqual(result.status, "BLOCKED")
        self.assertFalse(next(x.passed for x in result.checks if x.key == "archive"))
