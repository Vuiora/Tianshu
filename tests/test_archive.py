"""Checks that run without high-frequency physics traces."""

import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from tianshu import audit8, eyes
from tianshu.paths import INPUTS, RESULTS
from tianshu.runner import case_index
from tianshu.verify import read, table, verify_suite


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.mass = sum(float(r["total_g"]) for r in table(INPUTS / "mass.csv")) / 1000

    def test_archive_and_failure_groups(self):
        self.assertEqual(len(case_index()), 164)
        u12 = verify_suite(12, RESULTS / "u12", self.mass)
        u13 = verify_suite(13, RESULTS / "u13", self.mass)
        self.assertEqual(u12["off"], (8, 16))
        self.assertEqual(u13["cusp"], (16, 16))
        self.assertEqual(u13["plain"], (8, 16))
        self.assertEqual(u13["angles13"], (0, 10))

    def test_changed_rotor_peak_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "u13"
            shutil.copytree(RESULTS / "u13", copy)
            path = copy / "cusp_results.json"
            records = read(path)
            records[0]["cmd_N"] -= 0.01
            path.write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cuspautoP0 cmd_N"):
                verify_suite(13, copy, self.mass)

    def test_arm_is_self_contained(self):
        root = ElementTree.parse(INPUTS / "arm.xml").getroot()
        self.assertEqual(len(root.findall(".//joint")), 6)
        for element in root.iter():
            self.assertIn(element.tag, {"assembly", "geom", "joint", "body", "site"})
            self.assertFalse({"file", "mesh"} & element.attrib.keys())

    def test_slack_cannot_pass_eye_screen(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            bearing = np.zeros((2, 6, 6))
            bearing[:, :, 5] = -9.80665
            np.savez(directory / "slack_flex.npz", bearing=bearing)
            with (
                patch.object(audit8, "D", directory),
                patch.object(eyes, "D", directory),
            ):
                with redirect_stdout(StringIO()):
                    eyes.scan(["slack"])
            report = read(directory / "eyes.json")
            self.assertEqual(report["slack_samples"], {"slack": 12})
            self.assertEqual(report["bad_cases"], ["slack"])
            self.assertEqual(report["combinations"], 0)

    def test_archived_warning_is_not_an_intervention(self):
        rows = table(RESULTS / "u13" / "scorecard13.csv")
        angled = [r for r in rows if r["case"].startswith("y")]
        self.assertEqual(len(angled), 10)
        for row in angled:
            self.assertEqual(row["slip_warning"], "True")
            self.assertGreater(int(row["warning_ms"]), 0)
            self.assertEqual(row["overall"], "False")
