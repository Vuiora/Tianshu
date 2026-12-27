"""The public CNC handoff must be usable without the private CAD tree."""

import tempfile
import unittest
from pathlib import Path

from tools.check_cnc import FILE, prepare, rows, verify


class ShopPackage(unittest.TestCase):
    def test_checked_package_and_blank_local_records(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name).resolve() / "records"
            prepare(work)
            data, bom, checks = verify()
            self.assertEqual((len(data), len(bom), len(checks)), (58, 15, 206))
            for key, value in data.items():
                self.assertEqual((work / "受控副本" / key).read_bytes(), value)
            records = work / "记录"
            self.assertEqual(len(rows((records / "证据索引.csv").read_bytes())), 206)
            status = rows((records / "逐件状态.csv").read_bytes())
            self.assertEqual(len(status), 15)
            self.assertTrue(all(r["状态"] == "HOLD" for r in status))
            sheet = records / "首件检验汇总.csv"
            self.assertEqual(rows(sheet.read_bytes()), checks)
            sheet.write_bytes(b"local inspection")
            with self.assertRaises(FileExistsError):
                prepare(work)
            self.assertEqual(sheet.read_bytes(), b"local inspection")

    def test_modified_archive_never_extracted(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name).resolve()
            archive = folder / FILE.name
            archive.write_bytes(FILE.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare(folder / "work", archive)
            self.assertFalse((folder / "work").exists())
