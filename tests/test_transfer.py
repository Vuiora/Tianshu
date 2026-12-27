import unittest

from tianshu.transfer import BASE_MOMENT, CORNER, SYNC, Coupler, corner_masses


class TransferTests(unittest.TestCase):
    def test_retrim_keeps_existing_300g_positive(self):
        minus, plus = corner_masses(0.20)
        self.assertGreater(minus, 0)
        self.assertGreater(plus, 0)
        self.assertAlmostEqual(2 * (plus + minus), 0.300, places=12)
        self.assertAlmostEqual(
            2 * (plus - minus) * CORNER, BASE_MOMENT + 0.20, places=12
        )

    def test_retrim_rejects_mass_moment_outside_package(self):
        with self.assertRaises(ValueError):
            corner_masses(0.81)

    def test_finite_coupler(self):
        link = Coupler(**SYNC)
        self.assertEqual(link.force(0.00004, 0.03), 0.0)
        self.assertEqual(link.force(0.003, 0.0), 4.0)
        self.assertEqual(link.force(-0.003, 0.0), -4.0)
        self.assertAlmostEqual(link.force(0.00018, 0.01), 0.45)
