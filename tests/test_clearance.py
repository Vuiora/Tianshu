import unittest

import numpy as np

from tianshu.clearance import segment_box_distance


class ClearanceTests(unittest.TestCase):
    def test_parallel_segment_at_half_unit(self):
        self.assertAlmostEqual(
            segment_box_distance(
                np.array([[-1.0, 1.0, 0.0]]),
                np.array([[1.0, 1.0, 0.0]]),
                np.array([0.5, 0.5, 0.5]),
            )[0],
            0.5,
        )

    def test_segment_through_box_is_contact(self):
        self.assertAlmostEqual(
            segment_box_distance(
                np.array([[-1.0, 0.0, 0.0]]),
                np.array([[1.0, 0.0, 0.0]]),
                np.array([0.5, 0.5, 0.5]),
            )[0],
            0.0,
        )

    def test_tangent_corner_and_endpoints(self):
        a = np.array([[-1, 0.5, 0.5], [0.6, 0.6, 0.6], [0, 0, -1.4], [0.5, 0.5, 0.5]])
        b = np.array([[1, 0.5, 0.5], [0.6, 0.6, 0.6], [0, 0, -0.7], [0.6, 0.6, 0.6]])
        expected = [0, 0.1 * np.sqrt(3), 0.2, 0]
        for p, q in [(a, b), (b, a)]:
            got = segment_box_distance(p, q, [0.5, 0.5, 0.5])
            np.testing.assert_allclose(got, expected, atol=1.0e-8)

    def test_invalid_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            segment_box_distance(np.zeros((1, 2)), np.zeros((1, 2)), np.ones(3))
