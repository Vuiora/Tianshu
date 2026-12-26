import unittest

import numpy as np

from tianshu.roles import Exchange


class Checks(unittest.TestCase):
    def controller(self, **overrides):
        return Exchange(dict(cap=23.444, roles="auto", guard=0.09) | overrides, 0.002)

    def test_relabel(self):
        a, b = self.controller(), self.controller()
        rng = np.random.default_rng(511)
        perm = rng.permutation(6)
        for i in range(200):
            fields = [
                rng.uniform(lo, hi, 6) for lo, hi in [(2, 9), (16, 21.2), (17, 22)]
            ]
            v = a.step(0.002 * i, *fields)
            w = b.step(0.002 * i, *(x[perm] for x in fields))
            np.testing.assert_allclose(w, v[perm], atol=1.0e-12)
            np.testing.assert_array_equal(b.alarm, a.alarm[perm])
            self.assertLess(abs(v.sum()), 1.0e-12)

    def test_shortage_and_clear(self):
        a = self.controller()
        unit = np.ones(6)

        def send(i, q):
            return a.step(0.002 * i, unit * 8, unit * 20, unit * q)

        self.assertTrue(np.all(send(0, 21.3) == 0))
        self.assertTrue(a.alarm.all())
        self.assertLess(sum(a.log[-1][19:25]), sum(a.log[-1][25:31]))
        for i in range(1, 40):
            send(i, 19)
        self.assertTrue(a.alarm.all())
        send(40, 19)
        self.assertFalse(a.alarm.any())

    def test_delayed(self):
        a = self.controller(network_ms=10)
        for i in range(6):
            v = a.step(
                0.002 * i,
                np.ones(6) * 7,
                np.ones(6) * 19,
                np.array([21.3, 19, 19, 19, 19, 19]),
            )
            self.assertEqual(bool(v[0] < 0), i == 5)

    def test_load_preference(self):
        a = self.controller()
        v = a.step(
            0,
            np.array([7, 5, 9, 6, 6, 6]),
            np.array([21, 19, 19, 20, 19, 19]),
            np.array([21.4, 19, 19, 19, 19, 19]),
        )
        self.assertTrue(v[1] > v[2] and v[3] < v[4] and v[0] < 0)


if __name__ == "__main__":
    unittest.main()
