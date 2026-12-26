import unittest

import numpy as np

from tianshu.synergy import Cusp


class Tests(unittest.TestCase):
    def run_law(self, law, perm):
        controller = Cusp(
            dict(
                law=law, lead=0.75, network_ms=30, guard=0.09, roles="auto", cap=23.444
            ),
            0.002,
        )
        e = np.array([16.0, 21.1, 21.06, 20.7, 20.8, 20.85])
        load = np.arange(3.0, 9.0)
        x = []
        for k in range(220):
            v = e if 40 <= k < 140 else np.full(6, 19.0)
            x.append(controller.step(k * 0.002, load[perm], (v - 0.1)[perm], v[perm]))
        return np.array(controller.mac), np.array(x)

    def test_laws(self):
        p = [5, 2, 0, 4, 1, 3]
        for law in ["cusp", "filtered", "relay"]:
            a, b = self.run_law(law, list(range(6)))
            c, d = self.run_law(law, p)
            np.testing.assert_allclose(a[:, :6], c[:, :6], atol=1.0e-12)
            np.testing.assert_allclose(b[:, p], d, atol=1.0e-12)
            self.assertLess(abs(b.sum(1)).max(), 1e-10)
            self.assertLess(a[39, 1], 0)
            self.assertGreater(a[100, 1], 0)
            self.assertLess(a[-1, 1], 0)
            self.assertFalse(b[:55].any())
            self.assertGreater(b[100, 0], 0)

    def test_shadow(self):
        from tianshu.paths import RUNS
        from tianshu.review13 import get, slip_alert

        if not (RUNS / "scorecard13.csv").exists():
            self.skipTest(
                "Requires the traces from python -m tianshu reproduce --version 13"
            )
        for tag in ["cusp", "angles13"]:
            for cfg in get(tag + "_inputs"):
                r = slip_alert(cfg["name"])
                self.assertEqual(r["slip_warning"], r["slip_fail"])
                if r["slip_fail"]:
                    self.assertGreater(r["warning_ms"], 0)


if __name__ == "__main__":
    unittest.main()
