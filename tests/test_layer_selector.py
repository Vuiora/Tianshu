import unittest
from fractions import Fraction

from tianshu.layer_selector import Field, Layer, max_service_factor, select


def field():
    names = ("A", "B", "C")
    demand = dict(A=18, B=12, C=24)
    layers = tuple(Layer(n, demand[n], 12, (1,), 36, 4, 4, True) for n in names)
    links = {(a, b): (demand[a], 4) for a in names for b in names if a != b}
    return Field(layers, 4, (3,), 30, links)


class LayerSelectorTests(unittest.TestCase):
    def test_certificate_and_margin(self):
        f = field()
        schedule = select(f, Fraction(11, 10))
        self.assertIsNotNone(schedule)
        self.assertEqual(f.audit(schedule, Fraction(11, 10)), "")
        self.assertEqual(max_service_factor(f)[0], Fraction(3, 2))

    def test_unknown_interference_is_not_zero(self):
        f = field()
        links = dict(f.interference)
        del links["C", "A"]
        g = Field(f.layers, f.horizon, f.budget, f.interference_limit, links)
        self.assertIn("unknown_or_expired", g.reject(1, ("A", "C")))
        self.assertIsNone(select(g, Fraction(11, 10)))

    def test_clearance_and_deadline_are_hard(self):
        bad = list(field().layers)
        bad[1] = Layer("B", 12, 12, (1,), 36, 4, 4, clear=False)
        f = field()
        self.assertIsNone(
            select(
                Field(
                    tuple(bad),
                    f.horizon,
                    f.budget,
                    f.interference_limit,
                    f.interference,
                )
            )
        )
        self.assertIsNone(
            select(
                Field(f.layers, f.horizon, (1,), f.interference_limit, f.interference)
            )
        )


if __name__ == "__main__":
    unittest.main()
