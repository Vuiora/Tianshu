import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    from tianshu.liftoff import Trial, run
    from tianshu.sortie import audit


@unittest.skipUnless(
    importlib.util.find_spec("mujoco"), "MuJoCo is an optional simulation dependency"
)
class LiftoffTests(unittest.TestCase):
    def test_nominal_liftoff_landing_releases_fixture(self):
        result = run(Trial("nominal"))
        self.assertEqual(result["stop"], "complete")
        self.assertGreater(result["release_at"], 0)
        self.assertLess(abs(result["trace"][:, 1:3]).max(), 0.01)
        self.assertTrue(audit(Trial("nominal"), result)["cycle_ok"])
        # A simulated end time alone must never count as a safe landing.
        result["supports"][-1, 9] = 0.0
        self.assertFalse(audit(Trial("nominal"), result)["docked"])
        result["act"][0, 3, 1] += 0.05
        with self.assertRaises(ValueError):
            audit(Trial("nominal"), result)

    def test_permanent_aircraft_loss_is_not_claimed_safe(self):
        result = run(Trial("loss", fail=1))
        self.assertEqual(result["stop"], "state_limit")
        self.assertFalse(audit(Trial("loss", fail=1), result)["cycle_ok"])
