"""Unit tests for Vittra's organic (need- & maturation-driven) expert growth policy."""
import unittest
import torch

from minagi.pool import AutoGrow


class _DummyPool:
    def __init__(self, n=32, use_vals=None, born_vals=None, trial=2000):
        self._n = n
        self.use = torch.ones(n, dtype=torch.float32) if use_vals is None else torch.tensor(use_vals, dtype=torch.float32)
        self.born = torch.zeros(n, dtype=torch.float32) if born_vals is None else torch.tensor(born_vals, dtype=torch.float32)
        self.trial = float(trial)
        self.dying_at = 0.75
        self.grow_events = []

    def n_experts(self):
        return self._n

    def saturation(self):
        return {"experts": self._n, "idle": 0}

    def dying(self):
        return torch.zeros(self._n, dtype=torch.float32)

    def add_experts(self, k, seed_from=0, step=0, birth_gate=0.001):
        self._n += k
        self.use = torch.cat([self.use, torch.zeros(k)])
        self.born = torch.cat([self.born, torch.full((k,), float(step))])


class TestOrganicGrow(unittest.TestCase):
    def test_clock_policy_grows_immediately(self):
        pool = _DummyPool(n=32)
        g = AutoGrow(grow_k=1, max_experts=64, policy="clock")
        rec = g.step(1.0, pool, model_step=1000)
        self.assertEqual(rec["grew"], 1)
        self.assertEqual(pool.n_experts(), 33)

    def test_organic_waits_while_veterans_improving(self):
        # High guild pressure, 0 in flight, but loss is steadily falling
        use = [100.0] * 8 + [1.0] * 24
        pool = _DummyPool(n=32, use_vals=use)
        g = AutoGrow(grow_k=1, max_experts=64, policy="organic", plateau_window=4, plateau_eps=0.003, guild_pressure_min=2.0)
        for i, loss in enumerate([1.00, 0.96, 0.92, 0.88]):
            pool.use[:8] += 50.0
            rec = g.step(loss, pool, model_step=5000 + i * 100)
            self.assertEqual(rec["grew"], 0)
            self.assertIn("veterans still absorbing", rec["reason"])

    def test_organic_waits_when_too_many_newborns_in_trial(self):
        use = [100.0] * 8 + [1.0] * 24
        born = [0.0] * 28 + [4900.0] * 4  # 4 newborns still in trial
        pool = _DummyPool(n=32, use_vals=use, born_vals=born, trial=2000)
        g = AutoGrow(grow_k=1, max_experts=64, max_in_flight=4, policy="organic", plateau_window=2)
        g.step(0.80, pool, model_step=5000)
        rec = g.step(0.80, pool, model_step=5100)
        self.assertEqual(rec["grew"], 0)
        self.assertIn("newborns still in trial", rec["reason"])

    def test_organic_waits_when_guild_load_balanced(self):
        pool = _DummyPool(n=32, use_vals=[10.0] * 32)
        g = AutoGrow(grow_k=1, max_experts=64, policy="organic", plateau_window=2, guild_pressure_min=2.0)
        g.step(0.80, pool, model_step=5000)
        pool.use += 5.0  # completely uniform delta-use -> pressure = 1.0x
        rec = g.step(0.80, pool, model_step=5100)
        self.assertEqual(rec["grew"], 0)
        self.assertIn("guild load balanced", rec["reason"])

    def test_organic_grows_on_plateau_plus_guild_pressure(self):
        use = [10.0] * 32
        pool = _DummyPool(n=32, use_vals=use)
        g = AutoGrow(grow_k=1, max_experts=64, policy="organic", plateau_window=4, plateau_eps=0.003, guild_pressure_min=2.0)
        for i, loss in enumerate([0.85, 0.849, 0.849, 0.849]):
            pool.use[:8] += 40.0
            pool.use[8:] += 1.0
            rec = g.step(loss, pool, model_step=5000 + i * 100)
        self.assertEqual(rec["grew"], 1)
        self.assertEqual(pool.n_experts(), 33)
        self.assertIn("organic grow", rec["reason"])

    def test_organic_lane_aware_holds_on_easy_lane_and_grows_on_hard_lane(self):
        pool = _DummyPool(n=32, use_vals=[10.0] * 32)
        g = AutoGrow(grow_k=1, max_experts=64, policy="organic", plateau_window=2,
                     plateau_eps=0.003, guild_pressure_min=2.0, lane_aware=True)
        # Seed two lanes: hard (1.10) and easy (0.50)
        pool.use[:8] += 40.0
        g.step(1.10, pool, model_step=5000, lane_name="sv-matte-r5")
        pool.use[:8] += 40.0
        rec_easy = g.step(0.50, pool, model_step=5100, lane_name="en-stories-r5")
        # Plateau check: 0.50 vs 1.10 looks improving first, feed another 0.50 on easy lane -> plateau but below median
        pool.use[:8] += 40.0
        rec_easy2 = g.step(0.50, pool, model_step=5200, lane_name="en-stories-r5")
        self.assertEqual(rec_easy2["grew"], 0)
        self.assertIn("below median pressure", rec_easy2["reason"])
        # Now hit hard lane -> above median -> grows and records lane
        pool.use[:8] += 40.0
        rec_hard = g.step(1.10, pool, model_step=5300, lane_name="sv-matte-r5")
        self.assertEqual(rec_hard["grew"], 1)
        self.assertEqual(pool.grow_events[-1].get("lane"), "sv-matte-r5")


if __name__ == "__main__":
    unittest.main()
