#!/usr/bin/env python3
"""
Unit tests for Husets Fork v1.5 LaneSchedule (minagi/lanes.py):
  1. Clean Round Transition (Runda 2 -> Runda 3): brand-new R3 lanes start at
     read=0.0 and even 1/12 shares instead of inheriting R2's 4.02B read_chars.
  2. Phase 1-2 Frontier Exploration: fast-improving new lanes (sv-matte-r3,
     en-matte-r3, sv-chatt-r3) get full reread=1.0 during their first 3 passes
     and receive boosted reading shares (>8.33%).
  3. Anti-Overfitting Guard on Tiny Lanes (huset-r3 = 2.28M chars): when a lane
     has been read >= 2.0 epochs and its held-out loss starts rising (alpha < 0),
     its worth drops to 0.0 and its target share is clipped to FLOOR/12 (2.08%)
     rather than boosted by abs(alpha).
  4. Smooth Tapering Past FREE_EPOCHS (3.0) in Phases 3-6: small lanes taper
     down as epochs grow, shifting reading share to the large lanes (sv-web-r3,
     sv-chatt-r3, en-edu-r3).
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from minagi.lanes import LaneSchedule


R3_SIZES = {
    "en-chatt-r3":     329_280_000,
    "en-edu-r3":       443_050_000,
    "en-matte-r3":      18_630_000,
    "en-reasoning-r3": 176_540_000,
    "en-stories-r3":    80_920_000,
    "en-wiki-r3":       65_850_000,
    "huset-r3":          2_280_000,
    "sv-chatt-r3":     684_620_000,
    "sv-en-par-r3":     13_080_000,
    "sv-matte-r3":       7_570_000,
    "sv-web-r3":     1_048_960_000,
    "sv-wiki-r3":      162_500_000,
}
R3_LANES = sorted(R3_SIZES.keys())


class TestLaneScheduleV15(unittest.TestCase):

    def test_1_round2_to_round3_transition_resets_read_counts(self):
        r2_saved = {
            "mode": "auto",
            "unit": "characters",
            "shares": {"sv-grund-web": 0.25, "sv-wiki": 0.25, "eng-edu": 0.25, "huset": 0.25},
            "read": {"sv-grund-web": 1_000_000_000, "sv-wiki": 1_000_000_000, "eng-edu": 1_000_000_000, "huset": 1_017_131_520},
            "fits": {"sv-wiki": [50.0, 100.0, -10.0, 200.0, -20.0]},
            "last": 4_017_131_520.0,
            "credit": {},
        }
        sched = LaneSchedule.restore(
            r2_saved, R3_LANES, R3_SIZES, R3_LANES,
            mode="auto", total=4_017_131_520.0
        )
        for k in R3_LANES:
            self.assertEqual(sched.read[k], 0.0, f"{k} should start at 0.0 read chars in R3")
            self.assertAlmostEqual(sched.shares[k], 1.0 / 12.0, places=6)
        self.assertEqual(sched.fits, {})

    def test_2_phase1_frontier_exploration_boosts_new_lanes(self):
        sched = LaneSchedule(R3_LANES, R3_SIZES, R3_LANES, mode="auto")
        # Simulate 35 checks during Phase 1 (from 5M to 180M total chars = 0.4M to 15M per lane)
        # During this window, sv-matte-r3 (7.57M) is within 0..2 epochs (< FREE_EPOCHS=3.0)
        # and drops steeply (alpha = 0.25), while old lanes drop slowly (alpha = 0.04).
        for i in range(1, 36):
            tot = 5_000_000.0 * i
            for k in R3_LANES:
                sched.read[k] = tot / 12.0
            per_sub = {}
            for k in R3_LANES:
                d_k = sched.read[k]
                if k in ("sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"):
                    per_sub[k] = 2.5 * (d_k / 1e6) ** (-0.25)
                else:
                    per_sub[k] = 1.2 * (d_k / 1e6) ** (-0.04)
            sched.observe(tot, per_sub)

        self.assertAlmostEqual(sched.reread("sv-matte-r3"), 1.0, places=6)
        self.assertAlmostEqual(sched.reread("en-matte-r3"), 1.0, places=6)
        t = sched.targets()
        # All 4 frontier lanes should be boosted well above the 8.33% even share:
        for k in ("sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"):
            self.assertGreater(t[k], 0.11, f"Frontier lane {k} should be boosted >11% in Phase 1, got {t[k]:.4f}")

    def test_3_anti_overfitting_guard_throttles_tiny_lane_when_loss_rises(self):
        sched = LaneSchedule(R3_LANES, R3_SIZES, R3_LANES, mode="auto")
        # Simulate 35 checks where huset-r3 (2.28M) has read > 3 epochs (up to 10M chars = 4.4 epochs)
        # and its held-out loss is RISING (overfitting: alpha = -0.20, so L grows with D),
        # while competence lanes are improving (alpha = +0.08).
        for i in range(1, 36):
            tot = 4_000_000.0 * i
            for k in R3_LANES:
                sched.read[k] = tot / 12.0
            per_sub = {}
            for k in R3_LANES:
                d_k = sched.read[k]
                if k == "huset-r3":
                    per_sub[k] = 0.5 * (d_k / 1e6) ** (+0.20)  # rising loss (overfitting!)
                else:
                    per_sub[k] = 1.2 * (d_k / 1e6) ** (-0.08)  # falling loss
            sched.observe(tot, per_sub)

        self.assertEqual(sched.worth("huset-r3"), 0.0)
        t = sched.targets()
        self.assertAlmostEqual(t["huset-r3"], sched.FLOOR / 12.0, places=6)

    def test_4_smooth_tapering_past_free_epochs_shifts_share_to_large_lanes(self):
        sched = LaneSchedule(R3_LANES, R3_SIZES, R3_LANES, mode="auto")
        # At 1.8B total chars (~150M read in sv-matte-r3 = 19.8 epochs vs 0.14 epochs in sv-web-r3):
        sched.read["sv-matte-r3"] = 150_000_000.0
        sched.read["sv-web-r3"] = 150_000_000.0
        r_matte = sched.reread("sv-matte-r3")
        r_web = sched.reread("sv-web-r3")
        self.assertLess(r_matte, 0.35, f"sv-matte-r3 at 19.8 epochs should decay below 0.35, got {r_matte:.4f}")
        self.assertEqual(r_web, 1.0, "sv-web-r3 at 0.14 epochs should have reread=1.0")


if __name__ == "__main__":
    unittest.main()
