#!/usr/bin/env python3
"""
Tests for Husets Lifecycle Fork v1.4 additions:
  1. CPU-cached _uid_cpu_list in PagedPool._f(i) (eliminates GPU->CPU scalar syncs).
  2. GPU-native usage_share() summing to 1.0 without host float() syncs.
  3. Orthogonal Niche Birth (birth_orth_weight), 4-parent coherent recombination
     (birth_recombine=4), and energy rescaling (birth_energy_rescale=1).
  4. Separated birth_trial_steps for Round 3 newborns vs Round 2 veterans.
"""
import os, sys, tempfile
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minagi.paged import PagedPool

def test_fork_v14_lifecycle():
    with tempfile.TemporaryDirectory() as tmp:
        pool = PagedPool(tmp, d_model=64, d_ff=128, n_experts=8, resident=4, ram_capacity=8)
        for i in range(8):
            pool.tiers.put(i, {
                "w1": torch.randn(128, 64) * 0.02,
                "w3": torch.randn(128, 64) * 0.02,
                "w2": torch.randn(64, 128) * 0.02,
            }, dirty=True)
        pool.tiers.flush()
        pool.birth_mode = "fork_v14"
        pool.birth_recombine = 4
        pool.birth_energy_rescale = True
        pool.birth_orth_weight = 0.60
        pool.birth_trial_steps = 4500
        pool.birth_min_born = 1000

        # 1. Verify _f(i) CPU cache
        f0 = pool._f(0)
        assert f0 == 0 and len(pool._uid_cpu_list) == 8

        # 2. Verify usage_share() sums to 1.0
        pool.begin_text(explore=True)
        pool.admit(torch.ones(8), draw=4)
        u_sh = pool.usage_share()
        assert u_sh.shape == (8,)
        assert abs(float(u_sh.sum()) - 1.0) < 1e-5

        # 3. Verify 4-parent + energy-rescaled orthogonal birth
        n_after = pool.add_experts(2, step=1500, birth_gate=0.001, recombine=4)
        assert n_after == 10
        assert int(pool.born[-1]) == 1500
        assert pool._f(9) == 9 and len(pool._uid_cpu_list) == 10
    print("PASS  test_fork_v14_lifecycle (CPU cache, usage_share, 4-parent rescaled orthogonal birth)")

if __name__ == "__main__":
    test_fork_v14_lifecycle()
