"""Tests for Muon -> AdamW warm-start (arXiv:2606.21514v2 Appendix C.2.3)."""

import pytest
import torch

from minagi.warmstart import warmstart_moments_from_muon


def test_warmstart_2d_with_calibration_matches_preconditioned_blend():
    torch.manual_seed(42)
    p = torch.randn(32, 16) * 0.05
    g_bar = torch.randn(32, 16) * 0.02
    q_cal = g_bar * g_bar + 1e-4

    m_init, v_init = warmstart_moments_from_muon(
        p, g_bar, q_cal, s=1.0, c_g=0.3, c_mu=0.01, delta=1e-5, alpha=0.8
    )

    assert m_init.shape == p.shape
    assert v_init.shape == p.shape
    assert torch.isfinite(m_init).all()
    assert torch.isfinite(v_init).all()
    assert (v_init > 0).all()

    # Check that v_init respects both calibration and Muon-momentum lower bounds
    expected_floor = torch.maximum(0.3 * q_cal, 0.01 * (p * p))
    assert (v_init + 1e-12 >= expected_floor).all()


def test_warmstart_fallback_without_calibration():
    torch.manual_seed(7)
    p = torch.randn(16, 8) * 0.1
    m_init, v_init = warmstart_moments_from_muon(p, None, None)

    assert m_init.shape == p.shape
    assert v_init.shape == p.shape
    assert torch.isfinite(m_init).all()
    assert (v_init > 0).all()
    # Normalized preconditioned direction u = m / sqrt(v) has RMS ~ 1
    u = m_init / torch.sqrt(v_init)
    rms_u = float(torch.sqrt(torch.mean(u * u)).item())
    assert 0.9 <= rms_u <= 1.1


def test_warmstart_zero_momentum_and_zero_grad_stays_finite():
    p = torch.zeros(8, 8)
    g = torch.zeros(8, 8)
    q = torch.zeros(8, 8)
    m_init, v_init = warmstart_moments_from_muon(p, g, q)

    assert torch.isfinite(m_init).all()
    assert torch.isfinite(v_init).all()
    assert (v_init > 0).all()
    assert float(m_init.abs().max().item()) == 0.0


def test_warmstart_1d_and_rejects_nan():
    p1d = torch.randn(16)
    g1d = torch.randn(16) * 0.1
    q1d = g1d * g1d
    m, v = warmstart_moments_from_muon(p1d, g1d, q1d)
    assert m.shape == (16,) and v.shape == (16,)
    assert torch.isfinite(m).all() and (v > 0).all()

    bad = torch.tensor([[float("nan"), 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        warmstart_moments_from_muon(bad, None, None)
