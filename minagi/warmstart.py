"""
Warm-start AdamW optimizer state from a Muon checkpoint.

Implements Appendix C.2.3 of "Towards Understanding the Power and Limits of
the Muon Optimizer: A River-Valley Perspective" (arXiv:2606.21514v2, Nov 2026):

  1. Evaluate B calibration mini-batches on the frozen checkpoint parameters
     (without updating weights) to estimate:
       g_bar = (1/B) sum_l g_l
       q_cal = (1/B) sum_l (g_l * g_l)

  2. Initialize AdamW's second moment v_init from both the calibrated squared
     gradients and the stored Muon momentum buffer p:
       v_tilde = max(c_g * q_cal, c_mu * (s * p)^2)
       tau     = delta * max(1e-30, mean(v_tilde))
       v_init  = max(v_tilde, tau)

  3. Initialize AdamW's first moment m_init by blending the 5-step
     Newton-Schulz orthogonalised Muon direction Q with the calibrated
     preconditioned gradient direction u_grad:
       Q      = orthogonalise(s * p) * max(sqrt(r/c), sqrt(c/r))   (for 2D+)
       u_grad = g_bar / sqrt(v_init)
       u_muon = Q * (RMS(u_grad) / RMS(Q))
       u_init = alpha * u_muon + (1 - alpha) * u_grad
       m_init = u_init * sqrt(v_init)

     If calibration gradients are unavailable for a parameter (e.g. a paged
     expert not routed during the calibration batches), fall back to the
     orthogonalised Muon direction scaled by sqrt(v_init) without the
     gradient blend.

Parameters that already carry a valid AdamW second moment (e.g. 1D norms,
embeddings, decoupled AdamW router) are preserved as-is.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from minagi.muon import orthogonalise


def _rms(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x).clamp_min(0.0) + eps)


def _muon_direction(p: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalisation with aspect-ratio scaling
    matching Appendix C.2.3 of arXiv:2606.21514v2."""
    if p.ndim < 2:
        return p.float()
    orig_shape = p.shape
    mat = p.reshape(orig_shape[0], -1) if p.ndim > 2 else p
    r, c = mat.shape
    if float(mat.float().norm().item()) == 0.0:
        return torch.zeros_like(p, dtype=torch.float32)
    q = orthogonalise(mat, steps=steps).float()
    scale = max(math.sqrt(r / c), math.sqrt(c / r))
    q = q * scale
    return q.reshape(orig_shape)


def warmstart_moments_from_muon(
    muon_momentum: torch.Tensor,
    g_bar: Optional[torch.Tensor] = None,
    q_cal: Optional[torch.Tensor] = None,
    *,
    s: float = 1.0,
    c_g: float = 0.3,
    c_mu: float = 0.01,
    delta: float = 1e-5,
    alpha: float = 0.8,
    ns_steps: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (m_init, v_init) for AdamW from a stored Muon momentum tensor
    and optional calibration gradient statistics (g_bar, q_cal).

    Returns float32 tensors (m_init, v_init) of the same shape as muon_momentum.
    Raises ValueError if non-finite values are encountered.
    """
    p = muon_momentum.detach().float()
    if not torch.isfinite(p).all():
        raise ValueError("Non-finite values in muon_momentum")

    sp = s * p
    sp_sq = sp * sp

    has_cal = g_bar is not None and q_cal is not None
    if has_cal:
        gb = g_bar.detach().float()
        qc = q_cal.detach().float().clamp_min(0.0)
        if not torch.isfinite(gb).all() or not torch.isfinite(qc).all():
            raise ValueError("Non-finite values in calibration gradients")
        v_tilde = torch.maximum(c_g * qc, c_mu * sp_sq)
    else:
        v_tilde = c_mu * sp_sq

    mean_vt = float(v_tilde.mean().item()) if v_tilde.numel() > 0 else 0.0
    tau = delta * max(1e-30, mean_vt)
    v_init = v_tilde.clamp_min(tau)
    sqrt_v = torch.sqrt(v_init)

    q_dir = _muon_direction(sp, steps=ns_steps)
    rms_q = _rms(q_dir)

    if has_cal:
        u_grad = gb / sqrt_v
        if float(rms_q.item()) > 1e-11:
            u_muon = q_dir * (_rms(u_grad) / rms_q)
            u_init = alpha * u_muon + (1.0 - alpha) * u_grad
        else:
            u_init = u_grad
        m_init = u_init * sqrt_v
    else:
        # Fallback when parameter received no calibration gradient:
        # pure orthogonalised Muon direction in preconditioned coordinates.
        if float(rms_q.item()) > 1e-11:
            u_init = q_dir / rms_q
        else:
            u_init = torch.zeros_like(p)
        m_init = u_init * sqrt_v

    if not torch.isfinite(m_init).all() or not torch.isfinite(v_init).all():
        raise ValueError("Warm-start produced non-finite moments")

    return m_init, v_init
