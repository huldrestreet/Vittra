"""
Lightweight Chunkwise Titans-MAG Episodic Memory with Newton-Schulz Surprise
(inspired by Google Titans arXiv:2501.00663 & lucidrains titans-pytorch ATLAS).

Carries fast episodic weights (M, S) across 4,096-character context boundaries
within a document/conversation, both during training and evaluation, while W_out
is zero-initialized so step 0 is 100% bit-identical to the base checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .muon import orthogonalise


class TitansEpisodicMemory(nn.Module):
    def __init__(self, d_model: int, d_mem: int = 128):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.wq = nn.Linear(d_model, d_mem, bias=False)
        self.wk = nn.Linear(d_model, d_mem, bias=False)
        self.wv = nn.Linear(d_model, d_mem, bias=False)
        self.w_alpha = nn.Linear(d_model, 1, bias=True)
        self.w_theta = nn.Linear(d_model, 1, bias=True)
        self.w_out = nn.Linear(d_mem, d_model, bias=False)

        nn.init.normal_(self.wq.weight, 0.0, 0.02)
        nn.init.normal_(self.wk.weight, 0.0, 0.02)
        nn.init.normal_(self.wv.weight, 0.0, 0.02)
        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, -2.0)   # ~0.12 decay per sub-block
        nn.init.zeros_(self.w_theta.weight)
        nn.init.constant_(self.w_theta.bias, -1.5)   # ~0.18 surprise lr
        # Zero-init w_out so step 0 is strictly identity!
        nn.init.zeros_(self.w_out.weight)

        self._M = None
        self._S = None

    def reset_state(self):
        self._M = None
        self._S = None

    def get_state(self):
        if self._M is None or self._S is None:
            return None
        return (self._M.detach().clone(), self._S.detach().clone())

    def set_state(self, st):
        if st is None:
            self._M = None
            self._S = None
        else:
            self._M = st[0].detach().clone()
            self._S = st[1].detach().clone()

    def forward(self, x: torch.Tensor, sub_chunk: int = 512) -> torch.Tensor:
        """
        Process x [B, T, D] in causal sub-chunks of `sub_chunk` characters:
        sub-chunk j reads from M_{j-1}, then updates (M_j, S_j) via associative
        surprise orthogonalised with Newton-Schulz. State (M, S) persists across
        calls until reset_state() is called at document boundaries!
        """
        B, T, D = x.shape
        q = F.normalize(F.silu(self.wq(x)), dim=-1)      # [B, T, d_mem]
        k = F.normalize(F.silu(self.wk(x)), dim=-1)      # [B, T, d_mem]
        v = F.silu(self.wv(x))                           # [B, T, d_mem]
        alphas = torch.sigmoid(self.w_alpha(x)) * 0.25   # [B, T, 1]
        thetas = torch.sigmoid(self.w_theta(x)) * 0.30   # [B, T, 1]

        if self._M is None or self._M.shape[0] != B or self._M.device != x.device:
            M = torch.zeros(B, self.d_mem, self.d_mem, device=x.device, dtype=torch.float32)
            S = torch.zeros(B, self.d_mem, self.d_mem, device=x.device, dtype=torch.float32)
        else:
            # Detach state carried from previous forward window so BPTT doesn't leak across freed graphs
            M = self._M.detach().to(device=x.device, dtype=torch.float32)
            S = self._S.detach().to(device=x.device, dtype=torch.float32)

        outs = []
        for s in range(0, T, sub_chunk):
            e = min(T, s + sub_chunk)
            qs = q[:, s:e].float()                       # [B, L, d_mem]
            ks = k[:, s:e].float()
            vs = v[:, s:e].float()
            # 1. Read from memory M built by all preceding text in this document
            read_s = torch.bmm(qs, M)                    # [B, L, d_mem]
            outs.append(read_s.to(x.dtype))

            # 2. Compute associative surprise gradient: d/dM 0.5*||k @ M - v||^2 = k^T @ (k @ M - v) / L
            pred_v = torch.bmm(ks, M)                    # [B, L, d_mem]
            err = pred_v - vs                            # [B, L, d_mem]
            grad_M = torch.bmm(ks.transpose(1, 2), err) / max(e - s, 1)  # [B, d_mem, d_mem]

            # Orthogonalise surprise update with Newton-Schulz (no_grad on NS iteration for stability/speed,
            # while keeping differentiable scale through theta & alpha and read path through q, k, v, M)
            with torch.no_grad():
                ns_dir = orthogonalise(grad_M.detach(), steps=3).float()
            # Blend differentiable grad_M direction with spectral-normalised magnitude
            g_norm = grad_M.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            ns_norm = ns_dir.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            scaled_grad = grad_M * (ns_norm / g_norm).detach()

            a_mean = alphas[:, s:e].float().mean(dim=1, keepdim=True)    # [B, 1, 1]
            th_mean = thetas[:, s:e].float().mean(dim=1, keepdim=True)   # [B, 1, 1]
            S = 0.85 * S - th_mean * scaled_grad
            M = (1.0 - a_mean) * M + S

        self._M = M.detach()
        self._S = S.detach()
        mem_y = torch.cat(outs, dim=1)                   # [B, T, d_mem]
        return self.w_out(mem_y)
