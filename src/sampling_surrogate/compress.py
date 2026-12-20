from __future__ import annotations

import torch

__all__ = ["compress_energy", "compress_energy_grad_scale"]


def compress_energy(e: torch.Tensor, e_min: float, margin: float) -> torch.Tensor:
    """E' = E below the knee, e_min + margin + margin * log1p((E - knee)/margin) above it."""
    knee = e_min + margin
    u = (e - knee).clamp_min(0.0) / margin
    return torch.where(e <= knee, e, knee + margin * torch.log1p(u))


def compress_energy_grad_scale(e: torch.Tensor, e_min: float, margin: float) -> torch.Tensor:
    """dE'/dE: 1 below the knee, 1/(1 + u) above. Needed to put a true force on the compressed scale."""
    u = (e - e_min - margin).clamp_min(0.0) / margin
    return 1.0 / (1.0 + u)

