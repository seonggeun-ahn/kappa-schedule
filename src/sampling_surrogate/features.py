from __future__ import annotations

from typing import Callable

import torch

__all__ = ["FeatureMap", "pair_distances"]


class FeatureMap:
    """A callable (B, d) -> (B, D) that also knows its output dimension."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor], dim: int, name: str):
        self._fn, self._dim, self.name = fn, dim, name

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._fn(x)

    @property
    def dim(self) -> int:
        return self._dim

    def __repr__(self) -> str:
        return f"FeatureMap({self.name}, dim={self._dim})"


def pair_distances(n_particles: int, n_spatial: int) -> FeatureMap:
    """Sorted reciprocal pair distances 1/sqrt(d_ij^2 + 1), descending."""
    d = n_particles * (n_particles - 1) // 2

    def fn(x: torch.Tensor) -> torch.Tensor:
        p = x.reshape(len(x), n_particles, n_spatial)   # reshape: indexed inputs are not contiguous
        i, j = torch.triu_indices(n_particles, n_particles, offset=1, device=x.device)
        d2 = ((p[:, i] - p[:, j]) ** 2).sum(-1).sort(-1, descending=True).values
        return 1.0 / (d2 + 1.0).sqrt()

    return FeatureMap(fn, d, f"pair_distances(n={n_particles})")

