"""The 2-D target (25GMM) and the metrics computed against exact samples from it."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
VGS_DIR = os.path.join(ROOT, "external", "vgs_official")
sys.path.insert(0, VGS_DIR)


# --------------------------------------------------------------------------------- targets
def make_energy(name: str, device):
    """25GMM: 5x5 grid of Gaussians on {-10,-5,0,5,10}^2, Sigma = 0.3 I (the VGS paper's 2-D target)."""
    from vgs.energy.gauss import GMM
    if name != "25gmm":
        raise ValueError(name)
    e = GMM(dim=2, name="25_gmm", domain_scale=15.0)
    return _to(e, device), name


def _to(e, device):
    """The vendored GMM's `to` returns None."""
    e.to(device)
    return e


def mode_locations(energy):
    """The mixture means - the modes a coverage metric counts against."""
    return energy.loc.detach().cpu().float()


# --------------------------------------------------------------------------------- metrics
class Metrics:
    """Metrics against exact ground-truth samples."""

    def __init__(self, energy, device, n_ref=20000, n_grid=100, mode_thresh=0.01):
        self.energy, self.device, self.mode_thresh = energy, device, mode_thresh
        self.ref = energy.sample((n_ref,)).to(device).float()
        self.modes = mode_locations(energy).to(device)
        lo = self.ref.min(0).values - 1.0
        hi = self.ref.max(0).values + 1.0
        self.lo, self.hi, self.n_grid = lo, hi, n_grid
        gx = torch.linspace(float(lo[0]), float(hi[0]), n_grid, device=device)
        gy = torch.linspace(float(lo[1]), float(hi[1]), n_grid, device=device)
        self.grid = torch.cartesian_prod(gx, gy)
        with torch.no_grad():
            self.grid_e = (-energy.unnorm_log_prob(self.grid)).float().view(-1)
        self.ref_hist = self._hist(self.ref)
        with torch.no_grad():
            self.ref_energy = (-energy.unnorm_log_prob(self.ref)).float().view(-1)

    def _hist(self, x):
        idx = ((x - self.lo) / (self.hi - self.lo) * self.n_grid).long().clamp(0, self.n_grid - 1)
        flat = idx[:, 0] * self.n_grid + idx[:, 1]
        h = torch.bincount(flat, minlength=self.n_grid ** 2).float()
        return h / h.sum().clamp_min(1)

    def modes_reached(self, x, radius=2.5):
        """Modes with at least one point inside `radius` (half the 25gmm spacing)."""
        if x is None or len(x) == 0:
            return 0
        return int((torch.cdist(self.modes, x).min(1).values < radius).sum())

    def _mode_weights(self, x):
        d = torch.cdist(x, self.modes)
        near = d.argmin(1)
        w = torch.bincount(near, minlength=len(self.modes)).float()
        return w / w.sum().clamp_min(1)

    @torch.no_grad()
    def __call__(self, x, surrogate=None):
        x = x[torch.isfinite(x).all(1)]
        out = {"n_sample": len(x)}
        if len(x) < 10:
            return {**out, "tvd": 1.0, "w2": float("nan"), "energy_w1": float("nan"),
                    "tvd_e": 1.0, "mode_cover": 0, "mode_w_err": 1.0}
        out["tvd"] = float(0.5 * (self._hist(x) - self.ref_hist).abs().sum())

        import ot
        n = min(2000, len(x), len(self.ref))
        a = x[torch.randperm(len(x), device=x.device)[:n]]
        b = self.ref[torch.randperm(len(self.ref), device=x.device)[:n]]
        M = torch.cdist(a, b) ** 2
        u = torch.full((n,), 1.0 / n, device=x.device, dtype=torch.float64)
        out["w2"] = float(ot.emd2(u.cpu().numpy(), u.cpu().numpy(), M.double().cpu().numpy()) ** 0.5)

        with torch.no_grad():
            ex = (-self.energy.unnorm_log_prob(a)).float().view(-1)
        er = self.ref_energy[torch.randperm(len(self.ref_energy), device=x.device)[:n]]
        out["energy_w1"] = float((ex.sort().values - er.sort().values).abs().mean())
        # the paper's TVD-E protocol (DiKL's): 200 bins laid on the reference range
        h_ref, edges = np.histogram(er.cpu().numpy(), bins=200)
        h_gen, _ = np.histogram(ex.cpu().numpy(), bins=edges)
        out["tvd_e"] = float(0.5 * np.abs(h_ref / max(h_ref.sum(), 1) - h_gen / max(len(ex), 1)).sum()
                             + (1 - h_gen.sum() / max(len(ex), 1)))

        w = self._mode_weights(x)
        out["mode_cover"] = int((w >= self.mode_thresh).sum())
        out["n_modes"] = len(self.modes)
        out["mode_w_err"] = float((w - 1.0 / len(self.modes)).abs().sum())

        if surrogate is not None and surrogate.ready:
            mu, sd = surrogate.predict(self.grid)
            tgt = surrogate.targets(self.grid_e)
            out["gp_rmse_grid"] = float(((mu - tgt) ** 2).mean().sqrt())
            out["gp_sigma_max"] = float(sd.max())
            out["gp_sigma_med"] = float(sd.median())
            out["n_obs"] = surrogate.n_obs
        return out

