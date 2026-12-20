from __future__ import annotations

import math

import gpytorch
import torch

__all__ = ["ExactEnergyGP", "make_gp", "matern52_parts", "cross_energy_grad", "cross_grad_grad"]


class ExactEnergyGP(gpytorch.models.ExactGP):
    """Constant mean + ARD Matern-5/2, on normalised features and normalised compressed energies."""

    def __init__(self, train_u, train_y, likelihood, n_features: int):
        super().__init__(train_u, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=n_features))
        # same starting point as the hand-rolled version: l_p = sqrt(D), sigma_f^2 = 1, sigma_n^2 = 0.05
        self.covar_module.base_kernel.lengthscale = math.sqrt(n_features)
        self.covar_module.outputscale = 1.0

    def forward(self, u):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(u), self.covar_module(u))

    # -- the two hyper-parameters the analytic derivative blocks need -------------------------------------
    @property
    def lengthscale(self) -> torch.Tensor:
        return self.covar_module.base_kernel.lengthscale.detach().view(-1)

    @property
    def outputscale(self) -> torch.Tensor:
        return self.covar_module.outputscale.detach()


def make_gp(n_features: int, device, dtype=torch.float64, noise_floor: float = 1e-4):
    """Empty model + likelihood (training data is attached later by `set_train_data`)."""
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(noise_floor))
    likelihood.noise = 0.05
    model = ExactEnergyGP(None, None, likelihood, n_features)
    return model.to(device=device, dtype=dtype), likelihood.to(device=device, dtype=dtype)


# ----------------------------------------------------------------------------- analytic Matern-5/2 blocks
def matern52_parts(A: torch.Tensor, B: torch.Tensor, ls: torch.Tensor, os_: torch.Tensor):
    """k(A, B) and the two scalar factors the derivative blocks need."""
    Al, Bl = A / ls, B / ls
    d2 = (Al.pow(2).sum(1)[:, None] + Bl.pow(2).sum(1)[None] - 2 * Al @ Bl.T).clamp_min(1e-12)
    r = d2.sqrt()
    s5r = math.sqrt(5.0) * r
    ex = torch.exp(-s5r)
    k = os_ * (1 + s5r + 5.0 * d2 / 3.0) * ex
    a = os_ * (5.0 / 3.0) * (1 + s5r) * ex
    c = os_ * (25.0 / 3.0) * ex
    return k, a, c


def cross_energy_grad(Ua, Ug, Jg, ls, os_) -> torch.Tensor:
    """cov(f(a), df(b)/dx_b) -> (n_a, n_g * dim), chained through the feature Jacobian J = du/dx."""
    _, a, _ = matern52_parts(Ua, Ug, ls, os_)
    diff = (Ua[:, None, :] - Ug[None]) / ls ** 2
    v = a[..., None] * diff
    return torch.einsum("abp,bpi->abi", v, Jg).reshape(len(Ua), -1)


def cross_grad_grad(Ug, Jg, ls, os_, chunk: int = 16) -> torch.Tensor:
    """cov(df(a)/dx_a, df(b)/dx_b) = J_a^T [a(r) D - c(r) (D dv)(D dv)^T] J_b, in row chunks (it is n_g*dim square)."""
    n, D = Ug.shape
    dim = Jg.shape[2]
    _, a, c = matern52_parts(Ug, Ug, ls, os_)
    Dm = 1.0 / ls ** 2
    JD = Jg * Dm[None, :, None]
    K = torch.empty(n, dim, n, dim, dtype=Ug.dtype, device=Ug.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = torch.einsum("apj,bpi->ajbi", Jg[s:e], JD) * a[s:e, None, :, None]
        diff = (Ug[s:e, None, :] - Ug[None]) * Dm
        pa = torch.einsum("abp,apj->abj", diff, Jg[s:e])
        pb = torch.einsum("abp,bpi->abi", diff, Jg)
        blk -= (c[s:e, :, None, None] * pa[..., :, None] * pb[..., None, :]).permute(0, 2, 1, 3)
        K[s:e] = blk
        del blk, diff, pa, pb
    return K.reshape(n * dim, n * dim)


