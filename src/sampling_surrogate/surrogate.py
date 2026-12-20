from __future__ import annotations

from typing import Optional

import time

import gpytorch
import torch
from linear_operator.utils.cholesky import psd_safe_cholesky

from .compress import compress_energy, compress_energy_grad_scale
from .features import FeatureMap
from .kernel import cross_energy_grad, cross_grad_grad, make_gp


def _now(device) -> float:
    """Wall clock, after the GPU has caught up: CUDA work is queued, so an unsynchronised reading
    attributes time to whatever happens to synchronise next."""
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.time()

__all__ = ["GPSurrogate", "MIN_OBS"]

MIN_OBS = 16          # fewer observations than this and the ARD fit is not worth doing


class GPSurrogate:
    def __init__(self, feature_map: FeatureMap, input_dim: int, device="cpu", *,
                 margin: float = 100.0, kappa: float = 0.0, m: int = 4000, refit_every: int = 1000,
                 n_grad: int = 0, grad_noise: float = 1.0, n_hyp: int = 1500, hyp_iters: int = 150,
                 hyp_lr: float = 0.05, recondition: bool = True,
                 dtype=torch.float64, store_dtype=torch.float32):
        """feature_map: see `features`; input_dim: dimension of x (not of the features)."""
        self._fmap, self.dim, self.device, self.dtype = feature_map, input_dim, device, dtype
        self.store_dtype = store_dtype
        self.margin, self.kappa, self.m = margin, kappa, m
        self.refit_every, self.n_grad, self.grad_noise = refit_every, n_grad, grad_noise
        self.n_hyp, self.hyp_iters, self.hyp_lr = n_hyp, hyp_iters, hyp_lr
        self.recondition = recondition

        # a heteroscedastic likelihood has to exist from the start; its per-point scale is set at each fit
        self.model, self.likelihood = make_gp(feature_map.dim, device, dtype)

        self.x = torch.empty(0, input_dim, device=device, dtype=store_dtype)
        self.e = torch.empty(0, device=device, dtype=store_dtype)
        self.g = torch.empty(0, input_dim, device=device, dtype=store_dtype)
        self.has_g = torch.empty(0, dtype=torch.bool, device=device)
        self.e_min: Optional[float] = None
        self.ready = False                       # a posterior exists
        self._last_refit, self.n_refit, self.n_jitter, self.n_hyp_rollback = 0, 0, 0, 0
        # cumulative wall time, so a run can report what the surrogate itself cost. Split because the
        # two are paid on different schedules: the hyper-parameter fit only when refit_due, the
        # factorisation on every fit() call.
        self.hyp_seconds, self.condition_seconds = 0.0, 0.0
        self._gblock = None
        self._chol = None

    # ------------------------------------------------------------------------------------------ data
    @property
    def feat(self) -> FeatureMap:
        """The feature map."""
        return self._fmap

    @property
    def n_obs(self) -> int:
        return len(self.e)

    def targets(self, e: torch.Tensor) -> torch.Tensor:
        """Energies on the scale the GP regresses (compressed, still in kT)."""
        return compress_energy(e, self.e_min, self.margin)

    def add(self, x: torch.Tensor, e: torch.Tensor, g: Optional[torch.Tensor] = None) -> None:
        """Record labelled configurations. Non-finite labels are dropped rather than poisoning the fit."""
        x = x.detach().reshape(len(x), -1).to(self.device, self.store_dtype)
        e = e.detach().view(-1).to(self.device, self.store_dtype)
        ok = torch.isfinite(e)
        if g is not None:
            g = g.detach().reshape(len(x), -1).to(self.device, self.store_dtype)
            ok = ok & torch.isfinite(g).all(1)
        if not bool(ok.any()):
            return                               # nothing usable: e.min() below would fail on an empty tensor
        x, e = x[ok], e[ok]
        self.x = torch.cat([self.x, x])
        self.e = torch.cat([self.e, e])
        if g is None:
            self.g = torch.cat([self.g, torch.zeros_like(x)])
            self.has_g = torch.cat([self.has_g, torch.zeros(len(x), dtype=torch.bool, device=self.device)])
        else:
            self.g = torch.cat([self.g, g[ok]])
            self.has_g = torch.cat([self.has_g, torch.ones(len(x), dtype=torch.bool, device=self.device)])
        self.e_min = float(self.e.min())

    def _subset(self) -> torch.Tensor:
        n = len(self.e)
        if n <= self.m:
            return torch.arange(n, device=self.device)
        low = torch.argsort(self.e)[:self.m // 2]
        mask = torch.ones(n, dtype=torch.bool, device=self.device)
        mask[low] = False
        rest = torch.nonzero(mask)[:, 0]
        return torch.cat([low, rest[-(self.m - len(low)):]])

    def _u(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised features, in the GP's dtype."""
        # `fit` itself calls this before `ready` is set, so the guard is on the normalisation being known
        if not hasattr(self, "_xm"):
            raise RuntimeError(
                f"the surrogate has no posterior yet ({self.n_obs} observations): call add() then "
                f"fit(force_refit=True). fit() is a no-op below {MIN_OBS} observations, which is the most "
                f"likely reason if both were already called.")
        # cast to store_dtype first: _xm/_xs were computed from features of stored observations, so the
        # feature map has to run at the same precision on both sides or the normalisation is inconsistent
        return (self.feat(x.to(self.device, self.store_dtype)).to(self.dtype) - self._xm) / self._xs

    # ------------------------------------------------------------------------------------------ fit
    def _refit_due(self) -> bool:
        n = len(self.e)
        if self._last_refit == 0:
            return True
        # the schedule, plus geometric milestones while the data set is still doubling quickly
        return n - self._last_refit >= self.refit_every or n >= 2 * self._last_refit

    def fit(self, force_refit: bool = False) -> None:
        """Re-solve the posterior; refit the hyper-parameters only when due (or forced)."""
        if len(self.e) < MIN_OBS:
            return
        refit = force_refit or self._refit_due()
        if not refit and not self.recondition:
            return
        sel = self._subset()
        if refit:
            F = self.feat(self.x[sel]).to(self.dtype)
            t = self.targets(self.e[sel])
            window = t[self.e[sel] <= self.e_min + self.margin]
            ref = window if window.numel() >= 32 else t
            self._shift, self._scale = float(ref.mean()), float(ref.std().clamp_min(1e-3))
            self._xm, self._xs = F.mean(0), F.std(0).clamp_min(1e-6)

        self._sel = sel
        self._U = self._u(self.x[sel])
        self._y = ((self.targets(self.e[sel]) - self._shift) / self._scale).to(self.dtype)

        if refit:
            self._fit_hyperparameters()
            self._last_refit, self.n_refit = len(self.e), self.n_refit + 1
        self._condition()
        self.ready = True

    def _fit_hyperparameters(self) -> None:
        """Adam on GPyTorch's exact marginal likelihood, warm-started from the current values."""
        _t0 = _now(self.device)
        idx = torch.randperm(len(self._y), device=self.device)[:self.n_hyp]
        u, y = self._U[idx].contiguous(), self._y[idx].contiguous()
        self.model.set_train_data(u, y, strict=False)
        self.model.train(); self.likelihood.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.hyp_lr)
        good = {k: v.detach().clone() for k, v in self.model.state_dict().items()}   # last evaluated, not last produced
        failed = False
        with gpytorch.settings.max_cholesky_size(len(u) + 1), gpytorch.settings.cholesky_jitter(1e-6):
            for _ in range(self.hyp_iters):
                opt.zero_grad(set_to_none=True)
                try:
                    loss = -mll(self.model(u), y)
                except (torch.linalg.LinAlgError, gpytorch.utils.errors.NotPSDError,
                        gpytorch.utils.errors.NanError):
                    failed = True; break                # numerically ill-conditioned: fall back to `good`
                if not torch.isfinite(loss):
                    failed = True; break
                good = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()):
                    failed = True; break
                opt.step()
        if failed or not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
            self.model.load_state_dict(good)
            self.n_hyp_rollback += 1
        self.model.eval(); self.likelihood.eval()
        self.hyp_seconds += _now(self.device) - _t0

    @torch.no_grad()
    def _condition(self) -> None:
        """Attach the full subset to the model. With derivative observations, build the augmented system."""
        _t0 = _now(self.device)
        self.model.set_train_data(self._U.contiguous(), self._y.contiguous(), strict=False)
        self.model.eval(); self.likelihood.eval()
        self._gblock = self._grad_block()
        ls, os_ = self.model.lengthscale, self.model.outputscale
        noise = float(self.likelihood.noise.detach().squeeze().reshape(-1)[0])
        K = self.model.covar_module(self._U, self._U).to_dense() + noise * torch.eye(
            len(self._U), device=self.device, dtype=self.dtype)
        y = self._y - self.model.mean_module.constant.detach()
        if self._gblock is not None:
            _, Ug, Jg, gy = self._gblock
            Keg = cross_energy_grad(self._U, Ug, Jg, ls, os_)
            Kgg = cross_grad_grad(Ug, Jg, ls, os_)
            Kgg = Kgg + self.grad_noise * max(noise, 1e-3) * torch.eye(
                len(Kgg), device=self.device, dtype=self.dtype)
            K = torch.cat([torch.cat([K, Keg], 1), torch.cat([Keg.T, Kgg], 1)], 0)
            y = torch.cat([y, gy.reshape(-1)])
        # solved explicitly (Cholesky) rather than through GPyTorch's predictive path
        self._chol = psd_safe_cholesky(K, max_tries=10)
        self._alpha = torch.cholesky_solve(y[:, None], self._chol)
        self.condition_seconds += _now(self.device) - _t0

    def _grad_block(self):
        """The n_grad lowest-energy observations that carry a force, below the compression knee."""
        if self.n_grad <= 0 or not bool(self.has_g.any()):
            return None
        cand = torch.nonzero(self.has_g & (self.e <= self.e_min + self.margin))[:, 0]
        if len(cand) == 0:
            return None
        cand = cand[torch.argsort(self.e[cand])[:self.n_grad]]
        xg = self.x[cand]
        J = torch.func.vmap(torch.func.jacrev(lambda z: self._u(z[None])[0]))(xg.to(self.dtype))
        s = compress_energy_grad_scale(self.e[cand], self.e_min, self.margin).to(self.dtype)
        gy = self.g[cand].to(self.dtype) * s[:, None] / self._scale
        return cand, self._u(xg), J, gy

    # ------------------------------------------------------------------------------------- prediction
    def _exact(self, u: torch.Tensor, want_cov: bool = False):
        """GPyTorch's exact posterior, retried with more jitter rather than letting the loop die."""
        size = len(self._U) + len(u) + 1
        last = None
        for jitter in (1e-6, 1e-5, 1e-4, 1e-3):
            try:
                with gpytorch.settings.max_cholesky_size(size), gpytorch.settings.fast_pred_var(False), \
                     gpytorch.settings.cholesky_jitter(jitter):
                    dist = self.model(u)
                    out = (dist.mean, dist.covariance_matrix) if want_cov else \
                          (dist.mean, dist.variance.clamp_min(1e-10))
                if jitter > 1e-6:
                    self.n_jitter += 1
                return out
            except (torch.linalg.LinAlgError, gpytorch.utils.errors.NotPSDError,
                    gpytorch.utils.errors.NanError) as exc:
                last = exc
        raise RuntimeError("GP prediction failed even with jitter 1e-3") from last

    def _cross(self, u: torch.Tensor) -> torch.Tensor:
        """k(u, training set): the energy block, plus the derivative block when there is one."""
        Ks = self.model.covar_module(u, self._U).to_dense()
        if self._gblock is None:
            return Ks
        # augmented (energy + derivative) system: GPyTorch has no cross-block for a feature-space Jacobian
        _, Ug, Jg, _ = self._gblock
        return torch.cat([Ks, cross_energy_grad(u, Ug, Jg, self.model.lengthscale,
                                                self.model.outputscale)], 1)

    def _posterior(self, u: torch.Tensor):
        """(mean, variance) of the latent f at normalised features u, in normalised target units."""
        if self._chol is None:
            return self._exact(u)                      # only before the first _condition()
        Ks = self._cross(u)
        mean = self.model.mean_module.constant.detach() + (Ks @ self._alpha)[:, 0]
        v = torch.linalg.solve_triangular(self._chol, Ks.T, upper=False)
        return mean, (self.model.outputscale - (v * v).sum(0)).clamp_min(1e-10)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, chunk: int = 2048):
        """-> (mu, sigma) in compressed-energy units, on `x`'s device."""
        mus, sds = [], []
        for i in range(0, len(x), chunk):
            mean, var = self._posterior(self._u(x[i:i + chunk]))
            mus.append(mean * self._scale + self._shift)
            sds.append(var.sqrt() * self._scale)
        return torch.cat(mus).float().to(x.device), torch.cat(sds).float().to(x.device)

    def state(self) -> dict:
        noise = float(self.likelihood.noise.detach().squeeze().reshape(-1)[0]) if self.ready else float("nan")
        return {"n_obs": self.n_obs, "n_refit": self.n_refit, "n_hyp_rollback": self.n_hyp_rollback,
                "gp_hyp_seconds": round(self.hyp_seconds, 3),
                "gp_condition_seconds": round(self.condition_seconds, 3),
                "gp_system_size": 0 if self._chol is None else int(self._chol.shape[0]),
                "n_grad_obs": 0 if self._gblock is None else int(len(self._gblock[0])),
                "gp_noise": noise, "e_min_obs": self.e_min, "n_jitter": int(self.n_jitter)}

    def __repr__(self) -> str:
        return (f"GPSurrogate({self.feat}, n_obs={self.n_obs}, refits={self.n_refit}, "
                f"kappa={self.kappa})")
