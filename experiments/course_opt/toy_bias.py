"""1-D double-well toy showing the two failure modes of the kappa tilt.

kappa = 0: exp(-mu) leaks mass into regions with no observations, where the GP mean
           reverts to its prior and looks like a (fake) low-energy basin.
kappa = 1: exp(-(mu + sigma)) blocks that leak, but even where data is dense sigma > 0,
           so the distribution is pushed around by the uneven sigma (bias).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)


def E(x):
    return 2.0 * (x ** 2 - 1.0) ** 2 + 0.25 * x


x = np.linspace(-3.0, 3.0, 3000)
# observations: dense on the right well, sparse on the left well, none in the tails
xo = np.array([-1.3, -0.75, 0.0, 0.7, 0.85, 1.0, 1.15, 1.35])
yo = E(xo)
gp = GaussianProcessRegressor(ConstantKernel(4.0, "fixed") * Matern(0.5, "fixed", nu=2.5),
                              normalize_y=False, alpha=1e-6)
off = yo.mean()                       # constant prior mean = mean of the observations
gp.fit(xo[:, None], yo - off)
mu, sd = gp.predict(x[:, None], return_std=True)
mu = mu + off


def dens(u):
    p = np.exp(-(u - u.min()))
    return p / np.trapezoid(p, x)


p_true, p0, p1 = dens(E(x)), dens(mu), dens(mu + sd)
osc = sd.max() - sd.min()
kl10 = np.trapezoid(p1 * np.log(p1 / p0), x)

plt.rcParams.update({"font.size": 14})
fig, (ax, axs) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax.fill_between(x, p_true, color="0.85", label=r"true  $e^{-E}$")
ax.plot(x, p0, color="#d62728", lw=2.4, label=r"$\kappa=0$:  $e^{-\mu}$")
ax.plot(x, p1, color="#1f77b4", lw=2.4, label=r"$\kappa=1$:  $e^{-(\mu+\sigma)}$")
ax.plot(xo, np.zeros_like(xo), "kv", ms=10, label="observed E(x)", clip_on=False)
ax.set_ylabel("density", fontsize=15)
ax.set_ylim(bottom=0)
ax.legend(fontsize=12, loc="upper right", frameon=False)
ax.annotate("fake basin ($\\kappa=0$):\nmass leaks where\nthere is no data", xy=(-2.5, p0[x < -2.2].mean()),
            xytext=(-2.95, p0.max() * 0.62), fontsize=12, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728"))
ax.annotate("bias ($\\kappa=1$): sparse-data\nwell pushed down by $\\sigma$", xy=(-1.0, p1[np.abs(x + 1) < 0.05].mean()),
            xytext=(-0.35, 0.74), fontsize=12, color="#1f77b4",
            arrowprops=dict(arrowstyle="->", color="#1f77b4"))
ax.set_title(r"GP surrogate on a 1-D double well: the tilt $\kappa\sigma$ trades leak for bias", fontsize=14)
axs.plot(x, sd, color="0.3", lw=2)
axs.plot(xo, np.zeros_like(xo), "kv", ms=8, clip_on=False)
axs.set_ylabel(r"GP $\sigma(x)$", fontsize=15)
axs.set_xlabel("x", fontsize=15)
axs.set_ylim(bottom=0)
fig.text(0.5, 0.005,
         r"$\pi_\kappa \propto \pi_0 e^{-\kappa\sigma}$ $\Rightarrow$ $|\log(\pi_\kappa/\pi_0)| \leq \kappa\,\mathrm{osc}(\sigma)$, "
         r"$\mathrm{osc}(\sigma)=\sup\sigma-\inf\sigma$ $\Rightarrow$ $\mathrm{KL}(\pi_\kappa\|\pi_0)\leq\kappa\,\mathrm{osc}(\sigma)$."
         "\n" r"$\kappa_k\to 0$ removes this bias term; what remains is the surrogate error ($\pi_0$ vs. true).",
         ha="center", va="bottom", fontsize=11.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "fig0_toy_bias.png"), dpi=200)

tail = np.abs(x) > 1.8
left = (x < 0) & ~tail
m = lambda p, w: np.trapezoid(p * w, x)
print(f"osc(sigma) = {osc:.3f}, KL(pi_1||pi_0) = {kl10:.3f} (bound {osc:.3f})")
for nm, p in (("true", p_true), ("kappa0", p0), ("kappa1", p1)):
    print(f"{nm:7s} tail mass {m(p, tail):.3f}  left-well mass {m(p, left):.3f}  right-well mass {m(p, ~tail & ~left):.3f}")
