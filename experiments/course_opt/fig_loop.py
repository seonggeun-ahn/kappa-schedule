"""Slide 4: the surrogate-assisted sampling loop (BO-shaped)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
steps = ["1. Fit GP surrogate\n(μ, σ) on all calls so far",
         "2. Train sampler on\n$\\hat{E} = \\mu + \\kappa_k \\sigma$   (no E calls)",
         "3. Draw candidates\nfrom the sampler",
         "4. Pick m points with\nlargest σ  (maxvar)",
         "5. Call the true E(x)\nonly at those m points"]
cols = ["#e8eef7", "#fde9d9", "#e8eef7", "#e8eef7", "#e3f1e3"]
edge = ["#1f77b4", "#d62728", "#1f77b4", "#1f77b4", "#2ca02c"]
plt.rcParams.update({"font.size": 15})
fig, ax = plt.subplots(figsize=(11, 7.2))
ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.45, 1.4); ax.axis("off")
R = 1.0
ang = np.pi / 2 - 2 * np.pi * np.arange(5) / 5
pos = [(1.25 * R * np.cos(a), R * np.sin(a)) for a in ang]
w, h = 0.95, 0.36
for (x, y), t, c, e in zip(pos, steps, cols, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.06",
                                fc=c, ec=e, lw=2.2))
    ax.text(x, y, t, ha="center", va="center", fontsize=14)
for i in range(5):
    (x0, y0), (x1, y1) = pos[i], pos[(i + 1) % 5]
    d = np.array([x1 - x0, y1 - y0]); d /= np.linalg.norm(d)
    s = np.array([x0, y0]) + d * 0.42; t = np.array([x1, y1]) - d * 0.42
    ax.add_patch(FancyArrowPatch(s, t, arrowstyle="-|>", mutation_scale=22, lw=2, color="0.35",
                                 connectionstyle="arc3,rad=-0.15"))
ax.text(0, 0.05, "repeat for K = 100 rounds\nuntil the call budget\n(2000) is spent", ha="center", va="center",
        fontsize=14, color="0.25")
ax.text(0, -1.38, r"$\kappa_k$ (this project) only changes step 2: the energy the sampler learns.  "
        "Selection (step 4) uses σ only.", ha="center", fontsize=13, color="#d62728")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "fig_loop.png"), dpi=200)
