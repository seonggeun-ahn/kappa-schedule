"""fig5: switch-time sweep. x = fraction of rounds with kappa = 1 (0 = zero, 1 = const)."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(os.path.dirname(HERE), "results", "course_opt", "25gmm")
arms = [("zero", 0.0), ("switch25", 0.25), ("switch", 0.5), ("switch75", 0.75), ("const", 1.0)]
F = {a: {int(f.split("/")[-2][4:]): json.load(open(f)) for f in glob.glob(f"{root}/{a}/seed*/final.json")} for a, _ in arms}
seeds = sorted(set.intersection(*[set(F[a]) for a, _ in arms]))
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
xs = np.array([x for _, x in arms])
for ax, (k, lab) in zip(axes, [("tvd", "final grid TVD (↓)"), ("mode_cover", "final coverage /25 (↑)")]):
    Y = np.array([[F[a][s][k] for a, _ in arms] for s in seeds], float)
    for i, s in enumerate(seeds):
        ax.plot(xs, Y[i], "-o", color="0.75", lw=1.2, ms=4, zorder=1, label="each seed" if i == 0 else None)
    ax.errorbar(xs, Y.mean(0), yerr=Y.std(0), fmt="-o", color="#1f77b4", lw=2.8, ms=8, capsize=5, zorder=3, label="mean ± std")
    ax.set_xticks(xs); ax.set_xticklabels(["0\n(zero)", "1/4", "1/2\n(switch)", "3/4", "1\n(const)"])
    ax.set_xlabel("fraction of rounds trained with κ = 1, then κ = 0")
    ax.set_ylabel(lab); ax.grid(alpha=0.3)
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle(f"25GMM: when to switch the tilt off — n = {len(seeds)} seeds (lines join the same seed), same 2000-call budget", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(HERE, "figs", "fig5_switch_time.png"), dpi=200)
print("seeds", seeds)
