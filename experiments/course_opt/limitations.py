"""Limitation experiments on 25GMM -> course_opt/table_limitations.md, figs/fig6_limitations.png

Arms: zero / const (main runs), zero_unif / const_unif (half of the extra candidates uniform over
the box: --explore uniform --explore_frac 0.5), opt_const (optimistic tilt mu - sigma: --kappa_sign -1).
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "results", "course_opt", "25gmm")
ARMS = ["zero", "const", "zero_unif", "const_unif", "opt_const", "opt_linear", "opt_unif"]
LABEL = {"zero": "κ=0", "const": "κ=+1", "zero_unif": "κ=0 + uniform",
         "const_unif": "κ=+1 + uniform", "opt_const": "κ=−1 (optimistic)",
         "opt_linear": "κ=−1→0", "opt_unif": "κ=−1 + uniform"}
COLOR = {"zero": "#7f7f7f", "const": "#d62728", "zero_unif": "#9467bd",
         "const_unif": "#ff7f0e", "opt_const": "#17becf",
         "opt_linear": "#1f77b4", "opt_unif": "#2ca02c"}
KEYS = [("tvd", "grid TVD", 1), ("tvd_e", "energy TVD", 1), ("w2", "W2", 1),
        ("mode_cover", "coverage /25", 0), ("gp_rmse_grid", "GP RMSE", 1)]

F, L = {}, {}
for a in ARMS:
    for d in sorted(glob.glob(f"{ROOT}/{a}/seed*")):
        s = int(d.rsplit("seed", 1)[1])
        if os.path.exists(f"{d}/final.json"):
            F.setdefault(a, {})[s] = json.load(open(f"{d}/final.json"))
            rows = {}
            for l in open(f"{d}/log.jsonl"):
                if l.strip():
                    r = json.loads(l); rows[r["iter"]] = r      # the final record repeats the last iter
            L.setdefault(a, {})[s] = [rows[i] for i in sorted(rows)]
arms = [a for a in ARMS if a in F]

out = ["# Limitation experiments, 25GMM (mean ± std over seeds; budget 2000 calls)", "",
       "| arm | n | " + " | ".join(n for _, n, _ in KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
for a in arms:
    S = sorted(F[a])
    cells = []
    for k, _, _ in KEYS:
        v = np.array([F[a][s][k] for s in S], float)
        cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if k != "mode_cover" else f"{v.mean():.1f} ± {v.std():.1f}")
    out.append(f"| {LABEL[a]} | {len(S)} | " + " | ".join(cells) + " |")

out += ["", "## Paired (A better / tie / A worse, shared seeds)", "",
        "| A vs B | n | " + " | ".join(n for _, n, _ in KEYS) + " | mean diff grid TVD (A−B) |",
        "|---|---|" + "---|" * len(KEYS) + "---|"]
pairs = [("zero", "const"), ("zero_unif", "const_unif"), ("zero_unif", "zero"), ("const_unif", "const"),
         ("opt_const", "zero"), ("opt_const", "const"),
         ("opt_unif", "opt_const"), ("opt_unif", "zero_unif"), ("opt_linear", "opt_const"), ("opt_linear", "zero")]
for a, b in pairs:
    if a not in F or b not in F:
        continue
    S = sorted(set(F[a]) & set(F[b]))
    cells = []
    for k, _, lb in KEYS:
        x = np.array([F[a][s][k] for s in S], float); y = np.array([F[b][s][k] for s in S], float)
        w = ((x < y) if lb else (x > y)).sum(); t = (x == y).sum()
        cells.append(f"{w}/{t}/{len(S) - w - t}")
    d = np.array([F[a][s]["tvd"] - F[b][s]["tvd"] for s in S])
    out.append(f"| {LABEL[a]} vs {LABEL[b]} | {len(S)} | " + " | ".join(cells)
               + f" | {d.mean():+.4f} ({', '.join(f'{v:+.3f}' for v in d)}) |")

# coverage over calls (mean over seeds, at each evaluation)
out += ["", "## Coverage /25 at each evaluation (mean over seeds)", ""]
it0 = [r["iter"] for r in L[arms[0]][sorted(L[arms[0]])[0]]]
out += ["| arm | " + " | ".join(f"it {i}" for i in it0) + " |", "|---|" + "---|" * len(it0)]
for a in arms:
    M = np.array([[r["mode_cover"] for r in L[a][s]][:len(it0)] for s in sorted(L[a])], float)
    out.append(f"| {LABEL[a]} | " + " | ".join(f"{v:.1f}" for v in M.mean(0)) + " |")
open(os.path.join(HERE, "table_limitations.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for j, (k, name) in enumerate([("tvd", "final grid TVD ↓"), ("mode_cover", "final coverage /25 ↑")]):
    for i, a in enumerate(arms):
        v = np.array([F[a][s][k] for s in sorted(F[a])], float)
        ax[j].bar(i, v.mean(), color=COLOR[a], alpha=0.75, yerr=v.std(), capsize=4)
        ax[j].scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=14, color="k", zorder=3)
    ax[j].set_xticks(range(len(arms))); ax[j].set_xticklabels([LABEL[a] for a in arms], rotation=25, ha="right")
    ax[j].set_title(name)
    if k == "mode_cover":
        ax[j].set_ylim(15, 25.5)
for a in arms:
    S = sorted(L[a])
    C = np.array([[r["calls"] for r in L[a][s]][:len(it0)] for s in S], float).mean(0)
    M = np.array([[r["mode_cover"] for r in L[a][s]][:len(it0)] for s in S], float)
    ax[2].plot(C, M.mean(0), "-o", ms=3, color=COLOR[a], lw=2, label=LABEL[a])
    ax[2].fill_between(C, M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=COLOR[a], alpha=0.12)
ax[2].set_xlabel("true-energy calls"); ax[2].set_title("coverage /25 during training"); ax[2].legend(fontsize=8)
ns = sorted({len(F[a]) for a in arms})
fig.suptitle("25GMM, same 2000-call budget, " + " or ".join(map(str, ns)) + " paired seeds per arm", y=1.02)
fig.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figs", "fig6_limitations.png"), dpi=200, bbox_inches="tight")
print("saved figs/fig6_limitations.png")
