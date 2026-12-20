"""Aggregate results/course_opt/<task>/<arm>/seed<s>/ into figures + tables.

usage: python course_opt/analyze.py [--task 25gmm] [--fig4_only]
"""
import argparse
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "run"))
sys.path.insert(0, os.path.join(EXP, "lib"))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "external", "vgs_official"))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

ARMS = ["zero", "const", "switch", "linear", "switch25", "switch75", "cosine", "const_k2", "linear_k2", "opt_linear"]
LABEL = {"zero": "zero (κ=0)", "const": "const (κ=1)", "switch": "switch @K/2", "linear": "linear 1→0",
         "switch25": "switch @K/4", "switch75": "switch @3K/4", "cosine": "cosine 1→0",
         "const_k2": "const (κ=2)", "linear_k2": "linear 2→0", "opt_linear": "optimistic linear"}
COLOR = {"zero": "#7f7f7f", "const": "#d62728", "switch": "#1f77b4", "linear": "#2ca02c",
         "switch25": "#9ecae1", "switch75": "#08519c", "cosine": "#17becf",
         "const_k2": "#ff9896", "linear_k2": "#98df8a", "opt_linear": "#9467bd"}
TIER1 = ["zero", "const", "switch", "linear"]
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12})


def kappa_f(name, k, K):
    sys.path.insert(0, EXP)
    from boltzmann.kappa_schedule import kappa_schedule_value  # noqa
    base = {"const_k2": ("const", 2.0, 1.0), "linear_k2": ("linear", 2.0, 1.0),
            "opt_linear": ("linear", 1.0, -1.0)}.get(name, (name, 1.0, 1.0))
    return kappa_schedule_value(base[0], k, K, base[1], base[2])


def fig4(arms, K=100):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    k = np.arange(K)
    off = {"zero": -0.015, "const": 0.015}
    for a in arms:
        y = np.array([kappa_f(a, i, K) for i in k]) + off.get(a, 0)
        ax.step(k, y, where="post", lw=2.6, color=COLOR[a], label=LABEL[a])
    ax.set_xlabel("round k  (K = %d rounds, budget spent evenly)" % K)
    ax.set_ylabel(r"tilt $\kappa_k$")
    ax.set_title(r"Sampler target $\propto \exp(-(\mu_k+\kappa_k\sigma_k))$: the κ schedules compared")
    ax.legend(loc="center right", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "fig4_kappa_schedule.png" if set(arms) <= set(TIER1) else "fig4b_kappa_schedule_all.png"
    fig.savefig(os.path.join(FIGS, name), dpi=200)
    plt.close(fig)


def load(task):
    root = os.path.join(EXP, "results", "course_opt", task)
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "seed*"))):
        arm, seed = d.split("/")[-2], int(d.split("seed")[-1])
        rec = {"dir": d, "status": "missing"}
        if os.path.exists(os.path.join(d, "final.json")):
            rec["final"] = json.load(open(os.path.join(d, "final.json")))
            rec["status"] = "ok"
        elif os.path.exists(os.path.join(d, "FAILED")):
            rec["status"] = "FAILED"
        else:
            rec["status"] = "incomplete"
        logf = os.path.join(d, "log.jsonl") if os.path.exists(os.path.join(d, "log.jsonl")) else \
            next(iter(glob.glob(os.path.join(d, "raw", "*", "*", "log.jsonl"))), None)
        rows = []
        if logf and os.path.exists(logf):
            for line in open(logf):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "final" not in r:
                    rows.append(r)
        rec["rows"] = rows
        if rec["status"] == "ok":
            f = rec["final"]
            bad = any(isinstance(f.get(m), float) and not math.isfinite(f[m]) for m in ("tvd", "tvd_e", "w2"))
            if bad:
                rec["status"] = "diverged(NaN)"
        runs.setdefault(arm, {})[seed] = rec
    return runs


def ok_seeds(runs, arm):
    return sorted(s for s, r in runs.get(arm, {}).items() if r["status"] == "ok")


def fig1(task, runs, arms, seed):
    from metrics2d import make_energy, mode_locations
    import torch
    energy, _ = make_energy(task, "cpu")
    modes = mode_locations(energy).cpu().numpy()
    n = len(arms)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6), squeeze=False)
    lim = np.abs(modes).max() * 1.5
    for ax, a in zip(axes[0], arms):
        r = runs.get(a, {}).get(seed)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        if r is None or r["status"] != "ok":
            ax.set_title(f"{LABEL[a]}\n(no result)"); continue
        xs = np.load(os.path.join(r["dir"], "final_samples.npy"))[:3000]
        ax.scatter(xs[:, 0], xs[:, 1], s=2, alpha=0.35, color=COLOR[a])
        ax.scatter(modes[:, 0], modes[:, 1], marker="x", s=50, color="k", lw=1.5)
        f = r["final"]
        ax.set_title(f"{LABEL[a]}\ncoverage {f['mode_cover']}/25, grid TVD {f['tvd']:.3f}", fontsize=14)
    fig.suptitle(f"{task}: final sampler samples, seed {seed} (× = true modes), same call budget\n"
                 f"representative seed = the one whose zero−const grid-TVD gap is closest to the 5-seed mean gap",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(os.path.join(FIGS, "fig1_scatter.png"), dpi=200)
    plt.close(fig)


# per-task metric sets: (key, label, lower_is_better)
M = {
    "25gmm": {"calls": "calls",
              "curve": [("tvd", "grid TVD (↓)", 1), ("tvd_e", "energy TVD (↓)", 1),
                        ("mode_cover", "mode coverage /25 (↑)", 0), ("gp_rmse_grid", "GP RMSE on grid (↓)", 1)],
              "final": [("tvd", "grid TVD (↓)", 1), ("tvd_e", "energy TVD (↓)", 1), ("w2", "W2 (↓)", 1),
                        ("mode_cover", "coverage /25 (↑)", 0)],
              "table": ["tvd", "tvd_e", "w2", "mode_cover", "gp_rmse_grid", "time"]},
    "dw4": {"calls": "train_calls",
            "curve": [("tvd_d", "interatomic-distance TVD (↓)", 1), ("tvd_e", "energy TVD (↓)", 1),
                      ("w2", "W2 (↓)", 1), ("cal_onp_mae", "GP MAE on sampler samples (↓)", 1)],
            "final": [("tvd_d", "distance TVD (↓)", 1), ("tvd_e", "energy TVD (↓)", 1), ("w2", "W2 (↓)", 1)],
            "table": ["tvd_d", "tvd_e", "w2", "time"]},
}
TASK = "25gmm"


def curves(runs, arm, key):
    seeds = ok_seeds(runs, arm)
    xs, ys = None, []
    for s in seeds:
        rows = runs[arm][s]["rows"]
        c = [r[M[TASK]["calls"]] for r in rows]; v = [r.get(key) for r in rows]
        if xs is None:
            xs = c
        if len(v) != len(xs):
            continue
        ys.append(v)
    if not ys:
        return None, None, 0
    return np.array(xs), np.array(ys, dtype=float), len(ys)


def fig2(runs, arms, task):
    keys = [(k, l) for k, l, _ in M[task]["curve"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(5.25 * len(keys), 4.8))
    ns = []
    for ax, (k, lab) in zip(axes, keys):
        for a in arms:
            x, Y, n = curves(runs, a, k)
            if n == 0:
                continue
            m, s = Y.mean(0), Y.std(0)
            # x = iteration-based eval points; calls saturate at the budget, so plot vs iteration fraction
            ax.plot(np.arange(len(m)), m, color=COLOR[a], lw=2.4, label=f"{LABEL[a]}")
            ax.fill_between(np.arange(len(m)), m - s, m + s, color=COLOR[a], alpha=0.15)
            ns.append(n)
            ax._xt = x
        xt = getattr(ax, "_xt", None)
        if xt is not None:
            idx = np.arange(len(xt))
            ax.set_xticks(idx[::2]); ax.set_xticklabels([str(int(v)) for v in xt[::2]])
        ax.set_xlabel("cumulative energy calls")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        if k in ("gp_rmse_grid", "cal_onp_mae"):
            ax.set_yscale("log")
    axes[0].legend(frameon=False)
    fig.suptitle(f"{task}: metric vs. cumulative calls, mean ± std over n = {min(ns) if ns else 0} seeds", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig2_curves.png" if task == "25gmm" else f"fig2_curves_{task}.png"), dpi=200)
    plt.close(fig)


def final_table(runs, arms):
    out = {}
    for a in arms:
        seeds = ok_seeds(runs, a)
        out[a] = {s: runs[a][s]["final"] for s in seeds}
    return out


def fig3(runs, arms, task, fname="fig3_final_bar.png"):
    keys = [(k, l) for k, l, _ in M[task]["final"]]
    T = final_table(runs, arms)
    fig, axes = plt.subplots(1, len(keys), figsize=(5.25 * len(keys), 5.2))
    rng = np.random.default_rng(0)
    nmin = min([len(T[a]) for a in arms if T[a]] or [0])
    for ax, (k, lab) in zip(axes, keys):
        for i, a in enumerate(arms):
            v = np.array([T[a][s][k] for s in sorted(T[a])], dtype=float)
            if len(v) == 0:
                continue
            ax.bar(i, v.mean(), color=COLOR[a], alpha=0.75, yerr=v.std(), capsize=4)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, color="k", s=18, zorder=3)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([LABEL[a] for a in arms], rotation=25, ha="right")
        ax.set_ylabel(lab); ax.grid(alpha=0.3, axis="y")
        if k == "mode_cover":
            lo = min([min(T[a][s][k] for s in T[a]) for a in arms if T[a]] or [0])
            ax.set_ylim(max(0, lo - 3), 25.5)
    fig.suptitle(f"{task}: final metrics (bars = mean ± std, dots = seeds), n = {nmin} seeds, same call budget",
                 fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, fname), dpi=200)
    plt.close(fig)


def paired(T, a, b, k, lower_better=True):
    seeds = sorted(set(T[a]) & set(T[b]))
    w = t = 0
    for s in seeds:
        x, y = T[a][s][k], T[b][s][k]
        if x == y:
            t += 1
        elif (x < y) == lower_better:
            w += 1
    return w, t, len(seeds)


def table_md(runs, arms, task):
    T = final_table(runs, arms)
    keys = M[task]["table"]
    lines = ["| arm | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for a in arms:
        if not T[a]:
            continue
        cells = []
        for k in keys:
            v = np.array([T[a][s][k] for s in sorted(T[a])], dtype=float)
            cells.append(f"{v.mean():.4g} ± {v.std():.2g}" if k != "time" else f"{v.mean()/60:.1f} min")
        lines.append(f"| {LABEL[a]} | {len(T[a])} | " + " | ".join(cells) + " |")
    lines.append("")
    fk = M[task]["final"]
    lines.append("Paired wins (same seed; row arm strictly better than column arm), " + " / ".join(k for k, _, _ in fk) + ":")
    lines.append("")
    present = [a for a in arms if T[a]]
    lines.append("| row vs col | " + " | ".join(LABEL[b] for b in present) + " |")
    lines.append("|---|" + "---|" * len(present))
    for a in present:
        cells = []
        for b in present:
            if a == b:
                cells.append("-"); continue
            parts = []
            for k, _, lb in fk:
                w, t, n = paired(T, a, b, k, lower_better=bool(lb))
                parts.append(f"{w}/{n}" + (f" (tie {t})" if t else ""))
            cells.append(" · ".join(parts))
        lines.append(f"| {LABEL[a]} | " + " | ".join(cells) + " |")
    status = []
    for a in arms:
        for s, r in sorted(runs.get(a, {}).items()):
            if r["status"] != "ok":
                status.append(f"- {a} seed{s}: {r['status']}")
    lines.append("")
    lines.append("Runs not ok: " + ("none" if not status else ""))
    lines += status
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="25gmm")
    ap.add_argument("--fig4_only", action="store_true")
    ap.add_argument("--scatter_seed", type=int, default=3,
                    help="seed shown in fig1; 3 = the seed whose zero-const grid-TVD gap is closest to the 5-seed mean")
    a = ap.parse_args()
    fig4(TIER1)
    fig4(["zero", "const", "switch25", "switch", "switch75", "linear", "cosine"])
    if a.fig4_only:
        return
    global TASK
    TASK = a.task
    runs = load(a.task)
    t1 = [x for x in TIER1 if x in runs]
    t2 = [x for x in ARMS if x in runs and x not in TIER1]
    if a.task == "25gmm":
        fig1(a.task, runs, t1, a.scatter_seed)
    fig2(runs, t1, a.task)
    fig3(runs, t1, a.task, "fig3_final_bar.png" if a.task == "25gmm" else f"fig3_final_bar_{a.task}.png")
    if t2:
        fig3(runs, t1 + t2, a.task, "fig5_tier2.png" if a.task == "25gmm" else f"fig5_tier2_{a.task}.png")
    md = table_md(runs, t1 + t2, a.task)
    open(os.path.join(HERE, f"table_{a.task}.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
