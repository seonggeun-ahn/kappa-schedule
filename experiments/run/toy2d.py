#!/usr/bin/env python3
"""2-D driver (25GMM): GP surrogate + Value Gradient Sampler with a kappa schedule.

Each round (every --query_every sampler iterations) the GP is refit on all true-energy calls so far,
the sampler is trained on the surrogate energy mu + kappa_k * sigma, and the k_query candidates with
the largest GP standard deviation are sent to the true energy (maxvar selection).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
VGS_DIR = os.path.join(ROOT, "external", "vgs_official")
sys.path.insert(0, VGS_DIR)

from boltzmann.gp_surrogate import GPSurrogate  # noqa: E402
from boltzmann.kappa_schedule import kappa_schedule_value  # noqa: E402
from boltzmann.mbvgs import instantiate, instantiate_numbers  # noqa: E402
from sampling_surrogate.features import FeatureMap  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "lib"))
from metrics2d import Metrics, make_energy, mode_locations  # noqa: E402

CONFIG = os.path.join(VGS_DIR, "configs", "gmm.yaml")
EVAL_BASE = 990_000


class eval_rng:
    """Draw inside this block from a stream keyed by (seed, iter), then restore the training stream.
    Without it an evaluation would shift every later training draw."""

    def __init__(self, dev, seed):
        self.dev, self.seed = dev, seed

    def __enter__(self):
        self.cpu = torch.get_rng_state()
        self.gpu = torch.cuda.get_rng_state(self.dev) if torch.cuda.is_available() else None
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        return self

    def __exit__(self, *exc):
        torch.set_rng_state(self.cpu)
        if self.gpu is not None:
            torch.cuda.set_rng_state(self.gpu, self.dev)
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--energy", default="25gmm", choices=["25gmm"])
    ap.add_argument("--cond", default="maxvar", choices=["maxvar"],
                    help="selection rule: the k candidates with the largest GP sigma")
    ap.add_argument("--budget", type=int, default=2000, help="true-energy calls")
    ap.add_argument("--n_iter", type=int, default=3000)
    ap.add_argument("--query_every", type=int, default=10)
    ap.add_argument("--n_init", type=int, default=128)
    ap.add_argument("--k_query", type=int, default=None, help="queries per round (default: budget / rounds)")
    ap.add_argument("--n_cand", type=int, default=0, help="extra candidates (0: the batch, or batch size with --explore)")
    ap.add_argument("--kappa", type=float, default=2.0, help="fixed kappa, used when --kappa_schedule is not given")
    ap.add_argument("--kappa_schedule", default=None,
                    choices=["zero", "const", "switch", "switch25", "switch75", "linear", "cosine"],
                    help="kappa_k = kappa_sign * kappa0 * f(k/K) over query rounds "
                         "k = iter // query_every, K = n_iter // query_every. None: --kappa")
    ap.add_argument("--kappa0", type=float, default=1.0, help="kappa_schedule scale")
    ap.add_argument("--kappa_switch_frac", type=float, default=0.5,
                    help="kappa_schedule switch: round fraction at which kappa turns off")
    ap.add_argument("--kappa_sign", type=float, default=1.0, choices=[1.0, -1.0],
                    help="+1 pessimistic mu + kappa*sigma, -1 optimistic mu - kappa*sigma")
    ap.add_argument("--save_final_samples", type=int, default=0,
                    help="save the final evaluation samples as final_samples.npy")
    ap.add_argument("--margin", type=float, default=50.0, help="energy compression margin")
    ap.add_argument("--gp_points", type=int, default=4000)
    ap.add_argument("--gp_refit_every", type=int, default=250)
    ap.add_argument("--n_grad", type=int, default=0,
                    help="GP derivative observations: a paid call also returns grad E (0 disables)")
    ap.add_argument("--explore", default="none", choices=["none", "uniform"],
                    help="'uniform': part of the extra candidates are drawn uniformly over the domain box")
    ap.add_argument("--explore_frac", type=float, default=0.5, help="fraction of extra candidates explored")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--curve_csv", type=int, default=1, help="write curve.csv, one row per evaluation")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--n_grid", type=int, default=100, help="histogram grid per axis for the grid TVD")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out_dir", default="results/toy2d")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device if torch.cuda.is_available() else "cpu"
    energy, ename = make_energy(a.energy, dev)
    metrics = Metrics(energy, dev, n_grid=a.n_grid)
    run = os.path.join(ROOT, a.out_dir, ename, f"{a.tag}_{a.cond}_seed{a.seed}")
    os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run, "config.json"), "w"), indent=1)
    log = open(os.path.join(run, "log.jsonl"), "w")

    cfg = instantiate_numbers(yaml.safe_load(open(CONFIG)))
    sampler = instantiate(cfg["sampler"]).to(dev)
    for k in ("alpha_tilda", "sigma_tilda", "terminal_var"):
        if isinstance(getattr(sampler, k, None), torch.Tensor):
            setattr(sampler, k, getattr(sampler, k).to(dev))
    tr = cfg["training"]

    calls = {"n": 0}

    def true_energy(x, charge=True):
        """-> (B,)."""
        with torch.no_grad():
            e = (-energy.unnorm_log_prob(x)).float().view(-1)
        if charge:
            calls["n"] += len(x)
        return e

    def true_energy_grad(x, charge=True):
        """-> (e, grad E) from one call."""
        z = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            e = (-energy.unnorm_log_prob(z)).float().view(-1)
            (g,) = torch.autograd.grad(e.sum(), z)
        if charge:
            calls["n"] += len(x)
        return e.detach(), g.detach()

    def label(x):
        if a.n_grad > 0:
            return true_energy_grad(x)
        return true_energy(x), None

    # identity features: no invariance to encode in 2-D
    surrogate = GPSurrogate(2, 1, dev, margin=a.margin, kappa=a.kappa, m=a.gp_points, n_grad=a.n_grad,
                            refit_every=a.gp_refit_every,
                            feat=FeatureMap(lambda z: z, 2, "identity"), n_feat=2)

    modes = mode_locations(energy).to(dev)
    rounds = max(1, a.n_iter // a.query_every)
    _kf = None
    if a.kappa_schedule is not None:
        _kf = open(os.path.join(run, "kappa.csv"), "w")
        _kf.write("round,iter,calls,kappa\n")
    k_query = a.k_query if a.k_query is not None else max(0, -(-(a.budget - a.n_init) // rounds))
    print(f"{ename} | cond {a.cond} | budget {a.budget} | n_init {a.n_init} | k_query {k_query}/round "
          f"| {rounds} rounds", flush=True)

    _cf = _cw = None
    if a.curve_csv:
        _cf = open(os.path.join(run, "curve.csv"), "w", newline="")
        _cw = csv.writer(_cf)
        _cw.writerow(["tag", "cond", "seed", "calls", "iter", "wall_s", "n_obs",
                      "w2", "mode_cover", "tvd", "energy_w1", "sample_modes", "obs_modes"])
    t0 = time.time()
    diag = {}
    stop = None
    for it in range(a.n_iter):
        if _kf is not None and it % a.query_every == 0:
            surrogate.kappa = kappa_schedule_value(a.kappa_schedule, it // a.query_every, rounds,
                                                   a.kappa0, a.kappa_sign, a.kappa_switch_frac)
            _kf.write(f"{it // a.query_every},{it},{calls['n']},{surrogate.kappa}\n"); _kf.flush()
        d = sampler.sample(tr["batch_size"], dev, noise_scale=tr["noise_scale"])
        xT = d["sample"].detach()

        if it == 0 and surrogate.n_obs == 0:
            x0 = xT[:a.n_init]
            e0, g0 = label(x0)
            surrogate.add(x0, e0, g0); surrogate.fit(force_refit=True)
        elif it % a.query_every == 0 and calls["n"] < a.budget and k_query > 0:
            cand = xT
            n_extra = a.n_cand or (len(xT) if a.explore != "none" else 0)
            if n_extra:
                n_exp = int(a.explore_frac * n_extra) if a.explore != "none" else 0
                parts = []
                if n_extra - n_exp > 0:
                    parts.append(sampler.sample(n_extra - n_exp, dev,
                                                noise_scale=tr["noise_scale"])["sample"].detach())
                if n_exp:
                    # a.explore == "uniform": uniform over the reference-sample box
                    parts.append(metrics.lo + (metrics.hi - metrics.lo)
                                 * torch.rand(n_exp, 2, device=dev))
                    diag["exp_modes"] = metrics.modes_reached(parts[-1])
                cand = torch.cat([xT] + parts)
            k = min(k_query, a.budget - calls["n"], len(cand))
            _, sd = surrogate.predict(cand)
            idx = sd.argsort(descending=True)[:k]
            picked = cand[idx]
            eq, gq = label(picked)
            surrogate.add(picked, eq, gq); surrogate.fit()
        energy_fn = lambda z: (lambda mu_sd: (mu_sd[0] + surrogate.kappa * mu_sd[1])[:, None])(surrogate.predict(z))

        sampler.value_update_step_TD_lambda(d, energy=energy_fn, n_update=tr["n_update"],
                                            TD_lambda=tr.get("TD_lambda", 0.0),
                                            train_batch_size=tr.get("train_batch_size"))

        if (it + 1) % a.eval_every == 0 or it == a.n_iter - 1:
            # no torch.no_grad(): VGS's sample() differentiates its own value net to get the drift
            with eval_rng(dev, EVAL_BASE + 1000 * a.seed + it):
                d_ev = sampler.sample(a.n_eval, dev, noise_scale=1.0)
                xs = d_ev["sample"].detach()
                _m = metrics(xs, surrogate)
            row = {"iter": it + 1, "calls": calls["n"], "time": round(time.time() - t0, 1),
                   "explore": a.explore, **_m}
            if surrogate.n_obs:
                row["kappa_now"] = float(surrogate.kappa)
                row["obs_modes"] = metrics.modes_reached(surrogate.x.float())
                # where the budget was spent: off the support, and off the target's mass
                _ox = surrogate.x.float()
                row["obs_out_frac"] = float((_ox.abs().max(1).values > 12).float().mean())
                row["obs_lowp_frac"] = float(
                    (torch.cdist(_ox, modes).min(1).values >= 2.5).float().mean())
                row["sample_modes"] = metrics.modes_reached(xs)
                row.update(diag)
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
            if _cw is not None:
                _cw.writerow([a.tag, a.cond, a.seed, calls["n"], it + 1,
                              round(time.time() - t0, 1), int(surrogate.n_obs),
                              row.get("w2"), row.get("mode_cover"), row.get("tvd"),
                              row.get("energy_w1"), row.get("sample_modes"), row.get("obs_modes")])
                _cf.flush()

    row.update(final=1, stop=stop)
    if a.save_final_samples:
        np.save(os.path.join(run, "final_samples.npy"), xs.cpu().numpy())
    if _kf is not None:
        _kf.close()
    log.write(json.dumps(row) + "\n"); log.close()
    json.dump(row, open(os.path.join(run, "final.json"), "w"), indent=1)
    print("FINAL " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
