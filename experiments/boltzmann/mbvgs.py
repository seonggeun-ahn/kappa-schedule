"""Particle-system driver (DW4): GP surrogate + Value Gradient Sampler with a kappa schedule.

Each round (every --query_every sampler iterations) the k_query candidates from the current training
batch with the largest GP standard deviation are sent to the true energy, the GP is re-conditioned,
and the sampler is trained on the surrogate energy mu + kappa_k * sigma. Trajectories whose true
energy was just paid for use it instead of the surrogate.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VGS_DIR = os.path.join(ROOT, "external", "vgs_official")
sys.path.insert(0, VGS_DIR)
from myutils.particle_utils import remove_mean  # noqa: E402

from boltzmann.gp_surrogate import GPSurrogate  # noqa: E402
from boltzmann.kappa_schedule import kappa_schedule_value  # noqa: E402

# Derivative observations cost no extra oracle call (the oracle returns the force with the energy),
# but each adds n_particles * n_dim rows to the solved system.
N_GRAD_DEFAULT = {"dw4": 256}

SYSTEMS = {"dw4": ("configs/dw4.yaml", "datasets/particle_exp/test_DW4.npy")}


def label(E, x, want_force):
    """One paid oracle call, with the force when the surrogate is set up to use it."""
    if want_force:
        return E.with_force(x)
    return E(x).view(-1), None



def instantiate(node):
    if isinstance(node, dict):
        kw = {k: instantiate(v) for k, v in node.items() if k != "_target_"}
        if "_target_" in node:
            mod, name = node["_target_"].rsplit(".", 1)
            return getattr(importlib.import_module(mod), name)(**kw)
        return kw
    if isinstance(node, list):
        return [instantiate(v) for v in node]
    return node


def instantiate_numbers(node):
    """PyYAML (YAML 1.1) reads "1e-3" as a string where OmegaConf gave a float."""
    if isinstance(node, dict):
        return {k: instantiate_numbers(v) for k, v in node.items()}
    if isinstance(node, str) and node != "_target_":
        try:
            return float(node)
        except ValueError:
            return node
    return node


class Counted:
    """Counts every configuration whose true energy is computed (training and evaluation separately)."""

    def __init__(self, energy_model, device):
        self.m, self.device = energy_model, device
        self.train_calls = 0
        self.eval_calls = 0
        self.seconds = 0.0

    def __call__(self, x, eval=False):
        t0 = time.time()
        with torch.no_grad():
            e = -self.m.unnorm_log_prob(x).float().to(self.device)       # (B, 1)
        self.seconds += time.time() - t0
        if eval:
            self.eval_calls += x.shape[0]
        else:
            self.train_calls += x.shape[0]
        return e

    def with_force(self, x):
        """-> (e, dE/dx) from one call, which is how an oracle that returns forces behaves.

        Counted exactly like `__call__`: a force comes out of the same evaluation, so charging it
        twice would misreport the oracle budget.
        """
        t0 = time.time()
        z = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            e = -self.m.unnorm_log_prob(z).float().view(-1)
            (g,) = torch.autograd.grad(e.sum(), z)
        self.seconds += time.time() - t0
        self.train_calls += x.shape[0]
        return e.detach().to(self.device), g.detach().to(self.device)


class Counted:
    """Counts every configuration whose true energy is computed (training and evaluation separately)."""

    def __init__(self, energy_model, device):
        self.m, self.device = energy_model, device
        self.train_calls = 0
        self.eval_calls = 0
        self.seconds = 0.0

    def __call__(self, x, eval=False):
        t0 = time.time()
        with torch.no_grad():
            e = -self.m.unnorm_log_prob(x).float().to(self.device)       # (B, 1)
        self.seconds += time.time() - t0
        if eval:
            self.eval_calls += x.shape[0]
        else:
            self.train_calls += x.shape[0]
        return e

    def with_force(self, x):
        """-> (e, dE/dx) from one call, counted once."""
        t0 = time.time()
        z = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            e = -self.m.unnorm_log_prob(z).float().view(-1)
            (g,) = torch.autograd.grad(e.sum(), z)
        self.seconds += time.time() - t0
        self.train_calls += x.shape[0]
        return e.detach().to(self.device), g.detach().to(self.device)


# ----------------------------------------------------------------------------------------------- reward model
class GPReward(GPSurrogate):
    """The GP surrogate with the terminal cost VGS needs: mu + kappa * sigma, shaped (B, 1)."""
    def __init__(self, n_particles, n_dim, device, margin=100.0, kappa=0.0, m=4000,
                 refit_every=1000, recondition=True, **kw):
        super().__init__(n_particles, n_dim, device, margin=margin, kappa=kappa, m=m, refit_every=refit_every,
                         recondition=recondition, **kw)

    def reward_energy(self, x):
        mu, sd = self.predict(x)
        return (mu + self.kappa * sd)[:, None]


def tvd_hist(gen, ref, bins=200, w=None):
    """VGS/DiKL protocol: 200 bins on the reference range. The official metric renormalises the generated"""
    h_ref, edges = np.histogram(ref, bins=bins)
    h_gen, _ = np.histogram(gen, bins=edges, weights=w)
    total = w.sum() if w is not None else len(gen)
    out = float(1 - h_gen.sum() / total)
    tv = 0.5 * (np.abs(h_ref / h_ref.sum() - h_gen / total).sum() + out)
    return float(tv), out


def pair_dists(x, n_p, n_d):
    x = x.view(len(x), n_p, n_d)
    iu = torch.triu_indices(n_p, n_p, 1)
    return (x[:, iu[0]] - x[:, iu[1]]).norm(dim=-1)


def w2(x, y, n=2000, seed=0):
    g = np.random.default_rng(seed)
    x = x[g.choice(len(x), min(n, len(x)), replace=False)].cpu().double().numpy()
    y = y[g.choice(len(y), min(n, len(y)), replace=False)].cpu().double().numpy()
    C = ((x[:, None] - y[None]) ** 2).sum(-1)
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


@torch.no_grad()
def path_log_weights(d, e_true):
    logpf = torch.stack(d["l_logpf"], 1).sum(1)
    logpb = torch.stack(d["l_logpb"], 1).sum(1)
    return -e_true.view(-1) + logpb - logpf - d["logp0"]



def evaluate(sampler, E, test, n_p, n_d, n_eval, reward=None, seed=0):
    dev = test.device
    xs, lws = [], []
    for i in range(0, n_eval, 1000):                       # final noise ON so the last kernel has a density
        d = sampler.sample(min(1000, n_eval - i), dev, final_noise=True)
        x = remove_mean(d["sample"].detach(), n_p, n_d)
        e = E(x, eval=True)
        xs.append(x); lws.append(path_log_weights(d, e).detach())
    x = torch.cat(xs); lw = torch.cat(lws)
    lw = torch.nan_to_num(lw, nan=-1e30, posinf=-1e30)
    w = torch.softmax(lw.double(), 0)
    ess = float(1.0 / (w ** 2).sum() / len(w))
    e_gen = E(x, eval=True).view(-1).cpu().numpy(); E.eval_calls -= len(x)   # same samples: do not double count
    e_ref = E(test, eval=True).view(-1).cpu().numpy(); E.eval_calls -= len(test)
    d_gen = pair_dists(x, n_p, n_d).cpu().numpy(); d_ref = pair_dists(test, n_p, n_d).cpu().numpy()
    wn = w.cpu().numpy()
    wd = np.repeat(wn, d_gen.shape[1])
    tvd_e, out_e = tvd_hist(e_gen, e_ref)
    tvd_e_is, _ = tvd_hist(e_gen, e_ref, w=wn)
    tvd_d, _ = tvd_hist(d_gen.ravel(), d_ref.ravel())
    tvd_d_is, _ = tvd_hist(d_gen.ravel(), d_ref.ravel(), w=wd)
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.multinomial(w.float().cpu(), len(x), replacement=True, generator=g).to(dev)
    row = {"tvd_d": tvd_d, "tvd_e": tvd_e, "w2": w2(x, test), "tvd_d_is": tvd_d_is, "tvd_e_is": tvd_e_is,
           "w2_is": w2(x[idx], test), "ess": ess, "energy_out_of_range": out_e,
           "mean_e": float(np.median(e_gen)), "mean_e_ref": float(np.median(e_ref))}
    if reward is not None and reward.e_min is not None:
        mu, sd = reward.predict(x)
        tgt = reward.targets(torch.as_tensor(e_gen, device=dev))
        err = mu - tgt
        row.update({"reward_mae": float(err.abs().median()), "reward_hole_frac": float((err < -10).float().mean()),
                    "reward_std": float(sd.median())})
        et = torch.as_tensor(e_ref, device=dev)   # coverage diagnostics: 'onp' = the sampler's own samples, 'eq' = never queried
        mu_r, sd_r = reward.predict(test)
        for tag, m_, s_, t_ in (("onp", mu, sd, tgt), ("eq", mu_r, sd_r, reward.targets(et))):
            row.update(calibration_stats(m_, s_, t_, prefix=f"cal_{tag}_"))
    return row


def calibration_stats(mu, sd, target, prefix="", big=5.0):
    """1/2-sigma coverage, Spearman(sigma, |err|), AUROC of sigma for |err| > big, median |err| and bias."""
    from scipy.stats import spearmanr
    err = (mu - target).double()
    ae, s = err.abs().cpu().numpy(), sd.double().clamp_min(1e-12).cpu().numpy()
    z = ae / s
    out = {prefix + "mae": float(np.median(ae)), prefix + "bias": float(err.median()),
           prefix + "cov1": float((z <= 1).mean()), prefix + "cov2": float((z <= 2).mean()),
           prefix + "rho_sigma_err": float(spearmanr(s, ae).correlation) if len(ae) > 2 else float("nan")}
    pos = ae > big
    if 0 < pos.sum() < len(pos):
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        out[prefix + "auroc"] = float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
    else:
        out[prefix + "auroc"] = float("nan")
    return out


# ----------------------------------------------------------------------------------------------- main loop
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=list(SYSTEMS), default="dw4")
    ap.add_argument("--n_iter", type=int, default=None, help="default: the official config")
    ap.add_argument("--budget", type=int, default=None, help="training true-energy calls")
    ap.add_argument("--n_init", type=int, default=512, help="terminal states labelled at iteration 0 (<= batch)")
    ap.add_argument("--k_query", type=int, default=None, help="queries per round (default: spread the budget evenly)")
    ap.add_argument("--query_every", type=int, default=10)
    ap.add_argument("--kappa", type=float, default=1.0, help="fixed kappa, used when --kappa_schedule is not given")
    ap.add_argument("--kappa_schedule", default=None,
                    choices=["zero", "const", "switch", "switch25", "switch75", "linear", "cosine"],
                    help="kappa_k = kappa_sign*kappa0*f(k/K), k = it // query_every, "
                         "K = n_iter // query_every (see boltzmann/kappa_schedule.py). None: --kappa")
    ap.add_argument("--kappa0", type=float, default=1.0)
    ap.add_argument("--kappa_switch_frac", type=float, default=0.5,
                    help="kappa_schedule switch: round fraction at which kappa turns off")
    ap.add_argument("--kappa_sign", type=float, default=1.0, choices=[1.0, -1.0])
    ap.add_argument("--n_grad", type=int, default=None,
                    help="GP derivative observations: the n_grad lowest-energy points below the compression "
                         "knee also carry their force. Default: N_GRAD_DEFAULT. 0 disables it.")
    ap.add_argument("--gp_points", type=int, default=4000, help="conditioning subset size (lowest-energy + most recent)")
    ap.add_argument("--gp_refit_every", type=int, default=1000, help="refit hyper-parameters after this many new observations")
    ap.add_argument("--margin", type=float, default=100.0, help="energy compression margin")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--n_eval", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out_dir", default="results/mbvgs")
    a = ap.parse_args(argv)
    if a.n_grad is None:
        a.n_grad = N_GRAD_DEFAULT[a.system]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    cfg_path, test_path = SYSTEMS[a.system]
    cfg = instantiate_numbers(yaml.safe_load(open(os.path.join(VGS_DIR, cfg_path))))
    cfg["energy_model"]["data_path"] = None
    sampler = instantiate(cfg["sampler"]).to(dev)
    # the vendored class keeps alpha_tilda/sigma_tilda/terminal_var as plain tensors: move them too
    for k in ("alpha_tilda", "sigma_tilda", "terminal_var"):
        if isinstance(getattr(sampler, k, None), torch.Tensor):
            setattr(sampler, k, getattr(sampler, k).to(dev))
    E = Counted(instantiate(cfg["energy_model"]).to(dev), dev)
    n_p, n_d = sampler.value.n_particles, sampler.value.n_dim
    test = remove_mean(torch.tensor(np.load(os.path.join(VGS_DIR, test_path)), dtype=torch.float32), n_p, n_d).to(dev)
    tr = cfg["training"]
    n_iter = a.n_iter or tr["n_iter"]

    run_dir = os.path.join(a.out_dir, a.system, "surrogate", f"{a.tag}_seed{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    json.dump({**vars(a), "vgs_config": cfg}, open(os.path.join(run_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(run_dir, "log.jsonl"), "w")

    want_force = bool(a.n_grad)
    reward = GPReward(n_p, n_d, dev, margin=a.margin, kappa=a.kappa, m=a.gp_points,
                      refit_every=a.gp_refit_every, recondition=True, n_grad=a.n_grad)
    if a.k_query is None:
        rounds = max(1, n_iter // a.query_every)
        spare = None if a.budget is None else a.budget - a.n_init
        a.k_query = 16 if spare is None else max(0, -(-spare // rounds))
    print(f"surrogate: n_init {a.n_init}, k_query {a.k_query} every {a.query_every} iterations", flush=True)

    t0 = time.time()
    stop = None
    _kf = None
    if a.kappa_schedule is not None:
        _kK = max(1, n_iter // a.query_every)
        _kf = open(os.path.join(run_dir, "kappa.csv"), "w"); _kf.write("round,iter,calls,kappa\n")
    for it in range(n_iter):
        if _kf is not None and it % a.query_every == 0:
            reward.kappa = kappa_schedule_value(a.kappa_schedule, it // a.query_every, _kK, a.kappa0,
                                                a.kappa_sign, a.kappa_switch_frac)
            _kf.write(f"{it // a.query_every},{it},{E.train_calls},{reward.kappa}\n"); _kf.flush()
        d = sampler.sample(tr["batch_size"], dev, noise_scale=tr["noise_scale"])
        xT = remove_mean(d["sample"].detach(), n_p, n_d)
        left = (a.budget - E.train_calls) if a.budget is not None else 10 ** 12
        known_idx, known_e = [], []
        if it == 0:
            k = min(a.n_init, left, len(xT))
            e0, g0 = label(E, xT[:k], want_force)
            reward.add(xT[:k], e0, g0); known_idx.append(torch.arange(k, device=dev)); known_e.append(e0)
            reward.fit(force_refit=True)
        if it > 0 and it % a.query_every == 0 and left > 0 and a.k_query > 0:
            k = min(a.k_query, left, len(xT))
            cand = xT
            perm = torch.randperm(len(cand), device=dev)   # candidate order; keeps the RNG stream of the stored runs
            _, sd = reward.predict(cand[perm])
            idx = perm[sd.argsort(descending=True)[:k]]   # maxvar: the k largest GP sigma
            eq, gq = label(E, cand[idx], want_force)
            reward.add(cand[idx], eq, gq)
            known_idx.append(idx); known_e.append(eq)
            reward.fit()
        elif it > 0 and it % a.query_every == 0:
            reward.fit()                                   # budget spent: keep the posterior current
        if known_idx:
            ki, ke = torch.cat(known_idx), reward.targets(torch.cat(known_e))

            def energy_fn(x, ki=ki, ke=ke):              # labelled trajectories get their true (compressed) energy
                r = reward.reward_energy(x).clone()
                r[ki, 0] = ke
                return r
        else:
            energy_fn = reward.reward_energy
        dtrain = sampler.value_update_step_TD_lambda(d, energy=energy_fn, n_update=tr["n_update"],
                                                     TD_lambda=tr.get("TD_lambda", 0.0),
                                                     train_batch_size=tr.get("train_batch_size"))
        if it % a.eval_every == 0 or it == n_iter - 1:
            row = {"iter": it, "train_calls": E.train_calls, "time": time.time() - t0, "energy_seconds": E.seconds,
                   "v_loss": float(dtrain["value/v_loss_avg_"]),
                   **evaluate(sampler, E, test, n_p, n_d, a.n_eval, reward, a.seed)}
            row["n_obs"] = len(reward.e)
            row["kappa_now"] = float(reward.kappa)
            row.update({k: v for k, v in reward.state().items()
                        if k.startswith("gp_") or k == "n_grad_obs" or k == "n_refit"})
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    row = {"iter": it, "final": 1, "stop": stop, "train_calls": E.train_calls, "time": time.time() - t0,
           **{k: v for k, v in reward.state().items()
              if k.startswith("gp_") or k in ("n_grad_obs", "n_refit")},
           **evaluate(sampler, E, test, n_p, n_d, a.n_eval, reward, a.seed)}
    if _kf is not None:
        _kf.close()
    log.write(json.dumps(row) + "\n"); log.close()
    json.dump(row, open(os.path.join(run_dir, "final.json"), "w"))
    print("FINAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == "__main__":
    main()
