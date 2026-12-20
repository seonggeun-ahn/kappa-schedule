# Optimization for AI (Fall 2026) — Team 01 course project

Code, configuration files and stored results for the Team 01 course project. The method, results and
discussion are in the submitted report (`Team_01_report.pdf`). This README covers setup and how to reproduce
every experiment, table and figure in the report.

## Contents

```
src/sampling_surrogate/        model library (installed with pip install -e .)
experiments/
  run/toy2d.py                 driver for the 2-D task (25GMM)
  boltzmann/mbvgs.py           driver for the particle task (DW4)
  boltzmann/kappa_schedule.py  per-round schedule of the --kappa coefficient
  boltzmann/gp_surrogate.py, lib/metrics2d.py
  external/vgs_official/       third-party sampler code and configs (MIT License, see its LICENSE)
  course_opt/
    run_sweep.sh               runs a set of arms x seeds (restart-safe)
    make_figures.sh            rebuilds every table and figure from stored results
    analyze.py, paired.py, limitations.py, fig5_switch_time.py, toy_bias.py, fig_loop.py
    figs/                      figures used in the report
    table_*.md, paired_*.md    tables used in the report
  results/course_opt/<task>/<arm>/seed<s>/
    config.json  final.json  log.jsonl  kappa.csv  curve.csv  final_samples.npy
```

## Setup

Python ≥ 3.10 and one CUDA GPU (the smoke test also runs on CPU).

```bash
conda create -n team01 python=3.11 -y && conda activate team01
pip install torch --index-url https://download.pytorch.org/whl/cu128   # choose the wheel for your CUDA
pip install -r requirements.txt       # pinned versions used for all runs
pip install -e .
```

## Reproduce

All commands run from `experiments/`.

**Smoke test** (about 1 min on CPU):

```bash
cd experiments
python run/toy2d.py --energy 25gmm --cond maxvar --budget 200 --n_iter 20 --query_every 10 \
  --eval_every 20 --n_eval 500 --n_grid 30 --kappa_schedule linear --device cpu \
  --tag smoke --out_dir /tmp/team01_smoke
```

**A single run** with the main protocol (2000 calls, 100 rounds of 19, 3000 iterations):

```bash
python run/toy2d.py --energy 25gmm --cond maxvar --budget 2000 --n_iter 3000 --query_every 30 --n_init 128 \
  --eval_every 300 --n_eval 5000 --n_grid 30 --save_final_samples 1 \
  --kappa_schedule switch --kappa_switch_frac 0.5 --kappa0 1 --seed 0 --tag switch --out_dir /tmp/team01_run
```

Schedule options: `--kappa_schedule {zero,const,switch,linear,cosine}`, `--kappa0` (scale),
`--kappa_switch_frac` (switch round as a fraction of the number of rounds), `--kappa_sign {1,-1}`.
The value used in each round is written to `kappa.csv`.

**All experiments in the report.** Each arm × seed is one run; finished runs are skipped on restart.
`arm_args()` in `course_opt/run_sweep.sh` lists the exact options of every arm.

```bash
# main comparison and switch time (5 seeds): 30 runs
TASK=25gmm ARMS="zero const switch linear switch25 switch75" SEEDS="0 1 2 3 4" PAR=8 bash course_opt/run_sweep.sh
# DW4 pilot (3 seeds): 12 runs
TASK=dw4 ARMS="zero const switch linear" SEEDS="0 1 2" PAR=4 bash course_opt/run_sweep.sh
# follow-up arms (5 seeds): 15 runs
TASK=25gmm ARMS="zero_unif const_unif opt_const" SEEDS="0 1 2 3 4" PAR=6 bash course_opt/run_sweep.sh
# additional follow-up arms (3 seeds): 6 runs
TASK=25gmm ARMS="opt_unif opt_linear" SEEDS="0 1 2" PAR=6 bash course_opt/run_sweep.sh
```

Results are written to `experiments/results/course_opt/<task>/<arm>/seed<s>/`. Set `GPU=<id>` to choose the
device and `PY=<python>` to choose the interpreter.

Run time on one RTX PRO 4500 (32 GB): a 25GMM run took 55–140 min with 6–15 runs sharing the GPU; a DW4 run
took 11–20 min with 4 runs sharing it.

**Tables and figures** from the stored results (CPU only, a few seconds):

```bash
bash course_opt/make_figures.sh
```

This writes `course_opt/figs/*.png`, `course_opt/table_25gmm.md`, `table_dw4.md`, `table_limitations.md`,
`paired_25gmm.md` and `paired_dw4.md`.

## Metrics

Computed on 5000 samples (2000 for DW4) drawn after the last iteration (`lib/metrics2d.py` and
`boltzmann/mbvgs.py`):

- grid TVD: total variation between 2-D histograms of samples and target on a 30 × 30 grid (main metric)
- energy TVD: total variation between energy histograms
- W2: 2-Wasserstein distance between sample sets
- coverage: number of the 25 mixture components that receive samples
- GP RMSE: model mean against the true energy on a grid
- DW4: TVD of the inter-particle distance histogram, energy TVD, W2
