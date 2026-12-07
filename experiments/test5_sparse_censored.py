#!/usr/bin/env python3
"""
Test 5: Sparse and Top-Censored Training Data
=============================================
On dense Sobol training sets, several Suite B surrogates are hard to beat by any
optimizer: the best design already in the training set is close to the true
maximum. This test asks whether the optimizers add value over the data when the
training set is smaller and/or has its best designs removed (Design-Bench-style
top-censoring).

For every task, training-set size n and censoring fraction c:
  1. Draw ceil(n / (1 - c)) scrambled Sobol points (seed 7 + replicate), label them
     with the true function plus 2.5% Gaussian noise (as in Suite B), and drop the
     top c fraction by observed label, leaving n training points.
  2. Train the Suite B 128x3 ReLU MLP on them (same optimizer, epochs and seed).
  3. Run the Suite B solvers (same settings) on the surrogate over [0, 1]^d.
  4. Record each solver's true value, surrogate value, boundary hits and OOD ratio,
     and two references that need no optimizer:
       - best_obs_true: true value of the training point with the best observed label
       - best_true_in_train: best true value among the training points
     The quantity of interest is each solver's gain over best_obs_true.

Censoring is strong on these benchmarks: removing the top 2% already lowers the
best training design a lot, and at 25% only a small fraction of the true maximum
remains (e.g. Hartmann-6D: 0.31 of 3.32), so the default grid stops at 10%.

Solvers and their settings are imported from jgo_phase1_experiments.py, so they
are identical to Suite B (Float32 only).

Usage:
  Default grid, 10 seeds (Hartmann-6D, RobotArm-10D, AntennaArray-12D;
  n in {300, 1000, 3000}; c in {0, 0.02, 0.10}):
      python experiments/test5_sparse_censored.py --outdir results
  Fast check (3 seeds):
      python experiments/test5_sparse_censored.py --quick
  Custom grid:
      python experiments/test5_sparse_censored.py --tasks Hartmann-6D --n-train 500 2000 \\
          --censor 0 0.2 --seeds 10 --surrogate-reps 3
  Skip the slow CPU-managed CMA-ES:
      python experiments/test5_sparse_censored.py --no-cmaes
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgo_phase1_experiments as p1  # noqa: E402

TASKS = {
    # name: (d, factory, true maximum or None)
    "Hartmann-6D": (6, p1.make_hartmann_6d_fn, 3.3224),
    "HeatSources-8D": (8, p1.make_heat_8d_fn, 1.0000),
    "RobotArm-10D": (10, p1.make_robot_arm_10d_fn, 0.9900),
    "AntennaArray-12D": (12, p1.make_antenna_array_12d_fn, 0.9524),
}

METHODS = ["AMIO (p=1)", "AMIO-Robust", "CE (top-10%)", "CBO (aniso)", "CMA-ES (6-st)", "Adam (64-st)", "Sobol"]


def build_training_set(f_true, d: int, n_train: int, censor: float, rep: int, device):
    """Sobol pool -> noisy labels -> drop the top `censor` fraction -> n_train points."""
    n_pool = int(math.ceil(n_train / (1.0 - censor)))
    X_pool = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7 + rep).draw(n_pool).to(device)
    gen = torch.Generator(device="cpu").manual_seed(1000 + rep)
    with torch.no_grad():
        y_clean = f_true(X_pool)
        noise = torch.randn(n_pool, generator=gen).to(device)
        y_obs = y_clean + 0.025 * y_clean.std().item() * noise
    keep = torch.argsort(y_obs)[:n_train]  # lowest n_train observed labels
    return X_pool[keep], y_obs[keep], y_clean[keep]


def train_mlp(X_tr: torch.Tensor, y_tr: torch.Tensor, d: int, epochs: int = 450) -> nn.Module:
    """Same training recipe as jgo_phase1_experiments.train_surrogate."""
    torch.manual_seed(7)
    model = p1.SurrogateMLP(d, width=128).to(X_tr.device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.mse_loss(model(X_tr), y_tr).backward()
        opt.step()
        sched.step()
    return model.eval()


def run_solvers(f_opt, low, high, sd: int, use_cmaes: bool):
    r_amio = p1.amio_optimize(f_opt, low, high, p=1.0, max_branches=4, n_iters=40, n_samples=4096, r_min=0.0, seed=sd)
    r_rob = p1.amio_optimize(f_opt, low, high, p=1.0, max_branches=4, n_iters=40, n_samples=4096, r_min=0.20, seed=sd)
    x_ce, ms_ce = p1.cross_entropy_optimize(f_opt, low, high, n_iters=40, n_samples=4096, seed=sd)
    x_cbo, ms_cbo = p1.cbo_optimize(f_opt, low, high, n_iters=40, n_particles=4096, seed=sd)
    runs = [
        ("AMIO (p=1)", r_amio["x"], r_amio["ms"]),
        ("AMIO-Robust", r_rob["x"], r_rob["ms"]),
        ("CE (top-10%)", x_ce, ms_ce),
        ("CBO (aniso)", x_cbo, ms_cbo),
    ]
    if use_cmaes:
        x_cma, ms_cma = p1.multistart_cmaes(f_opt, low, high, n_restarts=6, max_evals_total=48_000, seed=sd)
        runs.append(("CMA-ES (6-st)", x_cma, ms_cma))
    x_adam, ms_adam = p1.multistart_adam(f_opt, low, high, n_starts=64, n_steps=200, lr=0.03, seed=sd)
    x_sob, ms_sob = p1.sobol_baseline(f_opt, low, high, n_evals=r_amio["evals"], seed=sd)
    runs += [("Adam (64-st)", x_adam, ms_adam), ("Sobol", x_sob, ms_sob)]
    return runs


def run_cell(task: str, n_train: int, censor: float, seeds: List[int], reps: int, use_cmaes: bool, device) -> Dict:
    d, factory, true_max = TASKS[task]
    f_true = factory(device)
    low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
    X_val = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=11).draw(4000).to(device)
    with torch.no_grad():
        y_val = f_true(X_val)

    cell = {"task": task, "d": d, "n_train": n_train, "censor": censor, "true_max": true_max,
            "seeds": seeds, "replicates": []}
    for rep in range(reps):
        X_tr, y_obs, y_clean = build_training_set(f_true, d, n_train, censor, rep, device)
        model = train_mlp(X_tr, y_obs, d)
        with torch.no_grad():
            pred = model(X_val)
            r2 = 1.0 - ((pred - y_val) ** 2).sum().item() / ((y_val - y_val.mean()) ** 2).sum().item()
            ref_nn = torch.cdist(X_val[:512], X_tr).min(dim=-1).values.median().item()
        best_obs_true = float(y_clean[torch.argmax(y_obs)])
        rec = {"rep": rep, "r2": float(r2), "ref_nn": float(ref_nn),
               "best_obs_true": best_obs_true, "best_true_in_train": float(y_clean.max()),
               "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in METHODS}}
        for sd in seeds:
            for m_name, x_sol, ms in run_solvers(model, low, high, sd, use_cmaes):
                if x_sol is None:
                    continue
                with torch.no_grad():
                    md = rec["methods"][m_name]
                    md["true"].append(float(f_true(x_sol.unsqueeze(0)).item()))
                    md["surr"].append(float(model(x_sol.unsqueeze(0)).item()))
                    md["bnd"].append(int(((x_sol < 0.01) | (x_sol > 0.99)).sum().item()))
                    md["ood"].append(float(torch.cdist(x_sol.unsqueeze(0), X_tr).min().item()) / ref_nn)
                    md["ms"].append(float(ms))
        cell["replicates"].append(rec)
    return cell


def print_cell(cell: Dict) -> None:
    reps = cell["replicates"]
    ref = np.mean([r["best_obs_true"] for r in reps])
    r2 = np.mean([r["r2"] for r in reps])
    print(f"\n--- {cell['task']} | n={cell['n_train']} | censor={cell['censor']:.2f} | "
          f"R^2={r2:.3f} | best training design (by label)={ref:.4f} | true max={cell['true_max']}")
    print(f"{'Method':<14} | {'f_true mean +/- std':>20} | {'gain vs data':>12} | {'beats data':>10} | {'Bnd':>4} | {'OODx':>5}")
    for m in METHODS:
        vals, gains, bnd, ood = [], [], [], []
        for r in reps:
            md = r["methods"][m]
            vals += md["true"]; bnd += md["bnd"]; ood += md["ood"]
            gains += [v - r["best_obs_true"] for v in md["true"]]
        if not vals:
            continue
        print(f"{m:<14} | {np.mean(vals):9.4f} +/- {np.std(vals):7.4f} | {np.mean(gains):+12.4f} | "
              f"{sum(g > 0 for g in gains):>4}/{len(gains):<5} | {np.mean(bnd):4.1f} | {np.mean(ood):5.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Test 5: sparse and top-censored training data")
    ap.add_argument("--tasks", nargs="+", default=["Hartmann-6D", "RobotArm-10D", "AntennaArray-12D"], choices=list(TASKS))
    ap.add_argument("--n-train", nargs="+", type=int, default=[300, 1000, 3000])
    ap.add_argument("--censor", nargs="+", type=float, default=[0.0, 0.02, 0.10])
    ap.add_argument("--seeds", type=int, default=10, help="optimizer seeds per surrogate")
    ap.add_argument("--surrogate-reps", type=int, default=1, help="independent training sets per cell")
    ap.add_argument("--quick", action="store_true", help="3 optimizer seeds")
    ap.add_argument("--no-cmaes", action="store_true", help="skip CPU-managed CMA-ES (slow)")
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()
    if any(not 0.0 <= c < 1.0 for c in args.censor):
        ap.error("--censor values must be in [0, 1)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(3 if args.quick else args.seeds))
    use_cmaes = (not args.no_cmaes) and p1.HAS_CMAES
    print(f"Device: {device} | seeds: {len(seeds)} | surrogate reps: {args.surrogate_reps} | CMA-ES: {use_cmaes}")

    t0 = time.perf_counter()
    cells = []
    for task in args.tasks:
        for n in args.n_train:
            for c in args.censor:
                cell = run_cell(task, n, c, seeds, args.surrogate_reps, use_cmaes, device)
                print_cell(cell)
                cells.append(cell)

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "test5_sparse_censored.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(run_env.record({"device": str(device), "methods": METHODS, "cells": cells}), fh, indent=1)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s. Saved -> {out_path}")


if __name__ == "__main__":
    main()
