#!/usr/bin/env python3
"""
Fast Add-On Check (20 seeds, same seed schedule as jgo_phase1_experiments.py):
  1. Tests eigenvector valley splitting for p=0 and p=2 on Suite A (modularity check)
  2. Computes Spearman rank correlation rho alongside R^2 for the 4-bit PTQ surrogates
     in Suite B (explaining why optimizers succeed even when scale shift makes R^2 < 0).
"""

import json
import os
import time
import numpy as np
from scipy.stats import spearmanr
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402

import jgo_phase1_experiments as exp


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [101 + 17 * i for i in range(20)]
    outdir = "jgo_results"
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()

    print(f"Running modular split check (p=0, p=2) + 4-bit Spearman rho on {device} (20 seeds)...\n")

    # ------------------------------------------------------------------
    # Part 1: Suite A modular splitting check for p=0 and p=2
    # ------------------------------------------------------------------
    heat_fn = exp.make_heat_8d_fn(device)
    benchmarks = [
        exp.make_deceptive_bifunnel_6d(device),
        exp.make_exact_twinpeaks_8d(device),
        ("ExactHeat24Modes-8D", 8, heat_fn, torch.zeros(8, device=device), torch.ones(8, device=device), 1.0, 0.97),
        exp.make_shifted_rastrigin_8d(device),
        exp.make_shifted_ackley_10d(device),
        exp.make_shifted_rosenbrock_5d(device),
    ]

    split_results = {"seeds": seeds, "benchmarks": {}}
    print("=" * 86)
    print("MODULAR VALLEY-SPLITTING CHECK: AMIO (p=0, Split) & AMIO (p=2, Split) [20 seeds]")
    print("=" * 86)
    print(f"{'Benchmark':<22} | {'p=0 Split (mean+/-std, succ)':<28} | {'p=2 Split (mean+/-std, succ)':<28}")
    print("-" * 86)

    for b_name, d, fn, low, high, true_max, succ_thr in benchmarks:
        b_out = {}
        for p_val, label in [(0.0, "AMIO (p=0, Split)"), (2.0, "AMIO (p=2, Split)")]:
            vals, splits, ms_list = [], [], []
            for sd in seeds:
                r = exp.amio_optimize(fn, low, high, p=p_val, max_branches=6, n_iters=45, n_samples=4096, seed=sd)
                with torch.no_grad():
                    yt = float(fn(r["x"].unsqueeze(0)).item())
                vals.append(yt)
                splits.append(int(r["splits"]))
                ms_list.append(float(r["ms"]))
            b_out[label] = {
                "true": vals,
                "splits": splits,
                "ms": ms_list,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "succ": int(sum(v >= succ_thr for v in vals)),
                "avg_splits": float(np.mean(splits)),
            }
        split_results["benchmarks"][b_name] = b_out
        s0 = b_out["AMIO (p=0, Split)"]
        s2 = b_out["AMIO (p=2, Split)"]
        c0 = f"{s0['mean']:.3f}+/-{s0['std']:.3f} ({s0['succ']:>2}/20, sp={s0['avg_splits']:.1f})"
        c2 = f"{s2['mean']:.3f}+/-{s2['std']:.3f} ({s2['succ']:>2}/20, sp={s2['avg_splits']:.1f})"
        print(f"{b_name:<22} | {c0:<28} | {c2:<28}")

    # ------------------------------------------------------------------
    # Part 2: Spearman rank correlation rho for Float32 & 4-bit PTQ MLPs
    # ------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("SURROGATE FIDELITY CHECK: Validation R^2 vs. Spearman Rank Correlation rho")
    print("=" * 86)
    print(f"{'Benchmark':<18} | {'Float32 R^2':>11} | {'Float32 rho':>11} | {'4-bit R^2':>11} | {'4-bit rho':>11}")
    print("-" * 74)

    specs = [
        ("Hartmann-6D", 6, exp.make_hartmann_6d_fn(device), 2500),
        ("HeatSources-8D", 8, exp.make_heat_8d_fn(device), 6000),
        ("RobotArm-10D", 10, exp.make_robot_arm_10d_fn(device), 8000),
        ("AntennaArray-12D", 12, exp.make_antenna_array_12d_fn(device), 10000),
    ]
    fidelity = {}
    for b_name, d, f_true, n_train in specs:
        model, r2_f32, X_tr, _ = exp.train_surrogate(f_true, d, n_train, device)
        q_model = exp.QuantizedMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()

        sobol_val = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=999)
        X_val = sobol_val.draw(4000).to(device)
        with torch.no_grad():
            y_true = f_true(X_val).cpu().numpy()
            y_f32 = model(X_val).cpu().numpy()
            y_q4 = q_model(X_val).cpu().numpy()

        rho_f32 = float(spearmanr(y_true, y_f32).statistic)
        rho_q4 = float(spearmanr(y_true, y_q4).statistic)
        r2_q4 = float(1.0 - np.sum((y_q4 - y_true) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        fidelity[b_name] = {
            "f32_r2": float(r2_f32), "f32_spearman": rho_f32,
            "q4_r2": r2_q4, "q4_spearman": rho_q4,
        }
        print(f"{b_name:<18} | {r2_f32:11.4f} | {rho_f32:11.4f} | {r2_q4:11.4f} | {rho_q4:11.4f}")

    out_path = os.path.join(outdir, "p0_split_and_spearman.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(run_env.record({"split_check": split_results, "fidelity": fidelity}), fh, indent=2)
    print(f"\nDone in {(time.perf_counter() - t0):.1f}s. Saved -> {out_path}")


if __name__ == "__main__":
    main()
