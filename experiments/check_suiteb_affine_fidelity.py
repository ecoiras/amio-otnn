#!/usr/bin/env python3
"""
Suite B surrogate fidelity, including the affine diagnostic (Table 3)
====================================================================
Table 3's affine diagnostic (Pearson r_P and affine-corrected R^2 = max(r_P, 0)^2 under
static 4-bit PTQ) was computed on separately trained surrogates (Control D in
test4_controls.py), not on the surrogates optimized in Suite B. The Suite B models
were not saved, so this script rebuilds them exactly as jgo_phase1_experiments.py
does (train_surrogate: same data, seed and training; QuantizedMLP: same 4-bit
calibration) and reports, on one common set of 4,000 validation points:

    Float32 and 4-bit:  R^2, Pearson r_P, Spearman rho_S, affine-corrected R^2

Rebuild check: train_surrogate() returns the Float32 R^2 on its own 2,000 held-out
points, which Suite B logged in results/results_jgo.json. The script compares the two;
an exact match (to 1e-6) shows the rebuilt surrogates are the ones Suite B optimized. GPU
non-determinism or a different PyTorch version can break the match, so the PyTorch and
CUDA versions are recorded in the output.

Usage (from the repository root):
    python experiments/check_suiteb_affine_fidelity.py            -> results/suiteb_fidelity.json
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jgo_phase1_experiments as exp  # noqa: E402

SPECS = [  # exactly as run_suite_b() in jgo_phase1_experiments.py
    ("Hartmann-6D", 6, exp.make_hartmann_6d_fn, 2500),
    ("HeatSources-8D", 8, exp.make_heat_8d_fn, 6000),
    ("RobotArm-10D", 10, exp.make_robot_arm_10d_fn, 8000),
    ("AntennaArray-12D", 12, exp.make_antenna_array_12d_fn, 10000),
]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(1.0 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    r_p = float(pearsonr(y_true, y_pred).statistic)
    return {"r2": r2, "pearson": r_p, "spearman": float(spearmanr(y_true, y_pred).statistic),
            "affine_r2": float(max(r_p, 0.0) ** 2)}


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Suite B surrogate fidelity incl. affine diagnostic")
    ap.add_argument("--outdir", default=os.path.join(root, "results"))
    ap.add_argument("--suiteb-log", default=os.path.join(root, "results", "results_jgo.json"),
                    help="Suite B log, used to check the rebuilt surrogates against the logged R^2")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = {"device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "python": platform.python_version()}
    print("Environment:", env)

    logged = {}
    if os.path.exists(args.suiteb_log):
        tasks = json.load(open(args.suiteb_log, encoding="utf-8"))["suite_b"]["tasks"]
        logged = {v["benchmark"]: v["r2"] for v in tasks.values() if v.get("regime") == "Float32"}

    t0 = time.perf_counter()
    out = {"environment": env, "validation": "4000 scrambled Sobol points, seed 999 (as check_p0_split_and_spearman.py)",
           "tasks": {}}
    hdr = f"{'Benchmark':<18} | {'F32 R2':>7} {'r_P':>6} {'rho':>6} | {'4b R2':>7} {'r_P':>6} {'rho':>6} {'aff R2':>7} | rebuild check"
    print(hdr); print("-" * len(hdr))
    for name, d, factory, n_train in SPECS:
        f_true = factory(device)
        model, r2_heldout, X_tr, _ = exp.train_surrogate(f_true, d, n_train, device)
        q_model = exp.QuantizedMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()
        X_val = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=999).draw(4000).to(device)
        with torch.no_grad():
            y = f_true(X_val).cpu().numpy()
            m32 = metrics(y, model(X_val).cpu().numpy())
            m4 = metrics(y, q_model(X_val).cpu().numpy())
        ref = logged.get(name)
        check = {"f32_r2_heldout_rebuilt": float(r2_heldout), "f32_r2_heldout_logged": ref,
                 "matches_logged": None if ref is None else bool(abs(r2_heldout - ref) < 1e-6)}
        out["tasks"][name] = {"d": d, "n_train": n_train, "float32": m32, "q4": m4, "rebuild_check": check}
        status = "no log" if ref is None else (f"MATCH ({r2_heldout:.6f})" if check["matches_logged"]
                                               else f"DIFFERS: rebuilt {r2_heldout:.6f} vs logged {ref:.6f}")
        print(f"{name:<18} | {m32['r2']:7.3f} {m32['pearson']:6.3f} {m32['spearman']:6.3f} | "
              f"{m4['r2']:7.3f} {m4['pearson']:6.3f} {m4['spearman']:6.3f} {m4['affine_r2']:7.3f} | {status}")

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "suiteb_fidelity.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    n_match = sum(bool(t["rebuild_check"]["matches_logged"]) for t in out["tasks"].values())
    print(f"\nRebuilt surrogates matching the Suite B log: {n_match}/{len(SPECS)}")
    print(f"Done in {time.perf_counter() - t0:.1f}s. Saved -> {path}")


if __name__ == "__main__":
    main()
