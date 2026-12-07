"""Best-training-point baseline for the surrogate suites.

For every surrogate task, the training set is the first n_train points of a scrambled
Sobol sequence (seed 7), evaluated with the noise-free benchmark function. This script
rebuilds those sets exactly (no GPU or trained model needed) and reports the largest
true objective value among them: the score of simply returning the best design already
in the training data. Picking by the noisy training labels can only do as well or worse,
so these values are an upper bound on that baseline.

Usage:  python experiments/check_best_training_point.py  ->  results/best_training_point.json
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jgo_phase1_experiments as p1  # noqa: E402
import test2_depth_and_highdim as t2  # noqa: E402


def best_true(f_true, d, n_train):
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
    X_tr = sobol.draw(n_train)
    with torch.no_grad():
        y = f_true(X_tr)
    j = int(torch.argmax(y))
    x = X_tr[j]
    bnd = int(((x < 0.01) | (x > 0.99)).sum())  # same 1% wall band as the paper's Bnd metric on [0,1]^d
    return float(y[j]), bnd


if __name__ == "__main__":
    dev = torch.device("cpu")
    specs = [
        # name, d, f_true, n_train, used in
        ("Hartmann-6D", 6, p1.make_hartmann_6d_fn(dev), 2500, "Suite B, Test 1, Test 3 (MILP)"),
        ("HeatSources-8D", 8, p1.make_heat_8d_fn(dev), 6000, "Suite B"),
        ("RobotArm-10D", 10, p1.make_robot_arm_10d_fn(dev), 8000, "Suite B, Test 1, Test 2 (ResMLP), Test 3 (MILP)"),
        ("AntennaArray-12D", 12, p1.make_antenna_array_12d_fn(dev), 10000, "Suite B, Test 1, Test 2 (ResMLP), Test 3 (MILP)"),
        ("RobotArm-20D", 20, t2.make_robot_arm_fn(20, dev), 15000, "Test 2"),
        ("AntennaArray-32D", 32, t2.make_antenna_array_fn(32, dev), 20000, "Test 2"),
    ]
    out = {}
    for name, d, f, n, used in specs:
        val, bnd = best_true(f, d, n)
        out[name] = {"d": d, "n_train": n, "best_true_in_training_set": val, "bnd": bnd, "used_in": used}
        print(f"{name:18s} n_train={n:6d}  best true value in training set = {val:.4f}  bnd={bnd}   ({used})")
    (HERE.parent / "results" / "best_training_point.json").write_text(json.dumps(out, indent=2))
