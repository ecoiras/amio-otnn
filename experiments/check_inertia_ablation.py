#!/usr/bin/env python3
"""
Side Check: Threshold Inertia (h-Inertia) & Centroid Momentum (mu-Inertia) Ablation
===================================================================================
Tests whether adding inertia to the threshold level h_i and/or the centroid
trajectory mu_i accelerates convergence in AMIO (p=1) without triggering active-set
starvation or weakening out-of-distribution (OOD) protection on neural surrogates.

Variants compared (all using identical Sobol starts, p=1, mirror reflection):
  1. AMIO-Base          : Standard EMA-smoothed AMIO (beta_h=0, beta_mu=0)
  2. AMIO-hInert(0.6)   : Quantile-capped h-inertia (beta_h=0.6, cap at Q_0.90)
  3. AMIO-hInert(1.5)   : Aggressive quantile-capped h-inertia (beta_h=1.5, cap at Q_0.95)
  4. AMIO-muMom(0.5)    : Heavy-ball momentum on centroid step (beta_mu=0.5)
  5. AMIO-muMom+R1      : Centroid momentum + rank-1 covariance elongation along v_mu
  6. AMIO-Both (h+mu)   : Combined h-inertia (0.6) + centroid momentum (0.5)

Diagnostics reported:
  - f@15   : Early-iteration quality (directly measures convergence acceleration)
  - f@end  : Final quality at iteration T (45 for classical, 40/65 for surrogates)
  - Starve : Mean number of active-set starvation steps per run
  - Bnd    : Boundary hits (for neural surrogate OOD safety check)
  - ms     : GPU wall-clock time

Usage:
  Fast 3-seed check (~15s on CUDA):
      python check_inertia_ablation.py --quick

  Full 10-seed check (~45s on CUDA):
      python check_inertia_ablation.py --seeds 10
"""

import argparse
import json
import os
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn
import torch.nn.functional as F


def sync_time(device: torch.device) -> float:
    """Synchronize CUDA stream before reading high-resolution wall-clock timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def reflect_to_box(X: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Coordinate-wise mirror reflection of arbitrary samples X back into [low, high]."""
    span = (high - low).clamp(min=1e-12)
    rel = (X - low) / span
    mod2 = torch.remainder(rel, 2.0)
    folded = torch.where(mod2 <= 1.0, mod2, 2.0 - mod2)
    return torch.clamp(low + folded * span, low, high)


# ==============================================================================
# 1. Single-Branch AMIO (p=1) with Configurable h-Inertia & Centroid Momentum
# ==============================================================================

@torch.no_grad()
def amio_inertia_optimize(
    f: Callable[[torch.Tensor], torch.Tensor],
    low: torch.Tensor,
    high: torch.Tensor,
    n_iters: int = 45,
    n_samples: int = 4096,
    smooth_alpha: float = 0.70,
    inflation: float = 1.25,
    jitter: float = 1e-6,
    diagonal: bool = False,
    shrinkage: float = 0.0,
    beta_h: float = 0.0,
    q_floor: float = 0.10,
    beta_mu: float = 0.0,
    rank1_weight: float = 0.0,
    snap_iter: int = 15,
    seed: int = 42,
) -> Dict:
    """
    Single-branch AMIO (p=1) for clean isolation of inertia mechanisms:
      - Quantile-capped h-inertia:
          v_h   <- 0.5 * v_h + 0.5 * max(0, h_base - h_prev)
          h_cap <- max(h_base, quantile(y, 1 - q_floor))
          h_next <- min(h_base + beta_h * v_h, h_cap)
        Because both h_base <= h* and quantile(y) <= max(y) <= h*, h_next can
        never overshoot the true supremum h*.
      - Centroid momentum (mu-inertia):
          step <- smooth_alpha * (mu_new - mu)
          v_mu <- beta_mu * v_mu + step
          mu_next <- clamp(mu + v_mu, low, high)
      - Optional rank-1 momentum covariance update:
          cov_next <- cov_sm + rank1_weight * (v_mu @ v_mu^T)  [or v_mu^2 if diag]
    """
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    min_active = max(d + 4, 16) if diagonal else max(2 * d + 2, 16)
    gen = torch.Generator(device=device).manual_seed(seed)

    def weighted_moments(X_sub: torch.Tensor, m_pos: torch.Tensor):
        s = m_pos.sum()
        if s.item() <= 1e-12:
            w = torch.full((X_sub.shape[0],), 1.0 / max(X_sub.shape[0], 1), device=device, dtype=dtype)
        else:
            w = m_pos / s
        mu_w = (w[:, None] * X_sub).sum(dim=0)
        diff = X_sub - mu_w
        if diagonal:
            var = (w[:, None] * (diff ** 2)).sum(dim=0)
            return mu_w, var.clamp(min=rel_jitter)
        cov_w = (diff * w[:, None]).T @ diff
        cov_w = 0.5 * (cov_w + cov_w.T)
        if shrinkage > 0.0:
            cov_w = (1.0 - shrinkage) * cov_w + shrinkage * torch.diag(torch.diag(cov_w))
        return mu_w, cov_w

    # --- Iteration 0: Global Sobol pass ---
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    h0 = y0.mean().item()
    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0

    if active0.sum().item() < min_active:
        mu = 0.5 * (low + high)
        init_var = ((high - low) / 4.0) ** 2
        cov = init_var if diagonal else torch.diag(init_var)
        sc0 = f(mu.unsqueeze(0)).item()
        h = max(h0, sc0)
    else:
        h_int0 = h0 + m0.sum().item() / X0.shape[0]
        mu, cov = weighted_moments(X0[active0], m0[active0])
        mu = torch.clamp(mu, low, high)
        if not diagonal:
            cov = cov + rel_jitter * eye
        sc0 = f(mu.unsqueeze(0)).item()
        h = max(h_int0, sc0)

    best_mu = mu.clone()
    best_sc = sc0
    v_mu = torch.zeros(d, device=device, dtype=dtype)
    v_h = max(0.0, h - h0)
    starve_steps = 0
    snap_mu = best_mu.clone()

    # --- Adaptive Moment Loop ---
    for it in range(1, n_iters + 1):
        Z = torch.randn((n_samples, d), generator=gen, device=device, dtype=dtype)
        if diagonal:
            stds = (inflation * cov).clamp(min=rel_jitter).sqrt()
            X_in = reflect_to_box(mu + Z * stds[None, :], low, high)
        else:
            cov_s = 0.5 * (inflation * cov + inflation * cov.T) + rel_jitter * eye
            eigvals, eigvecs = torch.linalg.eigh(cov_s)
            eigvals = eigvals.clamp(min=rel_jitter)
            X_in = reflect_to_box(mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)

        y = f(X_in)
        m = torch.clamp(y - h, min=0.0)
        active = m > 0

        if active.sum().item() < min_active:
            # Active-set starvation fallback: shrink search window & damp momentum
            starve_steps += 1
            cov = (0.5 * cov).clamp(min=rel_jitter) if diagonal else (0.5 * cov + rel_jitter * eye)
            v_mu = 0.5 * v_mu
            v_h = 0.0
            if it == snap_iter:
                snap_mu = best_mu.clone()
            continue

        X_act, m_act = X_in[active], m[active]
        h_int = h + m.sum().item() / X_in.shape[0]
        mu_new, cov_new = weighted_moments(X_act, m_act)
        mu_new = torch.clamp(mu_new, low, high)
        sc_new = f(mu_new.unsqueeze(0)).item()
        if sc_new > best_sc:
            best_sc = sc_new
            best_mu = mu_new.clone()

        # Centroid update with optional heavy-ball momentum
        step_mu = smooth_alpha * (mu_new - mu)
        if beta_mu > 0.0:
            v_mu = beta_mu * v_mu + step_mu
            mu_next = torch.clamp(mu + v_mu, low, high)
        else:
            v_mu = step_mu
            mu_next = torch.clamp(mu + step_mu, low, high)

        # Covariance EMA + optional rank-1 momentum elongation along v_mu
        if diagonal:
            cov_next = (smooth_alpha * cov_new + (1.0 - smooth_alpha) * cov).clamp(min=rel_jitter)
            if rank1_weight > 0.0:
                cov_next = cov_next + rank1_weight * (v_mu ** 2)
        else:
            cov_next = smooth_alpha * cov_new + (1.0 - smooth_alpha) * cov
            if rank1_weight > 0.0:
                cov_next = cov_next + rank1_weight * torch.outer(v_mu, v_mu)
            cov_next = 0.5 * (cov_next + cov_next.T) + rel_jitter * eye

        sc_next = f(mu_next.unsqueeze(0)).item()
        if sc_next > best_sc:
            best_sc = sc_next
            best_mu = mu_next.clone()

        # Threshold update with optional quantile-capped h-inertia
        h_base = max(h_int, sc_new, sc_next)
        if beta_h > 0.0:
            dh = max(0.0, h_base - h)
            v_h = 0.5 * v_h + 0.5 * dh
            q_val = torch.quantile(y, 1.0 - q_floor).item()
            h_cap = max(h_base, q_val)
            h_next = min(h_base + beta_h * v_h, h_cap)
        else:
            h_next = h_base

        mu, cov, h = mu_next, cov_next, h_next
        if it == snap_iter:
            snap_mu = best_mu.clone()

    return {
        "x_end": best_mu,
        "x_snap": snap_mu,
        "starve": starve_steps,
        "ms": (sync_time(device) - t0) * 1000.0,
    }


# ==============================================================================
# 2. Classical & Neural-Surrogate Benchmarks
# ==============================================================================

def make_shifted_rosenbrock_5d(device: torch.device):
    d = 5
    shift = torch.tensor([0.3, -0.4, 0.2, -0.35, 0.15], device=device)

    def f(X):
        Z = X - shift
        return -torch.sum(100.0 * (Z[:, 1:] - Z[:, :-1] ** 2) ** 2 + (1.0 - Z[:, :-1]) ** 2, dim=-1)

    return {
        "name": "ShiftedRosenbrock-5D",
        "d": d, "f_opt": f, "f_true": f,
        "low": torch.full((d,), -2.0, device=device),
        "high": torch.full((d,), 2.0, device=device),
        "n_iters": 45, "diag": False, "is_surr": False,
    }


def make_shifted_ackley_10d(device: torch.device):
    d = 10
    shift = torch.tensor([1.2, -1.1, 0.9, -1.4, 0.8, -0.7, 1.3, -1.0, 0.6, -1.2], device=device)

    def f(X):
        Z = X - shift
        t1 = -20.0 * torch.exp(-0.2 * torch.sqrt((Z ** 2).mean(dim=-1) + 1e-12))
        t2 = -torch.exp(torch.cos(2.0 * np.pi * Z).mean(dim=-1))
        return -(t1 + t2 + 20.0 + np.e)

    return {
        "name": "ShiftedAckley-10D",
        "d": d, "f_opt": f, "f_true": f,
        "low": torch.full((d,), -5.0, device=device),
        "high": torch.full((d,), 5.0, device=device),
        "n_iters": 45, "diag": False, "is_surr": False,
    }


def make_shifted_rastrigin_8d(device: torch.device):
    d = 8
    shift = torch.tensor([1.1, -0.9, 1.3, -1.2, 0.7, -1.4, 0.8, -0.6], device=device)

    def f(X):
        Z = X - shift
        return -(10.0 * d + (Z ** 2 - 10.0 * torch.cos(2.0 * np.pi * Z)).sum(dim=-1))

    return {
        "name": "ShiftedRastrigin-8D",
        "d": d, "f_opt": f, "f_true": f,
        "low": torch.full((d,), -5.12, device=device),
        "high": torch.full((d,), 5.12, device=device),
        "n_iters": 45, "diag": False, "is_surr": False,
    }


def make_deceptive_bifunnel_6d(device: torch.device):
    d = 6
    c_dec = torch.full((d,), 0.32, device=device)
    c_glob = torch.full((d,), 0.74, device=device)

    def f(X):
        g_dec = 0.75 * torch.exp(-((X - c_dec) ** 2).mean(dim=-1) / (2.0 * 0.18 ** 2))
        g_glob = 1.00 * torch.exp(-((X - c_glob) ** 2).mean(dim=-1) / (2.0 * 0.105 ** 2))
        return torch.maximum(g_dec, g_glob)

    return {
        "name": "DeceptiveBiFunnel-6D",
        "d": d, "f_opt": f, "f_true": f,
        "low": torch.zeros(d, device=device),
        "high": torch.ones(d, device=device),
        "n_iters": 45, "diag": False, "is_surr": False,
    }


def make_robot_arm_surrogate(d: int, n_train: int, n_iters: int, diag: bool, device: torch.device):
    """Train a 128x3 ReLU MLP surrogate for d-link RobotArm to verify OOD safety."""
    link_len = 2.5 / float(d)
    angle_span = 2.2 * np.sqrt(10.0 / float(d))
    tgt_x, tgt_y = 1.35, 0.85
    obs_x, obs_y, obs_r = 0.65, 0.42, 0.38

    def f_true(X: torch.Tensor) -> torch.Tensor:
        theta = (X - 0.5) * angle_span
        phi = torch.cumsum(theta, dim=-1)
        px = torch.cumsum(link_len * torch.cos(phi), dim=-1)
        py = torch.cumsum(link_len * torch.sin(phi), dim=-1)
        dist_tgt_sq = (px[:, -1] - tgt_x) ** 2 + (py[:, -1] - tgt_y) ** 2
        dist_obs = torch.sqrt((px - obs_x) ** 2 + (py - obs_y) ** 2 + 1e-8)
        obs_pen = torch.relu(obs_r - dist_obs).pow(2).mean(dim=-1) * 10.0
        energy_pen = 0.04 * (theta ** 2).mean(dim=-1)
        return torch.exp(-dist_tgt_sq / 0.45) - 2.5 * obs_pen - energy_pen

    torch.manual_seed(7)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
    X_tr = sobol.draw(n_train).to(device)
    with torch.no_grad():
        y_clean = f_true(X_tr)
        y_tr = y_clean + 0.025 * max(y_clean.std().item(), 1e-6) * torch.randn_like(y_clean)

    model = nn.Sequential(
        nn.Linear(d, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    epochs = 260
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    gen_shuf = torch.Generator(device=device).manual_seed(7)
    batch_size = 512

    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen_shuf, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            F.mse_loss(model(X_tr[idx]).squeeze(-1), y_tr[idx]).backward()
            opt.step()
        sched.step()

    model.eval()
    f_surr = lambda X: model(X).squeeze(-1)
    tag = "Diag" if diag else "FullCov"
    return {
        "name": f"RobotArm-{d}D [MLP-3 F32 | {tag}]",
        "d": d, "f_opt": f_surr, "f_true": f_true,
        "low": torch.zeros(d, device=device),
        "high": torch.ones(d, device=device),
        "n_iters": n_iters, "diag": diag, "is_surr": True,
    }


# ==============================================================================
# 3. Main Ablation Runner
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="AMIO h-Inertia & Centroid Momentum Ablation")
    parser.add_argument("--seeds", type=int, default=10, help="Seeds per benchmark (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed smoke test")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Output folder")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    seeds = [101 + 17 * i for i in range(n_seeds)]

    variants = [
        ("AMIO-Base",        dict(beta_h=0.0, q_floor=0.10, beta_mu=0.0, rank1_weight=0.0)),
        ("AMIO-hInert(0.6)", dict(beta_h=0.6, q_floor=0.10, beta_mu=0.0, rank1_weight=0.0)),
        ("AMIO-hInert(1.5)", dict(beta_h=1.5, q_floor=0.05, beta_mu=0.0, rank1_weight=0.0)),
        ("AMIO-muMom(0.5)",  dict(beta_h=0.0, q_floor=0.10, beta_mu=0.5, rank1_weight=0.0)),
        ("AMIO-muMom+R1",    dict(beta_h=0.0, q_floor=0.10, beta_mu=0.5, rank1_weight=0.25)),
        ("AMIO-Both(h+mu)",  dict(beta_h=0.6, q_floor=0.10, beta_mu=0.5, rank1_weight=0.25)),
    ]

    print("=" * 92)
    print(f"INERTIA & MOMENTUM ABLATION | Device: {device} | Seeds: {n_seeds}")
    print("=" * 92)
    t0 = time.perf_counter()

    benchmarks = [
        make_shifted_rosenbrock_5d(device),
        make_shifted_ackley_10d(device),
        make_shifted_rastrigin_8d(device),
        make_deceptive_bifunnel_6d(device),
        make_robot_arm_surrogate(10, n_train=8000, n_iters=40, diag=False, device=device),
        make_robot_arm_surrogate(20, n_train=15000, n_iters=65, diag=True, device=device),
    ]

    all_results: Dict = {"seeds": seeds, "variants": [v[0] for v in variants], "tasks": {}}

    for b in benchmarks:
        b_name = b["name"]
        print(f"\n>>> {b_name} (d={b['d']}, T={b['n_iters']})")
        header = (
            f"{'Variant':<18} | {'f@15 (mean)':>11} | {'f@end (mean +/- std)':>22} | "
            f"{'Starve':>6} | {'Bnd':>5} | {'ms':>6}"
        )
        print(header)
        print("-" * len(header))

        t_rec: Dict = {"d": b["d"], "n_iters": b["n_iters"], "variants": {}}
        for v_name, kw in variants:
            f_snaps, f_ends, starves, bnds, mss = [], [], [], [], []
            for sd in seeds:
                res = amio_inertia_optimize(
                    b["f_opt"], b["low"], b["high"],
                    n_iters=b["n_iters"], n_samples=4096,
                    diagonal=b["diag"], snap_iter=15, seed=sd, **kw,
                )
                with torch.no_grad():
                    y_sn = float(b["f_true"](res["x_snap"].unsqueeze(0)).item())
                    y_en = float(b["f_true"](res["x_end"].unsqueeze(0)).item())
                    bnd = int(((res["x_end"] < b["low"] + 0.01 * (b["high"] - b["low"])) |
                               (res["x_end"] > b["high"] - 0.01 * (b["high"] - b["low"]))).sum().item())
                f_snaps.append(y_sn)
                f_ends.append(y_en)
                starves.append(int(res["starve"]))
                bnds.append(bnd)
                mss.append(float(res["ms"]))

            t_rec["variants"][v_name] = {
                "f15": f_snaps, "f_end": f_ends,
                "starve": starves, "bnd": bnds, "ms": mss,
            }
            print(
                f"{v_name:<18} | {np.mean(f_snaps):11.4f} | "
                f"{np.mean(f_ends):10.4f} +/- {np.std(f_ends):7.4f} | "
                f"{np.mean(starves):6.1f} | {np.mean(bnds):5.1f} | {np.mean(mss):6.1f}"
            )
        all_results["tasks"][b_name] = t_rec

    try:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = os.path.join(args.outdir, "check_inertia_ablation.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(run_env.record(all_results), fh, indent=2)
        print(f"\nDone in {(time.perf_counter() - t0):.1f}s. Saved -> {out_path}")
    except OSError as exc:
        print(f"\n[Warning] Could not save JSON output: {exc}")


if __name__ == "__main__":
    main()