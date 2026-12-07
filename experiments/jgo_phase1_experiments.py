#!/usr/bin/env python3
"""
Phase 1 Reproducible Experiment Suite for Journal of Global Optimization (JGO)
==============================================================================
Paper: Adaptive Moment Integral Optimization: A Unified Excess-Mass Framework
       for Global Optimization over Trained and Quantized Neural Surrogates

Suites:
  - Suite A: Classical & Multimodal Benchmarks (p-spectrum p in {0, 0.5, 1, 2}
             + eigenvector valley-splitting ablation vs. CE, CBO, CMA-ES)
  - Suite B: Trained (Float32) & Static 4-bit Quantized Neural Surrogates across
             4 realistic 6D-12D problems (Hartmann-6D, HeatSources-8D,
             RobotArm-10D, AntennaArray-12D) with OOD & boundary diagnostics.

Outputs (saved in --outdir, default: jgo_results/):
  - results_jgo.json          : Raw per-seed data for full reproducibility
  - tables_jgo.tex            : Publication-ready LaTeX tables (booktabs/sn-jnl)
  - fig1_valley_split_2d.pdf  : 2D geometric illustration of moments & splitting
  - fig2_p_spectrum.pdf       : Unified (f-h)_+^p spectrum & splitting ablation
  - fig3_ood_frontier.pdf     : Goodhart/OOD frontier & GPU speed-accuracy plot

Usage:
  Quick smoke test (3 seeds, ~1-2 min on CUDA):
      python jgo_phase1_experiments.py --quick

  Full paper run (20 seeds, ~8-12 min on CUDA):
      python jgo_phase1_experiments.py --seeds 20

  Regenerate tables & figures only from saved JSON:
      python jgo_phase1_experiments.py --suite figs --outdir jgo_results
"""

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn

try:
    from cmaes import CMA
    HAS_CMAES = True
except ImportError:
    HAS_CMAES = False


def sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


# ==============================================================================
# 1. Unified Excess-Mass Integral-Moment Optimizer (AMIO-p)
# ==============================================================================

@dataclass
class Branch:
    mu: torch.Tensor
    cov: torch.Tensor
    h: float
    score: float


@torch.no_grad()
def amio_optimize(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    p: float = 1.0,
    n_iters: int = 45,
    n_samples: int = 4096,
    max_branches: int = 6,
    smooth_alpha: float = 0.70,
    inflation: float = 1.25,
    jitter: float = 1e-6,
    r_min: float = 0.0,
    min_active_frac: float = 0.15,
    robust_eval_samples: int = 192,
    seed: int = 42,
    record_history: bool = False,
):
    """
    Unified Adaptive Moment Integral Optimizer with excess-mass exponent p >= 0:
      - p = 0.0 : Uniform superlevel indicator (Adaptive Zheng IGO)
      - p = 0.5 : Sublinear excess mass
      - p = 1.0 : Linear excess mass (AMIO, derived from Max(a,b) identity)
      - p = 2.0 : Quadratic excess mass
      - r_min > 0 : Scale-certified robust mode (eigenvalue floor + ball scoring)
    """
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    box_diag = torch.norm(high - low).item()
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    min_active = max(2 * d + 2, 16)

    robust_mode = r_min > 0.0
    min_sigma = (r_min / np.sqrt(d)) if robust_mode else 0.0
    var_floor = max(rel_jitter, min_sigma**2)
    gen = torch.Generator(device=device).manual_seed(seed)
    evals = 0
    history = []

    def power_weights(m_pos: torch.Tensor) -> torch.Tensor:
        if p == 0.0:
            return torch.ones_like(m_pos)
        scale = m_pos.max().clamp(min=1e-12)
        return (m_pos / scale).pow(p)

    def weighted_moments(X_sub: torch.Tensor, m_pos: torch.Tensor):
        raw_w = power_weights(m_pos)
        s = raw_w.sum()
        if s.item() <= 1e-12:
            mu = X_sub.mean(dim=0)
            diff = X_sub - mu
            cov = (diff.T @ diff) / max(X_sub.shape[0], 1)
        else:
            w = raw_w / s
            mu = (w[:, None] * X_sub).sum(dim=0)
            diff = X_sub - mu
            cov = (diff * w[:, None]).T @ diff
        cov = 0.5 * (cov + cov.T)
        return mu, cov

    def eval_centroid(mu_pt: torch.Tensor) -> float:
        nonlocal evals
        if not robust_mode:
            evals += 1
            return f(mu_pt.unsqueeze(0)).item()
        Z_loc = torch.randn((robust_eval_samples, d), generator=gen, device=device, dtype=dtype)
        X_loc = mu_pt + min_sigma * Z_loc
        in_b = ((X_loc >= low) & (X_loc <= high)).all(dim=-1)
        X_loc = X_loc[in_b] if in_b.any() else mu_pt.unsqueeze(0)
        evals += X_loc.shape[0]
        return f(X_loc).mean().item()

    def try_split(X_act, m_act, mu_c, cov_c, h_floor):
        _, e_vecs = torch.linalg.eigh(cov_c + rel_jitter * eye)
        v_dom = e_vecs[:, -1]
        side = ((X_act - mu_c) @ v_dom) >= 0
        if side.sum().item() >= min_active and (~side).sum().item() >= min_active:
            mu_p, cov_p = weighted_moments(X_act[side], m_act[side])
            mu_n, cov_n = weighted_moments(X_act[~side], m_act[~side])
            mu_p = torch.clamp(mu_p, low, high)
            mu_n = torch.clamp(mu_n, low, high)
            sp = eval_centroid(mu_p)
            sn = eval_centroid(mu_n)
            return [
                Branch(mu_p, cov_p + rel_jitter * eye, max(h_floor, sp), sp),
                Branch(mu_n, cov_n + rel_jitter * eye, max(h_floor, sn), sn),
            ], v_dom
        return None, None

    def merge_and_prune(cand_branches: List[Branch]) -> List[Branch]:
        key_fn = (lambda b: b.score) if robust_mode else (lambda b: max(b.h, b.score))
        cand_branches.sort(key=key_fn, reverse=True)
        kept: List[Branch] = []
        for cand in cand_branches:
            merged = False
            for k in kept:
                dist = torch.norm(cand.mu - k.mu).item()
                if dist < 0.015 * box_diag:
                    merged = True
                    break
                rad = np.sqrt(torch.trace(cand.cov).item() + torch.trace(k.cov).item() + 1e-12)
                if dist < 1.25 * rad:
                    mid = 0.5 * (cand.mu + k.mu)
                    v_mid = eval_centroid(mid)
                    if v_mid >= min(cand.score, k.score) - 1e-4:
                        merged = True
                        break
            if not merged:
                kept.append(cand)
                if len(kept) >= max_branches:
                    break
        return kept

    # --- Iteration 0: Global Sobol pass ---
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    evals += X0.shape[0]
    h0 = y0.mean().item()
    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0
    num_splits = 0

    if active0.sum().item() < min_active:
        mu0 = 0.5 * (low + high)
        cov0 = torch.diag(((high - low) / 4.0) ** 2)
        sc0 = eval_centroid(mu0)
        branches = [Branch(mu0, cov0, max(h0, sc0), sc0)]
        best_mu, best_score = mu0.clone(), sc0
    else:
        X_act0, m_act0 = X0[active0], m0[active0]
        h_int0 = h0 + m0.sum().item() / X0.shape[0]
        mu0, cov0 = weighted_moments(X_act0, m_act0)
        mu0 = torch.clamp(mu0, low, high)
        sc0 = eval_centroid(mu0)
        best_mu, best_score = mu0.clone(), sc0

        if record_history:
            history.append({
                "iter": 0,
                "pre_split": (mu0.cpu().numpy().copy(), cov0.cpu().numpy().copy()),
                "split_v": None,
                "branches": [(mu0.cpu().numpy().copy(), cov0.cpu().numpy().copy())],
            })

        valley0 = (sc0 < h_int0) if not robust_mode else (sc0 < 0.5 * (h0 + h_int0))
        if valley0 and max_branches > 1:
            children, v_dom = try_split(X_act0, m_act0, mu0, cov0, h_int0)
            if children is not None:
                branches = children
                num_splits += 1
                for ch in children:
                    if ch.score > best_score:
                        best_mu, best_score = ch.mu.clone(), ch.score
                if record_history:
                    history[-1]["split_v"] = v_dom.cpu().numpy().copy()
                    history[-1]["branches"] = [(b.mu.cpu().numpy().copy(), b.cov.cpu().numpy().copy()) for b in branches]
            else:
                branches = [Branch(mu0, cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]
        else:
            branches = [Branch(mu0, cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]

    # --- Adaptive Moment Loop ---
    for it in range(1, n_iters + 1):
        next_branches: List[Branch] = []
        per_branch = max(256, n_samples // len(branches))

        for br in branches:
            cov_s = 0.5 * (inflation * br.cov + inflation * br.cov.T) + rel_jitter * eye
            eigvals, eigvecs = torch.linalg.eigh(cov_s)
            eigvals = eigvals.clamp(min=var_floor)
            Z = torch.randn((per_branch, d), generator=gen, device=device, dtype=dtype)
            X = br.mu + Z @ (eigvecs * eigvals.sqrt()).T

            in_bounds = ((X >= low) & (X <= high)).all(dim=-1)
            X_in = X[in_bounds]
            if X_in.shape[0] < min_active:
                next_branches.append(Branch(torch.clamp(br.mu, low, high), 0.5 * br.cov, br.h, br.score))
                continue

            y = f(X_in)
            evals += X_in.shape[0]

            h_eff = br.h
            m = torch.clamp(y - h_eff, min=0.0)
            active = m > 0

            if robust_mode and active.float().mean().item() < min_active_frac:
                h_eff = torch.quantile(y, 1.0 - min_active_frac).item()
                m = torch.clamp(y - h_eff, min=0.0)
                active = m > 0

            if active.sum().item() < min_active:
                next_branches.append(Branch(br.mu, 0.5 * br.cov, h_eff, br.score))
                continue

            X_act, m_act = X_in[active], m[active]
            h_int = h_eff + m.sum().item() / X_in.shape[0]
            mu_new, cov_new = weighted_moments(X_act, m_act)
            mu_new = torch.clamp(mu_new, low, high)
            sc_new = eval_centroid(mu_new)
            if sc_new > best_score:
                best_mu, best_score = mu_new.clone(), sc_new

            e_vals, _ = torch.linalg.eigh(cov_new + rel_jitter * eye)
            if not robust_mode:
                valley = sc_new < h_int
            else:
                mid_level = 0.5 * (y.mean().item() + h_int)
                valley = (e_vals[-1].item() > (1.5 * min_sigma) ** 2) and (sc_new < mid_level)

            if valley and max_branches > 1:
                children, _ = try_split(X_act, m_act, mu_new, cov_new, h_int)
                if children is not None:
                    num_splits += 1
                    for ch in children:
                        if ch.score > best_score:
                            best_mu, best_score = ch.mu.clone(), ch.score
                    next_branches.extend(children)
                    continue

            mu_sm = torch.clamp(smooth_alpha * mu_new + (1.0 - smooth_alpha) * br.mu, low, high)
            cov_sm = smooth_alpha * cov_new + (1.0 - smooth_alpha) * br.cov
            cov_sm = 0.5 * (cov_sm + cov_sm.T) + rel_jitter * eye
            sc_sm = eval_centroid(mu_sm)
            if sc_sm > best_score:
                best_mu, best_score = mu_sm.clone(), sc_sm

            h_next = max(h_int, sc_new, sc_sm)
            next_branches.append(Branch(mu_sm, cov_sm, h_next, sc_sm))

        branches = merge_and_prune(next_branches)
        if record_history:
            history.append({
                "iter": it,
                "branches": [(b.mu.cpu().numpy().copy(), b.cov.cpu().numpy().copy()) for b in branches],
            })

    ms = (sync_time(device) - t0) * 1000.0
    out = {
        "x": best_mu,
        "evals": evals,
        "splits": num_splits,
        "end_branches": len(branches),
        "ms": ms,
    }
    if record_history:
        out["history"] = history
    return out


# ==============================================================================
# 2. Baselines: CE, Anisotropic CBO, Multi-Start CMA-ES, Multi-Start Adam, Sobol
# ==============================================================================

@torch.no_grad()
def cross_entropy_optimize(
    f, low, high, n_iters=45, n_samples=4096, elite_frac=0.10, smooth_alpha=0.70, jitter=1e-6, seed=42
):
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    gen = torch.Generator(device=device).manual_seed(seed)

    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    k0 = max(int(n_samples * elite_frac), 2 * d + 2)
    elites0 = X0[torch.topk(y0, k0).indices]
    mu = elites0.mean(dim=0)
    diff0 = elites0 - mu
    cov = (diff0.T @ diff0) / k0 + rel_jitter * eye
    best_mu, best_val = mu.clone(), f(mu.unsqueeze(0)).item()

    for _ in range(n_iters):
        cov_s = 0.5 * (cov + cov.T) + rel_jitter * eye
        eigvals, eigvecs = torch.linalg.eigh(cov_s)
        eigvals = eigvals.clamp(min=rel_jitter)
        Z = torch.randn((n_samples, d), generator=gen, device=device, dtype=dtype)
        X = mu + Z @ (eigvecs * eigvals.sqrt()).T
        in_b = ((X >= low) & (X <= high)).all(dim=-1)
        X_in = X[in_b]
        if X_in.shape[0] < 2 * d + 2:
            cov = 0.5 * cov
            continue
        y = f(X_in)
        k = min(max(int(X_in.shape[0] * elite_frac), 2 * d + 2), X_in.shape[0])
        elites = X_in[torch.topk(y, k).indices]
        mu_e = elites.mean(dim=0)
        diff = elites - mu_e
        cov_e = (diff.T @ diff) / k

        mu = torch.clamp(smooth_alpha * mu_e + (1.0 - smooth_alpha) * mu, low, high)
        cov = smooth_alpha * cov_e + (1.0 - smooth_alpha) * cov
        cov = 0.5 * (cov + cov.T) + rel_jitter * eye
        val_mu = f(mu.unsqueeze(0)).item()
        if val_mu > best_val:
            best_val = val_mu
            best_mu = mu.clone()

    return best_mu, (sync_time(device) - t0) * 1000.0


@torch.no_grad()
def cbo_optimize(
    f, low, high, n_iters=45, n_particles=4096, beta=20.0, lam_dt=0.20, sigma_sqrt_dt=0.35, seed=42
):
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    gen = torch.Generator(device=device).manual_seed(seed)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X = low + (high - low) * sobol.draw(n_particles).to(device=device, dtype=dtype)
    best_v, best_val = None, -float("inf")

    for _ in range(n_iters + 1):
        y = f(X)
        y_norm = (y - y.mean()) / y.std().clamp(min=1e-8)
        w = torch.softmax(beta * y_norm, dim=0)
        v_beta = torch.clamp((w[:, None] * X).sum(dim=0), low, high)
        val_v = f(v_beta.unsqueeze(0)).item()
        if val_v > best_val:
            best_val = val_v
            best_v = v_beta.clone()
        diff = X - v_beta
        Z = torch.randn((n_particles, d), generator=gen, device=device, dtype=dtype)
        X = torch.clamp(X - lam_dt * diff + sigma_sqrt_dt * diff.abs() * Z, low, high)

    return best_v, (sync_time(device) - t0) * 1000.0


def multistart_cmaes(f, low, high, n_restarts=6, max_evals_total=48_000, seed=42):
    if not HAS_CMAES:
        return None, 0.0
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    low_np, high_np = low.cpu().numpy(), high.cpu().numpy()
    bounds = np.column_stack([low_np, high_np])

    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    pts01 = 0.1 + 0.8 * sobol.draw(n_restarts).numpy()
    starts = [low_np + (high_np - low_np) * p for p in pts01]
    sigma0 = float(np.mean(high_np - low_np) * 0.20)
    per_restart = max_evals_total // n_restarts

    best_x, best_y = None, -float("inf")
    for r, mean_init in enumerate(starts):
        opt = CMA(mean=mean_init, sigma=sigma0, bounds=bounds, seed=seed + 100 * r)
        evals = 0
        while evals < per_restart:
            pts = [opt.ask() for _ in range(opt.population_size)]
            X_t = torch.tensor(np.array(pts), device=device, dtype=dtype)
            with torch.no_grad():
                y_np = f(X_t).detach().cpu().numpy()
            evals += len(pts)
            opt.tell([(p, float(-v)) for p, v in zip(pts, y_np)])
            idx = int(np.argmax(y_np))
            if y_np[idx] > best_y:
                best_y = float(y_np[idx])
                best_x = X_t[idx].clone()
            if opt.should_stop():
                break

    return best_x, (sync_time(device) - t0) * 1000.0


def multistart_adam(f, low, high, n_starts=64, n_steps=200, lr=0.03, seed=42):
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    sobol = torch.quasirandom.SobolEngine(dimension=low.numel(), scramble=True, seed=seed)
    X = (low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        y = f(X)
        loss = -y.sum()
        if loss.requires_grad:
            loss.backward()
            opt.step()
        with torch.no_grad():
            X.clamp_(low, high)
    with torch.no_grad():
        y = f(X)
        best_x = X[torch.argmax(y)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


@torch.no_grad()
def sobol_baseline(f, low, high, n_evals=180_000, seed=42):
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    sobol = torch.quasirandom.SobolEngine(dimension=low.numel(), scramble=True, seed=seed)
    best_x, best_y = None, -float("inf")
    remaining = n_evals
    while remaining > 0:
        chunk = min(remaining, 16384)
        X = low + (high - low) * sobol.draw(chunk).to(device=device, dtype=dtype)
        y = f(X)
        idx = torch.argmax(y)
        if y[idx].item() > best_y:
            best_y = y[idx].item()
            best_x = X[idx].clone()
        remaining -= chunk
    return best_x, (sync_time(device) - t0) * 1000.0


# ==============================================================================
# 3. Benchmark Functions (Suite A & Suite B)
# ==============================================================================

def make_deceptive_bifunnel_6d(device):
    d = 6
    c_dec = torch.full((d,), 0.32, device=device)
    c_glob = torch.full((d,), 0.74, device=device)
    def f(X):
        g_dec = 0.75 * torch.exp(-((X - c_dec) ** 2).mean(dim=-1) / (2.0 * 0.18**2))
        g_glob = 1.00 * torch.exp(-((X - c_glob) ** 2).mean(dim=-1) / (2.0 * 0.105**2))
        return torch.maximum(g_dec, g_glob)
    return "DeceptiveBiFunnel-6D", d, f, torch.zeros(d, device=device), torch.ones(d, device=device), 1.0, 0.90


def make_exact_twinpeaks_8d(device):
    d = 8
    c1 = torch.full((d,), 0.28, device=device)
    c2 = torch.full((d,), 0.72, device=device)
    def f(X):
        g1 = torch.exp(-((X - c1) ** 2).mean(dim=-1) / (2.0 * 0.14**2))
        g2 = torch.exp(-((X - c2) ** 2).mean(dim=-1) / (2.0 * 0.14**2))
        return torch.maximum(g1, g2)
    return "ExactTwinPeaks-8D", d, f, torch.zeros(d, device=device), torch.ones(d, device=device), 1.0, 0.95


def make_heat_8d_fn(device):
    g1d = torch.linspace(0.1, 0.9, 10, device=device)
    gx, gy = torch.meshgrid(g1d, g1d, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    ell2 = 2.0 * (0.22 ** 2)
    true_src = torch.tensor([[0.22, 0.28], [0.78, 0.25], [0.30, 0.76], [0.74, 0.72]], device=device)
    def field(src):
        diff = src[:, :, None, :] - grid[None, None, :, :]
        return torch.exp(-(diff ** 2).sum(dim=-1) / ell2).sum(dim=1)
    target = field(true_src.unsqueeze(0)).squeeze(0)
    def f(X):
        T = field(X.reshape(-1, 4, 2))
        mse = ((T - target[None, :]) ** 2).mean(dim=-1)
        return torch.exp(-2.5 * mse)
    return f


def make_shifted_rastrigin_8d(device):
    d = 8
    shift = torch.tensor([1.1, -0.9, 1.3, -1.2, 0.7, -1.4, 0.8, -0.6], device=device)
    def f(X):
        Z = X - shift
        return -(10.0 * d + (Z**2 - 10.0 * torch.cos(2.0 * np.pi * Z)).sum(dim=-1))
    return "ShiftedRastrigin-8D", d, f, torch.full((d,), -5.12, device=device), torch.full((d,), 5.12, device=device), 0.0, -0.5


def make_shifted_ackley_10d(device):
    d = 10
    shift = torch.tensor([1.2, -1.1, 0.9, -1.4, 0.8, -0.7, 1.3, -1.0, 0.6, -1.2], device=device)
    def f(X):
        Z = X - shift
        t1 = -20.0 * torch.exp(-0.2 * torch.sqrt((Z**2).mean(dim=-1) + 1e-12))
        t2 = -torch.exp(torch.cos(2.0 * np.pi * Z).mean(dim=-1))
        return -(t1 + t2 + 20.0 + np.e)
    return "ShiftedAckley-10D", d, f, torch.full((d,), -5.0, device=device), torch.full((d,), 5.0, device=device), 0.0, -0.5


def make_shifted_rosenbrock_5d(device):
    d = 5
    shift = torch.tensor([0.3, -0.4, 0.2, -0.35, 0.15], device=device)
    def f(X):
        Z = X - shift
        return -torch.sum(100.0 * (Z[:, 1:] - Z[:, :-1] ** 2) ** 2 + (1.0 - Z[:, :-1]) ** 2, dim=-1)
    return "ShiftedRosenbrock-5D", d, f, torch.full((d,), -2.0, device=device), torch.full((d,), 2.0, device=device), 0.0, -0.1


def make_hartmann_6d_fn(device):
    alpha = torch.tensor([1.0, 1.2, 3.0, 3.2], device=device)
    A = torch.tensor([
        [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
        [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
        [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
        [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
    ], device=device)
    P = 1e-4 * torch.tensor([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381],
    ], dtype=torch.float32, device=device)
    def f(X):
        diff = X[:, None, :] - P[None, :, :]
        return (alpha[None, :] * torch.exp(-(A[None, :, :] * diff**2).sum(dim=-1))).sum(dim=-1)
    return f


def make_robot_arm_10d_fn(device):
    link_len = 0.25
    tgt_x, tgt_y = 1.35, 0.85
    obs_x, obs_y, obs_r = 0.65, 0.42, 0.38
    def f(X):
        theta = (X - 0.5) * 2.2
        phi = torch.cumsum(theta, dim=-1)
        px = torch.cumsum(link_len * torch.cos(phi), dim=-1)
        py = torch.cumsum(link_len * torch.sin(phi), dim=-1)
        dist_tgt_sq = (px[:, -1] - tgt_x) ** 2 + (py[:, -1] - tgt_y) ** 2
        dist_obs = torch.sqrt((px - obs_x) ** 2 + (py - obs_y) ** 2 + 1e-8)
        obs_pen = torch.relu(obs_r - dist_obs).pow(2).sum(dim=-1)
        energy_pen = 0.04 * (theta ** 2).mean(dim=-1)
        return torch.exp(-dist_tgt_sq / 0.45) - 2.5 * obs_pen - energy_pen
    return f


def make_antenna_array_12d_fn(device):
    """
    12-Element Uniform Linear Phased Antenna Array Amplitude Tapering (d=12):
    Maximize broadside directivity while suppressing peak sidelobes in [18, 85] deg,
    placing deep interferer nulls at 26 deg & 42 deg, and keeping mean excitation near 0.55.
    Interior global optimum ~ 0.9524.
    """
    d = 12
    k_idx = torch.arange(d, dtype=torch.float32, device=device) - (d - 1) / 2.0
    sl_angles = torch.deg2rad(torch.linspace(18.0, 85.0, 40, device=device))
    null_angles = torch.deg2rad(torch.tensor([26.0, 42.0], device=device))

    ph_sl = np.pi * torch.outer(torch.sin(sl_angles), k_idx)      # (40, 12)
    ph_null = np.pi * torch.outer(torch.sin(null_angles), k_idx)  # (2, 12)
    C_sl, S_sl = torch.cos(ph_sl), torch.sin(ph_sl)
    C_nl, S_nl = torch.cos(ph_null), torch.sin(ph_null)
    sqrt_d = float(np.sqrt(d))

    def f(X):
        norm_sq = (X ** 2).sum(dim=-1) + 1e-6
        norm = torch.sqrt(norm_sq)
        main = X.sum(dim=-1) / (sqrt_d * norm)
        af_sl_sq = ((X @ C_sl.T) ** 2 + (X @ S_sl.T) ** 2) / (d * norm_sq[:, None])
        af_nl_sq = ((X @ C_nl.T) ** 2 + (X @ S_nl.T) ** 2) / (d * norm_sq[:, None])
        sl_max = af_sl_sq.max(dim=-1).values
        null_leak = af_nl_sq.mean(dim=-1)
        power_pen = (X.mean(dim=-1) - 0.55) ** 2
        return main - 3.0 * sl_max - 12.0 * null_leak - 1.5 * power_pen

    return f


# ==============================================================================
# 4. Neural Surrogate & Static 4-bit Post-Training Quantization
# ==============================================================================

class SurrogateMLP(nn.Module):
    def __init__(self, d: int, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def quantize_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class QuantizedMLP(nn.Module):
    def __init__(self, float_mlp: SurrogateMLP, bits: int, calib_x: torch.Tensor):
        super().__init__()
        self.qmax = (1 << (bits - 1)) - 1
        self.layers = nn.ModuleList([copy.deepcopy(m) for m in float_mlp.net if isinstance(m, nn.Linear)])
        self.act_scales = []
        with torch.no_grad():
            h = calib_x
            self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)
            for i, layer in enumerate(self.layers):
                layer.weight.copy_(quantize_sym(layer.weight, bits))
                layer.bias.copy_(quantize_sym(layer.bias, bits))
                h = layer(h)
                if i < len(self.layers) - 1:
                    h = torch.relu(h)
                    self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

    def _q_static(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale

    def forward(self, x):
        h = self._q_static(x, self.act_scales[0])
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
                h = self._q_static(h, self.act_scales[i + 1])
        return h.squeeze(-1)


def train_surrogate(f_true, d: int, n_train: int, device: torch.device, epochs: int = 450):
    torch.manual_seed(7)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
    X_all = sobol.draw(n_train + 2000).to(device)
    X_tr, X_val = X_all[:n_train], X_all[n_train:]

    with torch.no_grad():
        y_clean = f_true(X_tr)
        y_val = f_true(X_val)
        y_std = y_clean.std().item()
        y_tr = y_clean + 0.025 * y_std * torch.randn_like(y_clean)
        ref_nn = torch.cdist(X_val[:512], X_tr).min(dim=-1).values.median().item()

    model = SurrogateMLP(d, width=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X_tr), y_tr)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred = model(X_val)
        r2 = 1.0 - ((pred - y_val) ** 2).sum().item() / ((y_val - y_val.mean()) ** 2).sum().item()
    return model, float(r2), X_tr, float(ref_nn)


# ==============================================================================
# 5. Experiment Runners (Suite A & Suite B)
# ==============================================================================

def run_suite_a(device: torch.device, seeds: List[int]) -> Dict:
    print("\n" + "=" * 90)
    print(f"SUITE A: Classical & Multimodal p-Spectrum + Splitting Ablation ({len(seeds)} seeds)")
    print("=" * 90)

    heat_fn = make_heat_8d_fn(device)
    benchmarks = [
        make_deceptive_bifunnel_6d(device),
        make_exact_twinpeaks_8d(device),
        ("ExactHeat24Modes-8D", 8, heat_fn, torch.zeros(8, device=device), torch.ones(8, device=device), 1.0, 0.97),
        make_shifted_rastrigin_8d(device),
        make_shifted_ackley_10d(device),
        make_shifted_rosenbrock_5d(device),
    ]

    method_names = [
        "AMIO (p=0)",
        "AMIO (p=0.5)",
        "AMIO (p=1)",
        "AMIO (p=2)",
        "AMIO (p=1, Split)",
        "CE (top-10%)",
        "CBO (aniso)",
        "CMA-ES (6-st)",
    ]

    suite_a_results = {"seeds": seeds, "methods": method_names, "benchmarks": {}}

    for b_name, d, fn, low, high, true_max, succ_thr in benchmarks:
        print(f"\n>>> {b_name} (d={d}, true_max={true_max}, succ>={succ_thr})")
        b_data = {
            "d": d, "true_max": true_max, "succ_thr": succ_thr,
            "methods": {m: {"true": [], "ms": [], "splits": [], "end_br": []} for m in method_names},
        }

        for sd in seeds:
            r_p0 = amio_optimize(fn, low, high, p=0.0, max_branches=1, n_iters=45, n_samples=4096, seed=sd)
            r_p05 = amio_optimize(fn, low, high, p=0.5, max_branches=1, n_iters=45, n_samples=4096, seed=sd)
            r_p1 = amio_optimize(fn, low, high, p=1.0, max_branches=1, n_iters=45, n_samples=4096, seed=sd)
            r_p2 = amio_optimize(fn, low, high, p=2.0, max_branches=1, n_iters=45, n_samples=4096, seed=sd)
            r_sp = amio_optimize(fn, low, high, p=1.0, max_branches=6, n_iters=45, n_samples=4096, seed=sd)
            x_ce, ms_ce = cross_entropy_optimize(fn, low, high, n_iters=45, n_samples=4096, seed=sd)
            x_cbo, ms_cbo = cbo_optimize(fn, low, high, n_iters=45, n_particles=4096, seed=sd)
            x_cma, ms_cma = multistart_cmaes(fn, low, high, n_restarts=6, max_evals_total=60_000, seed=sd)

            runs = [
                ("AMIO (p=0)", r_p0["x"], r_p0["ms"], 0, 1),
                ("AMIO (p=0.5)", r_p05["x"], r_p05["ms"], 0, 1),
                ("AMIO (p=1)", r_p1["x"], r_p1["ms"], 0, 1),
                ("AMIO (p=2)", r_p2["x"], r_p2["ms"], 0, 1),
                ("AMIO (p=1, Split)", r_sp["x"], r_sp["ms"], r_sp["splits"], r_sp["end_branches"]),
                ("CE (top-10%)", x_ce, ms_ce, 0, 1),
                ("CBO (aniso)", x_cbo, ms_cbo, 0, 1),
                ("CMA-ES (6-st)", x_cma, ms_cma, 0, 1),
            ]
            with torch.no_grad():
                for m_name, x_sol, ms, spl, ebr in runs:
                    if x_sol is None:
                        continue
                    yt = float(fn(x_sol.unsqueeze(0)).item())
                    b_data["methods"][m_name]["true"].append(yt)
                    b_data["methods"][m_name]["ms"].append(float(ms))
                    b_data["methods"][m_name]["splits"].append(int(spl))
                    b_data["methods"][m_name]["end_br"].append(int(ebr))

        print(f"{'Method':<18} | {'f_true (mean +/- std)':>22} | {'Succ':>7} | {'Time(ms)':>8}")
        print("-" * 66)
        for m_name in method_names:
            vals = b_data["methods"][m_name]["true"]
            if not vals:
                continue
            succ = sum(v >= succ_thr for v in vals)
            print(
                f"{m_name:<18} | {np.mean(vals):10.4f} +/- {np.std(vals):7.4f} | "
                f"{succ:>2}/{len(vals):<4} | {np.mean(b_data['methods'][m_name]['ms']):8.1f}"
            )

        suite_a_results["benchmarks"][b_name] = b_data

    return suite_a_results


def run_suite_b(device: torch.device, seeds: List[int]) -> Dict:
    print("\n" + "=" * 90)
    print(f"SUITE B: Trained Float32 & 4-bit Quantized Neural Surrogates ({len(seeds)} seeds)")
    print("=" * 90)

    specs = [
        ("Hartmann-6D", 6, make_hartmann_6d_fn(device), 3.3224, 2500),
        ("HeatSources-8D", 8, make_heat_8d_fn(device), 1.0000, 6000),
        ("RobotArm-10D", 10, make_robot_arm_10d_fn(device), 0.9900, 8000),
        ("AntennaArray-12D", 12, make_antenna_array_12d_fn(device), 0.9524, 10000),
    ]

    method_names = [
        "AMIO (p=1)",
        "AMIO-Robust",
        "CE (top-10%)",
        "CBO (aniso)",
        "CMA-ES (6-st)",
        "Adam (64-st)",
        "Sobol",
    ]

    suite_b_results = {"seeds": seeds, "methods": method_names, "tasks": {}}

    for b_name, d, f_true, true_ref, n_train in specs:
        print("\n" + "-" * 90)
        print(f"Training 128x3 ReLU MLP for {b_name} (d={d}, n_train={n_train}, ref_max~{true_ref})...")
        model, r2_f32, X_tr, ref_nn = train_surrogate(f_true, d, n_train, device)
        q_model = QuantizedMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()
        with torch.no_grad():
            q_pred = q_model(X_tr[:1000])
            y_ref = f_true(X_tr[:1000])
            r2_q4 = float(1.0 - ((q_pred - y_ref) ** 2).sum().item() / ((y_ref - y_ref.mean()) ** 2).sum().item())
        print(f"  Float32 val R^2 = {r2_f32:.4f} | 4-bit PTQ R^2 = {r2_q4:.4f} | median NN = {ref_nn:.3f}")

        low = torch.zeros(d, device=device)
        high = torch.ones(d, device=device)

        for regime, f_opt, r2_val in [
            ("Float32", model, r2_f32),
            ("4bit", q_model, r2_q4),
        ]:
            task_key = f"{b_name} [{regime}]"
            t_data = {
                "benchmark": b_name, "regime": regime, "d": d,
                "true_ref": true_ref, "r2": r2_val, "ref_nn": ref_nn,
                "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in method_names},
            }

            for sd in seeds:
                r_amio = amio_optimize(f_opt, low, high, p=1.0, max_branches=4, n_iters=40, n_samples=4096, r_min=0.0, seed=sd)
                r_rob = amio_optimize(f_opt, low, high, p=1.0, max_branches=4, n_iters=40, n_samples=4096, r_min=0.20, seed=sd)
                x_ce, ms_ce = cross_entropy_optimize(f_opt, low, high, n_iters=40, n_samples=4096, seed=sd)
                x_cbo, ms_cbo = cbo_optimize(f_opt, low, high, n_iters=40, n_particles=4096, seed=sd)
                x_cma, ms_cma = multistart_cmaes(f_opt, low, high, n_restarts=6, max_evals_total=48_000, seed=sd)
                x_adam, ms_adam = multistart_adam(f_opt, low, high, n_starts=64, n_steps=200, lr=0.03, seed=sd)
                x_sob, ms_sob = sobol_baseline(f_opt, low, high, n_evals=r_amio["evals"], seed=sd)

                runs = [
                    ("AMIO (p=1)", r_amio["x"], r_amio["ms"]),
                    ("AMIO-Robust", r_rob["x"], r_rob["ms"]),
                    ("CE (top-10%)", x_ce, ms_ce),
                    ("CBO (aniso)", x_cbo, ms_cbo),
                    ("CMA-ES (6-st)", x_cma, ms_cma),
                    ("Adam (64-st)", x_adam, ms_adam),
                    ("Sobol", x_sob, ms_sob),
                ]
                with torch.no_grad():
                    for m_name, x_sol, ms in runs:
                        if x_sol is None:
                            continue
                        ys = float(f_opt(x_sol.unsqueeze(0)).item())
                        yt = float(f_true(x_sol.unsqueeze(0)).item())
                        bnd = int(((x_sol < 0.01) | (x_sol > 0.99)).sum().item())
                        nn_d = float(torch.cdist(x_sol.unsqueeze(0), X_tr).min().item())
                        t_data["methods"][m_name]["true"].append(yt)
                        t_data["methods"][m_name]["surr"].append(ys)
                        t_data["methods"][m_name]["bnd"].append(bnd)
                        t_data["methods"][m_name]["ood"].append(nn_d / ref_nn)
                        t_data["methods"][m_name]["ms"].append(float(ms))

            print(f"\n--- {task_key} ---")
            print(f"{'Method':<14} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'OODx':>5} | {'ms':>7}")
            print("-" * 76)
            for m_name in method_names:
                md = t_data["methods"][m_name]
                if not md["true"]:
                    continue
                print(
                    f"{m_name:<14} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                    f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f} | "
                    f"{np.mean(md['ood']):5.2f} | {np.mean(md['ms']):7.1f}"
                )

            suite_b_results["tasks"][task_key] = t_data

    return suite_b_results


# ==============================================================================
# 6. Statistical Analysis (Wilcoxon + Holm-Bonferroni + Friedman Ranks)
# ==============================================================================

def safe_wilcoxon(a: List[float], b: List[float]) -> float:
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a_arr - b_arr
    if len(diff) < 3 or np.allclose(diff, 0.0, atol=1e-12):
        return 1.0
    try:
        _, p = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(p)
    except Exception:
        return 1.0


def holm_adjust(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_suite_b_stats(suite_b: Dict) -> Dict:
    methods = [m for m in suite_b["methods"] if all(suite_b["tasks"][t]["methods"][m]["true"] for t in suite_b["tasks"])]
    stats_out = {"methods": methods, "friedman": {}, "wilcoxon_vs_amio": {}}

    for subset_name, filter_fn in [
        ("Float32", lambda t: t.endswith("[Float32]")),
        ("4bit", lambda t: t.endswith("[4bit]")),
        ("All", lambda t: True),
    ]:
        t_keys = [t for t in suite_b["tasks"] if filter_fn(t)]
        if not t_keys:
            continue
        # Rank matrix over (task x seed) blocks so Friedman has high statistical power
        rank_rows = []
        for tk in t_keys:
            n_s = len(suite_b["tasks"][tk]["methods"][methods[0]]["true"])
            for s_idx in range(n_s):
                row_vals = [suite_b["tasks"][tk]["methods"][m]["true"][s_idx] for m in methods]
                # Higher is better -> rank negative values (rank 1 = best)
                rank_rows.append(rankdata([-v for v in row_vals]))
        rank_mat = np.array(rank_rows)
        avg_ranks = {m: float(rank_mat[:, i].mean()) for i, m in enumerate(methods)}
        try:
            chi2, p_fr = friedmanchisquare(*[rank_mat[:, i] for i in range(len(methods))])
            chi2, p_fr = float(chi2), float(p_fr)
        except Exception:
            chi2, p_fr = 0.0, 1.0
        stats_out["friedman"][subset_name] = {"avg_ranks": avg_ranks, "chi2": chi2, "p_value": p_fr}

    # Per-task Wilcoxon tests: AMIO (p=1) vs. each competitor with Holm correction per task
    ref_m = "AMIO (p=1)"
    competitors = [m for m in methods if m != ref_m]
    for tk, t_data in suite_b["tasks"].items():
        raw_p = [safe_wilcoxon(t_data["methods"][ref_m]["true"], t_data["methods"][c]["true"]) for c in competitors]
        adj_p = holm_adjust(raw_p)
        res_tk = {}
        ref_mean = float(np.mean(t_data["methods"][ref_m]["true"]))
        for c, rp, ap in zip(competitors, raw_p, adj_p):
            c_mean = float(np.mean(t_data["methods"][c]["true"]))
            sign = "+" if ref_mean > c_mean else ("-" if ref_mean < c_mean else "=")
            res_tk[c] = {"p_raw": rp, "p_holm": ap, "amio_dir": sign}
        stats_out["wilcoxon_vs_amio"][tk] = res_tk

    return stats_out


# ==============================================================================
# 7. Auto-Export LaTeX Tables (sn-jnl / booktabs compatible)
# ==============================================================================

def sig_marker(p_holm: float, amio_dir: str) -> str:
    if p_holm >= 0.05:
        return ""
    stars = "***" if p_holm < 0.001 else ("**" if p_holm < 0.01 else "*")
    return f"$^{{{amio_dir}{stars}}}$"


def export_latex_tables(results: Dict, out_path: str):
    lines = [
        "% Auto-generated by jgo_phase1_experiments.py (booktabs / Springer sn-jnl)",
        "% Significance markers vs. AMIO (p=1): Holm-Bonferroni adjusted Wilcoxon",
        "% (+: AMIO significantly better; -: competitor significantly better; * p<0.05, ** p<0.01, *** p<0.001)",
        "",
    ]

    # --- Table 1: Suite A ---
    if "suite_a" in results and results["suite_a"]:
        sa = results["suite_a"]
        b_names = list(sa["benchmarks"].keys())
        methods = sa["methods"]
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(r"\caption{Suite A: Classical and multimodal benchmarks across the unified $(f-h)_+^p$ spectrum and baselines (mean $\pm$ std over " + str(len(sa["seeds"])) + r" seeds; success rate in parentheses). Best mean per benchmark in bold.}")
        lines.append(r"\label{tab:suite_a}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{l" + "c" * len(b_names) + r"}")
        lines.append(r"\toprule")
        short_hdr = [b.replace("DeceptiveBiFunnel", "BiFunnel").replace("ExactTwinPeaks", "TwinPeaks").replace("ExactHeat24Modes", "Heat24").replace("ShiftedRastrigin", "Rastrigin").replace("ShiftedAckley", "Ackley").replace("ShiftedRosenbrock", "Rosenbrock") for b in b_names]
        lines.append("Method & " + " & ".join(short_hdr) + r" \\")
        lines.append(r"\midrule")

        best_per_b = {}
        for bn in b_names:
            means = {m: np.mean(sa["benchmarks"][bn]["methods"][m]["true"]) for m in methods if sa["benchmarks"][bn]["methods"][m]["true"]}
            best_per_b[bn] = max(means.values())

        for m in methods:
            row = [m.replace("%", r"\%")]
            for bn in b_names:
                vals = sa["benchmarks"][bn]["methods"][m]["true"]
                if not vals:
                    row.append("--")
                    continue
                mu, sd = np.mean(vals), np.std(vals)
                thr = sa["benchmarks"][bn]["succ_thr"]
                succ = sum(v >= thr for v in vals)
                cell = f"{mu:.3f}$\\pm${sd:.3f} ({succ}/{len(vals)})"
                if abs(mu - best_per_b[bn]) <= 1e-3:
                    cell = r"\textbf{" + cell + "}"
                row.append(cell)
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}}")
        lines.append(r"\end{table}")
        lines.append("")

    # --- Tables 2 & 3: Suite B (Float32 and 4-bit) ---
    if "suite_b" in results and results["suite_b"]:
        sb = results["suite_b"]
        sb_stats = results.get("suite_b_stats", {})
        methods = sb["methods"]

        for regime, tab_label, cap_tag in [
            ("Float32", "tab:surr_f32", "Float32 trained ReLU MLP surrogates"),
            ("4bit", "tab:surr_q4", "Static 4-bit post-training quantized ReLU MLP surrogates"),
        ]:
            t_keys = [k for k in sb["tasks"] if sb["tasks"][k]["regime"] == regime]
            if not t_keys:
                continue
            lines.append(r"\begin{table}[t]")
            lines.append(r"\centering")
            lines.append(
                r"\caption{Suite B (" + cap_tag + r"): True objective $f_{\mathrm{true}}(x^*)$ (mean $\pm$ std over "
                + str(len(sb["seeds"]))
                + r" seeds), boundary hits, OOD ratio, and GPU runtime. Markers indicate Holm-adjusted Wilcoxon tests vs.\ AMIO ($p=1$).}"
            )
            lines.append(r"\label{" + tab_label + r"}")
            lines.append(r"\resizebox{\textwidth}{!}{%")
            lines.append(r"\begin{tabular}{l" + "c" * len(t_keys) + r"cc}")
            lines.append(r"\toprule")
            b_hdrs = [sb["tasks"][tk]["benchmark"] for tk in t_keys]
            lines.append("Method & " + " & ".join(b_hdrs) + r" & Avg Rank & Avg ms \\")
            lines.append(r"\midrule")

            best_per_t = {}
            for tk in t_keys:
                means = {m: np.mean(sb["tasks"][tk]["methods"][m]["true"]) for m in methods if sb["tasks"][tk]["methods"][m]["true"]}
                best_per_t[tk] = max(means.values())

            fr_ranks = sb_stats.get("friedman", {}).get(regime, {}).get("avg_ranks", {})
            wilc = sb_stats.get("wilcoxon_vs_amio", {})

            for m in methods:
                row = [m.replace("%", r"\%")]
                ms_all = []
                for tk in t_keys:
                    md = sb["tasks"][tk]["methods"][m]
                    if not md["true"]:
                        row.append("--")
                        continue
                    mu, sd = np.mean(md["true"]), np.std(md["true"])
                    ms_all.append(np.mean(md["ms"]))
                    mark = ""
                    if m != "AMIO (p=1)" and tk in wilc and m in wilc[tk]:
                        mark = sig_marker(wilc[tk][m]["p_holm"], wilc[tk][m]["amio_dir"])
                    cell = f"{mu:.3f}$\\pm${sd:.3f}{mark}"
                    if abs(mu - best_per_t[tk]) <= 1e-3:
                        cell = r"\textbf{" + cell + "}"
                    row.append(cell)
                rk_str = f"{fr_ranks[m]:.2f}" if m in fr_ranks else "--"
                ms_str = f"{np.mean(ms_all):.1f}" if ms_all else "--"
                row.extend([rk_str, ms_str])
                lines.append(" & ".join(row) + r" \\")
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}}")
            lines.append(r"\end{table}")
            lines.append("")

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[Saved LaTeX tables] -> {out_path}")


# ==============================================================================
# 8. Publication-Quality Vector PDF Figures (Matplotlib)
# ==============================================================================

def configure_plot_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def draw_cov_ellipse(ax, mu, cov, n_std=1.5, **kwargs):
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-8)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2.0 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mu, width=w, height=h, angle=theta, **kwargs)
    ax.add_patch(ell)


def generate_fig1_valley_split(device: torch.device, out_path: str):
    """Fig 1: 2D geometric illustration of AMIO covariance ellipsoids & eigenvector valley splitting."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # --- Panel A: 2D Symmetric Twin Peaks ---
    c1 = torch.tensor([-0.85, -0.55], device=device)
    c2 = torch.tensor([0.85, 0.55], device=device)
    def f_twin(X):
        g1 = torch.exp(-((X - c1) ** 2).sum(dim=-1) / (2 * 0.42**2))
        g2 = torch.exp(-((X - c2) ** 2).sum(dim=-1) / (2 * 0.42**2))
        return torch.maximum(g1, g2)

    low2 = torch.tensor([-2.0, -2.0], device=device)
    high2 = torch.tensor([2.0, 2.0], device=device)
    res_t = amio_optimize(f_twin, low2, high2, p=1.0, max_branches=4, n_iters=14, n_samples=4096, seed=7, record_history=True)

    gx = np.linspace(-2.0, 2.0, 180)
    XX, YY = np.meshgrid(gx, gx)
    grid_t = torch.tensor(np.column_stack([XX.ravel(), YY.ravel()]), dtype=torch.float32, device=device)
    with torch.no_grad():
        ZZ = f_twin(grid_t).cpu().numpy().reshape(XX.shape)

    ax = axes[0]
    ax.contourf(XX, YY, ZZ, levels=18, cmap="YlGnBu_r", alpha=0.82)
    ax.contour(XX, YY, ZZ, levels=10, colors="black", linewidths=0.35, alpha=0.35)

    h0 = res_t["history"][0]
    mu0, cov0 = h0["pre_split"]
    draw_cov_ellipse(ax, mu0, cov0, n_std=1.5, facecolor="none", edgecolor="#D55E00", lw=1.8, ls="--", label="Iter 0 ellipsoid (valley)")
    ax.scatter([mu0[0]], [mu0[1]], color="#D55E00", marker="x", s=70, lw=2, zorder=6, label=r"Initial centroid $\mu_0$ ($f(\mu_0)<h_0^{\mathrm{int}}$)")

    if h0["split_v"] is not None:
        v = h0["split_v"]
        perp = np.array([-v[1], v[0]])
        t_line = np.linspace(-1.7, 1.7, 50)
        ax.plot(mu0[0] + t_line * perp[0], mu0[1] + t_line * perp[1], color="#CC79A7", lw=2.0, ls=":", label=r"Split hyperplane $\perp v_1$")
        ax.annotate("", xy=mu0 + 0.75 * v, xytext=mu0, arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=2.0))

    colors_br = ["#0072B2", "#E69F00"]
    for idx_it, alpha_e in [(1, 0.55), (4, 0.75), (12, 1.0)]:
        if idx_it < len(res_t["history"]):
            for b_i, (b_mu, b_cov) in enumerate(res_t["history"][idx_it]["branches"][:2]):
                lbl = f"Branch {b_i+1} (iters 1,4,12)" if idx_it == 12 else None
                draw_cov_ellipse(ax, b_mu, b_cov, n_std=1.5, facecolor="none", edgecolor=colors_br[b_i], lw=1.6, alpha=alpha_e, label=lbl)
                if idx_it == 12:
                    ax.scatter([b_mu[0]], [b_mu[1]], color=colors_br[b_i], s=45, edgecolor="white", zorder=7)

    ax.set_title("(a) Eigenvector Valley Splitting on Twin Peaks")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.legend(loc="upper left", framealpha=0.88)

    # --- Panel B: 2D Shifted Rosenbrock Curved Ridge ---
    shift_r = torch.tensor([-0.25, 0.15], device=device)
    def f_rosen(X):
        Z = X - shift_r
        return -(100.0 * (Z[:, 1] - Z[:, 0] ** 2) ** 2 + (1.0 - Z[:, 0]) ** 2)

    res_r = amio_optimize(f_rosen, low2, high2, p=1.0, max_branches=2, n_iters=25, n_samples=4096, seed=11, record_history=True)
    with torch.no_grad():
        ZZ_r = np.log10(-f_rosen(grid_t).cpu().numpy().reshape(XX.shape) + 1.0)

    ax2 = axes[1]
    ax2.contourf(XX, YY, -ZZ_r, levels=20, cmap="YlGnBu_r", alpha=0.82)
    ax2.contour(XX, YY, -ZZ_r, levels=12, colors="black", linewidths=0.35, alpha=0.30)

    traj = []
    for it_idx in [0, 2, 5, 10, 18, 25]:
        if it_idx < len(res_r["history"]):
            b_mu, b_cov = res_r["history"][it_idx]["branches"][0]
            traj.append(b_mu)
            draw_cov_ellipse(ax2, b_mu, b_cov, n_std=1.5, facecolor="none", edgecolor="#D55E00", lw=1.5, alpha=0.35 + 0.65 * (it_idx / 25.0))
    traj = np.array(traj)
    ax2.plot(traj[:, 0], traj[:, 1], "-o", color="#D55E00", markersize=4, lw=1.6, label="AMIO centroid trajectory")
    opt_r = (1.0 + shift_r).cpu().numpy()
    ax2.scatter([opt_r[0]], [opt_r[1]], marker="*", s=160, color="#009E73", edgecolor="black", zorder=8, label="True global optimum")
    ax2.set_title("(b) Anisotropic Ellipsoid Alignment on Shifted Rosenbrock")
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("$x_2$")
    ax2.set_xlim(-2, 2)
    ax2.set_ylim(-2, 2)
    ax2.legend(loc="lower right", framealpha=0.88)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[Saved Figure 1] -> {out_path}")


def generate_fig2_p_spectrum(results: Dict, out_path: str):
    """Fig 2: Unified (f-h)_+^p spectrum tradeoff + macro-multimodal vs micro-rugged splitting ablation."""
    if "suite_a" not in results or not results["suite_a"]:
        return
    configure_plot_style()
    sa = results["suite_a"]["benchmarks"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # --- Panel A: Normalized success / quality across p in {0, 0.5, 1, 2} ---
    ax = axes[0]
    p_labels = ["AMIO (p=0)", "AMIO (p=0.5)", "AMIO (p=1)", "AMIO (p=2)"]
    p_x = [0.0, 0.5, 1.0, 2.0]

    # Plot success rates on DeceptiveBiFunnel-6D vs ShiftedRastrigin-8D
    curves = [
        ("DeceptiveBiFunnel-6D", "Deceptive Bi-Funnel (6D) — narrow taller peak", "#0072B2", "-o"),
        ("ShiftedRastrigin-8D", "Shifted Rastrigin (8D) — micro-rugged ripples", "#D55E00", "-s"),
        ("ShiftedAckley-10D", "Shifted Ackley (10D) — global funnel + ripples", "#009E73", "-^"),
    ]
    for b_key, lbl, col, fmt in curves:
        if b_key not in sa:
            continue
        thr = sa[b_key]["succ_thr"]
        ys = []
        for pm in p_labels:
            vals = sa[b_key]["methods"][pm]["true"]
            ys.append(100.0 * sum(v >= thr for v in vals) / max(len(vals), 1))
        ax.plot(p_x, ys, fmt, color=col, lw=2.0, markersize=6, label=lbl)

        # Reference markers for CE (left) and CBO (right)
        ce_vals = sa[b_key]["methods"]["CE (top-10%)"]["true"]
        cbo_vals = sa[b_key]["methods"]["CBO (aniso)"]["true"]
        ce_sr = 100.0 * sum(v >= thr for v in ce_vals) / max(len(ce_vals), 1)
        cbo_sr = 100.0 * sum(v >= thr for v in cbo_vals) / max(len(cbo_vals), 1)
        ax.scatter([-0.22], [ce_sr], color=col, marker="D", s=45, alpha=0.85)
        ax.scatter([2.25], [cbo_sr], color=col, marker="P", s=55, alpha=0.85)

    ax.axvline(-0.11, color="gray", ls=":", lw=0.9)
    ax.axvline(2.13, color="gray", ls=":", lw=0.9)
    ax.set_xticks([-0.22, 0.0, 0.5, 1.0, 2.0, 2.25])
    ax.set_xticklabels(["CE\n(top-10%)", "$p=0$\n(IGO)", "$p=0.5$", "$p=1$\n(AMIO)", "$p=2$", "CBO\n($p\\to\\infty$)"])
    ax.set_ylabel("Global Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.set_title(r"(a) Weighting Exponent Spectrum $(f(x)-h_i)_+^p$")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", framealpha=0.9)

    # --- Panel B: Valley-Splitting Ablation ---
    ax2 = axes[1]
    abl_tasks = [
        ("ExactTwinPeaks-8D", "TwinPeaks\n(8D)"),
        ("ExactHeat24Modes-8D", "Heat24\n(8D)"),
        ("DeceptiveBiFunnel-6D", "BiFunnel\n(6D)"),
        ("ShiftedRastrigin-8D", "Rastrigin\n(8D)"),
    ]
    present = [(k, lbl) for k, lbl in abl_tasks if k in sa]
    x_pos = np.arange(len(present))
    w = 0.25

    def get_sr(m_name):
        out = []
        for k, _ in present:
            vals = sa[k]["methods"][m_name]["true"]
            thr = sa[k]["succ_thr"]
            out.append(100.0 * sum(v >= thr for v in vals) / max(len(vals), 1))
        return out

    ax2.bar(x_pos - w, get_sr("AMIO (p=1)"), width=w, color="#56B4E9", edgecolor="black", lw=0.6, label="AMIO (p=1, NoSplit)")
    ax2.bar(x_pos, get_sr("AMIO (p=1, Split)"), width=w, color="#0072B2", edgecolor="black", lw=0.6, label="AMIO (p=1, Split)")
    ax2.bar(x_pos + w, get_sr("CE (top-10%)"), width=w, color="#E69F00", edgecolor="black", lw=0.6, label="CE (top-10%)")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in present])
    ax2.set_ylabel("Global Success Rate (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Eigenvector Splitting: Macro-Modes vs. Micro-Ripples")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[Saved Figure 2] -> {out_path}")


def generate_fig3_ood_frontier(results: Dict, out_path: str):
    """Fig 3: Goodhart/OOD scatter on RobotArm-10D + Speed vs. Friedman Rank across Suite B."""
    if "suite_b" not in results or not results["suite_b"]:
        return
    configure_plot_style()
    sb = results["suite_b"]
    sb_stats = results.get("suite_b_stats", {})

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))

    # --- Panel A: RobotArm-10D [Float32] Surrogate vs True Scatter ---
    ax = axes[0]
    tk = "RobotArm-10D [Float32]"
    palette = {
        "AMIO (p=1)": ("#0072B2", "o"),
        "AMIO-Robust": ("#56B4E9", "v"),
        "CE (top-10%)": ("#009E73", "s"),
        "CBO (aniso)": ("#E69F00", "^"),
        "CMA-ES (6-st)": ("#D55E00", "D"),
        "Adam (64-st)": ("#CC79A7", "X"),
        "Sobol": ("#777777", "P"),
    }
    if tk in sb["tasks"]:
        td = sb["tasks"][tk]["methods"]
        for m_name, (col, mk) in palette.items():
            if m_name not in td or not td[m_name]["true"]:
                continue
            ys = td[m_name]["surr"]
            yt = td[m_name]["true"]
            ood = np.mean(td[m_name]["ood"])
            bnd = np.mean(td[m_name]["bnd"])
            ax.scatter(
                ys, yt, color=col, marker=mk, s=42, alpha=0.82, edgecolor="white", lw=0.4,
                label=f"{m_name} (Bnd={bnd:.1f}, OOD={ood:.2f}x)",
            )
        ax.axhline(0.99, color="black", ls="--", lw=0.9, alpha=0.6)
        ax.text(1.01, 0.995, "True physical max (~0.99)", fontsize=8, va="bottom")
        ax.set_xlabel(r"Surrogate Prediction $\hat{f}(x^*)$")
        ax.set_ylabel(r"True Physical Objective $f_{\mathrm{true}}(x^*)$")
        ax.set_title("(a) Goodhart Over-Optimization on RobotArm-10D (Float32)")
        ax.grid(alpha=0.28)
        ax.legend(loc="lower left", fontsize=7.6, framealpha=0.9)

    # --- Panel B: GPU Wall-Clock Time vs. Average Friedman Rank (All 8 Surrogate Tasks) ---
    ax2 = axes[1]
    all_ranks = sb_stats.get("friedman", {}).get("All", {}).get("avg_ranks", {})
    for m_name, (col, mk) in palette.items():
        if m_name not in all_ranks:
            continue
        ms_list = [np.mean(sb["tasks"][k]["methods"][m_name]["ms"]) for k in sb["tasks"] if sb["tasks"][k]["methods"][m_name]["ms"]]
        if not ms_list:
            continue
        avg_ms = float(np.mean(ms_list))
        rk = all_ranks[m_name]
        ax2.scatter([avg_ms], [rk], color=col, marker=mk, s=110, edgecolor="black", lw=0.7, zorder=5)
        ax2.annotate(m_name, (avg_ms, rk), xytext=(7, 3), textcoords="offset points", fontsize=8.5)

    ax2.set_xscale("log")
    ax2.invert_yaxis()  # Lower rank (top) = better
    ax2.set_xlabel("Mean GPU Wall-Clock Runtime per Run (ms, log scale)")
    ax2.set_ylabel("Mean Friedman Rank across All 8 Surrogate Tasks (lower = better)")
    ax2.set_title("(b) Accuracy-Speed Pareto Frontier (Float32 + 4-bit PTQ)")
    ax2.grid(True, which="both", alpha=0.28)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[Saved Figure 3] -> {out_path}")


# ==============================================================================
# 9. CLI Main Entrypoint
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="JGO Phase 1 Unified Benchmark & Figure Generator")
    parser.add_argument("--seeds", type=int, default=20, help="Number of random seeds per task (default: 20)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test with 3 seeds")
    parser.add_argument("--suite", choices=["all", "A", "B", "figs"], default="all", help="Which suite to run")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Output directory for JSON, TeX, PDFs")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    json_path = os.path.join(args.outdir, "results_jgo.json")
    tex_path = os.path.join(args.outdir, "tables_jgo.tex")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    seeds = [101 + 17 * i for i in range(n_seeds)]

    print(f"Device: {device} | CMA-ES available: {HAS_CMAES} | Seeds: {n_seeds} | Suite: {args.suite}")

    results = {}
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as fh:
            results = json.load(fh)

    t_start = time.perf_counter()

    if args.suite in ("all", "A"):
        results["suite_a"] = run_suite_a(device, seeds)
        run_env.record(results, "suite_a")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

    if args.suite in ("all", "B"):
        results["suite_b"] = run_suite_b(device, seeds)
        results["suite_b_stats"] = compute_suite_b_stats(results["suite_b"])
        run_env.record(results, "suite_b")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

        print("\n" + "=" * 90)
        print("SUITE B FRIEDMAN AVERAGE RANKS (lower = better)")
        print("=" * 90)
        for subset_name, fr in results["suite_b_stats"]["friedman"].items():
            rk_str = " | ".join(f"{m}: {v:.2f}" for m, v in sorted(fr["avg_ranks"].items(), key=lambda kv: kv[1]))
            print(f"  [{subset_name:<7}] chi2={fr['chi2']:.1f}, p={fr['p_value']:.2e} -> {rk_str}")

    if args.suite == "figs" and "suite_b" in results and "suite_b_stats" not in results:
        results["suite_b_stats"] = compute_suite_b_stats(results["suite_b"])

    # Export LaTeX tables & vector PDF figures
    export_latex_tables(results, tex_path)
    generate_fig1_valley_split(device, os.path.join(args.outdir, "fig1_valley_split_2d.pdf"))
    generate_fig2_p_spectrum(results, os.path.join(args.outdir, "fig2_p_spectrum.pdf"))
    generate_fig3_ood_frontier(results, os.path.join(args.outdir, "fig3_ood_frontier.pdf"))

    print(f"\nDone in {(time.perf_counter() - t_start):.1f}s. Artifacts saved in: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
