#!/usr/bin/env python3
"""
Test 2: Deeper Residual Surrogates (Depth 6 & 8) & High-Dimensional Scaling (20D & 32D)
=======================================================================================
Directly tests two critical scaling questions for the unified integral-moment framework:

  Part A — Deeper Networks (ResMLP-6 & ResMLP-8, Float32 & Static 4-bit PTQ):
    - Benchmarks: RobotArm-10D (d=10) and AntennaArray-12D (d=12)
    - Tests whether OOD boundary collapse, 4-bit plateau resilience, and GPU speedups
      over multi-start CMA-ES strengthen as network depth increases to 6 and 8 layers.

  Part B — Higher Dimensions (d=20 & d=32, Float32 & Static 4-bit PTQ):
    - Benchmarks: RobotArm-20D (20-link planar arm) and AntennaArray-32D (32-element array)
    - Directly tests the high-dimensional rejection-sampling bottleneck (AMIO-Reject)
      against boundary-reflecting variants:
        * AMIO-Reflect (p=1, full covariance with light diagonal shrinkage + reflection)
        * AMIO-Diag    (p=1, O(d) diagonal covariance + reflection, zero eigendecomp)
        * AMIO-Robust  (scale-certified robust mode with reflection)
      alongside CE (Reflect), CBO (aniso), CMA-ES (4-st), Smoothed-Adam, ZO-ES, and Adam.

Usage:
  Fast 3-seed check (~2 min on CUDA):
      python test2_depth_and_highdim.py --quick

  Full 10-seed run (~6-9 min on CUDA):
      python test2_depth_and_highdim.py --seeds 10

  Run only Part A or Part B:
      python test2_depth_and_highdim.py --part A --seeds 10
      python test2_depth_and_highdim.py --part B --seeds 10
"""

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, spearmanr
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn
import torch.nn.functional as F

try:
    from cmaes import CMA
    HAS_CMAES = True
except ImportError:
    HAS_CMAES = False


def sync_time(device: torch.device) -> float:
    """Synchronize CUDA before reading wall-clock timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def reflect_to_box(X: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """
    Coordinate-wise mirror reflection of arbitrary points X into [low, high].
    Preserves 100% sample efficiency in high dimensions (d=20..50+) without piling
    mass onto box walls like hard clamping.
    """
    span = (high - low).clamp(min=1e-12)
    rel = (X - low) / span
    # Fold into [0, 2) via modulo, then mirror values > 1 back into [0, 1]
    mod2 = torch.remainder(rel, 2.0)
    folded = torch.where(mod2 <= 1.0, mod2, 2.0 - mod2)
    return torch.clamp(low + folded * span, low, high)


# ==============================================================================
# 1. Scalable Integral-Moment Optimizers (Rejection vs. Reflection, Full vs. Diag)
# ==============================================================================

@dataclass
class Branch:
    mu: torch.Tensor
    cov: torch.Tensor  # (d, d) if full-cov, or (d,) variance vector if diagonal
    h: float
    score: float


@torch.no_grad()
def eval_gaussian_ball(
    f: Callable[[torch.Tensor], torch.Tensor],
    centers: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    sigma: float,
    n_samples: int,
    gen: torch.Generator,
    use_reflection: bool = True,
) -> torch.Tensor:
    """
    Evaluate local Gaussian-smoothed score E[f(c + sigma * xi)] inside [low, high].
    Uses mirror reflection when use_reflection=True so high-D evaluations stay
    100% in-bounds without dropping samples.
    """
    m_pts, d = centers.shape
    Z = torch.randn((m_pts, n_samples, d), generator=gen, device=centers.device, dtype=centers.dtype)
    X_loc = centers[:, None, :] + sigma * Z

    if use_reflection:
        X_in = reflect_to_box(X_loc, low, high)
        y_all = f(X_in.reshape(-1, d)).reshape(m_pts, n_samples)
        return y_all.mean(dim=-1)

    in_b = ((X_loc >= low) & (X_loc <= high)).all(dim=-1)
    y_all = f(X_loc.reshape(-1, d)).reshape(m_pts, n_samples)
    in_b_f = in_b.to(dtype=centers.dtype)
    counts = in_b_f.sum(dim=-1)
    y_center = f(centers)
    return torch.where(counts > 0, (y_all * in_b_f).sum(dim=-1) / counts.clamp(min=1.0), y_center)


@torch.no_grad()
def amio_optimize(
    f: Callable[[torch.Tensor], torch.Tensor],
    low: torch.Tensor,
    high: torch.Tensor,
    p: float = 1.0,
    n_iters: int = 45,
    n_samples: int = 4096,
    max_branches: int = 4,
    smooth_alpha: float = 0.70,
    inflation: float = 1.25,
    jitter: float = 1e-6,
    r_min: float = 0.0,
    min_active_frac: float = 0.15,
    robust_eval_samples: int = 192,
    boundary_mode: str = "reflect",  # "reflect" or "reject"
    diagonal: bool = False,          # True -> O(d) diagonal variance, no eigendecomp
    shrinkage: float = 0.0,          # Ledoit-Wolf-style blend toward diag(cov)
    seed: int = 42,
) -> Tuple[torch.Tensor, float, float]:
    """
    Unified Adaptive Moment Integral Optimization supporting:
      - Rejection sampling (original) vs. mirror reflection (high-D scalable)
      - Full covariance (with optional diagonal shrinkage) vs. O(d) diagonal covariance
      - Standard (r_min=0) vs. scale-certified robust mode (r_min > 0)
    Returns: (best_x, elapsed_ms, avg_in_bounds_acceptance_rate)
    """
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    box_diag = torch.norm(high - low).item()
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    min_active = max(2 * d + 2, 16) if not diagonal else max(d + 4, 16)

    robust_mode = r_min > 0.0
    min_sigma = (r_min / np.sqrt(d)) if robust_mode else 0.0
    var_floor = max(rel_jitter, min_sigma**2)
    use_reflect = boundary_mode == "reflect"
    gen = torch.Generator(device=device).manual_seed(seed)
    accept_rates: List[float] = []

    def weighted_moments(X_sub: torch.Tensor, m_pos: torch.Tensor):
        if p == 0.0:
            raw_w = torch.ones_like(m_pos)
        else:
            scale = m_pos.max().clamp(min=1e-12)
            raw_w = (m_pos / scale).pow(p)
        s = raw_w.sum()
        if s.item() <= 1e-12:
            w = torch.full((X_sub.shape[0],), 1.0 / max(X_sub.shape[0], 1), device=device, dtype=dtype)
        else:
            w = raw_w / s

        mu = (w[:, None] * X_sub).sum(dim=0)
        diff = X_sub - mu
        if diagonal:
            var = (w[:, None] * (diff ** 2)).sum(dim=0)
            return mu, var.clamp(min=rel_jitter)

        cov = (diff * w[:, None]).T @ diff
        cov = 0.5 * (cov + cov.T)
        if shrinkage > 0.0:
            cov = (1.0 - shrinkage) * cov + shrinkage * torch.diag(torch.diag(cov))
        return mu, cov

    def eval_centroid(mu_pt: torch.Tensor) -> float:
        if not robust_mode:
            return f(mu_pt.unsqueeze(0)).item()
        return eval_gaussian_ball(
            f, mu_pt.unsqueeze(0), low, high, min_sigma, robust_eval_samples, gen, use_reflection=use_reflect
        ).item()

    def dom_direction_and_var(cov_obj: torch.Tensor) -> Tuple[torch.Tensor, float]:
        if diagonal:
            idx = int(torch.argmax(cov_obj).item())
            v = torch.zeros(d, device=device, dtype=dtype)
            v[idx] = 1.0
            return v, float(cov_obj[idx].item())
        e_vals, e_vecs = torch.linalg.eigh(cov_obj + rel_jitter * eye)
        return e_vecs[:, -1], float(e_vals[-1].item())

    def trace_of(cov_obj: torch.Tensor) -> float:
        return float(cov_obj.sum().item()) if diagonal else float(torch.trace(cov_obj).item())

    def try_split(X_act, m_act, mu_c, cov_c, h_floor):
        v_dom, _ = dom_direction_and_var(cov_c)
        side = ((X_act - mu_c) @ v_dom) >= 0
        if side.sum().item() >= min_active and (~side).sum().item() >= min_active:
            mu_p, cov_p = weighted_moments(X_act[side], m_act[side])
            mu_n, cov_n = weighted_moments(X_act[~side], m_act[~side])
            mu_p, mu_n = torch.clamp(mu_p, low, high), torch.clamp(mu_n, low, high)
            sp, sn = eval_centroid(mu_p), eval_centroid(mu_n)
            if not diagonal:
                cov_p = cov_p + rel_jitter * eye
                cov_n = cov_n + rel_jitter * eye
            return [
                Branch(mu_p, cov_p, max(h_floor, sp), sp),
                Branch(mu_n, cov_n, max(h_floor, sn), sn),
            ]
        return None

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
                rad = np.sqrt(trace_of(cand.cov) + trace_of(k.cov) + 1e-12)
                if dist < 1.25 * rad:
                    v_mid = eval_centroid(0.5 * (cand.mu + k.mu))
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
    h0 = y0.mean().item()
    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0

    if active0.sum().item() < min_active:
        mu0 = 0.5 * (low + high)
        init_var = ((high - low) / 4.0) ** 2
        cov0 = init_var if diagonal else torch.diag(init_var)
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

        valley0 = (sc0 < h_int0) if not robust_mode else (sc0 < 0.5 * (h0 + h_int0))
        if valley0 and max_branches > 1:
            children = try_split(X_act0, m_act0, mu0, cov0, h_int0)
            if children is not None:
                branches = children
                for ch in children:
                    if ch.score > best_score:
                        best_mu, best_score = ch.mu.clone(), ch.score
            else:
                branches = [Branch(mu0, cov0 if diagonal else cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]
        else:
            branches = [Branch(mu0, cov0 if diagonal else cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]

    # --- Main Adaptive Moment Loop ---
    for _ in range(n_iters):
        next_branches: List[Branch] = []
        per_branch = max(256, n_samples // len(branches))

        for br in branches:
            Z = torch.randn((per_branch, d), generator=gen, device=device, dtype=dtype)
            if diagonal:
                stds = (inflation * br.cov).clamp(min=var_floor).sqrt()
                X = br.mu + Z * stds[None, :]
            else:
                cov_s = 0.5 * (inflation * br.cov + inflation * br.cov.T) + rel_jitter * eye
                eigvals, eigvecs = torch.linalg.eigh(cov_s)
                eigvals = eigvals.clamp(min=var_floor)
                X = br.mu + Z @ (eigvecs * eigvals.sqrt()).T

            if use_reflect:
                X_in = reflect_to_box(X, low, high)
                accept_rates.append(1.0)
            else:
                in_bounds = ((X >= low) & (X <= high)).all(dim=-1)
                accept_rates.append(float(in_bounds.float().mean().item()))
                X_in = X[in_bounds]
                if X_in.shape[0] < min_active:
                    next_branches.append(Branch(torch.clamp(br.mu, low, high), 0.5 * br.cov, br.h, br.score))
                    continue

            y = f(X_in)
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

            _, max_eig = dom_direction_and_var(cov_new)
            if not robust_mode:
                valley = sc_new < h_int
            else:
                mid_level = 0.5 * (y.mean().item() + h_int)
                valley = (max_eig > (1.5 * min_sigma) ** 2) and (sc_new < mid_level)

            if valley and max_branches > 1:
                children = try_split(X_act, m_act, mu_new, cov_new, h_int)
                if children is not None:
                    for ch in children:
                        if ch.score > best_score:
                            best_mu, best_score = ch.mu.clone(), ch.score
                    next_branches.extend(children)
                    continue

            mu_sm = torch.clamp(smooth_alpha * mu_new + (1.0 - smooth_alpha) * br.mu, low, high)
            if diagonal:
                cov_sm = (smooth_alpha * cov_new + (1.0 - smooth_alpha) * br.cov).clamp(min=rel_jitter)
            else:
                cov_sm = smooth_alpha * cov_new + (1.0 - smooth_alpha) * br.cov
                cov_sm = 0.5 * (cov_sm + cov_sm.T) + rel_jitter * eye

            sc_sm = eval_centroid(mu_sm)
            if sc_sm > best_score:
                best_mu, best_score = mu_sm.clone(), sc_sm

            next_branches.append(Branch(mu_sm, cov_sm, max(h_int, sc_new, sc_sm), sc_sm))

        branches = merge_and_prune(next_branches)

    avg_acc = float(np.mean(accept_rates)) if accept_rates else 1.0
    return best_mu, (sync_time(device) - t0) * 1000.0, avg_acc


@torch.no_grad()
def cross_entropy_optimize(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    n_iters: int = 45,
    n_samples: int = 4096,
    elite_frac: float = 0.10,
    smooth_alpha: float = 0.70,
    jitter: float = 1e-6,
    boundary_mode: str = "reflect",
    shrinkage: float = 0.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """GPU-batched Cross-Entropy with reflection & optional shrinkage for high-D fairness."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    use_reflect = boundary_mode == "reflect"
    gen = torch.Generator(device=device).manual_seed(seed)

    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    k0 = max(int(n_samples * elite_frac), 2 * d + 2)
    elites0 = X0[torch.topk(y0, k0).indices]
    mu = elites0.mean(dim=0)
    diff0 = elites0 - mu
    cov = (diff0.T @ diff0) / k0
    if shrinkage > 0.0:
        cov = (1.0 - shrinkage) * cov + shrinkage * torch.diag(torch.diag(cov))
    cov = cov + rel_jitter * eye
    best_mu, best_val = mu.clone(), f(mu.unsqueeze(0)).item()

    for _ in range(n_iters):
        cov_s = 0.5 * (cov + cov.T) + rel_jitter * eye
        eigvals, eigvecs = torch.linalg.eigh(cov_s)
        eigvals = eigvals.clamp(min=rel_jitter)
        Z = torch.randn((n_samples, d), generator=gen, device=device, dtype=dtype)
        X = mu + Z @ (eigvecs * eigvals.sqrt()).T
        if use_reflect:
            X_in = reflect_to_box(X, low, high)
        else:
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
        if shrinkage > 0.0:
            cov_e = (1.0 - shrinkage) * cov_e + shrinkage * torch.diag(torch.diag(cov_e))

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
) -> Tuple[torch.Tensor, float]:
    """GPU-batched Anisotropic Consensus-Based Optimization (O(d), naturally high-D)."""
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


# ==============================================================================
# 2. Classical & Smoothed Baselines: CMA-ES, Smoothed-Adam, ZO-ES, Plain Adam
# ==============================================================================

def multistart_cmaes(
    f, low, high, n_restarts=4, max_evals_total=24_000, seed=42
) -> Tuple[Optional[torch.Tensor], float]:
    """Multi-start CMA-ES baseline (CPU ask/tell + GPU batched population evaluation)."""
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


def multistart_adam(f, low, high, n_starts=64, n_steps=200, lr=0.03, seed=42) -> Tuple[torch.Tensor, float]:
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    sobol = torch.quasirandom.SobolEngine(dimension=low.numel(), scramble=True, seed=seed)
    X = (low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        loss = -f(X).sum()
        if loss.requires_grad:
            loss.backward()
            opt.step()
        with torch.no_grad():
            X.clamp_(low, high)
    with torch.no_grad():
        best_x = X[torch.argmax(f(X))].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


def smoothed_adam(
    f, low, high, r_min=0.20, n_starts=64, n_steps=200, n_mc=32, lr=0.03, eval_samples=192, seed=42
) -> Tuple[torch.Tensor, float]:
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    sigma = r_min / np.sqrt(d)
    gen = torch.Generator(device=device).manual_seed(seed)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X = (low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)

    for _ in range(n_steps):
        opt.zero_grad()
        Z = torch.randn((n_starts, n_mc, d), generator=gen, device=device, dtype=dtype)
        X_pert = X[:, None, :] + sigma * Z
        y_pert = f(X_pert.reshape(-1, d)).reshape(n_starts, n_mc)
        loss = -y_pert.mean(dim=-1).sum()
        if loss.requires_grad:
            loss.backward()
            opt.step()
        with torch.no_grad():
            X.clamp_(low, high)

    with torch.no_grad():
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen, use_reflection=True)
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


def zeroth_order_es(
    f, low, high, r_min=0.20, n_starts=64, n_steps=200, n_pairs=16, lr=0.03, eval_samples=192, seed=42
) -> Tuple[torch.Tensor, float]:
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    sigma = r_min / np.sqrt(d)
    gen = torch.Generator(device=device).manual_seed(seed)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X = (low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)

    for _ in range(n_steps):
        opt.zero_grad()
        with torch.no_grad():
            Z = torch.randn((n_starts, n_pairs, d), generator=gen, device=device, dtype=dtype)
            y_pos = f((X[:, None, :] + sigma * Z).reshape(-1, d)).reshape(n_starts, n_pairs)
            y_neg = f((X[:, None, :] - sigma * Z).reshape(-1, d)).reshape(n_starts, n_pairs)
            grad_est = ((y_pos - y_neg)[:, :, None] * Z).mean(dim=1) / (2.0 * sigma)
        X.grad = -grad_est
        opt.step()
        with torch.no_grad():
            X.clamp_(low, high)

    with torch.no_grad():
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen, use_reflection=True)
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


# ==============================================================================
# 3. Scalable Physical Design Objectives (10D, 12D, 20D, 32D)
# ==============================================================================

def make_robot_arm_fn(d: int, device: torch.device):
    """
    d-link planar robotic arm inverse design (d=10 or d=20):
    Total reach fixed at 2.5 units (link_len = 2.5 / d), reaching (1.35, 0.85)
    while avoiding obstacle at (0.65, 0.42, r=0.38) and minimizing bending energy.
    """
    link_len = 2.5 / float(d)
    angle_span = 2.2 * np.sqrt(10.0 / float(d))  # Keeps cumulative curvature comparable across d
    tgt_x, tgt_y = 1.35, 0.85
    obs_x, obs_y, obs_r = 0.65, 0.42, 0.38

    def f(X: torch.Tensor) -> torch.Tensor:
        theta = (X - 0.5) * angle_span
        phi = torch.cumsum(theta, dim=-1)
        px = torch.cumsum(link_len * torch.cos(phi), dim=-1)
        py = torch.cumsum(link_len * torch.sin(phi), dim=-1)
        dist_tgt_sq = (px[:, -1] - tgt_x) ** 2 + (py[:, -1] - tgt_y) ** 2
        dist_obs = torch.sqrt((px - obs_x) ** 2 + (py - obs_y) ** 2 + 1e-8)
        obs_pen = torch.relu(obs_r - dist_obs).pow(2).mean(dim=-1) * 10.0
        energy_pen = 0.04 * (theta ** 2).mean(dim=-1)
        return torch.exp(-dist_tgt_sq / 0.45) - 2.5 * obs_pen - energy_pen

    return f


def make_antenna_array_fn(d: int, device: torch.device):
    """
    d-element uniform linear phased array amplitude tapering (d=12 or d=32):
    Maximizes broadside directivity while suppressing sidelobes and placing
    two deep interferer nulls. Scales cleanly to arbitrary array size d.
    """
    k_idx = torch.arange(d, dtype=torch.float32, device=device) - (d - 1) / 2.0
    sl_start = 18.0 if d <= 16 else 10.0
    null_deg = [26.0, 42.0] if d <= 16 else [16.0, 32.0]

    sl_angles = torch.deg2rad(torch.linspace(sl_start, 85.0, 48, device=device))
    null_angles = torch.deg2rad(torch.tensor(null_deg, device=device))
    ph_sl = np.pi * torch.outer(torch.sin(sl_angles), k_idx)
    ph_null = np.pi * torch.outer(torch.sin(null_angles), k_idx)
    C_sl, S_sl = torch.cos(ph_sl), torch.sin(ph_sl)
    C_nl, S_nl = torch.cos(ph_null), torch.sin(ph_null)
    sqrt_d = float(np.sqrt(d))

    def f(X: torch.Tensor) -> torch.Tensor:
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
# 4. Deep Residual ReLU MLP (Depth 3, 6, 8) + Static 4-bit PTQ Twin
# ==============================================================================

class ResidualSurrogateMLP(nn.Module):
    """
    Configurable-depth ReLU MLP / ResMLP (depth = number of hidden Linear layers):
      - Input layer: Linear(d, width) -> ReLU
      - Hidden residual layers (depth - 1): h = ReLU(h + res_scale * Linear(width, width)(h))
        (uses skip connections for depth >= 4 so 6- and 8-layer nets train cleanly)
      - Output head: Linear(width, 1)
    """
    def __init__(self, d: int, width: int = 128, depth: int = 6):
        super().__init__()
        self.depth = depth
        self.use_res = depth >= 4
        self.res_scale = 0.5 if self.use_res else 1.0
        self.in_layer = nn.Linear(d, width)
        self.hidden_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.out_layer = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.in_layer(x))
        for layer in self.hidden_layers:
            if self.use_res:
                h = F.relu(h + self.res_scale * layer(h))
            else:
                h = F.relu(layer(h))
        return self.out_layer(h).squeeze(-1)


def quantize_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class QuantizedResMLP(nn.Module):
    """Static symmetric 4-bit PTQ twin of ResidualSurrogateMLP."""
    def __init__(self, float_net: ResidualSurrogateMLP, bits: int, calib_x: torch.Tensor):
        super().__init__()
        self.use_res = float_net.use_res
        self.res_scale = float_net.res_scale
        self.qmax = (1 << (bits - 1)) - 1
        self.in_layer = copy.deepcopy(float_net.in_layer)
        self.hidden_layers = nn.ModuleList([copy.deepcopy(m) for m in float_net.hidden_layers])
        self.out_layer = copy.deepcopy(float_net.out_layer)
        self.act_scales: List[float] = []

        with torch.no_grad():
            h = calib_x
            self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

            self.in_layer.weight.copy_(quantize_sym(self.in_layer.weight, bits))
            self.in_layer.bias.copy_(quantize_sym(self.in_layer.bias, bits))
            h = F.relu(self.in_layer(h))
            self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

            for layer in self.hidden_layers:
                layer.weight.copy_(quantize_sym(layer.weight, bits))
                layer.bias.copy_(quantize_sym(layer.bias, bits))
                h = F.relu(h + self.res_scale * layer(h)) if self.use_res else F.relu(layer(h))
                self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

            self.out_layer.weight.copy_(quantize_sym(self.out_layer.weight, bits))
            self.out_layer.bias.copy_(quantize_sym(self.out_layer.bias, bits))

    def _q(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._q(x, self.act_scales[0])
        h = F.relu(self.in_layer(h))
        h = self._q(h, self.act_scales[1])
        for i, layer in enumerate(self.hidden_layers):
            h = F.relu(h + self.res_scale * layer(h)) if self.use_res else F.relu(layer(h))
            h = self._q(h, self.act_scales[i + 2])
        return self.out_layer(h).squeeze(-1)


def train_resmlp_and_quantize(
    f_true, d: int, n_train: int, depth: int, device: torch.device, epochs: int = 260, batch_size: int = 512
):
    """Train ResidualSurrogateMLP with mini-batch Adam + cosine schedule, then build 4-bit twin."""
    torch.manual_seed(7)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
    X_all = sobol.draw(n_train + 4000).to(device)
    X_tr, X_val = X_all[:n_train], X_all[n_train:]

    with torch.no_grad():
        y_clean = f_true(X_tr)
        y_val = f_true(X_val)
        y_std = max(y_clean.std().item(), 1e-6)
        y_tr = y_clean + 0.025 * y_std * torch.randn_like(y_clean)
        ref_nn = torch.cdist(X_val[:512], X_tr).min(dim=-1).values.median().item()

    model = ResidualSurrogateMLP(d, width=128, depth=depth).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    gen_shuf = torch.Generator(device=device).manual_seed(7)

    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen_shuf, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            loss = F.mse_loss(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    q_model = QuantizedResMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()

    with torch.no_grad():
        yv = y_val.cpu().numpy()
        pf = model(X_val).cpu().numpy()
        pq = q_model(X_val).cpu().numpy()

    def r2(yt, yp):
        return float(1.0 - np.sum((yp - yt) ** 2) / np.sum((yt - np.mean(yt)) ** 2))

    fid = {
        "f32_r2": r2(yv, pf), "f32_rho": float(spearmanr(yv, pf).statistic),
        "q4_r2": r2(yv, pq),  "q4_rho": float(spearmanr(yv, pq).statistic),
    }
    return model, q_model, X_tr, float(ref_nn), fid


# ==============================================================================
# 5. Part A (Depth 6 & 8) and Part B (20D & 32D) Runners
# ==============================================================================

def compute_friedman(tasks: Dict, methods: List[str], filter_fn) -> Tuple[Dict[str, float], float, float]:
    keys = [k for k in tasks if filter_fn(tasks[k])]
    active_m = [m for m in methods if all(tasks[k]["methods"][m]["true"] for k in keys)]
    if not keys or len(active_m) < 2:
        return {}, 0.0, 1.0
    rows = []
    for k in keys:
        n_s = len(tasks[k]["methods"][active_m[0]]["true"])
        for s_i in range(n_s):
            vals = [tasks[k]["methods"][m]["true"][s_i] for m in active_m]
            rows.append(rankdata([-v for v in vals]))
    mat = np.array(rows)
    ranks = {m: float(mat[:, i].mean()) for i, m in enumerate(active_m)}
    try:
        chi2, pv = friedmanchisquare(*[mat[:, i] for i in range(len(active_m))])
        return ranks, float(chi2), float(pv)
    except Exception:
        return ranks, 0.0, 1.0


def run_part_a_depth(device: torch.device, seeds: List[int], skip_cmaes: bool = False) -> Dict:
    print("\n" + "=" * 94)
    print(f"PART A: DEEPER RESIDUAL SURROGATES (ResMLP-6 & ResMLP-8) | Seeds: {len(seeds)}")
    print("=" * 94)

    methods = [
        "AMIO (p=1)",
        "AMIO-Robust",
        "CE (top-10%)",
        "CBO (aniso)",
        "CMA-ES (4-st)",
        "Smoothed-Adam",
        "ZO-ES (64-st)",
        "Adam (64-st)",
    ]
    specs = [
        ("RobotArm-10D", 10, make_robot_arm_fn(10, device), 8000),
        ("AntennaArray-12D", 12, make_antenna_array_fn(12, device), 10000),
    ]
    depths = [6, 8]
    tasks_out: Dict = {}

    for b_name, d, f_true, n_train in specs:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        for depth in depths:
            model, q_model, X_tr, ref_nn, fid = train_resmlp_and_quantize(f_true, d, n_train, depth, device)
            print("\n" + "=" * 94)
            print(
                f"{b_name} | ResMLP-Depth={depth} | "
                f"Float32 R2={fid['f32_r2']:.4f} (rho={fid['f32_rho']:.4f}) | "
                f"4-bit R2={fid['q4_r2']:.4f} (rho={fid['q4_rho']:.4f})"
            )
            print("=" * 94)

            for regime, f_opt in [("Float32", model), ("4bit", q_model)]:
                tk = f"{b_name} [ResMLP-{depth} | {regime}]"
                t_data = {
                    "benchmark": b_name, "depth": depth, "regime": regime, "d": d, "fidelity": fid,
                    "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in methods},
                }

                for sd in seeds:
                    x_amio, ms_amio, _ = amio_optimize(f_opt, low, high, p=1.0, n_iters=40, r_min=0.0, boundary_mode="reflect", seed=sd)
                    x_rob, ms_rob, _ = amio_optimize(f_opt, low, high, p=1.0, n_iters=40, r_min=0.20, boundary_mode="reflect", seed=sd)
                    x_ce, ms_ce = cross_entropy_optimize(f_opt, low, high, n_iters=40, boundary_mode="reflect", seed=sd)
                    x_cbo, ms_cbo = cbo_optimize(f_opt, low, high, n_iters=40, seed=sd)
                    if skip_cmaes or not HAS_CMAES:
                        x_cma, ms_cma = None, 0.0
                    else:
                        x_cma, ms_cma = multistart_cmaes(f_opt, low, high, n_restarts=4, max_evals_total=24_000, seed=sd)
                    x_sadam, ms_sadam = smoothed_adam(f_opt, low, high, r_min=0.20, seed=sd)
                    x_zoes, ms_zoes = zeroth_order_es(f_opt, low, high, r_min=0.20, seed=sd)
                    x_adam, ms_adam = multistart_adam(f_opt, low, high, seed=sd)

                    runs = [
                        ("AMIO (p=1)", x_amio, ms_amio),
                        ("AMIO-Robust", x_rob, ms_rob),
                        ("CE (top-10%)", x_ce, ms_ce),
                        ("CBO (aniso)", x_cbo, ms_cbo),
                        ("CMA-ES (4-st)", x_cma, ms_cma),
                        ("Smoothed-Adam", x_sadam, ms_sadam),
                        ("ZO-ES (64-st)", x_zoes, ms_zoes),
                        ("Adam (64-st)", x_adam, ms_adam),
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

                print(f"\n--- {tk} ---")
                print(f"{'Method':<15} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'OODx':>5} | {'ms':>8}")
                print("-" * 78)
                for m_name in methods:
                    md = t_data["methods"][m_name]
                    if not md["true"]:
                        continue
                    print(
                        f"{m_name:<15} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                        f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f} | "
                        f"{np.mean(md['ood']):5.2f} | {np.mean(md['ms']):8.1f}"
                    )
                tasks_out[tk] = t_data

    return {"methods": methods, "tasks": tasks_out}


def run_part_b_highdim(device: torch.device, seeds: List[int], skip_cmaes: bool = False) -> Dict:
    print("\n" + "=" * 94)
    print(f"PART B: HIGHER DIMENSIONS (d=20 & d=32) + REJECTION vs REFLECTION/DIAG ABLATION | Seeds: {len(seeds)}")
    print("=" * 94)

    methods = [
        "AMIO-Reject",
        "AMIO-Reflect",
        "AMIO-Diag",
        "AMIO-Robust",
        "CE (Reflect)",
        "CBO (aniso)",
        "CMA-ES (4-st)",
        "Smoothed-Adam",
        "ZO-ES (64-st)",
        "Adam (64-st)",
    ]
    specs = [
        ("RobotArm-20D", 20, make_robot_arm_fn(20, device), 15_000, 65),
        ("AntennaArray-32D", 32, make_antenna_array_fn(32, device), 20_000, 80),
    ]
    tasks_out: Dict = {}

    for b_name, d, f_true, n_train, n_iters_hd in specs:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        # Train a 3-layer width-128 ReLU MLP for clean apples-to-apples dimensional scaling
        model, q_model, X_tr, ref_nn, fid = train_resmlp_and_quantize(f_true, d, n_train, depth=3, device=device)
        shrink_hd = 0.25 if d >= 20 else 0.0
        print("\n" + "=" * 94)
        print(
            f"{b_name} (d={d}, n_train={n_train}, T={n_iters_hd}) | "
            f"Float32 R2={fid['f32_r2']:.4f} (rho={fid['f32_rho']:.4f}) | "
            f"4-bit R2={fid['q4_r2']:.4f} (rho={fid['q4_rho']:.4f})"
        )
        print("=" * 94)

        for regime, f_opt in [("Float32", model), ("4bit", q_model)]:
            tk = f"{b_name} [MLP-3 | {regime}]"
            t_data = {
                "benchmark": b_name, "d": d, "regime": regime, "fidelity": fid,
                "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": [], "acc": []} for m in methods},
            }

            for sd in seeds:
                x_rej, ms_rej, acc_rej = amio_optimize(
                    f_opt, low, high, p=1.0, n_iters=n_iters_hd, n_samples=4096,
                    max_branches=2, boundary_mode="reject", diagonal=False, seed=sd
                )
                x_ref, ms_ref, acc_ref = amio_optimize(
                    f_opt, low, high, p=1.0, n_iters=n_iters_hd, n_samples=4096,
                    max_branches=2, boundary_mode="reflect", diagonal=False, shrinkage=shrink_hd, seed=sd
                )
                x_diag, ms_diag, acc_diag = amio_optimize(
                    f_opt, low, high, p=1.0, n_iters=n_iters_hd, n_samples=4096,
                    max_branches=2, boundary_mode="reflect", diagonal=True, seed=sd
                )
                x_rob, ms_rob, acc_rob = amio_optimize(
                    f_opt, low, high, p=1.0, n_iters=n_iters_hd, n_samples=4096,
                    max_branches=2, r_min=0.25, boundary_mode="reflect", diagonal=True, seed=sd
                )
                x_ce, ms_ce = cross_entropy_optimize(
                    f_opt, low, high, n_iters=n_iters_hd, n_samples=4096,
                    boundary_mode="reflect", shrinkage=shrink_hd, seed=sd
                )
                x_cbo, ms_cbo = cbo_optimize(f_opt, low, high, n_iters=n_iters_hd, n_particles=4096, seed=sd)
                if skip_cmaes or not HAS_CMAES:
                    x_cma, ms_cma = None, 0.0
                else:
                    x_cma, ms_cma = multistart_cmaes(f_opt, low, high, n_restarts=4, max_evals_total=24_000, seed=sd)
                x_sadam, ms_sadam = smoothed_adam(f_opt, low, high, r_min=0.25, seed=sd)
                x_zoes, ms_zoes = zeroth_order_es(f_opt, low, high, r_min=0.25, seed=sd)
                x_adam, ms_adam = multistart_adam(f_opt, low, high, seed=sd)

                runs = [
                    ("AMIO-Reject", x_rej, ms_rej, acc_rej),
                    ("AMIO-Reflect", x_ref, ms_ref, acc_ref),
                    ("AMIO-Diag", x_diag, ms_diag, acc_diag),
                    ("AMIO-Robust", x_rob, ms_rob, acc_rob),
                    ("CE (Reflect)", x_ce, ms_ce, 1.0),
                    ("CBO (aniso)", x_cbo, ms_cbo, 1.0),
                    ("CMA-ES (4-st)", x_cma, ms_cma, 1.0),
                    ("Smoothed-Adam", x_sadam, ms_sadam, 1.0),
                    ("ZO-ES (64-st)", x_zoes, ms_zoes, 1.0),
                    ("Adam (64-st)", x_adam, ms_adam, 1.0),
                ]
                with torch.no_grad():
                    for m_name, x_sol, ms, acc in runs:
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
                        t_data["methods"][m_name]["acc"].append(float(acc))

            print(f"\n--- {tk} ---")
            print(f"{'Method':<15} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'OODx':>5} | {'Acc%':>5} | {'ms':>8}")
            print("-" * 86)
            for m_name in methods:
                md = t_data["methods"][m_name]
                if not md["true"]:
                    continue
                print(
                    f"{m_name:<15} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                    f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f} | "
                    f"{np.mean(md['ood']):5.2f} | {100.0*np.mean(md['acc']):5.1f} | {np.mean(md['ms']):8.1f}"
                )
            tasks_out[tk] = t_data

    return {"methods": methods, "tasks": tasks_out}


def main():
    parser = argparse.ArgumentParser(description="Test 2: Depth 6/8 ResMLPs & High-D (20D/32D) Scaling")
    parser.add_argument("--seeds", type=int, default=10, help="Seeds per task (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed preview")
    parser.add_argument("--part", choices=["all", "A", "B"], default="all", help="Run Part A, Part B, or all")
    parser.add_argument("--no-cmaes", action="store_true", help="Skip CPU CMA-ES for ultra-fast GPU-only run")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Output folder")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    seeds = [101 + 17 * i for i in range(n_seeds)]
    print(f"Device: {device} | CMA-ES available: {HAS_CMAES} | Seeds: {n_seeds} | Part: {args.part}")

    t0 = time.perf_counter()
    results = {"seeds": seeds}

    if args.part in ("all", "A"):
        part_a = run_part_a_depth(device, seeds, skip_cmaes=args.no_cmaes)
        results["part_a_depth"] = part_a
        print("\n" + "=" * 94)
        print("PART A (DEPTH 6 & 8) FRIEDMAN AVERAGE RANKS (lower = better)")
        print("=" * 94)
        fr_a = {}
        for lbl, fn in [
            ("Depth 6 & 8 Float32", lambda t: t["regime"] == "Float32"),
            ("Depth 6 & 8 4-bit  ", lambda t: t["regime"] == "4bit"),
            ("Depth 6 & 8 ALL    ", lambda t: True),
        ]:
            rk, chi2, pv = compute_friedman(part_a["tasks"], part_a["methods"], fn)
            fr_a[lbl.strip()] = {"avg_ranks": rk, "chi2": chi2, "p_value": pv}
            rk_s = " | ".join(f"{m}: {v:.2f}" for m, v in sorted(rk.items(), key=lambda kv: kv[1]))
            print(f"  [{lbl}] chi2={chi2:6.1f}, p={pv:.1e}\n      {rk_s}")
        results["part_a_friedman"] = fr_a

    if args.part in ("all", "B"):
        part_b = run_part_b_highdim(device, seeds, skip_cmaes=args.no_cmaes)
        results["part_b_highdim"] = part_b
        print("\n" + "=" * 94)
        print("PART B (20D & 32D) FRIEDMAN AVERAGE RANKS (lower = better)")
        print("=" * 94)
        fr_b = {}
        for lbl, fn in [
            ("High-D Float32", lambda t: t["regime"] == "Float32"),
            ("High-D 4-bit  ", lambda t: t["regime"] == "4bit"),
            ("High-D ALL    ", lambda t: True),
        ]:
            rk, chi2, pv = compute_friedman(part_b["tasks"], part_b["methods"], fn)
            fr_b[lbl.strip()] = {"avg_ranks": rk, "chi2": chi2, "p_value": pv}
            rk_s = " | ".join(f"{m}: {v:.2f}" for m, v in sorted(rk.items(), key=lambda kv: kv[1]))
            print(f"  [{lbl}] chi2={chi2:6.1f}, p={pv:.1e}\n      {rk_s}")
        results["part_b_friedman"] = fr_b

    try:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = os.path.join(args.outdir, "test2_depth_and_highdim.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(run_env.record(results), fh, indent=2)
        print(f"\nDone in {(time.perf_counter() - t0):.1f}s. Saved -> {out_path}")
    except OSError as exc:
        print(f"\n[Warning] Could not save JSON output: {exc}")


if __name__ == "__main__":
    main()