#!/usr/bin/env python3
"""
Test 1 Add-On: Clean Tanh Surrogate Verification (Float32 & Static 4-bit PTQ)
=============================================================================
Fixes the Tanh vanishing-gradient underfitting observed in Test 1 (where
full-batch Adam over 450 steps on uncentered [0, 1]^d inputs stalled at
R^2 = 0.025 on RobotArm-10D) using:
  1. Xavier/Glorot initialization with tanh gain (5/3),
  2. Input centering z = 2*x - 1 in [-1, 1]^d and target standardization,
  3. Mini-batch Adam (batch_size=256, cosine LR schedule over 350 epochs),
  4. Exact algebraic folding of input/output affine transforms back into the
     first and last nn.Linear layers so the resulting 128x3 Tanh MLP and its
     static 4-bit PTQ twin have the exact same architecture and interface as
     the ReLU and GELU surrogates in test1_smoothing_activations.py.

Benchmarks (10 seeds, exact same seed schedule & 7 methods as Test 1):
  - Hartmann-6D      (d=6,  n_train=2,500)
  - RobotArm-10D     (d=10, n_train=8,000)
  - AntennaArray-12D (d=12, n_train=10,000)

Usage:
  Fast 3-seed check (~20-30s on CUDA):
      python test1_verify_tanh.py --quick

  Full 10-seed verification (~1-1.5 min on CUDA):
      python test1_verify_tanh.py --seeds 10
"""

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, spearmanr
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn
import torch.nn.functional as F


def sync_time(device: torch.device) -> float:
    """Synchronize CUDA stream before reading high-resolution wall-clock time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


# ==============================================================================
# 1. Integral-Moment Optimizers: AMIO (p=1), AMIO-Robust, CE, Anisotropic CBO
# ==============================================================================

@dataclass
class Branch:
    mu: torch.Tensor
    cov: torch.Tensor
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
) -> torch.Tensor:
    """
    Estimate local Gaussian-smoothed score E_{xi ~ N(0, sigma^2 I)}[f(c + xi)]
    restricted to [low, high] for a batch of centers (M, d).
    """
    m_pts, d = centers.shape
    Z = torch.randn((m_pts, n_samples, d), generator=gen, device=centers.device, dtype=centers.dtype)
    X_loc = centers[:, None, :] + sigma * Z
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
    n_iters: int = 40,
    n_samples: int = 4096,
    max_branches: int = 4,
    smooth_alpha: float = 0.70,
    inflation: float = 1.25,
    jitter: float = 1e-6,
    r_min: float = 0.0,
    min_active_frac: float = 0.15,
    robust_eval_samples: int = 192,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Unified Adaptive Moment Integral Optimization (standard or scale-certified robust)."""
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

    def weighted_moments(X_sub: torch.Tensor, m_pos: torch.Tensor):
        if p == 0.0:
            raw_w = torch.ones_like(m_pos)
        else:
            scale = m_pos.max().clamp(min=1e-12)
            raw_w = (m_pos / scale).pow(p)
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
        return mu, 0.5 * (cov + cov.T)

    def eval_centroid(mu_pt: torch.Tensor) -> float:
        if not robust_mode:
            return f(mu_pt.unsqueeze(0)).item()
        return eval_gaussian_ball(f, mu_pt.unsqueeze(0), low, high, min_sigma, robust_eval_samples, gen).item()

    def try_split(X_act, m_act, mu_c, cov_c, h_floor):
        _, e_vecs = torch.linalg.eigh(cov_c + rel_jitter * eye)
        v_dom = e_vecs[:, -1]
        side = ((X_act - mu_c) @ v_dom) >= 0
        if side.sum().item() >= min_active and (~side).sum().item() >= min_active:
            mu_p, cov_p = weighted_moments(X_act[side], m_act[side])
            mu_n, cov_n = weighted_moments(X_act[~side], m_act[~side])
            mu_p, mu_n = torch.clamp(mu_p, low, high), torch.clamp(mu_n, low, high)
            sp, sn = eval_centroid(mu_p), eval_centroid(mu_n)
            return [
                Branch(mu_p, cov_p + rel_jitter * eye, max(h_floor, sp), sp),
                Branch(mu_n, cov_n + rel_jitter * eye, max(h_floor, sn), sn),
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
                rad = np.sqrt(torch.trace(cand.cov).item() + torch.trace(k.cov).item() + 1e-12)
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

    # Iteration 0: Global Sobol initialization
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    h0 = y0.mean().item()
    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0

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

        valley0 = (sc0 < h_int0) if not robust_mode else (sc0 < 0.5 * (h0 + h_int0))
        if valley0 and max_branches > 1:
            children = try_split(X_act0, m_act0, mu0, cov0, h_int0)
            if children is not None:
                branches = children
                for ch in children:
                    if ch.score > best_score:
                        best_mu, best_score = ch.mu.clone(), ch.score
            else:
                branches = [Branch(mu0, cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]
        else:
            branches = [Branch(mu0, cov0 + rel_jitter * eye, max(h_int0, sc0), sc0)]

    for _ in range(n_iters):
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
                children = try_split(X_act, m_act, mu_new, cov_new, h_int)
                if children is not None:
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

            next_branches.append(Branch(mu_sm, cov_sm, max(h_int, sc_new, sc_sm), sc_sm))

        branches = merge_and_prune(next_branches)

    return best_mu, (sync_time(device) - t0) * 1000.0


@torch.no_grad()
def cross_entropy_optimize(
    f, low, high, n_iters=40, n_samples=4096, elite_frac=0.10, smooth_alpha=0.70, jitter=1e-6, seed=42
) -> Tuple[torch.Tensor, float]:
    """GPU-batched full-covariance Cross-Entropy method (p=0 quantile limit)."""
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
    f, low, high, n_iters=40, n_particles=4096, beta=20.0, lam_dt=0.20, sigma_sqrt_dt=0.35, seed=42
) -> Tuple[torch.Tensor, float]:
    """GPU-batched Anisotropic Consensus-Based Optimization (p -> infinity limit)."""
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
# 2. Gradient, Smoothed-Gradient, and Zeroth-Order Baselines
# ==============================================================================

def multistart_adam(
    f, low, high, n_starts=64, n_steps=200, lr=0.03, seed=42
) -> Tuple[torch.Tensor, float]:
    """Standard multi-start Adam maximizing pointwise surrogate f(x)."""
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


def smoothed_adam(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    r_min: float = 0.20,
    n_starts: int = 64,
    n_steps: int = 200,
    n_mc: int = 32,
    lr: float = 0.03,
    eval_samples: int = 192,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Reparameterized Gaussian-Smoothed Multi-Start Adam at sigma = r_min / sqrt(d)."""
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
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen)
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


def zeroth_order_es(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    r_min: float = 0.20,
    n_starts: int = 64,
    n_steps: int = 200,
    n_pairs: int = 16,
    lr: float = 0.03,
    eval_samples: int = 192,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Derivative-Free Multi-Start Antithetic Zeroth-Order ES (OpenAI-ES + Adam)."""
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
            X_pos = X[:, None, :] + sigma * Z
            X_neg = X[:, None, :] - sigma * Z
            y_pos = f(X_pos.reshape(-1, d)).reshape(n_starts, n_pairs)
            y_neg = f(X_neg.reshape(-1, d)).reshape(n_starts, n_pairs)
            diff = y_pos - y_neg
            grad_est = (diff[:, :, None] * Z).mean(dim=1) / (2.0 * sigma)
        X.grad = -grad_est
        opt.step()
        with torch.no_grad():
            X.clamp_(low, high)

    with torch.no_grad():
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen)
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


# ==============================================================================
# 3. Ground-Truth Objectives
# ==============================================================================

def make_hartmann_6d_fn(device: torch.device):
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


def make_robot_arm_10d_fn(device: torch.device):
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


def make_antenna_array_12d_fn(device: torch.device):
    d = 12
    k_idx = torch.arange(d, dtype=torch.float32, device=device) - (d - 1) / 2.0
    sl_angles = torch.deg2rad(torch.linspace(18.0, 85.0, 40, device=device))
    null_angles = torch.deg2rad(torch.tensor([26.0, 42.0], device=device))

    ph_sl = np.pi * torch.outer(torch.sin(sl_angles), k_idx)
    ph_null = np.pi * torch.outer(torch.sin(null_angles), k_idx)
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
# 4. Properly Initialized & Mini-Batch Trained Tanh MLP + Static 4-bit PTQ
# ==============================================================================

class TanhSurrogateMLP(nn.Module):
    """Standard 128x3 Tanh MLP initialized with Xavier gain (5/3)."""
    def __init__(self, d: int, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1),
        )
        tanh_gain = nn.init.calculate_gain("tanh")
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        for i, layer in enumerate(linears):
            gain = tanh_gain if i < len(linears) - 1 else 1.0
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def quantize_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class QuantizedTanhMLP(nn.Module):
    """Static symmetric 4-bit PTQ for the folded Tanh MLP."""
    def __init__(self, float_mlp: TanhSurrogateMLP, bits: int, calib_x: torch.Tensor):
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
                    h = torch.tanh(h)
                    self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

    def _q_static(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._q_static(x, self.act_scales[0])
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = torch.tanh(h)
                h = self._q_static(h, self.act_scales[i + 1])
        return h.squeeze(-1)


def train_clean_tanh_and_quantize(
    f_true, d: int, n_train: int, device: torch.device, epochs: int = 350, batch_size: int = 256
):
    """
    Train a 128x3 Tanh MLP cleanly using centered inputs [-1, 1]^d, standardized
    targets, Xavier initialization, and mini-batch Adam; then algebraically fold
    input/output scaling back into the first and last linear layers.
    """
    torch.manual_seed(7)
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
    X_all = sobol.draw(n_train + 4000).to(device)
    X_tr, X_val = X_all[:n_train], X_all[n_train:]

    with torch.no_grad():
        y_clean = f_true(X_tr)
        y_val = f_true(X_val)
        y_mean = y_clean.mean().item()
        y_std = max(y_clean.std().item(), 1e-6)
        y_tr = y_clean + 0.025 * y_std * torch.randn_like(y_clean)
        ref_nn = torch.cdist(X_val[:512], X_tr).min(dim=-1).values.median().item()

        # Standardized training tensors
        X_tr_c = 2.0 * X_tr - 1.0
        y_tr_n = (y_tr - y_mean) / y_std

    model = TanhSurrogateMLP(d, width=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    gen_shuf = torch.Generator(device=device).manual_seed(7)

    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen_shuf, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            loss = F.mse_loss(model(X_tr_c[idx]), y_tr_n[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    # Reference predictions before folding
    with torch.no_grad():
        ref_pred = model(2.0 * X_val - 1.0) * y_std + y_mean

        # Algebraically fold z = 2*x - 1 into first Linear layer:
        #   W0 @ (2*x - 1) + b0 = (2*W0) @ x + (b0 - W0.sum(dim=1))
        first_lin = model.net[0]
        w0 = first_lin.weight.data.clone()
        b0 = first_lin.bias.data.clone()
        first_lin.weight.data.copy_(2.0 * w0)
        first_lin.bias.data.copy_(b0 - w0.sum(dim=1))

        # Algebraically fold y_std * out + y_mean into final Linear layer
        last_lin = model.net[-1]
        last_lin.weight.data.mul_(y_std)
        last_lin.bias.data.mul_(y_std).add_(y_mean)

        # Verify exact algebraic equivalence on validation set
        folded_pred = model(X_val)
        max_err = (folded_pred - ref_pred).abs().max().item()
        if max_err > 1e-4:
            raise RuntimeError(f"Affine folding mismatch detected: max_err={max_err:.2e}")

    q_model = QuantizedTanhMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()

    with torch.no_grad():
        y_v_np = y_val.cpu().numpy()
        p_f32 = model(X_val).cpu().numpy()
        p_q4 = q_model(X_val).cpu().numpy()

    def r2_score(y_t, y_p):
        return float(1.0 - np.sum((y_p - y_t) ** 2) / np.sum((y_t - np.mean(y_t)) ** 2))

    fidelity = {
        "f32_r2": r2_score(y_v_np, p_f32),
        "f32_rho": float(spearmanr(y_v_np, p_f32).statistic),
        "q4_r2": r2_score(y_v_np, p_q4),
        "q4_rho": float(spearmanr(y_v_np, p_q4).statistic),
    }
    return model, q_model, X_tr, float(ref_nn), fidelity


# ==============================================================================
# 5. Runner, Friedman Summary & Automatic Merge with Existing ReLU/GELU Results
# ==============================================================================

def compute_friedman_subset(tasks: Dict, methods: List[str], filter_fn) -> Tuple[Dict[str, float], float, float]:
    keys = [k for k in tasks if filter_fn(tasks[k])]
    if not keys:
        return {}, 0.0, 1.0
    rows = []
    for k in keys:
        n_s = len(tasks[k]["methods"][methods[0]]["true"])
        for s_i in range(n_s):
            vals = [tasks[k]["methods"][m]["true"][s_i] for m in methods]
            rows.append(rankdata([-v for v in vals]))
    mat = np.array(rows)
    ranks = {m: float(mat[:, i].mean()) for i, m in enumerate(methods)}
    try:
        chi2, p_val = friedmanchisquare(*[mat[:, i] for i in range(len(methods))])
        return ranks, float(chi2), float(p_val)
    except Exception:
        return ranks, 0.0, 1.0


def main():
    parser = argparse.ArgumentParser(description="Test 1 Add-On: Clean Tanh Verification")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed preview")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Results directory")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    seeds = [101 + 17 * i for i in range(n_seeds)]

    methods = [
        "AMIO (p=1)",
        "AMIO-Robust",
        "CE (top-10%)",
        "CBO (aniso)",
        "Smoothed-Adam",
        "ZO-ES (64-st)",
        "Adam (64-st)",
    ]

    specs = [
        ("Hartmann-6D", 6, make_hartmann_6d_fn(device), 3.3224, 2500),
        ("RobotArm-10D", 10, make_robot_arm_10d_fn(device), 0.9900, 8000),
        ("AntennaArray-12D", 12, make_antenna_array_12d_fn(device), 0.9524, 10000),
    ]

    print("=" * 92)
    print(f"TEST 1 TANH VERIFICATION (Clean Xavier + Mini-Batch Training) | Device: {device} | Seeds: {n_seeds}")
    print("=" * 92)

    t_global = time.perf_counter()
    tanh_tasks = {}

    for b_name, d, f_true, true_ref, n_train in specs:
        low = torch.zeros(d, device=device)
        high = torch.ones(d, device=device)

        model, q_model, X_tr, ref_nn, fid = train_clean_tanh_and_quantize(f_true, d, n_train, device)
        print("\n" + "=" * 92)
        print(
            f"{b_name} | Activation: TANH (Clean) | "
            f"Float32 R2={fid['f32_r2']:.4f} (rho={fid['f32_rho']:.4f}) | "
            f"4-bit R2={fid['q4_r2']:.4f} (rho={fid['q4_rho']:.4f})"
        )
        print("=" * 92)

        for regime, f_opt in [("Float32", model), ("4bit", q_model)]:
            tk = f"{b_name} [TANH | {regime}]"
            t_data = {
                "benchmark": b_name,
                "activation": "tanh",
                "regime": regime,
                "d": d,
                "true_ref": true_ref,
                "fidelity": fid,
                "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in methods},
            }

            for sd in seeds:
                x_amio, ms_amio = amio_optimize(f_opt, low, high, p=1.0, r_min=0.0, seed=sd)
                x_rob, ms_rob = amio_optimize(f_opt, low, high, p=1.0, r_min=0.20, seed=sd)
                x_ce, ms_ce = cross_entropy_optimize(f_opt, low, high, seed=sd)
                x_cbo, ms_cbo = cbo_optimize(f_opt, low, high, seed=sd)
                x_sadam, ms_sadam = smoothed_adam(f_opt, low, high, r_min=0.20, seed=sd)
                x_zoes, ms_zoes = zeroth_order_es(f_opt, low, high, r_min=0.20, seed=sd)
                x_adam, ms_adam = multistart_adam(f_opt, low, high, seed=sd)

                runs = [
                    ("AMIO (p=1)", x_amio, ms_amio),
                    ("AMIO-Robust", x_rob, ms_rob),
                    ("CE (top-10%)", x_ce, ms_ce),
                    ("CBO (aniso)", x_cbo, ms_cbo),
                    ("Smoothed-Adam", x_sadam, ms_sadam),
                    ("ZO-ES (64-st)", x_zoes, ms_zoes),
                    ("Adam (64-st)", x_adam, ms_adam),
                ]
                with torch.no_grad():
                    for m_name, x_sol, ms in runs:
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
            print(f"{'Method':<15} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'OODx':>5} | {'ms':>7}")
            print("-" * 77)
            for m_name in methods:
                md = t_data["methods"][m_name]
                print(
                    f"{m_name:<15} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                    f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f} | "
                    f"{np.mean(md['ood']):5.2f} | {np.mean(md['ms']):7.1f}"
                )

            tanh_tasks[tk] = t_data

    # --- Standalone Tanh Friedman Breakdown ---
    print("\n" + "=" * 92)
    print("VERIFIED TANH SUMMARY: FRIEDMAN AVERAGE RANKS (lower = better)")
    print("=" * 92)
    tanh_summary = {}
    for lbl, fn in [
        ("Tanh Float32 (3 tasks)", lambda t: t["regime"] == "Float32"),
        ("Tanh 4-bit   (3 tasks)", lambda t: t["regime"] == "4bit"),
        ("Tanh ALL     (6 tasks)", lambda t: True),
    ]:
        ranks, chi2, pv = compute_friedman_subset(tanh_tasks, methods, fn)
        tanh_summary[lbl] = {"avg_ranks": ranks, "chi2": chi2, "p_value": pv}
        rk_str = " | ".join(f"{m}: {v:.2f}" for m, v in sorted(ranks.items(), key=lambda kv: kv[1]))
        print(f"  [{lbl}] chi2={chi2:6.1f}, p={pv:.1e}\n      {rk_str}")

    out_payload = {
        "seeds": seeds,
        "methods": methods,
        "tanh_tasks": tanh_tasks,
        "tanh_summary_friedman": tanh_summary,
    }

    # --- Optional Merge with Existing ReLU & GELU Tasks from test1_smoothing_activations.json ---
    existing_candidates = [
        os.path.join(args.outdir, "test1_smoothing_activations.json"),
        "test1_smoothing_activations.json",
    ]
    existing_path = next((p for p in existing_candidates if os.path.exists(p)), None)
    if existing_path is not None and not args.quick:
        try:
            with open(existing_path, "r", encoding="utf-8") as fh:
                prev = json.load(fh)
            if prev.get("seeds") == seeds:
                merged_tasks = {k: v for k, v in prev["tasks"].items() if v.get("activation") != "tanh"}
                merged_tasks.update(tanh_tasks)
                print("\n" + "=" * 92)
                print("UPDATED 18-TASK FRIEDMAN RANKS (ReLU + GELU + Verified Clean Tanh)")
                print("=" * 92)
                merged_summary = {}
                for lbl, fn in [
                    ("Float32 (All Acts)", lambda t: t["regime"] == "Float32"),
                    ("4-bit   (All Acts)", lambda t: t["regime"] == "4bit"),
                    ("ALL 18 TASKS      ", lambda t: True),
                ]:
                    ranks, chi2, pv = compute_friedman_subset(merged_tasks, methods, fn)
                    merged_summary[lbl.strip()] = {"avg_ranks": ranks, "chi2": chi2, "p_value": pv}
                    rk_str = " | ".join(f"{m}: {v:.2f}" for m, v in sorted(ranks.items(), key=lambda kv: kv[1]))
                    print(f"  [{lbl}] chi2={chi2:6.1f}, p={pv:.1e}\n      {rk_str}")
                out_payload["merged_18_summary_friedman"] = merged_summary
        except Exception as exc:
            print(f"\n[Note] Skipped merge with {existing_path}: {exc}")

    try:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = os.path.join(args.outdir, "test1_tanh_verified.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(run_env.record(out_payload, "tanh_verification"), fh, indent=2)
        print(f"\nDone in {(time.perf_counter() - t_global):.1f}s. Saved -> {out_path}")
    except OSError as exc:
        print(f"\n[Warning] Could not save JSON output: {exc}")


if __name__ == "__main__":
    main()