#!/usr/bin/env python3
"""
Test 3: Real & Non-Uniform Offline MBO (Data-Init + Ensemble LCB) & Exact MILP OTNN Check
=========================================================================================
Two further checks for the unified integral-moment framework:

  Part A — Non-Uniform & Real-World Offline Model-Based Optimization (MBO):
    1. RobotArm-10D (Offline-Clustered): Training data drawn from 3 localized
       suboptimal clusters with top-15% censoring (leaving vast empty OOD space).
    2. AntennaArray-12D (Offline-Clustered): Historical suboptimal tapering clusters
       with top-15% censoring.
    3. UCI-Diabetes-10D (Real Clinical Data, always available offline via sklearn):
       Held-out ExtraTrees oracle trained on all real records; surrogate MLPs trained
       strictly on the suboptimal bottom 75% of real patients.
    4. Real-CalHousing-8D (20,640 real records via sklearn, auto-included if cached or
       downloadable, skipped cleanly otherwise): Suboptimal bottom-75% offline split.

    Evaluates:
      - Box-Init vs. Data-Init AMIO (showing why initializing iteration 0 on X_train
        anchors the excess-mass centroid & covariance to the real data manifold).
      - Single-MLP (M=1) vs. 5-MLP Deep Ensemble LCB (mu_ens - 1.5 * std_ens) across
        AMIO (Data-Init), AMIO-Robust (Data-Init), CE (Data-Init), CBO (Data-Init),
        Smoothed-Adam (Data-Init), and Adam (Data-Init).

  Part B — Exact MILP OTNN Verification (HiGHS via scipy.optimize.milp):
    - Trains compact ReLU surrogates (2 x 32 hidden neurons) on Hartmann-6D,
      RobotArm-10D, and AntennaArray-12D.
    - Encodes each ReLU network as an exact Big-M MILP using tight Interval Bound
      Propagation (IBP) and solves it with HiGHS to find the certified (or best
      incumbent) global maximum of f_hat(x).
    - Compares Exact MILP directly against AMIO (p=1), AMIO-Robust, CE, CBO, and
      Adam (64-st) on f_surr, f_true, boundary hits, OOD ratio, and wall-clock time.

Usage:
  Fast 3-seed check (~1-1.5 min on CUDA):
      python test3_offline_mbo_and_milp.py --quick

  Full 10-seed run (~4-5 min on CUDA):
      python test3_offline_mbo_and_milp.py --seeds 10

  Run only Part A or Part B:
      python test3_offline_mbo_and_milp.py --part A --seeds 10
      python test3_offline_mbo_and_milp.py --part B --seeds 10 --milp-timeout 60
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.stats import friedmanchisquare, rankdata, spearmanr
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import run_env  # noqa: E402
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.datasets import fetch_california_housing, load_diabetes
    from sklearn.ensemble import ExtraTreesRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def sync_time(device: torch.device) -> float:
    """Synchronize CUDA before reading wall-clock timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def reflect_to_box(X: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Coordinate-wise mirror reflection of arbitrary points X into [low, high]."""
    span = (high - low).clamp(min=1e-12)
    rel = (X - low) / span
    mod2 = torch.remainder(rel, 2.0)
    folded = torch.where(mod2 <= 1.0, mod2, 2.0 - mod2)
    return torch.clamp(low + folded * span, low, high)


# ==============================================================================
# 1. Data-Initialized & Box-Initialized Optimizers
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
    """Estimate local Gaussian-smoothed score E[f(c + sigma * xi)] inside [low, high]."""
    m_pts, d = centers.shape
    Z = torch.randn((m_pts, n_samples, d), generator=gen, device=centers.device, dtype=centers.dtype)
    X_in = reflect_to_box(centers[:, None, :] + sigma * Z, low, high)
    y_all = f(X_in.reshape(-1, d)).reshape(m_pts, n_samples)
    return y_all.mean(dim=-1)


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
    init_data: Optional[torch.Tensor] = None,
    shrinkage: float = 0.05,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """
    Unified AMIO (p=1) with optional offline Data Initialization:
      - If init_data is None: iteration 0 draws global Sobol samples over [low, high].
      - If init_data is provided (offline dataset X_train): iteration 0 evaluates f
        directly on init_data so mu_0 is strictly a convex combination of high-reward
        real samples and Sigma_0 aligns with the empirical data manifold covariance.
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
        cov = (diff * w[:, None]).T @ diff
        cov = 0.5 * (cov + cov.T)
        if shrinkage > 0.0:
            cov = (1.0 - shrinkage) * cov + shrinkage * torch.diag(torch.diag(cov))
        return mu, cov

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

    # --- Iteration 0: Either Offline Dataset or Global Sobol Box ---
    if init_data is not None:
        if init_data.shape[0] > n_samples:
            perm = torch.randperm(init_data.shape[0], generator=gen, device=device)[:n_samples]
            X0 = init_data[perm]
        else:
            X0 = init_data
        y0 = f(X0)
        # Focus iteration 0 on upper half of offline dataset to start on the high-reward manifold
        h0 = torch.quantile(y0, 0.70).item()
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
        y0 = f(X0)
        h0 = y0.mean().item()

    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0

    if active0.sum().item() < min_active:
        mu0 = X0.mean(dim=0)
        diff0 = X0 - mu0
        cov0 = (diff0.T @ diff0) / max(X0.shape[0], 1) + rel_jitter * eye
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

    # --- Adaptive Moment Loop (with mirror reflection) ---
    for _ in range(n_iters):
        next_branches: List[Branch] = []
        per_branch = max(256, n_samples // len(branches))

        for br in branches:
            cov_s = 0.5 * (inflation * br.cov + inflation * br.cov.T) + rel_jitter * eye
            eigvals, eigvecs = torch.linalg.eigh(cov_s)
            eigvals = eigvals.clamp(min=var_floor)
            Z = torch.randn((per_branch, d), generator=gen, device=device, dtype=dtype)
            X_in = reflect_to_box(br.mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)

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
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    n_iters: int = 40,
    n_samples: int = 4096,
    elite_frac: float = 0.10,
    smooth_alpha: float = 0.70,
    jitter: float = 1e-6,
    init_data: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Full-covariance Cross-Entropy with mirror reflection and optional offline data init."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    gen = torch.Generator(device=device).manual_seed(seed)

    if init_data is not None:
        X0 = init_data
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)

    y0 = f(X0)
    k0 = min(max(int(X0.shape[0] * elite_frac), 2 * d + 2), X0.shape[0])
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
        X_in = reflect_to_box(mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)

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
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    n_iters: int = 40,
    n_particles: int = 4096,
    beta: float = 20.0,
    lam_dt: float = 0.20,
    sigma_sqrt_dt: float = 0.35,
    init_data: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Anisotropic Consensus-Based Optimization with optional offline data initialization."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    gen = torch.Generator(device=device).manual_seed(seed)

    if init_data is not None:
        idx = torch.randint(0, init_data.shape[0], (n_particles,), generator=gen, device=device)
        X = torch.clamp(init_data[idx] + 0.01 * torch.randn((n_particles, d), generator=gen, device=device, dtype=dtype), low, high)
    else:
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


def multistart_adam(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    n_starts: int = 64,
    n_steps: int = 200,
    lr: float = 0.03,
    init_data: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Multi-start Adam initialized either from top offline samples or Sobol box points."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    gen = torch.Generator(device=device).manual_seed(seed)

    if init_data is not None:
        with torch.no_grad():
            y_init = f(init_data)
            k_top = min(n_starts, init_data.shape[0])
            top_pts = init_data[torch.topk(y_init, k_top).indices]
            if k_top < n_starts:
                extra = init_data[torch.randint(0, init_data.shape[0], (n_starts - k_top,), generator=gen, device=device)]
                pts0 = torch.cat([top_pts, extra], dim=0)
            else:
                pts0 = top_pts
            pts0 = torch.clamp(pts0 + 0.005 * torch.randn_like(pts0, generator=gen), low, high)
        X = pts0.clone().detach().requires_grad_(True)
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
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
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    r_min: float = 0.20,
    n_starts: int = 64,
    n_steps: int = 200,
    n_mc: int = 32,
    lr: float = 0.03,
    eval_samples: int = 192,
    init_data: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """Reparameterized Gaussian-Smoothed Multi-Start Adam with optional offline data init."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    sigma = r_min / np.sqrt(d)
    gen = torch.Generator(device=device).manual_seed(seed)

    if init_data is not None:
        with torch.no_grad():
            y_init = f(init_data)
            k_top = min(n_starts, init_data.shape[0])
            top_pts = init_data[torch.topk(y_init, k_top).indices]
            pts0 = top_pts if k_top == n_starts else torch.cat(
                [top_pts, init_data[torch.randint(0, init_data.shape[0], (n_starts - k_top,), generator=gen, device=device)]],
                dim=0,
            )
            pts0 = torch.clamp(pts0 + 0.005 * torch.randn_like(pts0, generator=gen), low, high)
        X = pts0.clone().detach().requires_grad_(True)
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X = (low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)).clone().detach().requires_grad_(True)

    opt = torch.optim.Adam([X], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        Z = torch.randn((n_starts, n_mc, d), generator=gen, device=device, dtype=dtype)
        y_pert = f((X[:, None, :] + sigma * Z).reshape(-1, d)).reshape(n_starts, n_mc)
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


# ==============================================================================
# 2. Surrogate MLP, Deep Ensemble LCB, and Exact Big-M MILP Solver (HiGHS)
# ==============================================================================

class SurrogateMLP(nn.Module):
    def __init__(self, d: int, width: int = 128, depth: int = 3):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(d, width), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.ReLU()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_mlp_ensemble(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    d: int,
    n_models: int = 5,
    width: int = 128,
    depth: int = 3,
    epochs: int = 300,
    batch_size: int = 256,
    weight_decay: float = 1e-4,
) -> List[SurrogateMLP]:
    """Train M independent ReLU MLPs on (X_tr, y_tr) for Single-MLP and Ensemble LCB."""
    device = X_tr.device
    n_tr = X_tr.shape[0]
    bs = min(batch_size, n_tr)
    models: List[SurrogateMLP] = []

    for m_idx in range(n_models):
        torch.manual_seed(100 + 37 * m_idx)
        model = SurrogateMLP(d, width=width, depth=depth).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        gen = torch.Generator(device=device).manual_seed(100 + 37 * m_idx)

        for _ in range(epochs):
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                opt.zero_grad()
                F.mse_loss(model(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            sched.step()

        model.eval()
        models.append(model)
    return models


def make_ensemble_lcb(models: List[SurrogateMLP], kappa: float = 1.5) -> Callable[[torch.Tensor], torch.Tensor]:
    """Lower Confidence Bound objective: mean_m f_m(x) - kappa * std_m f_m(x)."""
    def f_lcb(X: torch.Tensor) -> torch.Tensor:
        preds = torch.stack([m(X) for m in models], dim=0)  # (M, B)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0, unbiased=False).clamp(min=1e-8)
        return mean - kappa * std
    return f_lcb


def solve_relu_milp_highs(
    model: SurrogateMLP,
    d: int,
    time_limit: float = 45.0,
) -> Dict:
    """
    Exact Big-M MILP encoding of a trained ReLU MLP over [0, 1]^d using tight
    Interval Bound Propagation (IBP), solved via scipy.optimize.milp (HiGHS).

    For each hidden neuron a_j = w_j^T h_prev + b_j with IBP bounds [L_j, U_j]:
      - U_j <= 0 : permanently inactive -> h_j = 0 (pruned, no binary variable)
      - L_j >= 0 : permanently active   -> h_j = a_j (linear equality, no binary)
      - L_j < 0 < U_j : unstable ReLU   -> binary z_j in {0, 1} with exact Big-M:
            h_j >= 0,  h_j >= a_j,  h_j <= U_j * z_j,  h_j <= a_j - L_j * (1 - z_j)
    """
    t0 = time.perf_counter()
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    hidden_layers = linears[:-1]
    out_layer = linears[-1]

    # --- 1. Interval Bound Propagation (IBP) ---
    l_prev = np.zeros(d, dtype=np.float64)
    u_prev = np.ones(d, dtype=np.float64)
    layer_info = []
    n_total_relus = 0
    n_unstable = 0

    for layer in hidden_layers:
        W = layer.weight.detach().cpu().numpy().astype(np.float64)
        b = layer.bias.detach().cpu().numpy().astype(np.float64)
        W_pos = np.maximum(W, 0.0)
        W_neg = np.minimum(W, 0.0)
        L_pre = W_pos @ l_prev + W_neg @ u_prev + b
        U_pre = W_pos @ u_prev + W_neg @ l_prev + b
        l_post = np.maximum(0.0, L_pre)
        u_post = np.maximum(0.0, U_pre)
        n_total_relus += W.shape[0]
        n_unstable += int(np.sum((L_pre < -1e-9) & (U_pre > 1e-9)))
        layer_info.append((W, b, L_pre, U_pre, l_post, u_post))
        l_prev, u_prev = l_post, u_post

    # --- 2. Variable Indexing ---
    # Indices: [x (0..d-1), h^(1), ..., h^(L), z_unstable]
    var_lb: List[float] = [0.0] * d
    var_ub: List[float] = [1.0] * d
    integrality: List[int] = [0] * d
    h_indices: List[np.ndarray] = [np.arange(d, dtype=int)]
    z_map: List[Dict[int, int]] = []

    cursor = d
    for W, b, L_pre, U_pre, l_post, u_post in layer_info:
        w_l = W.shape[0]
        idx_h = np.arange(cursor, cursor + w_l, dtype=int)
        h_indices.append(idx_h)
        cursor += w_l
        for j in range(w_l):
            var_lb.append(float(l_post[j]))
            var_ub.append(float(u_post[j]))
            integrality.append(0)

    for l_idx, (W, b, L_pre, U_pre, l_post, u_post) in enumerate(layer_info):
        zm = {}
        for j in range(W.shape[0]):
            if L_pre[j] < -1e-9 and U_pre[j] > 1e-9:
                zm[j] = cursor
                var_lb.append(0.0)
                var_ub.append(1.0)
                integrality.append(1)
                cursor += 1
        z_map.append(zm)

    n_vars = cursor

    # --- 3. Sparse Constraint Matrix Construction ---
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    c_lb: List[float] = []
    c_ub: List[float] = []
    row_id = 0

    def add_row(entries: List[Tuple[int, float]], lb_v: float, ub_v: float):
        nonlocal row_id
        for col_i, coeff in entries:
            if abs(coeff) > 1e-14:
                rows.append(row_id)
                cols.append(col_i)
                vals.append(coeff)
        c_lb.append(lb_v)
        c_ub.append(ub_v)
        row_id += 1

    for l_idx, (W, b, L_pre, U_pre, l_post, u_post) in enumerate(layer_info):
        prev_idx = h_indices[l_idx]
        curr_idx = h_indices[l_idx + 1]
        zm = z_map[l_idx]

        for j in range(W.shape[0]):
            hj = int(curr_idx[j])
            Lj, Uj, bj = float(L_pre[j]), float(U_pre[j]), float(b[j])
            if Uj <= 1e-9:
                # Permanently dead: h_j already fixed to [0, 0] via bounds
                continue
            if Lj >= -1e-9:
                # Permanently active: h_j - w_j^T h_prev == b_j
                ent = [(hj, 1.0)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])]
                add_row(ent, bj, bj)
            else:
                zj = zm[j]
                # (1) h_j - w_j^T h_prev >= b_j
                ent1 = [(hj, 1.0)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])]
                add_row(ent1, bj, np.inf)
                # (2) h_j - U_j * z_j <= 0
                add_row([(hj, 1.0), (zj, -Uj)], -np.inf, 0.0)
                # (3) h_j - w_j^T h_prev - L_j * z_j <= b_j - L_j
                ent3 = [(hj, 1.0), (zj, -Lj)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])]
                add_row(ent3, -np.inf, bj - Lj)

    A_csc = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    constraints = LinearConstraint(A_csc, np.array(c_lb), np.array(c_ub))
    bounds = Bounds(np.array(var_lb), np.array(var_ub))

    # --- 4. Objective: Minimize -(w_out^T h^(L)) ---
    w_out = out_layer.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b_out = float(out_layer.bias.detach().cpu().numpy().reshape(-1)[0])
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[h_indices[-1]] = -w_out

    res = milp(
        c=c_obj,
        integrality=np.array(integrality, dtype=int),
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-4},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res.x is None:
        return {
            "success": False,
            "status": int(res.status),
            "message": str(res.message),
            "n_relus": n_total_relus,
            "n_unstable": n_unstable,
            "ms": elapsed_ms,
        }

    x_sol = np.clip(res.x[:d], 0.0, 1.0).astype(np.float32)
    milp_obj = float(-res.fun + b_out)
    # Verify exact match with PyTorch forward pass
    dev = next(model.parameters()).device
    with torch.no_grad():
        pt_obj = float(model(torch.tensor(x_sol, device=dev).unsqueeze(0)).item())

    return {
        "success": True,
        "optimal": bool(res.status == 0),
        "status": int(res.status),
        "message": str(res.message),
        "x": x_sol,
        "milp_obj": milp_obj,
        "pytorch_obj": pt_obj,
        "consistency_err": abs(milp_obj - pt_obj),
        "n_relus": n_total_relus,
        "n_unstable": n_unstable,
        "ms": elapsed_ms,
    }


# ==============================================================================
# 3. Ground-Truth Objectives & Non-Uniform / Real Offline Datasets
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


def build_clustered_offline_dataset(
    f_true: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    n_keep: int,
    device: torch.device,
    censor_top_frac: float = 0.15,
    cluster_std: float = 0.14,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Create a realistic non-uniform, clustered offline MBO dataset:
      - Samples from 3 localized Gaussian operating clusters inside [0.22, 0.78]^d
        (leaving large empty OOD regions near the hypercube corners).
      - Censors the top 15% of designs so the optimizer must extrapolate slightly
        beyond the best observed historical design without collapsing OOD.
    """
    gen = torch.Generator(device=device).manual_seed(19)
    n_raw = int(n_keep / (1.0 - censor_top_frac)) + 500
    centers = torch.tensor(
        np.random.default_rng(19).uniform(0.24, 0.76, size=(3, d)),
        dtype=torch.float32, device=device,
    )
    c_ids = torch.randint(0, 3, (n_raw,), generator=gen, device=device)
    X_raw = torch.clamp(centers[c_ids] + cluster_std * torch.randn((n_raw, d), generator=gen, device=device), 0.02, 0.98)

    with torch.no_grad():
        y_clean = f_true(X_raw)
        thr = torch.quantile(y_clean, 1.0 - censor_top_frac).item()
        keep = y_clean <= thr
        X_tr = X_raw[keep][:n_keep]
        y_tr_clean = y_clean[keep][:n_keep]
        y_std = max(y_tr_clean.std().item(), 1e-6)
        y_tr = y_tr_clean + 0.025 * y_std * torch.randn_like(y_tr_clean)
        best_obs = float(y_tr_clean.max().item())
        # Median nearest-neighbor distance within the offline dataset
        sub = X_tr[:512]
        dmat = torch.cdist(sub, X_tr)
        dmat.fill_diagonal_(1e9)
        ref_nn = float(dmat.min(dim=-1).values.median().item())

    return X_tr, y_tr, best_obs, ref_nn


def build_real_tabular_offline_task(
    name: str,
    X_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    subopt_quantile: float = 0.75,
    max_train: int = 8000,
) -> Dict:
    """
    Standard Design-Bench-style offline MBO task from a real tabular dataset:
      1. Clip features at [1st, 99th] percentiles and normalize to [0, 1]^d.
      2. Scale target y to [0, 1] using full-dataset range.
      3. Fit an independent non-neural ExtraTrees oracle on ALL real data as f_true.
      4. Restrict the surrogate training set X_tr strictly to the suboptimal bottom
         75% of real observations so optimizers must improve over historical logs.
    """
    q01 = np.percentile(X_np, 1.0, axis=0)
    q99 = np.percentile(X_np, 99.0, axis=0)
    span = np.maximum(q99 - q01, 1e-8)
    X_01 = np.clip((X_np - q01) / span, 0.0, 1.0).astype(np.float32)

    y_min, y_max = float(y_np.min()), float(y_np.max())
    y_01 = ((y_np - y_min) / max(y_max - y_min, 1e-8)).astype(np.float32)

    oracle = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, random_state=7, n_jobs=-1)
    oracle.fit(X_01, y_01)
    y_oracle_all = oracle.predict(X_01).astype(np.float32)

    # Suboptimal offline training split: bottom 75% of real data
    thr = float(np.quantile(y_01, subopt_quantile))
    mask = y_01 <= thr
    X_sub = X_01[mask]
    y_sub = y_01[mask]
    if X_sub.shape[0] > max_train:
        rng = np.random.default_rng(7)
        idx = rng.choice(X_sub.shape[0], size=max_train, replace=False)
        X_sub, y_sub = X_sub[idx], y_sub[idx]

    X_tr = torch.tensor(X_sub, dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_sub, dtype=torch.float32, device=device)
    best_obs = float(oracle.predict(X_sub).max())
    best_all = float(y_oracle_all.max())

    with torch.no_grad():
        sub = X_tr[: min(512, X_tr.shape[0])]
        dmat = torch.cdist(sub, X_tr)
        dmat.fill_diagonal_(1e9)
        ref_nn = float(dmat.min(dim=-1).values.median().item())

    def f_true_oracle(X_t: torch.Tensor) -> torch.Tensor:
        x_np = np.clip(X_t.detach().cpu().numpy(), 0.0, 1.0)
        preds = oracle.predict(x_np).astype(np.float32)
        return torch.tensor(preds, device=X_t.device, dtype=X_t.dtype)

    return {
        "name": name,
        "d": X_01.shape[1],
        "f_true": f_true_oracle,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "best_obs": best_obs,
        "best_all": best_all,
        "ref_nn": ref_nn,
        "width": 64 if X_sub.shape[0] < 1000 else 128,
        "depth": 2 if X_sub.shape[0] < 1000 else 3,
    }


# ==============================================================================
# 4. Part A (Offline MBO) & Part B (Exact MILP) Runners
# ==============================================================================

def compute_friedman(tasks: Dict, methods: List[str], filter_fn) -> Tuple[Dict[str, float], float, float]:
    keys = [k for k in tasks if filter_fn(tasks[k])]
    active_m = [m for m in methods if all(m in tasks[k]["methods"] and tasks[k]["methods"][m]["true"] for k in keys)]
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


def run_part_a_offline_mbo(device: torch.device, seeds: List[int]) -> Dict:
    print("\n" + "=" * 96)
    print(f"PART A: NON-UNIFORM & REAL-WORLD OFFLINE MBO (Data-Init vs Box-Init + 5-MLP LCB) | Seeds: {len(seeds)}")
    print("=" * 96)

    offline_tasks = []

    # 1. Clustered Offline RobotArm-10D
    f_rob = make_robot_arm_10d_fn(device)
    X_r, y_r, best_r, nn_r = build_clustered_offline_dataset(f_rob, 10, 6000, device)
    offline_tasks.append({
        "name": "RobotArm-10D (Offline-Clustered)", "d": 10, "f_true": f_rob,
        "X_tr": X_r, "y_tr": y_r, "best_obs": best_r, "best_all": 0.990,
        "ref_nn": nn_r, "width": 128, "depth": 3,
    })

    # 2. Clustered Offline AntennaArray-12D
    f_ant = make_antenna_array_12d_fn(device)
    X_a, y_a, best_a, nn_a = build_clustered_offline_dataset(f_ant, 12, 8000, device)
    offline_tasks.append({
        "name": "AntennaArray-12D (Offline-Clustered)", "d": 12, "f_true": f_ant,
        "X_tr": X_a, "y_tr": y_a, "best_obs": best_a, "best_all": 0.9524,
        "ref_nn": nn_a, "width": 128, "depth": 3,
    })

    # 3. Real UCI Diabetes-10D (bundled offline in scikit-learn)
    if HAS_SKLEARN:
        diab = load_diabetes()
        # Maximize negative disease progression (healthier outcome)
        offline_tasks.append(build_real_tabular_offline_task(
            "UCI-Diabetes-10D (Real Offline)", diab.data, -diab.target, device
        ))
        # 4. Real California Housing-8D (if cached or downloadable)
        try:
            cal = fetch_california_housing()
            offline_tasks.append(build_real_tabular_offline_task(
                "Real-CalHousing-8D (Real Offline)", cal.data, cal.target, device
            ))
        except Exception as exc:
            print(f"[Note] Skipping Real-CalHousing-8D (dataset unavailable offline): {exc}")
    else:
        print("[Note] scikit-learn not installed; skipping real UCI tabular datasets.")

    all_methods = [
        "1MLP + AMIO (Box)",
        "1MLP + AMIO (Data)",
        "1MLP + AMIO-Rob (Data)",
        "1MLP + CE (Data)",
        "1MLP + CBO (Data)",
        "1MLP + Sm-Adam (Data)",
        "1MLP + Adam (Data)",
        "5LCB + AMIO (Data)",
        "5LCB + CBO (Data)",
        "5LCB + Sm-Adam (Data)",
        "5LCB + Adam (Data)",
    ]

    out_tasks: Dict = {}
    for spec in offline_tasks:
        t_name = spec["name"]
        d = spec["d"]
        X_tr, y_tr = spec["X_tr"], spec["y_tr"]
        f_true = spec["f_true"]
        ref_nn = spec["ref_nn"]
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)

        print("\n" + "=" * 96)
        print(
            f"{t_name} | d={d} | n_train={X_tr.shape[0]} | "
            f"Best_obs={spec['best_obs']:.4f} | Oracle_ref={spec['best_all']:.4f}"
        )
        print("=" * 96)

        models = train_mlp_ensemble(
            X_tr, y_tr, d, n_models=5, width=spec["width"], depth=spec["depth"], epochs=280
        )
        f_single = models[0]
        f_lcb = make_ensemble_lcb(models, kappa=1.5)

        t_rec = {
            "name": t_name, "d": d, "n_train": int(X_tr.shape[0]),
            "best_obs": float(spec["best_obs"]), "best_all": float(spec["best_all"]),
            "methods": {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in all_methods},
        }

        for sd in seeds:
            # --- Single-MLP (M=1) runs ---
            x_box, ms_box = amio_optimize(f_single, low, high, r_min=0.0, init_data=None, seed=sd)
            x_dat, ms_dat = amio_optimize(f_single, low, high, r_min=0.0, init_data=X_tr, seed=sd)
            x_rob, ms_rob = amio_optimize(f_single, low, high, r_min=0.18, init_data=X_tr, seed=sd)
            x_ce, ms_ce = cross_entropy_optimize(f_single, low, high, init_data=X_tr, seed=sd)
            x_cbo, ms_cbo = cbo_optimize(f_single, low, high, init_data=X_tr, seed=sd)
            x_sa, ms_sa = smoothed_adam(f_single, low, high, r_min=0.18, init_data=X_tr, seed=sd)
            x_ad, ms_ad = multistart_adam(f_single, low, high, init_data=X_tr, seed=sd)

            # --- 5-MLP Deep Ensemble LCB (kappa=1.5) runs ---
            x_lcb_amio, ms_la = amio_optimize(f_lcb, low, high, r_min=0.0, init_data=X_tr, seed=sd)
            x_lcb_cbo, ms_lc = cbo_optimize(f_lcb, low, high, init_data=X_tr, seed=sd)
            x_lcb_sa, ms_lsa = smoothed_adam(f_lcb, low, high, r_min=0.18, init_data=X_tr, seed=sd)
            x_lcb_ad, ms_lad = multistart_adam(f_lcb, low, high, init_data=X_tr, seed=sd)

            runs = [
                ("1MLP + AMIO (Box)", x_box, ms_box, f_single),
                ("1MLP + AMIO (Data)", x_dat, ms_dat, f_single),
                ("1MLP + AMIO-Rob (Data)", x_rob, ms_rob, f_single),
                ("1MLP + CE (Data)", x_ce, ms_ce, f_single),
                ("1MLP + CBO (Data)", x_cbo, ms_cbo, f_single),
                ("1MLP + Sm-Adam (Data)", x_sa, ms_sa, f_single),
                ("1MLP + Adam (Data)", x_ad, ms_ad, f_single),
                ("5LCB + AMIO (Data)", x_lcb_amio, ms_la, f_lcb),
                ("5LCB + CBO (Data)", x_lcb_cbo, ms_lc, f_lcb),
                ("5LCB + Sm-Adam (Data)", x_lcb_sa, ms_lsa, f_lcb),
                ("5LCB + Adam (Data)", x_lcb_ad, ms_lad, f_lcb),
            ]

            with torch.no_grad():
                for m_name, x_sol, ms, f_eval in runs:
                    ys = float(f_eval(x_sol.unsqueeze(0)).item())
                    yt = float(f_true(x_sol.unsqueeze(0)).item())
                    bnd = int(((x_sol < 0.01) | (x_sol > 0.99)).sum().item())
                    nn_d = float(torch.cdist(x_sol.unsqueeze(0), X_tr).min().item())
                    t_rec["methods"][m_name]["true"].append(yt)
                    t_rec["methods"][m_name]["surr"].append(ys)
                    t_rec["methods"][m_name]["bnd"].append(bnd)
                    t_rec["methods"][m_name]["ood"].append(nn_d / ref_nn)
                    t_rec["methods"][m_name]["ms"].append(float(ms))

        print(f"{'Method':<24} | {'f_true (mean +/- std)':>22} | {'Gain vs Obs':>11} | {'Bnd':>5} | {'OODx':>5} | {'ms':>7}")
        print("-" * 86)
        for m_name in all_methods:
            md = t_rec["methods"][m_name]
            mu_t, sd_t = float(np.mean(md["true"])), float(np.std(md["true"]))
            gain = mu_t - spec["best_obs"]
            print(
                f"{m_name:<24} | {mu_t:10.4f} +/- {sd_t:7.4f} | {gain:+11.4f} | "
                f"{np.mean(md['bnd']):5.1f} | {np.mean(md['ood']):5.2f} | {np.mean(md['ms']):7.1f}"
            )
        out_tasks[t_name] = t_rec

    rk, chi2, pv = compute_friedman(out_tasks, all_methods, lambda _: True)
    print("\n" + "=" * 96)
    print(f"PART A FRIEDMAN RANKS (All {len(out_tasks)} Offline MBO Tasks) | chi2={chi2:.1f}, p={pv:.1e}")
    print("=" * 96)
    for m, v in sorted(rk.items(), key=lambda kv: kv[1]):
        print(f"  {m:<24} : {v:.2f}")

    return {
        "methods": all_methods,
        "tasks": out_tasks,
        "friedman": {"avg_ranks": rk, "chi2": chi2, "p_value": pv},
    }


def run_part_b_milp(device: torch.device, seeds: List[int], milp_timeout: float = 45.0) -> Dict:
    print("\n" + "=" * 96)
    print(f"PART B: EXACT BIG-M MILP OTNN VERIFICATION (HiGHS, timeout={milp_timeout:.0f}s) | Seeds: {len(seeds)}")
    print("=" * 96)

    specs = [
        ("Hartmann-6D [2x32 ReLU]", 6, make_hartmann_6d_fn(device), 2500, 32),
        ("RobotArm-10D [2x32 ReLU]", 10, make_robot_arm_10d_fn(device), 8000, 32),
        ("AntennaArray-12D [2x32 ReLU]", 12, make_antenna_array_12d_fn(device), 10000, 32),
    ]
    gpu_methods = ["AMIO (p=1)", "AMIO-Robust", "CE (top-10%)", "CBO (aniso)", "Smoothed-Adam", "Adam (64-st)"]
    out_tasks: Dict = {}

    for t_name, d, f_true, n_train, width in specs:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
        X_all = sobol.draw(n_train + 2000).to(device)
        X_tr, X_val = X_all[:n_train], X_all[n_train:]
        with torch.no_grad():
            y_clean = f_true(X_tr)
            y_val = f_true(X_val)
            y_std = max(y_clean.std().item(), 1e-6)
            y_tr = y_clean + 0.025 * y_std * torch.randn_like(y_clean)
            ref_nn = float(torch.cdist(X_val[:512], X_tr).min(dim=-1).values.median().item())

        model = train_mlp_ensemble(X_tr, y_tr, d, n_models=1, width=width, depth=2, epochs=320)[0]
        with torch.no_grad():
            yv = y_val.cpu().numpy()
            pv = model(X_val).cpu().numpy()
            r2 = float(1.0 - np.sum((pv - yv) ** 2) / np.sum((yv - np.mean(yv)) ** 2))
            rho = float(spearmanr(yv, pv).statistic)

        print("\n" + "=" * 96)
        print(f"{t_name} | d={d} | Val R^2={r2:.4f} (rho={rho:.4f}) | Solving Exact Big-M MILP (HiGHS)...")
        print("=" * 96)

        milp_res = solve_relu_milp_highs(model, d, time_limit=milp_timeout)
        milp_summary: Dict = {
            "success": milp_res["success"],
            "optimal": milp_res.get("optimal", False),
            "status": milp_res["status"],
            "n_relus": milp_res["n_relus"],
            "n_unstable": milp_res["n_unstable"],
            "ms": milp_res["ms"],
        }
        if milp_res["success"]:
            x_m = torch.tensor(milp_res["x"], device=device)
            with torch.no_grad():
                yt_m = float(f_true(x_m.unsqueeze(0)).item())
                ys_m = float(model(x_m.unsqueeze(0)).item())
                bnd_m = int(((x_m < 0.01) | (x_m > 0.99)).sum().item())
                ood_m = float(torch.cdist(x_m.unsqueeze(0), X_tr).min().item()) / ref_nn
            milp_summary.update({
                "f_true": yt_m, "f_surr": ys_m, "bnd": bnd_m, "ood": ood_m,
                "consistency_err": milp_res["consistency_err"],
            })
            tag = "CERTIFIED OPTIMAL" if milp_res["optimal"] else "TIME-LIMIT INCUMBENT"
            print(
                f"  [MILP {tag}] unstable={milp_res['n_unstable']}/{milp_res['n_relus']} | "
                f"consistency_err={milp_res['consistency_err']:.2e}"
            )
        else:
            print(f"  [MILP FAILED] status={milp_res['status']} ({milp_res['message']})")

        m_rec = {m: {"true": [], "surr": [], "bnd": [], "ood": [], "ms": []} for m in gpu_methods}
        for sd in seeds:
            x_amio, ms_amio = amio_optimize(model, low, high, r_min=0.0, seed=sd)
            x_rob, ms_rob = amio_optimize(model, low, high, r_min=0.20, seed=sd)
            x_ce, ms_ce = cross_entropy_optimize(model, low, high, seed=sd)
            x_cbo, ms_cbo = cbo_optimize(model, low, high, seed=sd)
            x_sa, ms_sa = smoothed_adam(model, low, high, r_min=0.20, seed=sd)
            x_ad, ms_ad = multistart_adam(model, low, high, seed=sd)

            for m_name, x_sol, ms in [
                ("AMIO (p=1)", x_amio, ms_amio),
                ("AMIO-Robust", x_rob, ms_rob),
                ("CE (top-10%)", x_ce, ms_ce),
                ("CBO (aniso)", x_cbo, ms_cbo),
                ("Smoothed-Adam", x_sa, ms_sa),
                ("Adam (64-st)", x_ad, ms_ad),
            ]:
                with torch.no_grad():
                    ys = float(model(x_sol.unsqueeze(0)).item())
                    yt = float(f_true(x_sol.unsqueeze(0)).item())
                    bnd = int(((x_sol < 0.01) | (x_sol > 0.99)).sum().item())
                    ood = float(torch.cdist(x_sol.unsqueeze(0), X_tr).min().item()) / ref_nn
                m_rec[m_name]["true"].append(yt)
                m_rec[m_name]["surr"].append(ys)
                m_rec[m_name]["bnd"].append(bnd)
                m_rec[m_name]["ood"].append(ood)
                m_rec[m_name]["ms"].append(float(ms))

        print(f"{'Method':<16} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'OODx':>5} | {'ms':>9}")
        print("-" * 80)
        if milp_summary["success"]:
            m_lbl = "Exact-MILP*" if milp_summary["optimal"] else "MILP (TL)"
            print(
                f"{m_lbl:<16} | {milp_summary['f_true']:10.4f} +/-  0.0000 | "
                f"{milp_summary['f_surr']:8.4f} | {milp_summary['bnd']:5.1f} | "
                f"{milp_summary['ood']:5.2f} | {milp_summary['ms']:9.1f}"
            )
        for m_name in gpu_methods:
            md = m_rec[m_name]
            print(
                f"{m_name:<16} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f} | "
                f"{np.mean(md['ood']):5.2f} | {np.mean(md['ms']):9.1f}"
            )

        out_tasks[t_name] = {
            "d": d, "r2": r2, "rho": rho, "milp": milp_summary, "methods": m_rec,
        }

    return {"tasks": out_tasks}


def main():
    parser = argparse.ArgumentParser(description="Test 3: Real/Offline MBO + Exact MILP OTNN Check")
    parser.add_argument("--seeds", type=int, default=10, help="Random seeds per task (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed check (20s MILP timeout)")
    parser.add_argument("--part", choices=["all", "A", "B"], default="all", help="Which part to run")
    parser.add_argument("--milp-timeout", type=float, default=45.0, help="HiGHS MILP time limit in seconds")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Output folder")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    timeout = 20.0 if args.quick else args.milp_timeout
    seeds = [101 + 17 * i for i in range(n_seeds)]

    print(f"Device: {device} | scikit-learn available: {HAS_SKLEARN} | Seeds: {n_seeds} | Part: {args.part}")
    t0 = time.perf_counter()
    results: Dict = {"seeds": seeds}

    if args.part in ("all", "A"):
        results["part_a_offline_mbo"] = run_part_a_offline_mbo(device, seeds)

    if args.part in ("all", "B"):
        results["part_b_milp"] = run_part_b_milp(device, seeds, milp_timeout=timeout)

    try:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = os.path.join(args.outdir, "test3_offline_mbo_and_milp.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(run_env.record(results), fh, indent=2)
        print(f"\nDone in {(time.perf_counter() - t0):.1f}s. Saved -> {out_path}")
    except OSError as exc:
        print(f"\n[Warning] Could not save JSON output: {exc}")


if __name__ == "__main__":
    main()