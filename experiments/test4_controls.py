#!/usr/bin/env python3
"""
Test 4: Controls A-E
====================
Four targeted empirical controls plus exact Demšar (2006) task-level Friedman
statistics across all existing JSON results:

  Control A — True Boundary-Optimum Benchmarks (Interior-Bias Confound):
    Tests two engineering/analytical problems whose TRUE physical optimum sits
    on active box constraints (nonzero outward gradient on k=4..6 faces):
      1. BoundaryTilt-8D  (d=8, exact optimum on 4 faces + 4 interior coords)
      2. AntennaSat-12D   (d=12, phased array with active amplifier saturation
                           at x_j = 1.0 on central elements, tapered edges)
    Evaluated on BOTH exact ground truth and trained 128x3 ReLU surrogates.

  Control B — Baseline Fairness & In-Bounds Smoothing:
    (B1) Matched-Budget Suite A: Runs AMIO (p=1, p=1 Split), CE, and CBO at
         61,440 evals (T=29, N=2048) vs. CMA-ES at 60,000 evals on all 6 Suite A
         benchmarks: the original 6-start CMA-ES (which may stop early) and/or
         IPOP-CMA-ES, which restarts until the budget is spent (--b-cmaes).
    (B2) In-Bounds Smoothed-Adam & ZO-ES: Directly compares Unclamped vs.
         Mirror-Reflected vs. Clamped perturbations in Smoothed-Adam and ZO-ES
         on RobotArm-10D and AntennaArray-12D (Float32 ReLU & Tanh) to isolate
         the exact boundary-reflection vs. global-moment mechanism.

  Control C — Trust-Region Exact MILP & Offline CbAS / No-Inflation Controls:
    (C1) Trust-Region MILP (HiGHS): On 2x32 ReLU surrogates (Hartmann-6D,
         RobotArm-10D, AntennaArray-12D), compares Unconstrained Box MILP,
         Data-Quantile Box MILP ([Q05, Q95]), and L-inf Trust-Region MILP
         (ball of radius delta=0.25 around best observed point) vs. GPU solvers.
    (C2) Offline MBO Controls: On clustered RobotArm-10D, clustered
         AntennaArray-12D, and Efron LARS Diabetes-10D (maximizing negative
         disease progression), adds CbAS-style prior-reweighted CE,
         Data-Init AMIO with inflation=1.0 (no splitting), and Trust-Region
         Adam alongside 5LCB+CBO, 1MLP+CE, and 1MLP+Adam.

  Control D — 4-Bit Quantization Distortion Analysis (Pearson r vs. Spearman rho):
    Reports Float32 & 4-bit R^2, Affine-Corrected R^2 (= Pearson r^2),
    Pearson r, and Spearman rho on a separately trained surrogate for each of
    the 4 Suite B benchmarks to separate pure
    affine scale/bias drift from nonlinear monotonic quantization warping.

  Control E — Demšar (2006) Task-Level Friedman Statistics:
    Reads your saved JSON logs (Suite B, Test 1 + Verified Tanh, Test 2,
    Test 3) and computes task-averaged Friedman ranks, chi^2, F_F,
    p-values, and Nemenyi critical differences (CD at alpha=0.05).

Usage:
  Fast 3-seed check (~1.5 min on CUDA):
      python test4_controls.py --quick

  Full 10-seed run (~4-5 min on CUDA):
      python test4_controls.py --seeds 10

  Run a single control (e.g., E for instant Demšar stats). Single-control runs
  update only that control's section of an existing test4_controls.json:
      python test4_controls.py --part E
      python test4_controls.py --part A --seeds 10

  Rerun Control B with IPOP-CMA-ES (restarts with doubling population until the
  60k budget is spent) next to the original 6-start CMA-ES:
      python test4_controls.py --part B --seeds 10 --b-cmaes both

  By default Control B1 also runs Table 2's own AMIO and CE code (rejection
  sampling) at the matched budget, next to this script's reflecting copies
  (--b-impl {controls,suite-a,both}).
"""

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, pearsonr, rankdata, spearmanr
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

try:
    from sklearn.datasets import load_diabetes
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
    """
    Differentiable coordinate-wise mirror reflection of X into [low, high].
    Uses floor-based modulo so PyTorch autograd gives exact +-1 derivatives.
    """
    span = (high - low).clamp(min=1e-12)
    rel = (X - low) / span
    k = torch.floor(rel / 2.0)
    mod2 = rel - 2.0 * k
    folded = torch.where(mod2 <= 1.0, mod2, 2.0 - mod2)
    return torch.clamp(low + folded * span, low, high)


# ==============================================================================
# 1. Core Optimizers (AMIO, AMIO-Diag, CE, CbAS-CE, CBO, CMA-ES, Sm-Adam, ZO-ES)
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
    mode: str = "reflect",
) -> torch.Tensor:
    """Estimate E[f(c + sigma * xi)] on [low, high] using reflect, clamp, or reject."""
    m_pts, d = centers.shape
    Z = torch.randn((m_pts, n_samples, d), generator=gen, device=centers.device, dtype=centers.dtype)
    X_loc = centers[:, None, :] + sigma * Z
    if mode == "reflect":
        X_in = reflect_to_box(X_loc, low, high)
        return f(X_in.reshape(-1, d)).reshape(m_pts, n_samples).mean(dim=-1)
    if mode == "clamp":
        X_in = torch.clamp(X_loc, low, high)
        return f(X_in.reshape(-1, d)).reshape(m_pts, n_samples).mean(dim=-1)
    in_b = ((X_loc >= low) & (X_loc <= high)).all(dim=-1)
    y_all = f(X_loc.reshape(-1, d)).reshape(m_pts, n_samples)
    in_b_f = in_b.to(dtype=centers.dtype)
    counts = in_b_f.sum(dim=-1)
    y_c = f(centers)
    return torch.where(counts > 0, (y_all * in_b_f).sum(dim=-1) / counts.clamp(min=1.0), y_c)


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
    diagonal: bool = False,
    shrinkage: float = 0.0,
    init_data: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, float, int]:
    """Unified AMIO returning (best_x, elapsed_ms, total_function_evals)."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    box_diag = torch.norm(high - low).item()
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    min_active = max(d + 4, 16) if diagonal else max(2 * d + 2, 16)

    robust_mode = r_min > 0.0
    min_sigma = (r_min / np.sqrt(d)) if robust_mode else 0.0
    var_floor = max(rel_jitter, min_sigma**2)
    gen = torch.Generator(device=device).manual_seed(seed)
    n_evals = 0

    def eval_batch(X_b: torch.Tensor) -> torch.Tensor:
        nonlocal n_evals
        n_evals += int(X_b.shape[0])
        return f(X_b)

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
            return mu, (w[:, None] * (diff ** 2)).sum(dim=0).clamp(min=rel_jitter)
        cov = (diff * w[:, None]).T @ diff
        cov = 0.5 * (cov + cov.T)
        if shrinkage > 0.0:
            cov = (1.0 - shrinkage) * cov + shrinkage * torch.diag(torch.diag(cov))
        return mu, cov

    def eval_centroid(mu_pt: torch.Tensor) -> float:
        nonlocal n_evals
        if not robust_mode:
            return eval_batch(mu_pt.unsqueeze(0)).item()
        n_evals += robust_eval_samples
        return eval_gaussian_ball(f, mu_pt.unsqueeze(0), low, high, min_sigma, robust_eval_samples, gen, "reflect").item()

    def dom_dir_var(cov_obj: torch.Tensor) -> Tuple[torch.Tensor, float]:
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
        v_dom, _ = dom_dir_var(cov_c)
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

    # --- Iteration 0 ---
    if init_data is not None:
        if init_data.shape[0] > n_samples:
            perm = torch.randperm(init_data.shape[0], generator=gen, device=device)[:n_samples]
            X0 = init_data[perm]
        else:
            X0 = init_data
        y0 = eval_batch(X0)
        h0 = torch.quantile(y0, 0.70).item()
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
        y0 = eval_batch(X0)
        h0 = y0.mean().item()

    m0 = torch.clamp(y0 - h0, min=0.0)
    active0 = m0 > 0
    if active0.sum().item() < min_active:
        mu0 = X0.mean(dim=0)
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

    for _ in range(n_iters):
        next_branches: List[Branch] = []
        per_branch = max(256, n_samples // len(branches))
        for br in branches:
            Z = torch.randn((per_branch, d), generator=gen, device=device, dtype=dtype)
            if diagonal:
                stds = (inflation * br.cov).clamp(min=var_floor).sqrt()
                X_in = reflect_to_box(br.mu + Z * stds[None, :], low, high)
            else:
                cov_s = 0.5 * (inflation * br.cov + inflation * br.cov.T) + rel_jitter * eye
                eigvals, eigvecs = torch.linalg.eigh(cov_s)
                eigvals = eigvals.clamp(min=var_floor)
                X_in = reflect_to_box(br.mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)

            y = eval_batch(X_in)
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

            _, max_eig = dom_dir_var(cov_new)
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

    return best_mu, (sync_time(device) - t0) * 1000.0, n_evals


@torch.no_grad()
def cross_entropy_optimize(
    f, low, high, n_iters=40, n_samples=4096, elite_frac=0.10, smooth_alpha=0.70,
    jitter=1e-6, init_data=None, seed=42
) -> Tuple[torch.Tensor, float, int]:
    """GPU-batched Cross-Entropy returning (best_x, ms, n_evals)."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    rel_jitter = jitter * ((high - low).mean().item() ** 2)
    gen = torch.Generator(device=device).manual_seed(seed)
    n_evals = 0

    if init_data is not None:
        X0 = init_data
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X0 = low + (high - low) * sobol.draw(n_samples).to(device=device, dtype=dtype)
    y0 = f(X0)
    n_evals += int(X0.shape[0])
    k0 = min(max(int(X0.shape[0] * elite_frac), 2 * d + 2), X0.shape[0])
    elites0 = X0[torch.topk(y0, k0).indices]
    mu = elites0.mean(dim=0)
    diff0 = elites0 - mu
    cov = (diff0.T @ diff0) / k0 + rel_jitter * eye
    best_mu, best_val = mu.clone(), f(mu.unsqueeze(0)).item()
    n_evals += 1

    for _ in range(n_iters):
        cov_s = 0.5 * (cov + cov.T) + rel_jitter * eye
        eigvals, eigvecs = torch.linalg.eigh(cov_s)
        eigvals = eigvals.clamp(min=rel_jitter)
        Z = torch.randn((n_samples, d), generator=gen, device=device, dtype=dtype)
        X_in = reflect_to_box(mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)
        y = f(X_in)
        n_evals += int(X_in.shape[0])
        k = min(max(int(X_in.shape[0] * elite_frac), 2 * d + 2), X_in.shape[0])
        elites = X_in[torch.topk(y, k).indices]
        mu_e = elites.mean(dim=0)
        diff = elites - mu_e
        cov_e = (diff.T @ diff) / k
        mu = torch.clamp(smooth_alpha * mu_e + (1.0 - smooth_alpha) * mu, low, high)
        cov = smooth_alpha * cov_e + (1.0 - smooth_alpha) * cov
        cov = 0.5 * (cov + cov.T) + rel_jitter * eye
        val_mu = f(mu.unsqueeze(0)).item()
        n_evals += 1
        if val_mu > best_val:
            best_val = val_mu
            best_mu = mu.clone()
    return best_mu, (sync_time(device) - t0) * 1000.0, n_evals


@torch.no_grad()
def cbas_ce_optimize(
    f,
    low: torch.Tensor,
    high: torch.Tensor,
    init_data: torch.Tensor,
    n_iters: int = 40,
    n_samples: int = 4096,
    elite_frac: float = 0.10,
    smooth_alpha: float = 0.70,
    prior_strength: float = 0.5,
    jitter: float = 1e-4,
    seed: int = 42,
) -> Tuple[torch.Tensor, float]:
    """
    CbAS-style Prior-Reweighted Cross-Entropy (Brookes et al. 2019):
      Fits a Gaussian generative prior p_0(x) = N(mu_data, Sigma_data) on the
      offline dataset X_train. At each iteration, elite samples drawn from the
      current search distribution q_t are reweighted by (p_0(x) / q_t(x))^prior_strength
      (in log-space, clipped for numerical stability), preventing off-manifold drift.
    """
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    eye = torch.eye(d, device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(seed)

    # Fit empirical Gaussian prior p_0 on X_train
    mu_p0 = init_data.mean(dim=0)
    diff_p0 = init_data - mu_p0
    cov_p0 = (diff_p0.T @ diff_p0) / max(init_data.shape[0], 1)
    cov_p0 = 0.5 * (cov_p0 + cov_p0.T) + 1e-3 * eye
    inv_p0 = torch.linalg.inv(cov_p0)

    def log_gauss(X: torch.Tensor, mu_g: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
        df = X - mu_g
        return -0.5 * ((df @ inv_cov) * df).sum(dim=-1)

    # Initialize q_0 from top elites of offline data
    y0 = f(init_data)
    k0 = min(max(int(init_data.shape[0] * elite_frac), 2 * d + 2), init_data.shape[0])
    elites0 = init_data[torch.topk(y0, k0).indices]
    mu = elites0.mean(dim=0)
    d0 = elites0 - mu
    cov = (d0.T @ d0) / k0 + jitter * eye

    # Score candidates via surrogate penalized slightly if far outside prior
    best_mu, best_score = mu.clone(), f(mu.unsqueeze(0)).item()

    for _ in range(n_iters):
        cov_s = 0.5 * (cov + cov.T) + jitter * eye
        eigvals, eigvecs = torch.linalg.eigh(cov_s)
        eigvals = eigvals.clamp(min=jitter)
        inv_q = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
        Z = torch.randn((n_samples, d), generator=gen, device=device, dtype=dtype)
        X_in = reflect_to_box(mu + Z @ (eigvecs * eigvals.sqrt()).T, low, high)

        y = f(X_in)
        k = min(max(int(X_in.shape[0] * elite_frac), 2 * d + 2), X_in.shape[0])
        top_idx = torch.topk(y, k).indices
        elites = X_in[top_idx]

        # Importance ratio w_j proportional to (p_0(x_j) / q_t(x_j))^prior_strength
        log_r = prior_strength * (log_gauss(elites, mu_p0, inv_p0) - log_gauss(elites, mu, inv_q))
        log_r = torch.clamp(log_r - log_r.max(), min=-15.0, max=0.0)
        w = torch.softmax(log_r, dim=0)

        mu_e = (w[:, None] * elites).sum(dim=0)
        diff = elites - mu_e
        cov_e = (diff * w[:, None]).T @ diff

        mu = torch.clamp(smooth_alpha * mu_e + (1.0 - smooth_alpha) * mu, low, high)
        cov = smooth_alpha * cov_e + (1.0 - smooth_alpha) * cov
        cov = 0.5 * (cov + cov.T) + jitter * eye

        # Track best in-prior centroid
        sc = f(mu.unsqueeze(0)).item()
        mahal = torch.sqrt(((mu - mu_p0) @ inv_p0 @ (mu - mu_p0)).clamp(min=0.0)).item()
        if mahal < 3.5 * np.sqrt(d) and sc > best_score:
            best_score = sc
            best_mu = mu.clone()

    return best_mu, (sync_time(device) - t0) * 1000.0


@torch.no_grad()
def cbo_optimize(
    f, low, high, n_iters=40, n_particles=4096, beta=20.0, lam_dt=0.20, sigma_sqrt_dt=0.35,
    init_data=None, seed=42
) -> Tuple[torch.Tensor, float, int]:
    """GPU-batched Anisotropic CBO returning (best_x, ms, n_evals)."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    gen = torch.Generator(device=device).manual_seed(seed)
    n_evals = 0

    if init_data is not None:
        idx = torch.randint(0, init_data.shape[0], (n_particles,), generator=gen, device=device)
        X = torch.clamp(init_data[idx] + 0.01 * torch.randn((n_particles, d), generator=gen, device=device, dtype=dtype), low, high)
    else:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
        X = low + (high - low) * sobol.draw(n_particles).to(device=device, dtype=dtype)

    best_v, best_val = None, -float("inf")
    for _ in range(n_iters + 1):
        y = f(X)
        n_evals += int(X.shape[0])
        y_norm = (y - y.mean()) / y.std().clamp(min=1e-8)
        w = torch.softmax(beta * y_norm, dim=0)
        v_beta = torch.clamp((w[:, None] * X).sum(dim=0), low, high)
        val_v = f(v_beta.unsqueeze(0)).item()
        n_evals += 1
        if val_v > best_val:
            best_val = val_v
            best_v = v_beta.clone()
        diff = X - v_beta
        Z = torch.randn((n_particles, d), generator=gen, device=device, dtype=dtype)
        X = torch.clamp(X - lam_dt * diff + sigma_sqrt_dt * diff.abs() * Z, low, high)
    return best_v, (sync_time(device) - t0) * 1000.0, n_evals


def multistart_cmaes(
    f, low, high, n_restarts=6, max_evals_total=60_000, seed=42
) -> Tuple[Optional[torch.Tensor], float, int]:
    """Multi-start CMA-ES returning (best_x, ms, total_evals)."""
    if not HAS_CMAES:
        return None, 0.0, 0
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
    total_evals = 0
    for r, mean_init in enumerate(starts):
        opt = CMA(mean=mean_init, sigma=sigma0, bounds=bounds, seed=seed + 100 * r)
        evals = 0
        while evals < per_restart:
            pts = [opt.ask() for _ in range(opt.population_size)]
            X_t = torch.tensor(np.array(pts), device=device, dtype=dtype)
            with torch.no_grad():
                y_np = f(X_t).detach().cpu().numpy()
            evals += len(pts)
            total_evals += len(pts)
            opt.tell([(p, float(-v)) for p, v in zip(pts, y_np)])
            idx = int(np.argmax(y_np))
            if y_np[idx] > best_y:
                best_y = float(y_np[idx])
                best_x = X_t[idx].clone()
            if opt.should_stop():
                break
    return best_x, (sync_time(device) - t0) * 1000.0, total_evals


def ipop_cmaes(
    f, low, high, max_evals_total=60_000, seed=42, inc_popsize=2
) -> Tuple[Optional[torch.Tensor], float, int, int]:
    """IPOP-CMA-ES (Auger & Hansen, 2005): restart CMA-ES whenever it stops,
    doubling the population each time, until the evaluation budget is spent.

    Unlike `multistart_cmaes`, which splits the budget over a fixed number of
    starts and lets each stop early, this uses the whole budget. Restart means are
    scrambled Sobol points in the inner 80% of the box (as in `multistart_cmaes`);
    sigma0 is 20% of the mean box width; the first run uses the library's default
    population size. A generation is only started if it fits in the remaining
    budget, so the total never exceeds `max_evals_total`.

    Returns (best_x, ms, total_evals, n_runs).
    """
    if not HAS_CMAES:
        return None, 0.0, 0, 0
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
    low_np, high_np = low.cpu().numpy(), high.cpu().numpy()
    bounds = np.column_stack([low_np, high_np])
    sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=seed)
    sigma0 = float(np.mean(high_np - low_np) * 0.20)

    best_x, best_y = None, -float("inf")
    total_evals, n_runs, popsize = 0, 0, None
    while True:
        mean_init = low_np + (high_np - low_np) * (0.1 + 0.8 * sobol.draw(1).numpy()[0])
        kwargs = {} if popsize is None else {"population_size": popsize}
        opt = CMA(mean=mean_init, sigma=sigma0, bounds=bounds, seed=seed + 100 * n_runs, **kwargs)
        popsize = opt.population_size
        if total_evals + popsize > max_evals_total:
            break
        n_runs += 1
        while total_evals + popsize <= max_evals_total:
            pts = [opt.ask() for _ in range(popsize)]
            X_t = torch.tensor(np.array(pts), device=device, dtype=dtype)
            with torch.no_grad():
                y_np = f(X_t).detach().cpu().numpy()
            total_evals += popsize
            opt.tell([(p, float(-v)) for p, v in zip(pts, y_np)])
            idx = int(np.argmax(y_np))
            if y_np[idx] > best_y:
                best_y = float(y_np[idx])
                best_x = X_t[idx].clone()
            if opt.should_stop():
                break
        popsize *= inc_popsize
    return best_x, (sync_time(device) - t0) * 1000.0, total_evals, n_runs


def multistart_adam(
    f, low, high, n_starts=64, n_steps=200, lr=0.03,
    init_data=None, tr_radius: float = 0.0, seed=42
) -> Tuple[torch.Tensor, float]:
    """Multi-start Adam with optional data init and L-inf trust-region box around starts."""
    device, dtype = low.device, low.dtype
    t0 = sync_time(device)
    d = low.numel()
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
        pts0 = low + (high - low) * sobol.draw(n_starts).to(device=device, dtype=dtype)
        X = pts0.clone().detach().requires_grad_(True)

    lb = torch.maximum(low[None, :], pts0 - tr_radius) if tr_radius > 0.0 else low[None, :]
    ub = torch.minimum(high[None, :], pts0 + tr_radius) if tr_radius > 0.0 else high[None, :]

    opt = torch.optim.Adam([X], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        loss = -f(X).sum()
        if loss.requires_grad:
            loss.backward()
            opt.step()
        with torch.no_grad():
            X.copy_(torch.clamp(X, lb, ub))

    with torch.no_grad():
        best_x = X[torch.argmax(f(X))].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


def smoothed_adam(
    f, low, high, r_min=0.20, n_starts=64, n_steps=200, n_mc=32, lr=0.03,
    eval_samples=192, pert_mode: str = "unclamped", seed=42
) -> Tuple[torch.Tensor, float]:
    """
    Reparameterized Gaussian-Smoothed Multi-Start Adam supporting three perturbation modes:
      - "unclamped" : X + sigma * Z (original Test 1)
      - "reflect"   : mirror-reflected in-bounds perturbations (exact in-bounds convolution)
      - "clamp"     : clamped in-bounds perturbations
    """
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
        if pert_mode == "reflect":
            X_pert = reflect_to_box(X_pert, low, high)
        elif pert_mode == "clamp":
            X_pert = torch.clamp(X_pert, low, high)
        y_pert = f(X_pert.reshape(-1, d)).reshape(n_starts, n_mc)
        loss = -y_pert.mean(dim=-1).sum()
        if loss.requires_grad:
            loss.backward()
            opt.step()
        with torch.no_grad():
            X.clamp_(low, high)

    sel_mode = "reflect" if pert_mode == "reflect" else ("clamp" if pert_mode == "clamp" else "reject")
    with torch.no_grad():
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen, sel_mode)
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


def zeroth_order_es(
    f, low, high, r_min=0.20, n_starts=64, n_steps=200, n_pairs=16, lr=0.03,
    eval_samples=192, pert_mode: str = "reflect", seed=42
) -> Tuple[torch.Tensor, float]:
    """Antithetic ZO-ES with configurable unclamped/reflected perturbations."""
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
            Xp = X[:, None, :] + sigma * Z
            Xn = X[:, None, :] - sigma * Z
            if pert_mode == "reflect":
                Xp = reflect_to_box(Xp, low, high)
                Xn = reflect_to_box(Xn, low, high)
            elif pert_mode == "clamp":
                Xp = torch.clamp(Xp, low, high)
                Xn = torch.clamp(Xn, low, high)
            yp = f(Xp.reshape(-1, d)).reshape(n_starts, n_pairs)
            yn = f(Xn.reshape(-1, d)).reshape(n_starts, n_pairs)
            grad_est = ((yp - yn)[:, :, None] * Z).mean(dim=1) / (2.0 * sigma)
        X.grad = -grad_est
        opt.step()
        with torch.no_grad():
            X.clamp_(low, high)

    with torch.no_grad():
        scores = eval_gaussian_ball(f, X.detach(), low, high, sigma, eval_samples, gen, "reflect")
        best_x = X[torch.argmax(scores)].detach().clone()
    return best_x, (sync_time(device) - t0) * 1000.0


# ==============================================================================
# 2. Surrogate MLP, Static 4-bit PTQ, and Trust-Region Big-M MILP (HiGHS)
# ==============================================================================

class SurrogateMLP(nn.Module):
    def __init__(self, d: int, width: int = 128, depth: int = 3, act_name: str = "relu"):
        super().__init__()
        self.act_name = act_name.lower()
        act_cls = {"relu": nn.ReLU, "tanh": nn.Tanh}[self.act_name]
        layers: List[nn.Module] = [nn.Linear(d, width), act_cls()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), act_cls()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        if self.act_name == "tanh":
            gain = nn.init.calculate_gain("tanh")
            lins = [m for m in self.net if isinstance(m, nn.Linear)]
            for i, lay in enumerate(lins):
                nn.init.xavier_uniform_(lay.weight, gain=gain if i < len(lins) - 1 else 1.0)
                nn.init.zeros_(lay.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
                    h = F.relu(h)
                    self.act_scales.append(h.abs().amax().clamp(min=1e-8).item() / self.qmax)

    def _q(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._q(x, self.act_scales[0])
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = self._q(F.relu(h), self.act_scales[i + 1])
        return h.squeeze(-1)


def train_mlp(
    X_tr: torch.Tensor, y_tr: torch.Tensor, d: int, width: int = 128, depth: int = 3,
    act_name: str = "relu", epochs: int = 300, batch_size: int = 256, seed: int = 7,
    weight_decay: float = 0.0
) -> SurrogateMLP:
    """Train ReLU or cleanly-folded Tanh MLP."""
    device = X_tr.device
    n_tr = X_tr.shape[0]
    bs = min(batch_size, n_tr)
    torch.manual_seed(seed)
    model = SurrogateMLP(d, width=width, depth=depth, act_name=act_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    gen = torch.Generator(device=device).manual_seed(seed)

    if act_name == "tanh":
        y_mean = y_tr.mean().item()
        y_std = max(y_tr.std().item(), 1e-6)
        X_in = 2.0 * X_tr - 1.0
        y_in = (y_tr - y_mean) / y_std
    else:
        X_in, y_in = X_tr, y_tr

    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            F.mse_loss(model(X_in[idx]), y_in[idx]).backward()
            opt.step()
        sched.step()

    model.eval()
    if act_name == "tanh":
        with torch.no_grad():
            fl = model.net[0]
            w0, b0 = fl.weight.data.clone(), fl.bias.data.clone()
            fl.weight.data.copy_(2.0 * w0)
            fl.bias.data.copy_(b0 - w0.sum(dim=1))
            ll = model.net[-1]
            ll.weight.data.mul_(y_std)
            ll.bias.data.mul_(y_std).add_(y_mean)
    return model


def solve_relu_milp_box(
    model: SurrogateMLP,
    d: int,
    lb_x: Optional[np.ndarray] = None,
    ub_x: Optional[np.ndarray] = None,
    time_limit: float = 45.0,
) -> Dict:
    """
    Exact Big-M MILP for a ReLU MLP over an arbitrary sub-box [lb_x, ub_x] subset [0,1]^d.
    Propagates tight Interval Bound Propagation (IBP) directly from [lb_x, ub_x],
    making trust-region MILPs both tighter and faster.
    """
    t0 = time.perf_counter()
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    hidden_layers, out_layer = linears[:-1], linears[-1]

    l_prev = np.zeros(d, dtype=np.float64) if lb_x is None else lb_x.astype(np.float64).copy()
    u_prev = np.ones(d, dtype=np.float64) if ub_x is None else ub_x.astype(np.float64).copy()
    layer_info = []
    n_relus, n_unstable = 0, 0

    for layer in hidden_layers:
        W = layer.weight.detach().cpu().numpy().astype(np.float64)
        b = layer.bias.detach().cpu().numpy().astype(np.float64)
        L_pre = np.maximum(W, 0.0) @ l_prev + np.minimum(W, 0.0) @ u_prev + b
        U_pre = np.maximum(W, 0.0) @ u_prev + np.minimum(W, 0.0) @ l_prev + b
        l_post, u_post = np.maximum(0.0, L_pre), np.maximum(0.0, U_pre)
        n_relus += W.shape[0]
        n_unstable += int(np.sum((L_pre < -1e-9) & (U_pre > 1e-9)))
        layer_info.append((W, b, L_pre, U_pre, l_post, u_post))
        l_prev, u_prev = l_post, u_post

    var_lb = list(l_prev_init := (np.zeros(d) if lb_x is None else lb_x.astype(np.float64)))
    var_ub = list(u_prev_init := (np.ones(d) if ub_x is None else ub_x.astype(np.float64)))
    integrality = [0] * d
    h_indices = [np.arange(d, dtype=int)]
    z_map = []
    cursor = d

    for W, b, L_pre, U_pre, l_post, u_post in layer_info:
        w_l = W.shape[0]
        h_indices.append(np.arange(cursor, cursor + w_l, dtype=int))
        cursor += w_l
        for j in range(w_l):
            var_lb.append(float(l_post[j]))
            var_ub.append(float(u_post[j]))
            integrality.append(0)

    for W, b, L_pre, U_pre, l_post, u_post in layer_info:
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
    rows, cols, vals, c_lb, c_ub = [], [], [], [], []
    row_id = 0

    def add_row(entries, lv, uv):
        nonlocal row_id
        for ci, cf in entries:
            if abs(cf) > 1e-14:
                rows.append(row_id)
                cols.append(ci)
                vals.append(cf)
        c_lb.append(lv)
        c_ub.append(uv)
        row_id += 1

    for l_idx, (W, b, L_pre, U_pre, l_post, u_post) in enumerate(layer_info):
        prev_idx, curr_idx, zm = h_indices[l_idx], h_indices[l_idx + 1], z_map[l_idx]
        for j in range(W.shape[0]):
            hj = int(curr_idx[j])
            Lj, Uj, bj = float(L_pre[j]), float(U_pre[j]), float(b[j])
            if Uj <= 1e-9:
                continue
            if Lj >= -1e-9:
                add_row([(hj, 1.0)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])], bj, bj)
            else:
                zj = zm[j]
                add_row([(hj, 1.0)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])], bj, np.inf)
                add_row([(hj, 1.0), (zj, -Uj)], -np.inf, 0.0)
                add_row([(hj, 1.0), (zj, -Lj)] + [(int(prev_idx[k]), -float(W[j, k])) for k in range(W.shape[1])], -np.inf, bj - Lj)

    A_csc = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    w_out = out_layer.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b_out = float(out_layer.bias.detach().cpu().numpy().reshape(-1)[0])
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[h_indices[-1]] = -w_out

    res = milp(
        c=c_obj,
        integrality=np.array(integrality, dtype=int),
        bounds=Bounds(np.array(var_lb), np.array(var_ub)),
        constraints=LinearConstraint(A_csc, np.array(c_lb), np.array(c_ub)),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-4},
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if res.x is None:
        return {"success": False, "optimal": False, "ms": ms, "n_unstable": n_unstable}

    x_sol = np.clip(res.x[:d], l_prev_init, u_prev_init).astype(np.float32)
    dev = next(model.parameters()).device
    with torch.no_grad():
        pt_obj = float(model(torch.tensor(x_sol, device=dev).unsqueeze(0)).item())
    return {
        "success": True,
        "optimal": bool(res.status == 0),
        "x": x_sol,
        "milp_obj": float(-res.fun + b_out),
        "pytorch_obj": pt_obj,
        "consistency_err": abs(float(-res.fun + b_out) - pt_obj),
        "n_unstable": n_unstable,
        "n_relus": n_relus,
        "ms": ms,
    }


# ==============================================================================
# 3. Benchmark Functions
# ==============================================================================

def make_hartmann_6d(device):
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
    return lambda X: (alpha[None, :] * torch.exp(-(A[None, :, :] * (X[:, None, :] - P[None, :, :]) ** 2).sum(dim=-1))).sum(dim=-1)


def make_heat_sources_8d(device):
    g1d = torch.linspace(0.1, 0.9, 10, device=device)
    gx, gy = torch.meshgrid(g1d, g1d, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (100, 2), matching Suite A/B
    true_src = torch.tensor([[0.22, 0.28], [0.78, 0.25], [0.30, 0.76], [0.74, 0.72]], device=device)
    ell2 = 2.0 * (0.22 ** 2)
    with torch.no_grad():
        target = torch.exp(-((grid[:, None, :] - true_src[None, :, :]) ** 2).sum(dim=-1) / ell2).sum(dim=-1)

    def f(X):
        src = X.reshape(-1, 4, 2)
        diff = grid[None, :, None, :] - src[:, None, :, :]
        field = torch.exp(-(diff ** 2).sum(dim=-1) / ell2).sum(dim=-1)
        mse = ((field - target[None, :]) ** 2).mean(dim=-1)
        return torch.exp(-2.5 * mse)
    return f


def make_robot_arm_10d(device):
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


def make_antenna_array_12d(device):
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
        return main - 3.0 * af_sl_sq.max(dim=-1).values - 12.0 * af_nl_sq.mean(dim=-1) - 1.5 * (X.mean(dim=-1) - 0.55) ** 2
    return f


# --- Control A: True Boundary-Optimum Benchmarks ---

def make_boundary_tilt_8d(device):
    """
    8D engineering control where 4 variables hit active box constraints with
    nonzero outward gradient (true x* = [0, 1, 0, 1, 0.55, 0.45, 0.60, 0.40],
    target slightly outside the box on the first 4 coordinates).
    Exact global maximum on [0, 1]^8 is f(x*) = 1.0000 (achieved at 4 walls).
    """
    tgt = torch.tensor([-0.15, 1.15, -0.15, 1.15, 0.55, 0.45, 0.60, 0.40], device=device)
    x_star = torch.clamp(tgt, 0.0, 1.0)
    base_d2 = ((x_star - tgt) ** 2).sum().item()

    def f(X):
        d2 = ((X - tgt[None, :]) ** 2).sum(dim=-1)
        # Normalized so exact max at x_star on [0,1]^8 equals 1.0
        return torch.exp(-(d2 - base_d2) / 0.65)
    return f, x_star


def make_antenna_saturated_12d(device):
    """
    12-element phased array WITH active amplifier saturation at x_j = 1.0:
    Maximizes broadside SNR + directivity minus sidelobes & interferer nulls
    without any artificial interior power penalty. The true optimum actively
    saturates central elements at the upper box bound x_j = 1.0 while tapering
    outer elements smoothly into the interior (~4-6 active walls).
    """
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
        # Linear radiated power reward drives central elements onto active upper bound 1.0
        return main + 0.25 * X.mean(dim=-1) - 3.0 * af_sl_sq.max(dim=-1).values - 12.0 * af_nl_sq.mean(dim=-1)
    return f


# ==============================================================================
# CONTROL A: True Boundary-Optimum Control (Interior-Bias Confound)
# ==============================================================================

def run_control_a(device: torch.device, seeds: List[int]) -> Dict:
    print("\n" + "=" * 96)
    print(f"CONTROL A: TRUE BOUNDARY-OPTIMUM BENCHMARKS (Interior-Bias Confound Check) | Seeds: {len(seeds)}")
    print("=" * 96)

    f_bt, _ = make_boundary_tilt_8d(device)
    f_as = make_antenna_saturated_12d(device)
    methods = [
        "AMIO (p=1)", "AMIO-Diag", "AMIO-Robust", "CE (top-10%)",
        "CBO (aniso)", "Sm-Adam (Refl)", "Adam (64-st)",
    ]
    out: Dict = {}

    for name, d, f_true, n_tr in [
        ("BoundaryTilt-8D (4 active walls)", 8, f_bt, 4000),
        ("AntennaSat-12D (active amp saturation)", 12, f_as, 10000),
    ]:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
        X_all = sobol.draw(n_tr + 3000).to(device)
        X_tr, X_val = X_all[:n_tr], X_all[n_tr:]
        with torch.no_grad():
            yc = f_true(X_tr)
            yv = f_true(X_val)
            y_tr = yc + 0.025 * max(yc.std().item(), 1e-6) * torch.randn_like(yc)
        surr = train_mlp(X_tr, y_tr, d, width=128, depth=3, act_name="relu", epochs=300)
        with torch.no_grad():
            pv = surr(X_val).cpu().numpy()
            yv_np = yv.cpu().numpy()
            r2 = float(1.0 - np.sum((pv - yv_np) ** 2) / np.sum((yv_np - np.mean(yv_np)) ** 2))

        for mode_lbl, f_opt in [("Exact Ground Truth", f_true), (f"Float32 Surrogate (R2={r2:.3f})", surr)]:
            tk = f"{name} [{mode_lbl}]"
            rec = {m: {"true": [], "surr": [], "bnd": []} for m in methods}
            for sd in seeds:
                xa, _, _ = amio_optimize(f_opt, low, high, p=1.0, r_min=0.0, diagonal=False, seed=sd)
                xd, _, _ = amio_optimize(f_opt, low, high, p=1.0, r_min=0.0, diagonal=True, seed=sd)
                xr, _, _ = amio_optimize(f_opt, low, high, p=1.0, r_min=0.20, diagonal=False, seed=sd)
                xce, _, _ = cross_entropy_optimize(f_opt, low, high, seed=sd)
                xcbo, _, _ = cbo_optimize(f_opt, low, high, seed=sd)
                xsa, _ = smoothed_adam(f_opt, low, high, r_min=0.20, pert_mode="reflect", seed=sd)
                xad, _ = multistart_adam(f_opt, low, high, seed=sd)
                for mn, xs in [
                    ("AMIO (p=1)", xa), ("AMIO-Diag", xd), ("AMIO-Robust", xr),
                    ("CE (top-10%)", xce), ("CBO (aniso)", xcbo), ("Sm-Adam (Refl)", xsa), ("Adam (64-st)", xad),
                ]:
                    with torch.no_grad():
                        rec[mn]["true"].append(float(f_true(xs.unsqueeze(0)).item()))
                        rec[mn]["surr"].append(float(f_opt(xs.unsqueeze(0)).item()))
                        rec[mn]["bnd"].append(int(((xs < 0.01) | (xs > 0.99)).sum().item()))

            print(f"\n--- {tk} ---")
            print(f"{'Method':<16} | {'f_true (mean +/- std)':>22} | {'f_opt':>8} | {'Bnd':>5}")
            print("-" * 60)
            for mn in methods:
                md = rec[mn]
                print(
                    f"{mn:<16} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                    f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f}"
                )
            out[tk] = rec
    return out


# ==============================================================================
# CONTROL B: (B1) Matched-Budget Suite A & (B2) In-Bounds Smoothed-Adam / ZO-ES
# ==============================================================================

def run_control_b(device: torch.device, seeds: List[int], b_cmaes: str = "both", b_impl: str = "both") -> Dict:
    """b_cmaes: "fixed" (6 fixed starts, early stopping), "ipop" (IPOP-CMA-ES, full budget), or "both".
    b_impl: which AMIO/CE implementation runs at the matched budget:
      "controls" - this script's copies (out-of-bounds draws mirror-reflected),
      "suite-a"  - the exact Table 2 code from jgo_phase1_experiments.py (out-of-bounds
                   draws rejected; 6 branches for the split variant, as in Table 2),
      "both"     - both, side by side.
    """
    print("\n" + "=" * 96)
    print(f"CONTROL B1: MATCHED-BUDGET SUITE A (~61k evals vs CMA-ES 60k) | Seeds: {len(seeds)}")
    print("=" * 96)

    # Suite A benchmarks matching original paper definitions
    def f_bifunnel(X):
        c1 = torch.full((6,), 0.32, device=device)
        c2 = torch.full((6,), 0.74, device=device)
        return torch.maximum(
            0.75 * torch.exp(-((X - c1) ** 2).mean(dim=-1) / (2 * 0.18 ** 2)),
            1.00 * torch.exp(-((X - c2) ** 2).mean(dim=-1) / (2 * 0.105 ** 2)),
        )

    def f_twinpeaks(X):
        c1 = torch.full((8,), 0.28, device=device)
        c2 = torch.full((8,), 0.72, device=device)
        return torch.maximum(
            torch.exp(-((X - c1) ** 2).mean(dim=-1) / (2.0 * 0.14 ** 2)),
            torch.exp(-((X - c2) ** 2).mean(dim=-1) / (2.0 * 0.14 ** 2)),
        )

    def f_rastrigin(X):
        sh = torch.tensor([1.1, -0.9, 1.3, -1.2, 0.7, -1.4, 0.8, -0.6], device=device)
        Z = X - sh
        return -(80.0 + (Z ** 2 - 10.0 * torch.cos(2 * np.pi * Z)).sum(dim=-1))

    def f_ackley(X):
        sh = torch.tensor([1.2, -1.1, 0.9, -1.4, 0.8, -0.7, 1.3, -1.0, 0.6, -1.2], device=device)
        Z = X - sh
        return -(-20.0 * torch.exp(-0.2 * torch.sqrt((Z ** 2).mean(dim=-1) + 1e-12))
                 - torch.exp(torch.cos(2 * np.pi * Z).mean(dim=-1)) + 20.0 + np.e)

    def f_rosenbrock(X):
        sh = torch.tensor([0.3, -0.4, 0.2, -0.35, 0.15], device=device)
        Z = X - sh
        return -torch.sum(100.0 * (Z[:, 1:] - Z[:, :-1] ** 2) ** 2 + (1.0 - Z[:, :-1]) ** 2, dim=-1)

    suite_a_specs = [
        ("BiFunnel-6D",   6, f_bifunnel,  torch.zeros(6, device=device),  torch.ones(6, device=device), 0.90),
        ("TwinPeaks-8D",  8, f_twinpeaks, torch.zeros(8, device=device),  torch.ones(8, device=device), 0.95),
        ("Heat24-8D",     8, make_heat_sources_8d(device), torch.zeros(8, device=device), torch.ones(8, device=device), 0.97),
        ("Rastrigin-8D",  8, f_rastrigin, torch.full((8,), -5.12, device=device), torch.full((8,), 5.12, device=device), -0.50),
        ("Ackley-10D",   10, f_ackley,    torch.full((10,), -5.0, device=device), torch.full((10,), 5.0, device=device), -0.50),
        ("Rosenbrock-5D", 5, f_rosenbrock,torch.full((5,), -2.0, device=device),  torch.full((5,), 2.0, device=device), -0.10),
    ]

    b1_methods = []
    if b_impl in ("controls", "both"):
        b1_methods += ["AMIO (p=1, 61k)", "AMIO (p=1,Split,61k)", "CE (61k)"]
    if b_impl in ("suite-a", "both"):
        b1_methods += ["AMIO (p=1, 61k) [Table 2 code, reject]", "AMIO (p=1,Split,61k) [Table 2 code, reject]",
                       "CE (61k) [Table 2 code, reject]"]
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import jgo_phase1_experiments as p1  # Table 2 implementations (rejection sampling)
    b1_methods.append("CBO (61k)")
    if b_cmaes in ("fixed", "both"):
        b1_methods.append("CMA-ES (60k)")
    if b_cmaes in ("ipop", "both"):
        b1_methods.append("IPOP-CMA-ES (60k)")
    b1_out: Dict = {}

    for bname, d, fn, lo, hi, thr in suite_a_specs:
        rec = {m: {"true": [], "evals": [], "ms": []} for m in b1_methods}
        if "IPOP-CMA-ES (60k)" in rec:
            rec["IPOP-CMA-ES (60k)"]["runs"] = []
        for sd in seeds:
            # 30 total batches (iter 0 + 29 iters) * 2048 = 61,440 evals (matched to 60k CMA-ES)
            if b_impl in ("controls", "both"):
                x1, ms1, ev1 = amio_optimize(fn, lo, hi, p=1.0, n_iters=29, n_samples=2048, max_branches=1, seed=sd)
                x2, ms2, ev2 = amio_optimize(fn, lo, hi, p=1.0, n_iters=29, n_samples=2048, max_branches=4, seed=sd)
                x3, ms3, ev3 = cross_entropy_optimize(fn, lo, hi, n_iters=29, n_samples=2048, seed=sd)
            x4, ms4, ev4 = cbo_optimize(fn, lo, hi, n_iters=29, n_particles=2048, seed=sd)
            runs = [("CBO (61k)", x4, ms4, ev4)]
            if "AMIO (p=1, 61k)" in rec:
                runs += [("AMIO (p=1, 61k)", x1, ms1, ev1), ("AMIO (p=1,Split,61k)", x2, ms2, ev2),
                         ("CE (61k)", x3, ms3, ev3)]
            if "AMIO (p=1, 61k) [Table 2 code, reject]" in rec:
                counter = {"n": 0}
                def fn_counted(X, _fn=fn, _c=counter):
                    _c["n"] += X.shape[0]
                    return _fn(X)
                for label, kw in [("AMIO (p=1, 61k) [Table 2 code, reject]", {"max_branches": 1}),
                                  ("AMIO (p=1,Split,61k) [Table 2 code, reject]", {"max_branches": 6})]:
                    counter["n"] = 0
                    r = p1.amio_optimize(fn_counted, lo, hi, p=1.0, n_iters=29, n_samples=2048, seed=sd, **kw)
                    runs.append((label, r["x"], r["ms"], counter["n"]))
                counter["n"] = 0
                x_ce, ms_ce = p1.cross_entropy_optimize(fn_counted, lo, hi, n_iters=29, n_samples=2048, seed=sd)
                runs.append(("CE (61k) [Table 2 code, reject]", x_ce, ms_ce, counter["n"]))
            if "CMA-ES (60k)" in rec:
                x5, ms5, ev5 = multistart_cmaes(fn, lo, hi, n_restarts=6, max_evals_total=60_000, seed=sd)
                runs.append(("CMA-ES (60k)", x5, ms5, ev5))
            if "IPOP-CMA-ES (60k)" in rec:
                x6, ms6, ev6, nr6 = ipop_cmaes(fn, lo, hi, max_evals_total=60_000, seed=sd)
                runs.append(("IPOP-CMA-ES (60k)", x6, ms6, ev6))
                rec["IPOP-CMA-ES (60k)"]["runs"].append(int(nr6))
            for mn, xs, ms, ev in runs:
                if xs is None:
                    continue
                with torch.no_grad():
                    rec[mn]["true"].append(float(fn(xs.unsqueeze(0)).item()))
                rec[mn]["evals"].append(int(ev))
                rec[mn]["ms"].append(float(ms))

        print(f"\n--- {bname} (Matched ~60k Evals | succ >= {thr}) ---")
        for mn in b1_methods:
            md = rec[mn]
            if not md["true"]:
                continue
            sr = sum(v >= thr for v in md["true"])
            print(
                f"  {mn:<44} | {np.mean(md['true']):9.4f} +/- {np.std(md['true']):7.4f} "
                f"({sr:2d}/{len(seeds)}) | evals={np.mean(md['evals']):7.0f} | {np.mean(md['ms']):7.1f} ms"
            )
        b1_out[bname] = rec

    # --- Control B2: In-Bounds Reflected / Clamped Smoothed-Adam & ZO-ES ---
    print("\n" + "=" * 96)
    print(f"CONTROL B2: IN-BOUNDS REFLECTED/CLAMPED SMOOTHED-ADAM & ZO-ES | Seeds: {len(seeds)}")
    print("=" * 96)

    b2_methods = [
        "AMIO-Robust", "AMIO (p=1)", "CBO (aniso)",
        "Sm-Adam (Unclamp)", "Sm-Adam (Reflect)", "Sm-Adam (Clamp)",
        "ZO-ES (Unclamp)", "ZO-ES (Reflect)", "Adam (64-st)",
    ]
    b2_out: Dict = {}

    for bname, d, f_true, n_tr, act in [
        ("RobotArm-10D [ReLU F32]", 10, make_robot_arm_10d(device), 8000, "relu"),
        ("RobotArm-10D [Tanh F32]", 10, make_robot_arm_10d(device), 8000, "tanh"),
        ("AntennaArray-12D [ReLU F32]", 12, make_antenna_array_12d(device), 10000, "relu"),
    ]:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
        X_tr = sobol.draw(n_tr).to(device)
        with torch.no_grad():
            yc = f_true(X_tr)
            y_tr = yc + 0.025 * max(yc.std().item(), 1e-6) * torch.randn_like(yc)
        model = train_mlp(X_tr, y_tr, d, width=128, depth=3, act_name=act, epochs=320)

        rec = {m: {"true": [], "surr": [], "bnd": []} for m in b2_methods}
        for sd in seeds:
            runs = [
                ("AMIO-Robust", amio_optimize(model, low, high, r_min=0.20, seed=sd)[0]),
                ("AMIO (p=1)", amio_optimize(model, low, high, r_min=0.0, seed=sd)[0]),
                ("CBO (aniso)", cbo_optimize(model, low, high, seed=sd)[0]),
                ("Sm-Adam (Unclamp)", smoothed_adam(model, low, high, r_min=0.20, pert_mode="unclamped", seed=sd)[0]),
                ("Sm-Adam (Reflect)", smoothed_adam(model, low, high, r_min=0.20, pert_mode="reflect", seed=sd)[0]),
                ("Sm-Adam (Clamp)", smoothed_adam(model, low, high, r_min=0.20, pert_mode="clamp", seed=sd)[0]),
                ("ZO-ES (Unclamp)", zeroth_order_es(model, low, high, r_min=0.20, pert_mode="unclamped", seed=sd)[0]),
                ("ZO-ES (Reflect)", zeroth_order_es(model, low, high, r_min=0.20, pert_mode="reflect", seed=sd)[0]),
                ("Adam (64-st)", multistart_adam(model, low, high, seed=sd)[0]),
            ]
            with torch.no_grad():
                for mn, xs in runs:
                    rec[mn]["true"].append(float(f_true(xs.unsqueeze(0)).item()))
                    rec[mn]["surr"].append(float(model(xs.unsqueeze(0)).item()))
                    rec[mn]["bnd"].append(int(((xs < 0.01) | (xs > 0.99)).sum().item()))

        print(f"\n--- {bname} ---")
        print(f"{'Method':<19} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5}")
        print("-" * 63)
        for mn in b2_methods:
            md = rec[mn]
            print(
                f"{mn:<19} | {np.mean(md['true']):10.4f} +/- {np.std(md['true']):7.4f} | "
                f"{np.mean(md['surr']):8.4f} | {np.mean(md['bnd']):5.1f}"
            )
        b2_out[bname] = rec

    return {"matched_budget_suite_a": b1_out, "inbounds_smoothing": b2_out}


# ==============================================================================
# CONTROL C: (C1) Trust-Region MILP (HiGHS) & (C2) Offline CbAS / TR Controls
# ==============================================================================

def run_control_c(device: torch.device, seeds: List[int], milp_timeout: float = 45.0) -> Dict:
    print("\n" + "=" * 96)
    print(f"CONTROL C1: TRUST-REGION EXACT BIG-M MILP (HiGHS) vs GPU SOLVERS | Seeds: {len(seeds)}")
    print("=" * 96)

    c1_out: Dict = {}
    for tname, d, f_true, n_tr in [
        ("Hartmann-6D [2x32 ReLU]", 6, make_hartmann_6d(device), 2500),
        ("RobotArm-10D [2x32 ReLU]", 10, make_robot_arm_10d(device), 8000),
        ("AntennaArray-12D [2x32 ReLU]", 12, make_antenna_array_12d(device), 10000),
    ]:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
        X_tr = sobol.draw(n_tr).to(device)
        with torch.no_grad():
            yc = f_true(X_tr)
            y_tr = yc + 0.025 * max(yc.std().item(), 1e-6) * torch.randn_like(yc)
        model = train_mlp(X_tr, y_tr, d, width=32, depth=2, act_name="relu", epochs=320, weight_decay=1e-4, seed=100)

        X_tr_np = X_tr.cpu().numpy()
        with torch.no_grad():
            best_obs_idx = int(torch.argmax(y_tr).item())
            x_best_obs = X_tr_np[best_obs_idx]
            y_best_obs_true = float(f_true(X_tr[best_obs_idx].unsqueeze(0)).item())

        # Three MILP formulations: Unconstrained Box, Data [Q05, Q95] Box, and L-inf Trust Region (delta=0.25)
        milp_configs = [
            ("MILP (Box [0,1])",   np.zeros(d), np.ones(d)),
            ("MILP (Data Q05-95)", np.quantile(X_tr_np, 0.05, axis=0), np.quantile(X_tr_np, 0.95, axis=0)),
            ("MILP (TR r=0.25)",   np.clip(x_best_obs - 0.25, 0.0, 1.0), np.clip(x_best_obs + 0.25, 0.0, 1.0)),
        ]
        milp_recs = {}
        print(f"\n--- {tname} (Best observed training pt f_true={y_best_obs_true:.4f}) ---")
        print(f"{'Method':<20} | {'f_true (mean +/- std)':>22} | {'f_surr':>8} | {'Bnd':>5} | {'ms':>8}")
        print("-" * 74)
        for mlbl, lb_m, ub_m in milp_configs:
            mr = solve_relu_milp_box(model, d, lb_x=lb_m, ub_x=ub_m, time_limit=milp_timeout)
            if mr["success"]:
                xt = torch.tensor(mr["x"], device=device)
                with torch.no_grad():
                    yt = float(f_true(xt.unsqueeze(0)).item())
                    ys = float(model(xt.unsqueeze(0)).item())
                    bnd = int(((xt < 0.01) | (xt > 0.99)).sum().item())
                tag = "*" if mr["optimal"] else " (TL)"
                print(f"{mlbl+tag:<20} | {yt:10.4f} +/-  0.0000 | {ys:8.4f} | {bnd:5.1f} | {mr['ms']:8.1f}")
                milp_recs[mlbl] = {"f_true": yt, "f_surr": ys, "bnd": bnd, "ms": mr["ms"], "optimal": mr["optimal"]}

        gpu_recs = {}
        for mn, fn_run in [
            ("AMIO (p=1)", lambda s: amio_optimize(model, low, high, r_min=0.0, seed=s)[:2]),
            ("AMIO-Robust", lambda s: amio_optimize(model, low, high, r_min=0.20, seed=s)[:2]),
            ("CBO (aniso)", lambda s: cbo_optimize(model, low, high, seed=s)[:2]),
        ]:
            ts, ss, bs, mss = [], [], [], []
            for sd in seeds:
                xs, ms = fn_run(sd)
                with torch.no_grad():
                    ts.append(float(f_true(xs.unsqueeze(0)).item()))
                    ss.append(float(model(xs.unsqueeze(0)).item()))
                    bs.append(int(((xs < 0.01) | (xs > 0.99)).sum().item()))
                mss.append(float(ms))
            print(f"{mn:<20} | {np.mean(ts):10.4f} +/- {np.std(ts):7.4f} | {np.mean(ss):8.4f} | {np.mean(bs):5.1f} | {np.mean(mss):8.1f}")
            gpu_recs[mn] = {"true": ts, "surr": ss, "bnd": bs, "ms": mss}
        c1_out[tname] = {"best_obs_true": y_best_obs_true, "milp": milp_recs, "gpu": gpu_recs}

    # --- Control C2: Offline MBO with CbAS-CE, No-Inflation AMIO, and Trust-Region Adam ---
    print("\n" + "=" * 96)
    print(f"CONTROL C2: OFFLINE MBO WITH CbAS-CE, NO-INFLATION AMIO & TR-ADAM | Seeds: {len(seeds)}")
    print("=" * 96)

    def build_clustered(f_t, d, n_keep):
        gen = torch.Generator(device=device).manual_seed(19)
        n_raw = int(n_keep / 0.85) + 500
        centers = torch.tensor(np.random.default_rng(19).uniform(0.24, 0.76, size=(3, d)), dtype=torch.float32, device=device)
        c_ids = torch.randint(0, 3, (n_raw,), generator=gen, device=device)
        X_raw = torch.clamp(centers[c_ids] + 0.14 * torch.randn((n_raw, d), generator=gen, device=device), 0.02, 0.98)
        with torch.no_grad():
            yc = f_t(X_raw)
            keep = yc <= torch.quantile(yc, 0.85).item()
            X_tr = X_raw[keep][:n_keep]
            y_c = yc[keep][:n_keep]
            y_tr = y_c + 0.025 * max(y_c.std().item(), 1e-6) * torch.randn_like(y_c)
            best_obs = float(y_c.max().item())
        return X_tr, y_tr, best_obs

    c2_tasks = []
    f_r10 = make_robot_arm_10d(device)
    Xr, yr, br = build_clustered(f_r10, 10, 6000)
    c2_tasks.append(("RobotArm-10D (Clustered)", 10, f_r10, Xr, yr, br, 128, 3))

    f_a12 = make_antenna_array_12d(device)
    Xa, ya, ba = build_clustered(f_a12, 12, 8000)
    c2_tasks.append(("AntennaArray-12D (Clustered)", 12, f_a12, Xa, ya, ba, 128, 3))

    if HAS_SKLEARN:
        diab = load_diabetes()
        X_np, y_np = diab.data, -diab.target  # Maximize NEGATIVE disease progression (healthier outcome)
        q01, q99 = np.percentile(X_np, 1.0, axis=0), np.percentile(X_np, 99.0, axis=0)
        X_01 = np.clip((X_np - q01) / np.maximum(q99 - q01, 1e-8), 0.0, 1.0).astype(np.float32)
        y_01 = ((y_np - y_np.min()) / max(float(y_np.max() - y_np.min()), 1e-8)).astype(np.float32)
        oracle = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, random_state=7, n_jobs=-1).fit(X_01, y_01)
        mask = y_01 <= float(np.quantile(y_01, 0.75))
        Xd = torch.tensor(X_01[mask], device=device)
        yd = torch.tensor(y_01[mask], device=device)
        bd = float(oracle.predict(X_01[mask]).max())
        f_diab = lambda Xt: torch.tensor(oracle.predict(np.clip(Xt.detach().cpu().numpy(), 0.0, 1.0)).astype(np.float32), device=Xt.device)
        c2_tasks.append(("Diabetes-10D (Efron LARS, -y)", 10, f_diab, Xd, yd, bd, 64, 2))

    c2_methods = [
        "1MLP + CbAS-CE", "1MLP + CE (Data)", "1MLP + AMIO-NoInfl",
        "1MLP + CBO (Data)", "1MLP + TR-Adam(0.15)", "1MLP + Adam (Data)",
    ]
    c2_out: Dict = {}
    for tname, d, f_true, X_tr, y_tr, b_obs, w, dep in c2_tasks:
        low, high = torch.zeros(d, device=device), torch.ones(d, device=device)
        model = train_mlp(X_tr, y_tr, d, width=w, depth=dep, act_name="relu", epochs=280, weight_decay=1e-4, seed=100)
        rec = {m: {"true": [], "bnd": [], "ms": []} for m in c2_methods}

        for sd in seeds:
            x_cbas, ms_cb = cbas_ce_optimize(model, low, high, init_data=X_tr, seed=sd)
            x_ce, ms_ce, _ = cross_entropy_optimize(model, low, high, init_data=X_tr, seed=sd)
            # Single-branch AMIO with inflation=1.0 (no off-manifold expansion!)
            x_ani, ms_ani, _ = amio_optimize(
                model, low, high, p=1.0, max_branches=1, inflation=1.0, shrinkage=0.10, init_data=X_tr, seed=sd
            )
            x_cbo, ms_cbo, _ = cbo_optimize(model, low, high, init_data=X_tr, seed=sd)
            x_trad, ms_tr = multistart_adam(model, low, high, init_data=X_tr, tr_radius=0.15, seed=sd)
            x_ad, ms_ad = multistart_adam(model, low, high, init_data=X_tr, tr_radius=0.0, seed=sd)

            for mn, xs, ms in [
                ("1MLP + CbAS-CE", x_cbas, ms_cb),
                ("1MLP + CE (Data)", x_ce, ms_ce),
                ("1MLP + AMIO-NoInfl", x_ani, ms_ani),
                ("1MLP + CBO (Data)", x_cbo, ms_cbo),
                ("1MLP + TR-Adam(0.15)", x_trad, ms_tr),
                ("1MLP + Adam (Data)", x_ad, ms_ad),
            ]:
                with torch.no_grad():
                    rec[mn]["true"].append(float(f_true(xs.unsqueeze(0)).item()))
                    rec[mn]["bnd"].append(int(((xs < 0.01) | (xs > 0.99)).sum().item()))
                rec[mn]["ms"].append(float(ms))

        print(f"\n--- {tname} (Best_obs={b_obs:.4f}) ---")
        print(f"{'Method':<22} | {'f_true (mean +/- std)':>22} | {'Gain':>8} | {'Bnd':>5} | {'ms':>6}")
        print("-" * 73)
        for mn in c2_methods:
            md = rec[mn]
            mt = float(np.mean(md["true"]))
            print(f"{mn:<22} | {mt:10.4f} +/- {np.std(md['true']):7.4f} | {mt - b_obs:+8.4f} | {np.mean(md['bnd']):5.1f} | {np.mean(md['ms']):6.1f}")
        c2_out[tname] = {"best_obs": b_obs, "methods": rec}

    return {"tr_milp": c1_out, "offline_controls": c2_out}


# ==============================================================================
# CONTROL D: Pearson r vs. Spearman rho on Static 4-bit PTQ Surrogates
# ==============================================================================

def run_control_d(device: torch.device) -> Dict:
    print("\n" + "=" * 96)
    print("CONTROL D: 4-BIT PTQ AFFINE DRIFT (PEARSON r) vs. NONLINEAR RANK WARPING (SPEARMAN rho)")
    print("=" * 96)

    specs = [
        ("Hartmann-6D",      6, make_hartmann_6d(device),      2500),
        ("HeatSources-8D",   8, make_heat_sources_8d(device),  6000),
        ("RobotArm-10D",    10, make_robot_arm_10d(device),    8000),
        ("AntennaArray-12D",12, make_antenna_array_12d(device),10000),
    ]
    print(f"{'Benchmark':<18} | {'F32 R2':>7} | {'4b R2':>7} | {'4b AffR2':>8} | {'4b Pear r':>9} | {'4b Spear':>8}")
    print("-" * 74)
    out: Dict = {}

    for bname, d, f_true, n_tr in specs:
        sobol = torch.quasirandom.SobolEngine(dimension=d, scramble=True, seed=7)
        X_all = sobol.draw(n_tr + 4000).to(device)
        X_tr, X_val = X_all[:n_tr], X_all[n_tr:]
        with torch.no_grad():
            yc = f_true(X_tr)
            yv = f_true(X_val)
            y_tr = yc + 0.025 * max(yc.std().item(), 1e-6) * torch.randn_like(yc)

        model = train_mlp(X_tr, y_tr, d, width=128, depth=3, act_name="relu", epochs=450, batch_size=n_tr, seed=7)
        q_model = QuantizedMLP(model, bits=4, calib_x=X_tr[:2048]).to(device).eval()

        with torch.no_grad():
            yv_np = yv.cpu().numpy()
            pf = model(X_val).cpu().numpy()
            pq = q_model(X_val).cpu().numpy()

        def r2(yt, yp):
            return float(1.0 - np.sum((yp - yt) ** 2) / np.sum((yt - np.mean(yt)) ** 2))

        r_f32 = float(pearsonr(yv_np, pf).statistic)
        rho_f32 = float(spearmanr(yv_np, pf).statistic)
        r_q4 = float(pearsonr(yv_np, pq).statistic)
        rho_q4 = float(spearmanr(yv_np, pq).statistic)
        # Best positive-affine fit R^2 = (max(r, 0))^2
        aff_r2_q4 = float(max(r_q4, 0.0) ** 2)

        rec = {
            "f32_r2": r2(yv_np, pf), "f32_pearson": r_f32, "f32_spearman": rho_f32,
            "q4_r2": r2(yv_np, pq), "q4_affine_r2": aff_r2_q4,
            "q4_pearson": r_q4, "q4_spearman": rho_q4,
        }
        print(
            f"{bname:<18} | {rec['f32_r2']:7.3f} | {rec['q4_r2']:7.3f} | "
            f"{rec['q4_affine_r2']:8.3f} | {rec['q4_pearson']:9.3f} | {rec['q4_spearman']:8.3f}"
        )
        out[bname] = rec
    return out


# ==============================================================================
# CONTROL E: Demšar (2006) Task-Level Friedman Statistics on Saved JSON Files
# ==============================================================================

def demsar_friedman_table(task_means: np.ndarray, methods: List[str], label: str) -> Dict:
    """
    Exact Demšar (2006) procedure:
      - task_means: shape (N_tasks, k_methods), where each entry is the per-task
        mean over seeds (eliminating seed pseudoreplication).
      - Computes average ranks, Friedman chi^2, Iman-Davenport F_F, and Nemenyi CD (alpha=0.05).
    """
    n_tasks, k = task_means.shape
    ranks_mat = np.array([rankdata([-v for v in row]) for row in task_means])
    avg_ranks = ranks_mat.mean(axis=0)
    chi2, p_chi2 = friedmanchisquare(*[ranks_mat[:, i] for i in range(k)])

    # Iman-Davenport F_F statistic (recommended by Demšar 2006 for small N_tasks)
    denom = max(n_tasks * (k - 1) - chi2, 1e-12)
    f_stat = ((n_tasks - 1) * chi2) / denom
    df1, df2 = k - 1, (k - 1) * (n_tasks - 1)
    p_iman = float(1.0 - f_dist.cdf(f_stat, df1, df2))

    # Critical values q_{0.05} for two-tailed Nemenyi test (Demšar 2006 Table 5)
    q05_table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219}
    q_val = q05_table.get(k, 3.22)
    cd = float(q_val * np.sqrt(k * (k + 1) / (6.0 * n_tasks)))

    ranked = sorted(zip(methods, avg_ranks), key=lambda kv: kv[1])
    rk_str = " | ".join(f"{m}: {r:.2f}" for m, r in ranked)
    print(f"  [{label:<28}] N_tasks={n_tasks:2d}, k={k:2d} | chi2={chi2:5.2f} (p={p_chi2:.2e}) | Iman F={f_stat:5.2f} (p={p_iman:.2e}) | CD={cd:.2f}")
    print(f"      {rk_str}")
    return {
        "n_tasks": n_tasks, "k": k, "chi2": float(chi2), "p_chi2": float(p_chi2),
        "iman_f": float(f_stat), "p_iman": p_iman, "nemenyi_cd_05": cd,
        "avg_ranks": {m: float(r) for m, r in zip(methods, avg_ranks)},
    }


def run_control_e_demsar(search_dirs: List[str]) -> Dict:
    print("\n" + "=" * 96)
    print("CONTROL E: DEMŠAR (2006) TASK-LEVEL FRIEDMAN & IMAN-DAVENPORT TESTS (No Seed Pseudoreplication)")
    print("=" * 96)

    def load_json(fname: str) -> Optional[Dict]:
        for sd in search_dirs:
            p = os.path.join(sd, fname)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as fh:
                    return json.load(fh)
        return None

    out: Dict = {}

    # 1. Suite B (8 tasks: 4 Float32 + 4 4-bit)
    rj = load_json("results_jgo.json")
    if rj and "suite_b" in rj:
        sb = rj["suite_b"]["tasks"]
        methods = ["AMIO (p=1)", "AMIO-Robust", "CE (top-10%)", "CBO (aniso)", "CMA-ES (6-st)", "Adam (64-st)", "Sobol"]
        mat_all = np.array([[np.mean(sb[tk]["methods"][m]["true"]) for m in methods] for tk in sb])
        mat_f32 = np.array([[np.mean(sb[tk]["methods"][m]["true"]) for m in methods] for tk in sb if "Float32" in tk])
        mat_q4 = np.array([[np.mean(sb[tk]["methods"][m]["true"]) for m in methods] for tk in sb if "4bit" in tk])
        out["SuiteB_All8"] = demsar_friedman_table(mat_all, methods, "Suite B All (8 tasks)")
        out["SuiteB_F32"] = demsar_friedman_table(mat_f32, methods, "Suite B Float32 (4 tasks)")
        out["SuiteB_4bit"] = demsar_friedman_table(mat_q4, methods, "Suite B 4-bit (4 tasks)")

    # 2. Test 1 (18 tasks: ReLU + GELU + Verified Clean Tanh)
    t1 = load_json("test1_smoothing_activations.json")
    t1_tanh = load_json("test1_tanh_verified.json")
    if t1 and t1_tanh:
        methods = t1["methods"]
        merged = {k: v for k, v in t1["tasks"].items() if v.get("activation") != "tanh"}
        merged.update(t1_tanh["tanh_tasks"])
        mat_18 = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged])
        mat_f32 = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged if merged[tk]["regime"] == "Float32"])
        mat_q4 = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged if merged[tk]["regime"] == "4bit"])
        mat_relu = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged if merged[tk]["activation"] == "relu"])
        mat_gelu = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged if merged[tk]["activation"] == "gelu"])
        mat_tanh = np.array([[np.mean(merged[tk]["methods"][m]["true"]) for m in methods] for tk in merged if merged[tk]["activation"] == "tanh"])
        out["Test1_All18"] = demsar_friedman_table(mat_18, methods, "Test 1 All (18 tasks)")
        out["Test1_F32_9"] = demsar_friedman_table(mat_f32, methods, "Test 1 Float32 (9 tasks)")
        out["Test1_4bit_9"] = demsar_friedman_table(mat_q4, methods, "Test 1 4-bit (9 tasks)")
        out["Test1_ReLU_6"] = demsar_friedman_table(mat_relu, methods, "Test 1 ReLU (6 tasks)")
        out["Test1_GELU_6"] = demsar_friedman_table(mat_gelu, methods, "Test 1 GELU (6 tasks)")
        out["Test1_Tanh_6"] = demsar_friedman_table(mat_tanh, methods, "Test 1 Tanh (6 tasks)")

    # 3. Test 2 Part A (Depth 6 & 8: 8 tasks)
    t2 = load_json("test2_depth_and_highdim.json")
    if t2 and "part_a_depth" in t2:
        pa = t2["part_a_depth"]["tasks"]
        methods = t2["part_a_depth"]["methods"]
        mat_8 = np.array([[np.mean(pa[tk]["methods"][m]["true"]) for m in methods] for tk in pa])
        out["Test2_Depth8"] = demsar_friedman_table(mat_8, methods, "Test 2 Depth 6&8 (8 tasks)")

    # 4. Test 3 Part A (Offline MBO: 3 tasks)
    t3 = load_json("test3_offline_mbo_and_milp.json")
    if t3 and "part_a_offline_mbo" in t3:
        po = t3["part_a_offline_mbo"]["tasks"]
        methods = t3["part_a_offline_mbo"]["methods"]
        mat_3 = np.array([[np.mean(po[tk]["methods"][m]["true"]) for m in methods] for tk in po])
        out["Test3_Offline3"] = demsar_friedman_table(mat_3, methods, "Test 3 Offline MBO (3 tasks)")

    return out


# ==============================================================================
# Main Entrypoint
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Test 4: Controls A-E")
    parser.add_argument("--seeds", type=int, default=10, help="Seeds per task (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed check")
    parser.add_argument("--part", choices=["all", "A", "B", "C", "D", "E"], default="all", help="Which control to run")
    parser.add_argument("--milp-timeout", type=float, default=45.0, help="HiGHS MILP time limit (s)")
    parser.add_argument("--b-cmaes", choices=["fixed", "ipop", "both"], default="both",
                        help="Control B1 CMA-ES variant: 6 fixed starts (original), IPOP restarts using the full 60k budget, or both")
    parser.add_argument("--b-impl", choices=["controls", "suite-a", "both"], default="both",
                        help="Control B1 AMIO/CE code: this script's reflecting copies, the exact Table 2 code "
                             "(rejection sampling, from jgo_phase1_experiments.py), or both")
    parser.add_argument("--outdir", type=str, default=r"..\results", help="Output directory")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory holding saved JSONs for Control E")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 3 if args.quick else args.seeds
    seeds = [101 + 17 * i for i in range(n_seeds)]
    timeout = 20.0 if args.quick else args.milp_timeout

    print(f"Device: {device} | CMA-ES: {HAS_CMAES} | sklearn: {HAS_SKLEARN} | Seeds: {n_seeds} | Part: {args.part}")
    t0 = time.perf_counter()
    results: Dict = {"seeds": seeds}

    if args.part in ("all", "A"):
        results["control_a_boundary"] = run_control_a(device, seeds)
    if args.part in ("all", "B"):
        results["control_b_fairness"] = run_control_b(device, seeds, b_cmaes=args.b_cmaes, b_impl=args.b_impl)
    if args.part in ("all", "C"):
        results["control_c_tr_milp_cbas"] = run_control_c(device, seeds, milp_timeout=timeout)
    if args.part in ("all", "D"):
        results["control_d_pearson_spearman"] = run_control_d(device)
    if args.part in ("all", "E"):
        search_dirs = [
            d_p for d_p in [
                args.results_dir,
                args.outdir,
                "jgo_results",
                "results",
                os.path.join("amio-otnn", "results"),
                os.path.join("..", "results"),
                ".",
            ]
            if d_p
        ]
        results["control_e_demsar"] = run_control_e_demsar(search_dirs)
        if not results["control_e_demsar"]:
            print(f"  [Warning] No saved JSONs found for Control E. Searched: {search_dirs}")

    try:
        os.makedirs(args.outdir, exist_ok=True)
        out_name = "test4_control_e_demsar.json" if args.part == "E" else "test4_controls.json"
        out_path = os.path.join(args.outdir, out_name)
        run_env.record(results, None if args.part in ("all", "E") else f"control_{args.part.lower()}")
        if args.part not in ("all", "E") and os.path.exists(out_path):
            # Running one control: keep the other controls already in the log.
            with open(out_path, "r", encoding="utf-8") as fh:
                previous = json.load(fh)
            previous.update({k: v for k, v in results.items() if k not in ("seeds", "environment_by_part")})
            previous.setdefault("environment_by_part", {}).update(results.get("environment_by_part", {}))
            if previous.get("seeds") != results["seeds"]:
                previous.setdefault("seeds_by_part", {})[args.part] = results["seeds"]
            results = previous
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nDone in {(time.perf_counter() - t0):.1f}s. Saved -> {out_path}")
    except OSError as exc:
        print(f"\n[Warning] Could not save JSON output: {exc}")


if __name__ == "__main__":
    main()