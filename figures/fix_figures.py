#!/usr/bin/env python3
"""
Regenerate Figure 2 and Figure 3 from results_phase1.json with clean,
non-overlapping external legends, right-aligned reference text, a concise
y-axis label, and inward-aligned annotations.
"""

import argparse
import json
import os
import sys
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_plot_style() -> None:
    """Apply consistent serif typography and publication export defaults."""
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


def generate_fig2_p_spectrum(results: Dict, out_path: str) -> None:
    """Generate Figure 2: unified (f-h)_+^p spectrum and valley-splitting ablation."""
    if "suite_a" not in results or not results["suite_a"]:
        print("[Warning] 'suite_a' data not found in JSON; skipping Figure 2.")
        return

    configure_plot_style()
    sa = results["suite_a"]["benchmarks"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))

    # --- Panel A: Unified (f-h)_+^p spectrum ---
    ax = axes[0]
    p_labels = ["AMIO (p=0)", "AMIO (p=0.5)", "AMIO (p=1)", "AMIO (p=2)"]
    p_x = [0.0, 0.5, 1.0, 2.0]

    curves = [
        ("DeceptiveBiFunnel-6D", "Deceptive Bi-Funnel (6D): narrow taller peak", "#0072B2", "-o"),
        ("ShiftedRastrigin-8D", "Shifted Rastrigin (8D): micro-rugged ripples", "#D55E00", "-s"),
        ("ShiftedAckley-10D", "Shifted Ackley (10D): global funnel + ripples", "#009E73", "-^"),
    ]
    for b_key, lbl, col, fmt in curves:
        if b_key not in sa:
            continue
        thr = sa[b_key]["succ_thr"]
        ys = [
            100.0 * sum(v >= thr for v in sa[b_key]["methods"][pm]["true"])
            / max(len(sa[b_key]["methods"][pm]["true"]), 1)
            for pm in p_labels
        ]
        ax.plot(p_x, ys, fmt, color=col, lw=2.0, markersize=6, label=lbl)

        ce_vals = sa[b_key]["methods"]["CE (top-10%)"]["true"]
        cbo_vals = sa[b_key]["methods"]["CBO (aniso)"]["true"]
        ce_sr = 100.0 * sum(v >= thr for v in ce_vals) / max(len(ce_vals), 1)
        cbo_sr = 100.0 * sum(v >= thr for v in cbo_vals) / max(len(cbo_vals), 1)
        ax.scatter([-0.55], [ce_sr], color=col, marker="D", s=46, alpha=0.88, zorder=4)
        ax.scatter([2.55], [cbo_sr], color=col, marker="P", s=58, alpha=0.88, zorder=4)

    ax.axvline(-0.28, color="gray", ls=":", lw=0.9)
    ax.axvline(2.28, color="gray", ls=":", lw=0.9)
    ax.set_xlim(-0.80, 2.80)
    ax.set_xticks([-0.55, 0.0, 0.5, 1.0, 2.0, 2.55])
    ax.set_xticklabels([
        "CE\n(top-10%)",
        "$p=0$\n(Zheng)",
        "$p=0.5$",
        "$p=1$\n(AMIO)",
        "$p=2$",
        "CBO\n($p\\to\\infty$)",
    ])
    ax.set_ylabel("Global Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.set_title(r"(a) Weighting Exponent Spectrum $(f(x)-h_t)_+^p$")
    ax.grid(axis="y", alpha=0.3)
    # Place legend cleanly below the x-axis so it never overlaps any curve
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=1,
        frameon=True,
        framealpha=0.95,
        fontsize=8.3,
    )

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

    def get_sr(m_name: str):
        return [
            100.0 * sum(v >= sa[k]["succ_thr"] for v in sa[k]["methods"][m_name]["true"])
            / max(len(sa[k]["methods"][m_name]["true"]), 1)
            for k, _ in present
        ]

    ax2.bar(x_pos - w, get_sr("AMIO (p=1)"), width=w, color="#56B4E9", edgecolor="black", lw=0.6, label="AMIO ($p=1$, NoSplit)")
    ax2.bar(x_pos, get_sr("AMIO (p=1, Split)"), width=w, color="#0072B2", edgecolor="black", lw=0.6, label="AMIO ($p=1$, Split)")
    ax2.bar(x_pos + w, get_sr("CE (top-10%)"), width=w, color="#E69F00", edgecolor="black", lw=0.6, label="CE (top-10%)")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in present])
    ax2.set_ylabel("Global Success Rate (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title("(b) Eigenvector Splitting: Macro-Modes vs. Micro-Ripples")
    ax2.grid(axis="y", alpha=0.3)
    # Place legend cleanly below the x-axis so it never overlaps any bar
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.3,
    )

    fig.subplots_adjust(wspace=0.25, bottom=0.27)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"[Updated Figure 2] -> {out_path}")


def generate_fig3_ood_frontier(results: Dict, out_path: str, task_ranks: Dict = None, best_train: float = None) -> None:
    """Generate Figure 3: Goodhart/OOD scatter and GPU runtime vs. Friedman rank."""
    if "suite_b" not in results or not results["suite_b"]:
        print("[Warning] 'suite_b' data not found in JSON; skipping Figure 3.")
        return

    configure_plot_style()
    sb = results["suite_b"]
    sb_stats = results.get("suite_b_stats", {})

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.35))

    palette = {
        "AMIO (p=1)": ("#0072B2", "o"),
        "AMIO-Robust": ("#56B4E9", "v"),
        "CE (top-10%)": ("#009E73", "s"),
        "CBO (aniso)": ("#E69F00", "^"),
        "CMA-ES (6-st)": ("#D55E00", "D"),
        "Adam (64-st)": ("#CC79A7", "X"),
        "Sobol": ("#777777", "P"),
    }

    # --- Panel A: RobotArm-10D [Float32] Goodhart / OOD Scatter ---
    ax = axes[0]
    tk = "RobotArm-10D [Float32]"
    if tk in sb["tasks"]:
        td = sb["tasks"][tk]["methods"]
        for m_name, (col, mk) in palette.items():
            if m_name not in td or not td[m_name]["true"]:
                continue
            ys, yt = td[m_name]["surr"], td[m_name]["true"]
            ood = np.mean(td[m_name]["ood"])
            bnd = np.mean(td[m_name]["bnd"])
            ax.scatter(
                ys, yt, color=col, marker=mk, s=40, alpha=0.82, edgecolor="white", lw=0.4,
                label=f"{m_name} (Bnd={bnd:.1f}, OOD={ood:.2f}x)",
            )
    ax.axhline(0.99, color="black", ls="--", lw=0.9, alpha=0.65)
    if best_train is not None:
        ax.axhline(best_train, color="#444444", ls=":", lw=1.1, alpha=0.9)
        ax.text(0.985, best_train - 0.012, f"Best training design ({best_train:.3f})",
                transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=8.0, color="#444444")
    ax.set_ylim(0.08, 1.09)
    # Right-aligned inside the top-right edge of the frame above the dashed line
    ax.text(
        0.985, 1.005, "True physical max (~0.99)",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8.3, color="#222222",
    )
    ax.set_xlabel(r"Surrogate Prediction $\hat{f}(x^*)$")
    ax.set_ylabel(r"True Physical Objective $f_{\mathrm{true}}(x^*)$")
    ax.set_title("(a) Goodhart Over-Optimization on RobotArm-10D (Float32)")
    ax.grid(alpha=0.28)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # --- Panel B: GPU Wall-Clock Time vs. Friedman Rank ---
    ax2 = axes[1]
    all_ranks = task_ranks if task_ranks is not None else sb_stats.get("friedman", {}).get("All", {}).get("avg_ranks", {})
    ms_vals = []
    rk_vals = []

    # Verified non-overlapping (dx, dy, ha, va) offsets keeping all labels inside frame
    offsets = {
        "CBO (aniso)": (8, -1, "left", "center"),
        "CE (top-10%)": (-8, -10, "center", "top"),
        "AMIO (p=1)": (0, 11, "center", "bottom"),
        "AMIO-Robust": (9, -1, "left", "center"),
        "Sobol": (9, 0, "left", "center"),
        "Adam (64-st)": (9, 0, "left", "center"),
        "CMA-ES (6-st)": (-9, 0, "right", "center"),
    }

    for m_name, (col, mk) in palette.items():
        if m_name not in all_ranks:
            continue
        ms_list = [
            np.mean(sb["tasks"][k]["methods"][m_name]["ms"])
            for k in sb["tasks"]
            if sb["tasks"][k]["methods"][m_name]["ms"]
        ]
        if not ms_list:
            continue
        avg_ms = float(np.mean(ms_list))
        rk = float(all_ranks[m_name])
        ms_vals.append(avg_ms)
        rk_vals.append(rk)
        ax2.scatter([avg_ms], [rk], color=col, marker=mk, s=105, edgecolor="black", lw=0.7, zorder=5)
        dx, dy, ha, va = offsets.get(m_name, (8, 0, "left", "center"))
        ax2.annotate(
            m_name, (avg_ms, rk),
            xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.5,
        )

    ax2.set_xscale("log")
    if ms_vals and rk_vals:
        ax2.set_xlim(min(ms_vals) * 0.55, max(ms_vals) * 1.95)
        ax2.set_ylim(max(rk_vals) + 0.45, max(1.0, min(rk_vals) - 0.50))
    else:
        ax2.invert_yaxis()
    ax2.set_xlabel("Mean Wall-Clock Runtime per Run (ms, log scale)")
    ax2.set_ylabel("Task-level Friedman rank (lower = better)")
    ax2.set_title("(b) Accuracy-Speed Pareto Frontier (All 8 Tasks)")
    ax2.grid(True, which="both", alpha=0.28)

    fig.subplots_adjust(wspace=0.26)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"[Updated Figure 3] -> {out_path}")


def resolve_json_path(outdir: str, explicit_json: str = None) -> str:
    """Locate results_phase1.json in --json, <outdir>/results_phase1.json, or current directory."""
    candidates = []
    if explicit_json:
        candidates.append(explicit_json)
    candidates.extend([
        os.path.join(outdir, "results_phase1.json"),
        "results_phase1.json",
    ])
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not locate results_phase1.json. Checked: {', '.join(candidates)}"
    )


def main() -> None:
    """Regenerate Figures 2 and 3 from the logs in results/ (written back to results/)."""
    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    parser = argparse.ArgumentParser(description="Regenerate Figures 2 and 3")
    parser.add_argument("--outdir", type=str, default=res_dir, help="Output directory for PDFs")
    parser.add_argument("--json", type=str, default=os.path.join(res_dir, "results_phase1.json"))
    args = parser.parse_args()
    with open(args.json, "r", encoding="utf-8") as fh:
        res = json.load(fh)
    with open(os.path.join(res_dir, "test4_control_e_demsar.json"), "r", encoding="utf-8") as fh:
        task_ranks = json.load(fh)["control_e_demsar"]["SuiteB_All8"]["avg_ranks"]
    with open(os.path.join(res_dir, "best_training_point.json"), "r", encoding="utf-8") as fh:
        best_train = json.load(fh)["RobotArm-10D"]["best_true_in_training_set"]
    os.makedirs(args.outdir, exist_ok=True)
    generate_fig2_p_spectrum(res, os.path.join(args.outdir, "fig2_p_spectrum.pdf"))
    generate_fig3_ood_frontier(res, os.path.join(args.outdir, "fig3_ood_frontier.pdf"),
                               task_ranks=task_ranks, best_train=best_train)


if __name__ == "__main__":
    main()
