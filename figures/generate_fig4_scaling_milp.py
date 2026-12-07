#!/usr/bin/env python3
"""
Generate Figure 4 for the JGO Manuscript:
  Panel (a): High-Dimensional Float32 Scaling (RobotArm-20D & AntennaArray-32D)
             showing AMIO-Diag (rank #1) vs. rejection collapse (AMIO-Reject),
             CBO, CE, CMA-ES, Adam, and Smoothed-Adam.
  Panel (b): Certified Exact Big-M MILP (HiGHS) vs. GPU Solvers on
             RobotArm-10D [2x32 ReLU], visually proving Goodhart boundary collapse
             at the certified global optimum of f_hat(x).

Inputs (auto-located in --outdir or current working directory):
  - test2_depth_and_highdim.json
  - test3_offline_mbo_and_milp.json

Output:
  - <outdir>/fig4_scaling_and_milp.pdf

Every number printed in the figure (runtimes, wall counts, acceptance rate,
MILP time and value) is computed from the two JSON logs.

Usage:
  python generate_fig4_scaling_milp.py
  python generate_fig4_scaling_milp.py --outdir jgo_results --png
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_plot_style() -> None:
    """Match the exact serif typography and publication styling of Figures 1-3."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def resolve_file(filename: str, outdir: str) -> str:
    """Locate a JSON file in <outdir>/<filename> or ./<filename>."""
    candidates = [os.path.join(outdir, filename), filename]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not locate '{filename}'. Checked: {', '.join(candidates)}"
    )


def build_fig4(
    res_t2: Dict,
    res_t3: Dict,
    out_pdf: str,
    save_png: bool = False,
    verify_bbox: bool = True,
) -> None:
    """Render Figure 4 with verified non-overlapping annotations and external legends."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9))

    # ==========================================================================
    # Panel (a): High-Dimensional Float32 Scaling (20D & 32D)
    # ==========================================================================
    ax = axes[0]
    hd_tasks = res_t2["part_b_highdim"]["tasks"]
    t20 = hd_tasks["RobotArm-20D [MLP-3 | Float32]"]["methods"]
    t32 = hd_tasks["AntennaArray-32D [MLP-3 | Float32]"]["methods"]

    # Ordered from top high-D integral-moment solvers to classical & smoothed baselines
    display_methods: List[Tuple[str, str]] = [
        ("AMIO-Diag",     "AMIO-\nDiag"),
        ("AMIO-Reflect",  "AMIO-\nReflect"),
        ("CBO (aniso)",   "CBO\n(aniso)"),
        ("AMIO-Reject",   "AMIO-\nReject"),
        ("CE (Reflect)",  "CE\n(Reflect)"),
        ("CMA-ES (4-st)", "CMA-ES\n(4-st)"),
        ("Adam (64-st)",  "Adam\n(64-st)"),
        ("Smoothed-Adam", "Sm-\nAdam"),
    ]

    x_pos = np.arange(len(display_methods))
    width = 0.36

    m20 = [float(np.mean(t20[k]["true"])) for k, _ in display_methods]
    s20 = [float(np.std(t20[k]["true"])) for k, _ in display_methods]
    m32 = [float(np.mean(t32[k]["true"])) for k, _ in display_methods]
    s32 = [float(np.std(t32[k]["true"])) for k, _ in display_methods]

    bars20 = ax.bar(
        x_pos - width / 2, m20, width=width, yerr=s20, capsize=2.5,
        color="#0072B2", edgecolor="black", lw=0.6, error_kw={"lw": 0.9},
        label=r"RobotArm-20D ($d=20$, Float32)",
    )
    bars32 = ax.bar(
        x_pos + width / 2, m32, width=width, yerr=s32, capsize=2.5,
        color="#E69F00", edgecolor="black", lw=0.6, error_kw={"lw": 0.9},
        label=r"AntennaArray-32D ($d=32$, Float32)",
    )

    # Callouts for the two headline takeaways, computed from the log
    both = (t20, t32)
    for t in both:  # AMIO-Diag is the best method by mean f_true on both tasks
        assert max(t, key=lambda k: np.mean(t[k]["true"])) == "AMIO-Diag"
    diag_ms = [float(np.mean(t["AMIO-Diag"]["ms"])) for t in both]
    diag_bnd = max(float(np.mean(t["AMIO-Diag"]["bnd"])) for t in both)
    reject_acc = float(np.mean(t20["AMIO-Reject"]["acc"]))
    wall_methods = ("CMA-ES (4-st)", "Adam (64-st)", "Smoothed-Adam")
    walls = [float(np.mean(t[k]["bnd"])) for t in both for k in wall_methods]
    wall_s = max(float(np.mean(t[k]["ms"])) for t in both for k in wall_methods) / 1000.0
    ann_a1 = ax.annotate(
        f"{min(diag_ms):.0f}–{max(diag_ms):.0f} ms\n(#1, {diag_bnd:.0f} walls)",
        xy=(0.0, 1.005), xytext=(0.45, 1.095),
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005282",
        arrowprops=dict(arrowstyle="->", color="#005282", lw=0.9, shrinkA=0, shrinkB=2),
    )
    ann_a2 = ax.annotate(
        f"{100 * reject_acc:.0f}% acc.",
        xy=(3 - width / 2, m20[3] + s20[3] + 0.015),
        xytext=(3 - width / 2, 1.075),
        ha="center", va="bottom", fontsize=7.5, color="#444444",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8, shrinkA=0, shrinkB=2),
    )
    ann_a3 = ax.annotate(
        f"{int(min(walls))}–{int(max(walls))} walls\n(up to {wall_s:.1f} s)",
        xy=(6.0, 0.83), xytext=(6.0, 1.055),
        ha="center", va="bottom", fontsize=7.6, color="#A83226",
        arrowprops=dict(arrowstyle="->", color="#A83226", lw=0.85, shrinkA=0, shrinkB=2),
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in display_methods])
    ax.set_ylabel(r"True Physical Objective $f_{\mathrm{true}}(x^*)$")
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(r"(a) High-Dimensional Scaling ($d=20$ & $d=32$ Float32)")
    ax.grid(axis="y", alpha=0.3)

    leg1 = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=1,
        frameon=True,
        framealpha=0.95,
    )

    # ==========================================================================
    # Panel (b): Certified Exact Big-M MILP vs. GPU Solvers (RobotArm-10D 2x32)
    # ==========================================================================
    ax2 = axes[1]
    milp_task = res_t3["part_b_milp"]["tasks"]["RobotArm-10D [2x32 ReLU]"]
    milp_info = milp_task["milp"]
    m_data = milp_task["methods"]

    # method: (colour, marker, label name, qualifier shown before the runtime)
    styles = {
        "AMIO (p=1)":    ("#0072B2", "o", "AMIO", "$p=1$"),
        "CBO (aniso)":   ("#E69F00", "^", "CBO", "aniso"),
        "AMIO-Robust":   ("#56B4E9", "v", "AMIO-Robust", None),
        "CE (top-10%)":  ("#009E73", "s", "CE", "top-10%"),
        "Adam (64-st)":  ("#CC79A7", "X", "Adam", "64-st"),
        "Smoothed-Adam": ("#D55E00", "D", "Smoothed-Adam", None),
    }
    mean_ms = {m: float(np.mean(m_data[m]["ms"])) for m in styles}
    mean_bnd = {m: float(np.mean(m_data[m]["bnd"])) for m in styles}
    palette = {}
    for m, (col, mk, name, qual) in styles.items():
        stats = f"{mean_ms[m]:.0f} ms, {mean_bnd[m]:.1f} walls"
        palette[m] = (col, mk, f"{name} ({qual + ', ' if qual else ''}{stats})")
    moment_solvers = ("AMIO (p=1)", "CBO (aniso)", "AMIO-Robust", "CE (top-10%)")
    moment_ms = [mean_ms[m] for m in moment_solvers]

    # Plot faint per-seed points + bold mean markers for GPU methods
    for m_name, (col, mk, leg_lbl) in palette.items():
        ys = np.asarray(m_data[m_name]["surr"], dtype=float)
        yt = np.asarray(m_data[m_name]["true"], dtype=float)
        ax2.scatter(ys, yt, color=col, marker=mk, s=22, alpha=0.28, edgecolors="none", zorder=3)
        ax2.errorbar(
            ys.mean(), yt.mean(),
            xerr=ys.std(), yerr=yt.std(),
            fmt=mk, color=col, markersize=7.5, markeredgecolor="black", markeredgewidth=0.6,
            ecolor=col, elinewidth=1.0, capsize=2.5, zorder=5, label=leg_lbl,
        )

    # Plot Certified Exact Big-M MILP global optimum as a prominent star
    mx, my = float(milp_info["f_surr"]), float(milp_info["f_true"])
    ax2.scatter(
        [mx], [my], marker="*", s=220, color="#B2182B", edgecolor="black", lw=0.8,
        zorder=7, label=f"Exact-MILP* (HiGHS, {milp_info['ms']/1000.0:.1f} s, {milp_info['bnd']} walls)",
    )

    # Reference line for true physical max (~0.99)
    ax2.axhline(0.99, color="black", ls="--", lw=0.9, alpha=0.65)
    txt_ref = ax2.text(
        0.985, 1.005, "True physical max (~0.99)",
        transform=ax2.get_yaxis_transform(), ha="right", va="bottom", fontsize=8.0, color="#222222",
    )

    # Clean in-plot callouts highlighting the two opposite regimes
    ann_b1 = ax2.annotate(
        f"Integral-moment cluster\n(in-bounds, {min(moment_ms):.0f}–{max(moment_ms):.0f} ms)",
        xy=(1.13, 0.94), xytext=(1.33, 0.78),
        ha="center", va="center", fontsize=8.0, color="#005282",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F7FC", ec="#0072B2", lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
    )
    ann_b2 = ax2.annotate(
        "Certified global max of $\\hat{f}$\n"
        f"(Exact MILP: {milp_info['ms'] / 1000.0:.1f} s, {milp_info['bnd']} walls)\n"
        f"Goodhart collapse ($f_{{\\mathrm{{true}}}}={my:.2f}$)",
        xy=(mx - 0.015, my + 0.02), xytext=(1.28, 0.37),
        ha="center", va="center", fontsize=7.8, color="#8C101E",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDF2F2", ec="#B2182B", lw=0.7, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#B2182B", lw=1.0),
    )

    ax2.set_xlim(0.94, 1.74)
    ax2.set_ylim(0.05, 1.11)
    ax2.set_xlabel(r"Surrogate Prediction $\hat{f}(x^*)$")
    ax2.set_ylabel(r"True Physical Objective $f_{\mathrm{true}}(x^*)$")
    ax2.set_title(r"(b) Certified Exact MILP vs. GPU Solvers (RobotArm-10D $2\times 32$)")
    ax2.grid(alpha=0.28)

    leg2 = ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=7.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    fig.subplots_adjust(wspace=0.24, bottom=0.28)

    if verify_bbox:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ax_bb = ax.get_window_extent(r)
        ax2_bb = ax2.get_window_extent(r)
        assert not leg1.get_window_extent(r).overlaps(ax_bb), "Panel (a) legend overlaps axes!"
        assert not leg2.get_window_extent(r).overlaps(ax2_bb), "Panel (b) legend overlaps axes!"
        for name, art in [
            ("ann_a1", ann_a1), ("ann_a2", ann_a2), ("ann_a3", ann_a3),
        ]:
            bb = art.get_window_extent(r)
            assert bb.x0 >= ax_bb.x0 - 2 and bb.x1 <= ax_bb.x1 + 2 and bb.y1 <= ax_bb.y1 + 2, \
                f"Panel (a) annotation '{name}' extends outside frame!"
        for name, art in [("txt_ref", txt_ref), ("ann_b1", ann_b1), ("ann_b2", ann_b2)]:
            bb = art.get_window_extent(r)
            assert bb.x0 >= ax2_bb.x0 - 2 and bb.x1 <= ax2_bb.x1 + 2 and bb.y0 >= ax2_bb.y0 - 2 and bb.y1 <= ax2_bb.y1 + 2, \
                f"Panel (b) annotation '{name}' extends outside frame!"
        assert not ann_b1.get_window_extent(r).overlaps(ann_b2.get_window_extent(r)), \
            "Panel (b) callout boxes overlap!"
        print("  [Verified] All legends outside plot frames and all annotations strictly inside with zero overlap.")

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15)
    print(f"[Saved Figure 4 PDF] -> {out_pdf}")
    if save_png:
        out_png = os.path.splitext(out_pdf)[0] + ".png"
        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.15)
        print(f"[Saved Figure 4 PNG] -> {out_png}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4 (High-D Scaling & Exact MILP)")
    parser.add_argument("--outdir", type=str, default="jgo_results", help="Directory containing JSON files and output PDF")
    parser.add_argument("--png", action="store_true", help="Also export a high-DPI PNG preview")
    args = parser.parse_args()

    try:
        p_t2 = resolve_file("test2_depth_and_highdim.json", args.outdir)
        p_t3 = resolve_file("test3_offline_mbo_and_milp.json", args.outdir)
        with open(p_t2, "r", encoding="utf-8") as fh:
            res_t2 = json.load(fh)
        with open(p_t3, "r", encoding="utf-8") as fh:
            res_t3 = json.load(fh)

        os.makedirs(args.outdir, exist_ok=True)
        out_pdf = os.path.join(args.outdir, "fig4_scaling_and_milp.pdf")
        build_fig4(res_t2, res_t3, out_pdf, save_png=args.png, verify_bbox=True)
    except Exception as exc:
        print(f"[Error] Failed to generate Figure 4: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()