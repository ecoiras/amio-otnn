"""Test 5 (sparse and top-censored training data): summary table rows and figure,
built directly from results/test5_sparse_censored.json.

Usage:  python figures/make_test5_table_fig.py
  -> results/tables_test5.tex   (table rows + the statistics quoted in the paper)
  -> results/fig5_sparse_censored.pdf

Every quantity is a mean over the cell's training sets x optimizer seeds. "Gain" is a
solver's true value minus the true value of the training design with the best
observed label (the reference that needs no optimizer).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as fdist, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
R2_USABLE = 0.5  # a cell is "usable" if all its surrogates reach this validation R^2
TASKS = ["Hartmann-6D", "AntennaArray-12D", "RobotArm-10D"]
STYLE = {  # same colours and markers as Figure 3
    "AMIO (p=1)": ("#0072B2", "o", "-"),
    "AMIO-Robust": ("#56B4E9", "v", "-"),
    "CE (top-10%)": ("#009E73", "s", "-"),
    "CBO (aniso)": ("#E69F00", "^", "-"),
    "CMA-ES (6-st)": ("#D55E00", "D", "-"),
    "Adam (64-st)": ("#CC79A7", "X", "-"),
    "Sobol": ("#777777", "P", "--"),
}
TEX = {"AMIO (p=1)": r"AMIO ($p=1$)", "CE (top-10%)": r"CE (top-10\%)", "CBO (aniso)": "CBO (aniso)",
       "CMA-ES (6-st)": "CMA-ES (6-st)", "Adam (64-st)": "Adam (64-st)", "AMIO-Robust": "AMIO-Robust", "Sobol": "Sobol"}


def load():
    R = json.loads((RES / "test5_sparse_censored.json").read_text())
    return R, R["methods"], R["cells"]


def per_cell(cell, m, what="true"):
    reps = cell["replicates"]
    if what == "true":
        return float(np.mean(np.concatenate([r["methods"][m]["true"] for r in reps])))
    if what == "gain":
        return float(np.mean(np.concatenate([np.asarray(r["methods"][m]["true"]) - r["best_obs_true"] for r in reps])))
    if what == "ms":
        return float(np.mean(np.concatenate([r["methods"][m]["ms"] for r in reps])))
    raise ValueError(what)


def usable(cell):
    return min(r["r2"] for r in cell["replicates"]) >= R2_USABLE


def demsar(cells, methods):
    X = np.array([[per_cell(c, m) for m in methods] for c in cells])
    N, k = X.shape
    ranks = np.array([rankdata(-row) for row in X]).mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(ranks ** 2) - k * (k + 1) ** 2 / 4)
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p = float(fdist.sf(ff, k - 1, (k - 1) * (N - 1)))
    q05 = {7: 2.949}[k]
    cd = q05 * np.sqrt(k * (k + 1) / (6 * N))
    return dict(zip(methods, ranks)), {"N": N, "chi2": chi2, "FF": ff, "p": p, "CD": cd}


def table(R, methods, cells):
    good = [c for c in cells if usable(c)]
    r_all, s_all = demsar(cells, methods)
    r_good, s_good = demsar(good, methods)
    r_task = {t: demsar([c for c in cells if c["task"] == t], methods)[0] for t in TASKS}
    rows = []
    best = {"all": min(r_all.values()), "good": min(r_good.values()), **{t: min(r_task[t].values()) for t in TASKS}}
    bold = lambda v, b: f"\\textbf{{{v:.2f}}}" if abs(v - b) < 1e-9 else f"{v:.2f}"
    for m in sorted(methods, key=lambda m: r_all[m]):
        beats = sum(per_cell(c, m, "gain") > 0 for c in cells)
        med = np.median([per_cell(c, m, "gain") for c in good])
        ms = np.mean([per_cell(c, m, "ms") for c in cells])
        rows.append(f"{TEX[m]} & {bold(r_all[m], best['all'])} & {bold(r_good[m], best['good'])} & "
                    f"{bold(r_task['Hartmann-6D'][m], best['Hartmann-6D'])} & {bold(r_task['AntennaArray-12D'][m], best['AntennaArray-12D'])} & "
                    f"{beats}/{len(cells)} & {med:+.3f} & {ms:.0f} \\\\")
    # paired comparisons quoted in the text (usable cells)
    pairs = {}
    for a, b in [("CBO (aniso)", "AMIO-Robust"), ("CBO (aniso)", "AMIO (p=1)"), ("CBO (aniso)", "CE (top-10%)"),
                 ("AMIO-Robust", "AMIO (p=1)")]:
        d = np.array([per_cell(c, a) - per_cell(c, b) for c in good])
        pairs[f"{a} vs {b}"] = (int((d > 0).sum()), len(d), float(wilcoxon(d).pvalue))
    return rows, s_all, s_good, pairs, len(good)


def figure(R, methods, cells, out):
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
                         "legend.fontsize": 8.8, "xtick.labelsize": 9, "ytick.labelsize": 9, "savefig.bbox": "tight"})
    censors = sorted({c["censor"] for c in cells})
    ns = sorted({c["n_train"] for c in cells})
    fig, axes = plt.subplots(len(TASKS), len(censors), figsize=(11.0, 8.6), sharex=True, sharey="row")
    for i, task in enumerate(TASKS):
        for j, cz in enumerate(censors):
            ax = axes[i, j]
            sub = {c["n_train"]: c for c in cells if c["task"] == task and c["censor"] == cz}
            bad = [n for n in ns if not usable(sub[n])]
            if bad:
                ax.axvspan(min(bad) / 1.35, max(bad) * 1.35, color="#EEEEEE", zorder=0, lw=0)
                ax.text(np.sqrt(min(bad) * max(bad)), 0.96, f"surrogate $R^2<{R2_USABLE}$", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8, color="#555555")
            ax.axhline(0.0, color="#333333", ls=":", lw=1.0, zorder=1)
            for m in methods:
                col, mk, ls = STYLE[m]
                ax.plot(ns, [per_cell(sub[n], m, "gain") for n in ns], ls=ls, lw=1.5, color=col, marker=mk,
                        ms=6.5, mec="white", mew=0.7, label=m, zorder=3)
            ax.set_xscale("log")
            ax.set_xticks(ns)
            ax.set_xticklabels([str(n) for n in ns])
            ax.minorticks_off()
            ax.grid(axis="y", alpha=0.28)
            if i == 0:
                ax.set_title(f"top {int(round(100 * cz))}% censored" if cz > 0 else "no censoring")
            if j == 0:
                ax.set_ylabel(f"{task}\ngain over best\ntraining design")
            if i == len(TASKS) - 1:
                ax.set_xlabel("training-set size $n$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.02), handlelength=2.2)
    fig.subplots_adjust(hspace=0.16, wspace=0.08, bottom=0.11)
    fig.savefig(out, pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    R, methods, cells = load()
    rows, s_all, s_good, pairs, n_good = table(R, methods, cells)
    lines = ["% Generated by figures/make_test5_table_fig.py -- do not edit by hand.",
             f"% All cells: N={s_all['N']}, chi2={s_all['chi2']:.2f}, F_F={s_all['FF']:.2f}, p={s_all['p']:.1e}, CD={s_all['CD']:.2f}",
             f"% Usable cells (R2>={R2_USABLE}): N={s_good['N']}, chi2={s_good['chi2']:.2f}, F_F={s_good['FF']:.2f}, p={s_good['p']:.1e}, CD={s_good['CD']:.2f}"]
    lines += [f"% {k}: wins {w}/{n} usable cells, Wilcoxon p={p:.2g}" for k, (w, n, p) in pairs.items()]
    lines += ["% --- table rows ---", *rows]
    (RES / "tables_test5.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(R, methods, cells, RES / "fig5_sparse_censored.pdf")
    print(f"[Saved] {RES / 'fig5_sparse_censored.pdf'}")
