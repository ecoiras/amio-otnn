"""Build the fidelity table (Suite B + Control D) and the controls table (A, C1, C2)
directly from the JSON logs in results/, so every number in them traces to a log.

Usage:  python figures/make_tables_controls_fidelity.py  ->  results/tables_controls_fidelity.tex
"""
import json
import statistics as st
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def load(name):
    return json.loads((RES / name).read_text())


def mean_sd(x):
    if isinstance(x, list):
        return float(np.mean(x)), (float(np.std(x)) if len(x) > 1 else 0.0)
    return float(x), None


def cell(val, sd, bnd, digits, bold):
    v = f"{val:.{digits}f}"
    if sd is not None:
        v += "$\\pm$" + f"{sd:.{digits}f}".lstrip("0")  # compact: 0.0024 -> .0024
    if bold:
        v = f"\\textbf{{{v}}}"
    return v + (f" ({bnd:.1f})" if bnd is not None else "")


def tex_label(m):
    """Method names as they appear in the logs -> LaTeX."""
    return (m.replace("%", "\\%").replace("(p=1)", "($p=1$)")
             .replace("Sm-Adam (Refl)", "Sm-Adam (Refl)"))


def fidelity_table():
    suite_b = load("p0_split_and_spearman.json")["fidelity"]
    ctrl_d = load("test4_controls.json")["control_d_pearson_spearman"]
    dims = {"Hartmann-6D": 6, "HeatSources-8D": 8, "RobotArm-10D": 10, "AntennaArray-12D": 12}
    rows = []
    for task, d in dims.items():
        b, c = suite_b[task], ctrl_d[task]
        rows.append(
            f"{task} ($d={d}$) & {b['f32_r2']:.3f} & {b['f32_spearman']:.3f} & {b['q4_r2']:.3f} & "
            f"{b['q4_spearman']:.3f} & {c['q4_r2']:.3f} & {c['q4_affine_r2']:.3f} & {c['q4_pearson']:.3f} \\\\"
        )
    gains = [ctrl_d[t]["q4_affine_r2"] - ctrl_d[t]["q4_r2"] for t in dims]
    return rows, min(gains), max(gains)


def controls_a():
    """Two blocks (one per benchmark), columns: exact truth, Float32 surrogate."""
    A = load("test4_controls.json")["control_a_boundary"]
    cols = list(A.keys())  # BT exact, BT surr, AS exact, AS surr
    methods = list(A[cols[0]].keys())
    best = {c: max(st.mean(A[c][m]["true"]) for m in methods) for c in cols}
    blocks = []
    for pair in (cols[:2], cols[2:]):
        rows = []
        for m in methods:
            cells = []
            for c in pair:
                mu, sd = mean_sd(A[c][m]["true"])
                cells.append(cell(mu, sd, st.mean(A[c][m]["bnd"]), 4, abs(mu - best[c]) < 1e-12))
            rows.append(f"{tex_label(m)} & " + " & ".join(cells) + " \\\\")
        blocks.append(rows)
    return blocks


def controls_c1():
    C = load("test4_controls.json")["control_c_tr_milp_cbas"]["tr_milp"]
    tasks = list(C.keys())
    names = [("milp", "MILP (Box [0,1])", "MILP (Box $[0,1]^d$)$^*$"),
             ("milp", "MILP (Data Q05-95)", "MILP (Data $Q_{05\\text{--}95}$)$^*$"),
             ("milp", "MILP (TR r=0.25)", "MILP (TR $r=0.25$)$^*$"),
             ("gpu", "AMIO (p=1)", "AMIO ($p=1$, no TR)"),
             ("gpu", "AMIO-Robust", "AMIO-Robust (no TR)"),
             ("gpu", "CBO (aniso)", "CBO (aniso, no TR)")]
    def val(t, kind, key):
        d = C[t][kind][key]
        if kind == "milp":
            return d["f_true"], None, float(d["bnd"]), d["ms"]
        mu, sd = mean_sd(d["true"])
        return mu, sd, st.mean(d["bnd"]), st.mean(d["ms"])
    best = {t: max([val(t, k, key)[0] for k, key, _ in names] + [C[t]["best_obs_true"]]) for t in tasks}
    rows = []
    for kind, key, label in names:
        cells, times = [], []
        for t in tasks:
            mu, sd, bnd, ms = val(t, kind, key)
            digits = 3
            cells.append(cell(mu, sd, bnd, digits, abs(mu - best[t]) < 1e-9))
            times.append(ms)
        rows.append(f"{label} & " + " & ".join(cells) + f" & {st.mean(times):.0f} \\\\")
    obs = [C[t]["best_obs_true"] for t in tasks]
    rows.append("Best training point & " + " & ".join(
        (f"\\textbf{{{o:.3f}}}" if abs(o - best[t]) < 1e-9 else f"{o:.3f}") for o, t in zip(obs, tasks)) + " & -- \\\\")
    return rows


def controls_c2():
    O = load("test4_controls.json")["control_c_tr_milp_cbas"]["offline_controls"]
    tasks = list(O.keys())
    order = ["1MLP + CE (Data)", "1MLP + CBO (Data)", "1MLP + TR-Adam(0.15)", "1MLP + CbAS-CE",
             "1MLP + AMIO-NoInfl", "1MLP + Adam (Data)"]
    labels = {m: m.replace("1MLP + ", "") for m in order}
    labels["1MLP + TR-Adam(0.15)"] = "TR-Adam ($r=0.15$)"
    best = {t: max(st.mean(O[t]["methods"][m]["true"]) for m in order) for t in tasks}
    rows = []
    for m in order:
        cells, times = [], []
        for t in tasks:
            d = O[t]["methods"][m]
            mu, sd = mean_sd(d["true"])
            cells.append(cell(mu, sd, st.mean(d["bnd"]), 3, abs(mu - best[t]) < 1e-12))
            times.append(st.mean(d["ms"]))
        rows.append(f"{labels.get(m, m)} & " + " & ".join(cells) + f" & {st.mean(times):.0f} \\\\")
    rows.append("Best training point & " + " & ".join(f"{mean_sd(O[t]['best_obs'])[0]:.3f}" for t in tasks) + " & -- \\\\")
    return rows



def controls_b1():
    """Control B1 (matched ~60k budgets on Suite A): successes out of 10 per benchmark, plus evaluations used."""
    B = load("test4_controls.json")["control_b_fairness"]["matched_budget_suite_a"]
    thr = {"BiFunnel-6D": 0.90, "TwinPeaks-8D": 0.95, "Heat24-8D": 0.97,
           "Rastrigin-8D": -0.50, "Ackley-10D": -0.50, "Rosenbrock-5D": -0.10}
    order = [("AMIO (p=1, 61k)", r"AMIO, reflect"),
             ("AMIO (p=1,Split,61k)", r"AMIO Split, reflect"),
             ("AMIO (p=1, 61k) [Table 2 code, reject]", r"AMIO, T2 code"),
             ("AMIO (p=1,Split,61k) [Table 2 code, reject]", r"AMIO Split, T2 code"),
             ("CE (61k)", r"CE, reflect"),
             ("CE (61k) [Table 2 code, reject]", r"CE, T2 code"),
             ("CBO (61k)", "CBO"),
             ("CMA-ES (60k)", "CMA-ES, 6 starts"),
             ("IPOP-CMA-ES (60k)", "IPOP-CMA-ES")]
    rows = []
    for key, label in order:
        cells = []
        for b in thr:
            v = B[b][key]["true"]
            cells.append(f"{sum(x >= thr[b] for x in v)}/{len(v)}")
        ev = [e for b in thr for e in B[b][key]["evals"]]
        lo, hi = f"{min(ev)/1000:.1f}", f"{max(ev)/1000:.1f}"
        rows.append(f"{label} & " + " & ".join(cells) + (f" & {lo}k" if lo == hi else f" & {lo}--{hi}k") + " \\\\")
    return rows


def fidelity_table_suiteb():
    """Table 3 computed entirely on the rebuilt Suite B surrogates (results/suiteb_fidelity.json),
    if that file exists. Returns (rows, gain_min, gain_max, n_matching_rebuilds, n_tasks) or None."""
    path = RES / "suiteb_fidelity.json"
    if not path.exists():
        return None
    F = json.loads(path.read_text())["tasks"]
    dims = {"Hartmann-6D": 6, "HeatSources-8D": 8, "RobotArm-10D": 10, "AntennaArray-12D": 12}
    rows, gains = [], []
    for task, d in dims.items():
        a, q = F[task]["float32"], F[task]["q4"]
        rows.append(f"{task} ($d={d}$) & {a['r2']:.3f} & {a['spearman']:.3f} & {q['r2']:.3f} & {q['spearman']:.3f} & "
                    f"{q['affine_r2']:.3f} & {q['pearson']:.3f} \\\\")
        gains.append(q["affine_r2"] - q["r2"])
    n_match = sum(bool(F[t]["rebuild_check"]["matches_logged"]) for t in dims)
    return rows, min(gains), max(gains), n_match, len(dims)

if __name__ == "__main__":
    fid_rows, gmin, gmax = fidelity_table()
    out = ["% Generated by figures/make_tables_controls_fidelity.py -- do not edit by hand.",
           f"% Control D affine gain range: {gmin:+.2f} to {gmax:+.2f}",
           "% --- fidelity rows ---", *fid_rows,
           "% --- Control A BoundaryTilt rows ---", *controls_a()[0],
           "% --- Control A AntennaSat rows ---", *controls_a()[1],
           "% --- Control C1 rows ---", *controls_c1(),
           "% --- Control C2 rows ---", *controls_c2(),
           "% --- Control B1 rows ---", *controls_b1()]
    sb = fidelity_table_suiteb()
    if sb is not None:
        rows, gmin, gmax, n_match, n_tasks = sb
        out += [f"% --- fidelity rows, Suite B surrogates only (rebuilt; {n_match}/{n_tasks} match the Suite B log; "
                f"affine gain {gmin:+.2f} to {gmax:+.2f}) ---", *rows]
    (RES / "tables_controls_fidelity.tex").write_text("\n".join(out) + "\n")
    print("\n".join(out))
