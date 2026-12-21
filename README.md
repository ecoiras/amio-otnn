# Adaptive Moment Integral Optimization (AMIO)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24930640.svg)](https://doi.org/10.5281/zenodo.24930640)

Code, raw experimental logs, figures, and manuscript source (prepared for *Optimization and Engineering*) for:

> **Adaptive Moment Integral Optimization: An Excess-Mass Framework for Global Optimization over Trained and Quantized Neural Surrogates**
> Enrique Coiras, European Union Satellite Centre (2026)

---

## Overview

Optimizing over a trained neural surrogate exposes two practical failure modes:

1. **Surrogate over-optimization (Goodhart's Law):** surrogates with high validation $R^2$ still extrapolate spuriously near the faces and corners of the design box. Unconstrained pointwise maximization (`Adam`, `CMA-ES`, or exact MILP) tends to exploit these artifacts, giving high predicted scores $\hat{f}(x^\ast)$ but poor true designs $f_{\mathrm{true}}(x^\ast)$.
2. **Zero-gradient quantization plateaus:** static low-bit post-training quantization makes $\nabla \hat{f} = 0$ almost everywhere and adds scale and offset drift.

Starting from the identity $\max(a, b) = b + (a - b)_+$, the paper studies a one-parameter excess-mass family of sample weights

$$
w_{t,p}(x) \propto (f(x) - h_t)_+^p, \qquad p \ge 0,
$$

which connects Zheng's integral level-set optimization and full-covariance Cross-Entropy ($p = 0$), linear excess-mass AMIO ($p = 1$), and the Boltzmann weighting of Consensus-Based Optimization ($p \to \infty$). Relating the fixed-domain excess-mass recurrence to classical optimal stopping, the paper establishes its interior and upper-semicontinuous boundary convergence rates, derives the closed-form moments of the family on quadratics, and evaluates modular eigenvector valley splitting, a scale-regularized robust mode (`AMIO-Robust`), mirror reflection, and an $O(d)$ diagonal variant (`AMIO-Diag`) alongside `CE` and anisotropic `CBO`.

Population methods that move to the centroid of an in-bounds sample cloud are pulled back from the box walls by a $\Theta(\sigma)$ inward shift; local Gaussian smoothing of a gradient (`Smoothed-Adam`, `ZO-ES`) is not, because smoothing a linear boundary ramp leaves its slope unchanged.

---

## Main empirical findings

Statistics are Demšar (2006) task-level tests: Friedman ranks on per-task means, Iman–Davenport $F_F$, and Nemenyi critical differences (CD).

| Suite | Scope | Finding |
| :--- | :--- | :--- |
| **Suite A** (20 seeds) | 6 classical and multimodal benchmarks, $d = 5$–$10$ | Height weighting ($p \ge 1$) solves the asymmetric deceptive funnel; eigenvector splitting lifts every $p \in \{0, 1, 2\}$ from 0/20 to 20/20 on *TwinPeaks-8D* and *Heat24-8D*. CE wins *Rastrigin-8D*; CMA-ES wins *Ackley-10D* and *Rosenbrock-5D*. |
| **Suite B** (20 seeds) | 4 engineering surrogates, $d = 6$–$12$, Float32 and 4-bit | Over 8 tasks ($\chi^2 = 27.05$, $p = 1.4 \times 10^{-4}$), AMIO-Robust (2.50), AMIO (2.63), CBO (2.75), and CE (3.00) form a statistically tied top group ahead of CMA-ES (5.25), Sobol (5.88), and Adam (6.00). |
| **Test 1** (10 seeds) | 18 tasks: ReLU / GELU / Tanh × Float32 / 4-bit | The four integral-moment and consensus solvers tie (2.61–2.89; CBO leads overall at 2.61 and CE leads 4-bit at 2.11) and all are significantly better than Smoothed-Adam (5.67) and Adam (6.17) (CD = 2.12). |
| **Test 2** (10 seeds) | Depth-6/8 residual nets; 20D and 32D Float32 | `AMIO-Diag` is best on both *RobotArm-20D* (0.992) and *AntennaArray-32D* (0.970) in about 55 ms. |
| **Test 3** (10 seeds) | Offline model-based optimization; exact Big-M MILP | HiGHS certifies the unconstrained surrogate maximum of *RobotArm-10D* at an 8-wall corner with $f_{\mathrm{true}} = 0.167$. Offline, data-initialized CE and ensemble-LCB CBO do best; AMIO fails on the most clustered task. |
| **Test 4** (10 seeds) | Controls A–E | Interior bias on true boundary optima (A), matched budgets and in-bounds smoothing (B), trust-region MILP and offline baselines (C), 4-bit affine-fidelity diagnostic (D), task-level statistics (E). |
| **Test 5** (3 training sets × 10 seeds) | Sparse and top-censored training data; Hartmann-6D, RobotArm-10D, AntennaArray-12D | With the best designs censored and an accurate surrogate, the population solvers beat the best training design; CBO leads (rank 1.81 over 27 cells; beats the data in 19/27 cells, all within the 21 cells with surrogate $R^2 \ge 0.5$), AMIO-Robust is second overall and first on Hartmann-6D. No solver beats data the surrogate cannot fit. |

**Important caveat — the best training design.** On several surrogate tasks, simply returning the best design already in the surrogate's (dense, Sobol) training set matches or beats every optimizer: *HeatSources-8D* (0.944, not reached by any method), *RobotArm-10D* (0.981, tied only by AMIO-Robust in Suite B), and the $2 \times 32$ MILP surrogates. There the benchmarks measure how much quality each optimizer *loses* to OOD artifacts rather than its ability to find better designs. `AMIO-Diag` on *AntennaArray-32D* is a clear exception (0.970 vs. 0.884). See `results/best_training_point.json`.

**Timing.** Population solvers run as GPU batches; CMA-ES uses the CPU ask/tell library with GPU-batched evaluation, and the MILPs run on CPU. Reported speedups therefore compare GPU vectorization with sequential CPU loops, not with a GPU-native CMA-ES.

**Computing environment.** All timing and primary benchmark experiments in the paper come from one run of the full pipeline (`run_all_experiments.bat`) on an NVIDIA RTX A2000 12GB (PyTorch 2.11.0, CUDA 12.8, Python 3.14; exact packages in `results/pip-freeze-a2000.txt`), while Test 4 Controls B and D (which report only evaluation counts, success rates, and validation correlations) were re-executed with unified benchmark definitions matching Suites A–B. Rerunning on the same machine reproduces most results bit-for-bit; CMA-ES on neural surrogates and a few surrogate trainings differ between runs, most likely because of non-deterministic GPU kernels or updated library versions. Each JSON log records its GPU, PyTorch, CUDA and Python versions (`experiments/run_env.py`).

---

## Repository structure

    amio-otnn/
    ├── README.md
    ├── LICENSE
    ├── requirements.txt
    ├── experiments/
    │   ├── jgo_phase1_experiments.py        # Suites A & B (20 seeds) + Suite A/B tables, Figure 1
    │   ├── check_p0_split_and_spearman.py   # Splitting for p=0 and p=2; Suite B surrogate fidelity
    │   ├── check_inertia_ablation.py        # Threshold-inertia and centroid-momentum ablation
    │   ├── test1_smoothing_activations.py   # Test 1: ReLU/GELU/Tanh, Smoothed-Adam, ZO-ES
    │   ├── test1_verify_tanh.py             # Test 1: clean Tanh retraining + merged 18-task ranks
    │   ├── test2_depth_and_highdim.py       # Test 2: ResMLP-6/8 depth + 20D/32D scaling
    │   ├── test3_offline_mbo_and_milp.py    # Test 3: offline MBO (ensemble LCB) + exact HiGHS MILP
    │   ├── test4_controls.py                # Test 4: Controls A-E
    │   ├── test5_sparse_censored.py         # Test 5: sparse and top-censored training data
    │   ├── check_suiteb_affine_fidelity.py  # Table 3 affine diagnostic on the Suite B surrogates
    │   ├── check_best_training_point.py     # Best true value in each surrogate's training set
    │   └── run_env.py                       # Records GPU / PyTorch / CUDA versions in every JSON log
    ├── figures/
    │   ├── fix_figures.py                   # Figures 2 & 3 from the JSON logs
    │   ├── generate_fig4_scaling_milp.py    # Figure 4 (20D/32D scaling & exact MILP)
    │   ├── make_tables_controls_fidelity.py # Fidelity table and control tables from the JSON logs
    │   └── make_test5_table_fig.py          # Test 5 table and Figure 5 from the JSON log
    ├── results/
    │   ├── results_jgo.json                 # Suites A & B raw data (20 seeds)
    │   ├── p0_split_and_spearman.json       # p=0/p=2 splitting + Suite B fidelity
    │   ├── check_inertia_ablation.json      # Inertia / momentum ablation
    │   ├── test1_smoothing_activations.json # Test 1 raw data
    │   ├── test1_tanh_verified.json         # Test 1 Tanh verification + merged ranks
    │   ├── test2_depth_and_highdim.json     # Test 2 raw data
    │   ├── test3_offline_mbo_and_milp.json  # Test 3 raw data
    │   ├── test4_controls.json              # Test 4, Controls A-D
    │   ├── test4_control_e_demsar.json      # Test 4, Control E (task-level statistics)
    │   ├── test5_sparse_censored.json       # Test 5 raw data (3 training sets x 10 seeds per cell)
    │   ├── tables_test5.tex                 # Auto-generated Test 5 table rows and statistics
    │   ├── best_training_point.json         # Best-training-design reference values
    │   ├── tables_jgo.tex                   # Auto-exported Suite A & B tables
    │   ├── tables_controls_fidelity.tex     # Auto-generated fidelity and control-table rows
    │   └── fig1-5 *.pdf                     # Figures 1-5
    └── paper/
        ├── amio_jgo_sn_jnl.tex              # Manuscript (Springer Nature sn-jnl template)
        ├── amio_jgo_sn_jnl.pdf              # Compiled manuscript
        ├── references.bib                   # Bibliography
        ├── sn-jnl.cls, sn-mathphys-num.bst  # Springer Nature class and bibliography style
        └── fig*.pdf                         # Copies of Figures 1-5 for compilation

---

## Installation

Python 3.10+ with a CUDA-capable GPU is recommended; the scripts also run on CPU, more slowly.

    pip install -r requirements.txt

If `pip install torch` selects a CPU-only build, install the CUDA wheel matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Reproducing the experiments

On Windows, `run_all_experiments.bat` runs every step below in order inside the `.venv-amio`
virtual environment, writes each step's output to `results\logs\`, stops at the first failure, and
can resume from a given step (`run_all_experiments.bat 7`).

Most scripts take `--seeds`, `--outdir`, and a `--quick` 3-seed smoke test. Unless `--outdir` is given they write to `jgo_results/` (Test 4 defaults to `../results`); the paper's logs live in `results/`. Run from the repository root:

    # Suites A & B (Tables 2, 4, 5; Figure 1)
    python experiments/jgo_phase1_experiments.py --seeds 20 --outdir results
    python experiments/check_p0_split_and_spearman.py          # writes jgo_results/; move into results/

    # Test 1: local smoothing and activations (Table 6)
    python experiments/test1_smoothing_activations.py --seeds 10 --outdir results
    python experiments/test1_verify_tanh.py --seeds 10 --outdir results

    # Test 2: depth and high-dimensional scaling (Table 7); threshold-inertia ablation (Remark 2)
    python experiments/test2_depth_and_highdim.py --seeds 10 --outdir results
    python experiments/check_inertia_ablation.py --seeds 10 --outdir results

    # Test 3: exact MILP and offline MBO (Tables 8, 9)
    python experiments/test3_offline_mbo_and_milp.py --seeds 10 --outdir results

    # Test 4: Controls A-D, then Control E (task-level statistics) (Tables 3, 10, 11, 12)
    python experiments/test4_controls.py --seeds 10 --outdir results
    python experiments/test4_controls.py --part E --outdir results

    # Control B only, with IPOP-CMA-ES (restarts until the 60k budget is spent) next to
    # the original 6-start CMA-ES, and Table 2's own AMIO/CE code (rejection sampling) next
    # to this script's reflecting copies; updates only Control B in results/test4_controls.json
    python experiments/test4_controls.py --part B --seeds 10 --b-cmaes both --b-impl both --outdir results

    # Table 3 affine diagnostic on the Suite B surrogates themselves: rebuilds them exactly as
    # Suite B does and checks the rebuild against the logged R^2 (GPU, about a minute)
    python experiments/check_suiteb_affine_fidelity.py

    # Best-training-design reference (CPU only, seconds)
    python experiments/check_best_training_point.py

    # Test 5: sparse and top-censored training data (Table 13, Figure 5).
    # Sweeps training-set size and censoring of the best designs, and reports each
    # solver's gain over the best training design. Add --no-cmaes to skip CMA-ES.
    python experiments/test5_sparse_censored.py --seeds 10 --surrogate-reps 3 --outdir results

---

## Regenerating figures and tables, and compiling the paper

From the saved logs in `results/`, without rerunning any benchmark:

    python figures/fix_figures.py                                 # Figures 2 and 3
    python figures/generate_fig4_scaling_milp.py --outdir results # Figure 4
    python figures/make_tables_controls_fidelity.py               # Table 3 and Tables 10-12 rows
    python figures/make_test5_table_fig.py                        # Table 13 rows and Figure 5
    cp results/fig*.pdf paper/

Compile with pdfLaTeX + BibTeX:

    cd paper
    pdflatex amio_jgo_sn_jnl
    bibtex   amio_jgo_sn_jnl
    pdflatex amio_jgo_sn_jnl
    pdflatex amio_jgo_sn_jnl

---

## Citation

    @article{Coiras2026AMIO,
      author  = {Coiras, Enrique},
      title   = {Adaptive Moment Integral Optimization: An Excess-Mass Framework
                 for Global Optimization over Trained and Quantized Neural Surrogates},
      year    = {2026},
      note    = {Preprint. Code available at https://doi.org/10.5281/zenodo.24930640}
    }

To cite the code and logs themselves (all versions; Zenodo also gives each release its own DOI):

    @software{Coiras2026AMIOcode,
      author    = {Coiras, Enrique},
      title     = {{AMIO}: code, logs and manuscript source},
      year      = {2026},
      publisher = {Zenodo},
      doi       = {10.5281/zenodo.24930640},
      url       = {https://doi.org/10.5281/zenodo.24930640}
    }

---

## License

Released under the [MIT License](LICENSE).
