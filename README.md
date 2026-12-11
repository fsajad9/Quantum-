# Code: cancellation-induced measurement barriers in variational quantum PDE solvers

Everything needed to reproduce the numerical results, figures and tables of the paper and its
Supplementary Material (SM). Section S7 of the SM has the same information in more detail.

## Environment

Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2.
Circuit-level checks: Qiskit 2.6.3, Qiskit Aer 0.18.4, PennyLane 0.45.1.
Reference machine: 2 cores of an Intel Xeon at 2.1 GHz, no GPU.

    pip install -r requirements.txt

Run every command from this folder. Scripts write JSON to `results/`; the figure scripts read
only `results/`, so the stored data reproduce the figures without rerunning anything.

## Reproduce everything

    python run_static.py && python run_v3.py                         # exact variances, ~45 s
    python run_dynamic.py mc spsa && python run_extra.py ts spsa      # Monte Carlo + 1536 SPSA runs, ~4 min
    python run_finite_lower.py && python run_finite_lower_periodic.py # Theorem 4 constants, ~2 s
    python run_single_mode.py && python run_eps0_mc.py                # ~3 s
    python run_search_check.py                                        # ~2.5 min
    python make_figures.py && python make_figures_v3.py               # figures -> figs/
    python quantum/qiskit_verify.py && python quantum/pennylane_verify.py
    SEEDS=8 python quantum/qiskit_vqa_poisson.py

Rerunning from scratch reproduces the stored `results/*.json` exactly (relative differences
<= 2e-12 from floating-point rounding).

## Files

| Script | Output | Paper |
|---|---|---|
| `vpde.py` | engine: problem classes, exact single-shot variances, delta-method cost variance, cancellation-free gap, competitor search (both signs), bounds | all |
| `run_static.py` | R1 Poisson, R2 robustness, R3 energy vs LS/advection, R4 dimension, R5 variable coefficients, R7 Fourier escape, R8 attenuation, R10 anatomy | Figs. 1, 2a, 4; Figs. S1-S3, S5; Tables S2, S3 |
| `run_v3.py` | R11 two-sided bounds, R12 direct numerator, R13 global noise bounds | Figs. 3, 5 |
| `run_dynamic.py mc` / `spsa` | R1_montecarlo (exact outcome sampling), R9 SPSA (5 budgets x 8 grids x 32 seeds) | Figs. 2b, 6; Table S4 |
| `run_extra.py ts` / `spsa` | R6 time stepping, R9b SPSA with S = 1000 N^2 (8 grids x 32 seeds) | Fig. S4, Fig. 6b |
| `run_finite_lower.py` | R14: K1, K2 of Theorem 4 for Dirichlet Poisson | Theorem 5(iii) |
| `run_finite_lower_periodic.py` | R15: K1, K2 for periodic energy and LS | Theorem 6 |
| `run_single_mode.py` | R16: single-|k| data, Fourier denominator | Theorem 6, SM S2 |
| `run_eps0_mc.py` | R17: threshold eps_0 and finite-shot Monte Carlo | Table S1 |
| `run_search_check.py` | R18: competitor search vs optimisation over mode combinations | Sec. 4 Method, SM S2 |
| `run_allocation.py` | allocation gains (printed) | Proposition 2 |
| `make_figures.py`, `make_figures_v3.py` | `figs/*.pdf` | all figures |
| `quantum/` | Qiskit and PennyLane circuits, verification, VQA (see `quantum/README.md`) | Fig. 7, SM S4 |

## Determinism and seeds

* Exact computations are deterministic. Variable-coefficient eigenvectors use `eigsh` with the fixed
  start vector (1, ..., 1), and the competitor search evaluates both signs of every direction.
* Poisson Monte Carlo: seed n (number of qubits). Finite-shot Monte Carlo: seed 1.
* SPSA: seeds s = 0..31, generator seed 1000 n + s + 7919 floor(log10 S).
* Competitor-search check: seed 0, 30 Nelder-Mead starts.
* Qiskit VQA: s = 0..7 (`SEEDS=8`), SPSA seed 7919 n + 31 s, initial perturbation seed 1000 n + s.

## Fit ranges for exponents

Least-squares slope of log S against log N: largest 5 grids (R11, R12), largest 6 (Table S3),
largest 3 (dimension series), largest 4 (single mode), full range (Table S2, Poisson,
variable coefficients), N = 256..2048 (time stepping).
