"""Single-mode data b ~ sin(2 pi x) for periodic least squares with a Fourier denominator
and shift-test numerator (Theorem 6, single-|k| case). Writes results/R16_single_mode.json."""
import json, numpy as np
from vpde import Periodic, worst_shots, cost_and_var, fit_slope, Z95

out = {}
Ns = [2 ** j for j in range(3, 13)]
for eps in [1e-3, 1e-5, 1e-7]:
    rows = []
    for N in Ns:
        x = np.arange(N) / N
        p = Periodic(N, np.sin(2 * np.pi * x), cost="ls", scheme="spectral")
        n, vn = p.numerator(p.psi_star)
        S, _ = worst_shots(p, eps)
        pm = Periodic(N, 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x), cost="ls", scheme="spectral")
        Sm, _ = worst_shots(pm, eps)
        rows.append(dict(N=N, S_single=S, S_multi=Sm, Rnum_star=4 * vn / n ** 2,
                         Rnum_pred=4 * 2 * np.sin(2 * np.pi / N) ** 2 / n ** 2))
    sl = fit_slope([r["N"] for r in rows[-4:]], [r["S_single"] for r in rows[-4:]])
    out[str(eps)] = dict(rows=rows, slope_single_tail=sl,
                         slope_Rnum=fit_slope([r["N"] for r in rows[-4:]], [r["Rnum_star"] for r in rows[-4:]]))
    print(eps, "tail slope single", round(sl, 2), "Rnum slope", round(out[str(eps)]["slope_Rnum"], 2))
    for r in rows:
        print(f'  N={r["N"]:5d} S1={r["S_single"]:.3e} Smulti={r["S_multi"]:.3e} Rnum*={r["Rnum_star"]:.3e} pred={r["Rnum_pred"]:.3e} S1*eps^2/N^2={r["S_single"]*eps**2/r["N"]**2:.3e} S1*eps/N^4={r["S_single"]*eps/r["N"]**4:.3e}')
json.dump(out, open("results/R16_single_mode.json", "w"), indent=1)
