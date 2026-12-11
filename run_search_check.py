"""Does maximising S(psi) over general linear combinations of the K lowest modes exceed the
eigenvector search used in the paper? Multistart Nelder-Mead/L-BFGS on the unit sphere of span(U)."""
import json, numpy as np
from scipy.optimize import minimize
from vpde import DirichletEnergy, Periodic, worst_shots, shots_for
rng = np.random.default_rng(0)
rows = []
def fper(N):
    x = np.arange(N) / N; return 1 + np.sin(2*np.pi*x) + 0.5*np.cos(4*np.pi*x)
cases = [("Poisson energy", lambda N: DirichletEnergy(N, np.ones(N))),
         ("periodic LS shift", lambda N: Periodic(N, fper(N), cost="ls")),
         ("periodic energy shift", lambda N: Periodic(N, fper(N), cost="energy"))]
for name, mk in cases:
    for N in (64, 256):
        p = mk(N); eps = 1e-3
        S0, _ = worst_shots(p, eps)
        U = p.low_modes(12)
        f = lambda a: -np.log(shots_for(p, a @ U, eps)) if np.linalg.norm(a @ U - (a @ U @ p.psi_star) * p.psi_star) > 1e-9 else 0.0
        best = 0
        for _ in range(30):
            r = minimize(f, rng.standard_normal(len(U)), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10))
            best = max(best, np.exp(-r.fun))
        rows.append(dict(case=name, N=N, S_eig=S0, S_comb=best, ratio=best / S0))
        print(rows[-1])
json.dump(rows, open("results/R18_search_check.json", "w"), indent=1)
