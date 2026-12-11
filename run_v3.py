"""Experiments added in v3 of the paper:
R11  two-sided resolution theorem: lower bound (Thm 1), simulated, upper bound (Thm 2)
R12  escape with Fourier-basis denominator and direct numerator-state measurement
R13  global spectral-shift sensitivity bounds (Theorem 5)
"""
import json, os
import numpy as np
from vpde import (Z95, DirichletEnergy, Periodic, VariableCoeff, cost_and_var,
                  worst_shots, fit_slope)

os.makedirs("results", exist_ok=True)
EPS = 1e-3
dump = lambda name, obj: json.dump(obj, open(f"results/{name}.json", "w"), indent=1)


def two_sided(p, KD, s, Kn, wnorm2):
    Cs, Vs, Ds = cost_and_var(p, p.psi_star)
    ns, _ = p.numerator(p.psi_star)
    lam1, lam2 = p.lam12
    rho = lam2 / lam1
    tau = wnorm2 / ns ** 2
    Pi = tau * Ds / lam1
    Gam = KD * Ds ** (s - 2) + 4 * Kn / ns ** 2
    R = Vs / Cs ** 2
    z2 = Z95 ** 2
    return {"N": p.N, "lower": z2 * R / (rho * EPS) ** 2, "sim": worst_shots(p, EPS)[0],
            "upper": 6 * z2 * Pi ** 2 * Gam / EPS ** 2, "Pi": Pi, "tau": tau, "Gamma": Gam, "R": R, "rho": rho}


def fper(N):
    x = np.arange(N) / N
    return 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)


R11 = {}
fam = {
    "Poisson, energy (Sato)": lambda N: (DirichletEnergy(N, np.ones(N)), 5.0, 1.0, 1.0, None),
    "periodic, energy (shift)": lambda N: (Periodic(N, fper(N), c=1.0, cost="energy"), 4.0, 1.0, 1.0, None),
    "periodic, LS (shift)": lambda N: (Periodic(N, fper(N), c=1.0, cost="ls"), None, 0.5, None, "ls"),
    "variable coeff., split": lambda N: (VariableCoeff(N, np.ones(N), lambda x: 1 + 0.5 * np.sin(2 * np.pi * x), scheme="split"), 6 * 1.5 ** 2, 0.0, 1.0, None),
}
for name, mk in fam.items():
    rows = []
    nmax = 13 if "LS" in name or "split" in name else 15
    for n in range(4, nmax):
        N = 2 ** n
        p, KD, s, Kn, tag = mk(N)
        wn2 = 1.0
        if tag == "ls":
            KD, Kn = 16 * (p.al ** 2 + 1), p.al ** 2 + 2
            wn2 = float(np.linalg.norm(p.w) ** 2)
        rows.append(two_sided(p, KD, s, Kn, wn2))
    Ns = [r["N"] for r in rows]
    R11[name] = {"rows": rows, "slopes": {k: fit_slope(Ns[-5:], [r[k] for r in rows][-5:]) for k in ("lower", "sim", "upper")}}
    print(name, R11[name]["slopes"], "upper/sim", rows[-1]["upper"] / rows[-1]["sim"], "sim/lower", rows[-1]["sim"] / rows[-1]["lower"])
dump("R11_twosided", R11)

R12 = {}
for label, kw in (("LS: shift den., shift num.", dict(scheme="shift", numerator="shift")),
                  ("LS: Fourier den., shift num.", dict(scheme="spectral", numerator="shift")),
                  ("LS: Fourier den., direct num.", dict(scheme="spectral", numerator="direct")),
                  ("energy: Fourier den.", dict(scheme="spectral", numerator="shift", cost="energy"))):
    rows = []
    for n in range(3, 13):
        N = 2 ** n
        kk = dict(kw); cost = kk.pop("cost", "ls")
        p = Periodic(N, fper(N), c=1.0, cost=cost, **kk)
        S, _ = worst_shots(p, EPS, K=min(N // 2, 256))
        Cs, Vs, Ds = cost_and_var(p, p.psi_star)
        ow = float(p.psi_star @ p.w / np.linalg.norm(p.w))
        rows.append({"N": N, "S": S, "o_w": ow})
    sl = fit_slope([r["N"] for r in rows][-5:], [r["S"] for r in rows][-5:])
    R12[label] = {"rows": rows, "slope": sl}
    print(label, "slope %.2f" % sl, "S first/last %.3e %.3e" % (rows[0]["S"], rows[-1]["S"]), "o_w %.4f" % rows[-1]["o_w"])
dump("R12_direct", R12)

R13 = {}
for N in (16, 64, 1024):
    p = DirichletEnergy(N, np.ones(N))
    lam, Q = np.linalg.eigh(p.A.toarray())
    c = Q.T @ p.psi_star; u = 1 / lam; pi = c ** 2; l1 = lam[0]
    PP = pi[:, None] * pi[None, :]
    g = float(np.sqrt(0.5 * np.sum(PP * (u[:, None] - u[None, :]) ** 2)))
    rows = []
    for t in np.logspace(-4, 2, 61):
        eta = t * l1
        f = 1 / (1 + eta * u)
        I = 0.5 * np.sum(PP * (f[:, None] - f[None, :]) ** 2) / (pi @ f ** 2)
        rows.append({"eta_over_lam1": float(t), "ratio": float(I / (eta * g) ** 2),
                     "lo": float((1 + t) ** -4), "hi": float((1 + t) ** 2)})
    R13[str(N)] = {"g": g, "lam1": float(l1), "theta": g * float(l1), "rows": rows}
    print("N", N, "theta", g * l1)
dump("R13_noise_global", R13)
