"""Static (single-solve) experiments R1-R5, R7, R8, R10. Writes results/*.json."""
import json, os, time
import numpy as np
from vpde import *

os.makedirs("results", exist_ok=True)
EPS = 1e-3
t0 = time.time()


def dump(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"), indent=1)
    print(f"[{time.time() - t0:6.1f}s] wrote {name}", flush=True)


def closed_form_poisson(N, eps, z=Z95, tight=True):
    Dst = 10 / (N * N + 2 * N + 2)
    fac = (2 - Dst) if tight else 1.0
    return z * z * fac * (N - 1) * (N - 2) * (N * N + 2 * N + 2) / (160 * (N + 1) * (N + 2) * eps ** 2)


# ---------------- R1: Poisson, energy, eps sweep, bounds -------------------
R1 = []
for n in range(3, 17):
    N = 2 ** n
    p = DirichletEnergy(N, np.ones(N))
    row = {"n": n, "N": N, "kappa": p.lam12[0] and float(4 / p.lam12[0])}
    for eps in (1e-2, 1e-3, 1e-4):
        S, k = worst_shots(p, eps, K=40)
        row[f"S_{eps:g}"] = S
        row[f"k_{eps:g}"] = int(k)
        row[f"S_lemma_{eps:g}"] = shots_for(p, lemma_direction(p), eps)
        row[f"bound_{eps:g}"] = theorem_bound(p, eps)
        row[f"closed_{eps:g}"] = closed_form_poisson(N, eps)
    R1.append(row)
dump("R1_poisson", R1)

# ---------------- R10: anatomy of the cancellation --------------------------
R10 = []
for n in range(3, 17):
    N = 2 ** n
    p = DirichletEnergy(N, np.ones(N))
    t = p.terms(p.psi_star)
    D = float(p.psi_star @ p.B_mul(p.psi_star))
    x = np.arange(N) / N
    f = 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    q = Periodic(N, f, cost="ls")
    tq = q.terms(q.psi_star)
    Dq = float(q.psi_star @ q.B_mul(q.psi_star))
    R10.append({"N": N, "one_minus_mu1": 1 - t[0][1], "one_minus_mu2": 1 - t[1][1], "D_energy": D,
                "var_energy": denominator_var(p, p.psi_star),
                "ls_one_minus_m1": 1 - tq[0][1], "ls_one_minus_m2": 1 - tq[1][1], "D_ls": Dq,
                "var_ls": denominator_var(q, q.psi_star)})
dump("R10_anatomy", R10)

# ---------------- R2: robustness to data and boundary conditions -----------
def rhs_family(N, kind, periodic=False, seed=0):
    x = (np.arange(N) / N) if periodic else (np.arange(1, N + 1) / (N + 1))
    if kind == "constant":
        return np.ones(N)
    if kind == "sine":
        return np.sin(np.pi * x) if not periodic else 1 + np.sin(2 * np.pi * x)
    if kind == "bump":
        return np.exp(-((x - 0.3) / 0.05) ** 2) + (0 if not periodic else 0.0)
    if kind == "random":
        rng = np.random.default_rng(seed)
        K = 10
        a = rng.standard_normal(K) / (1 + np.arange(K)) ** 2
        if periodic:
            ph = rng.uniform(0, 2 * np.pi, K)
            return 1 + sum(a[k] * np.cos(2 * np.pi * (k + 1) * x + ph[k]) for k in range(K))
        return sum(a[k] * np.sin(np.pi * (k + 1) * x) for k in range(K))
    if kind == "kink":
        return np.where(x < 0.5, 1.0, -0.5)
    raise ValueError(kind)


R2 = {"dirichlet": {}, "periodic_energy": {}, "periodic_ls": {}}
for kind in ("constant", "sine", "bump", "random", "kink"):
    rows = []
    for n in range(4, 15):
        N = 2 ** n
        p = DirichletEnergy(N, rhs_family(N, kind))
        rows.append({"N": N, "S": worst_shots(p, EPS)[0], "bound": theorem_bound(p, EPS), "bound_ref": refined_bound(p, EPS)})
    R2["dirichlet"][kind] = rows
for kind in ("sine", "random", "bump"):
    for cost, nmax in (("energy", 15), ("ls", 13)):
        rows = []
        for n in range(4, nmax):
            N = 2 ** n
            f = rhs_family(N, kind, periodic=True)
            if kind == "bump":
                f = 1 + np.exp(-((np.arange(N) / N - 0.3) / 0.05) ** 2)
            p = Periodic(N, f, c=1.0, cost=cost)
            rows.append({"N": N, "S": worst_shots(p, EPS)[0], "bound": theorem_bound(p, EPS), "bound_ref": refined_bound(p, EPS)})
        R2[f"periodic_{cost}"][kind] = rows
dump("R2_robustness", R2)

# ---------------- R3: energy vs least squares, c and advection sweeps ------
R3 = []
for c in (0.1, 1.0, 10.0):
    for v in (0.0, 5.0, 20.0, 50.0):
        for cost in ("energy", "ls"):
            if cost == "energy" and v != 0.0:
                continue
            rows = []
            for n in range(3, 14):
                N = 2 ** n
                x = np.arange(N) / N
                f = 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
                p = Periodic(N, f, c=c, v=v, cost=cost)
                rows.append({"N": N, "S": worst_shots(p, EPS)[0], "bound": theorem_bound(p, EPS), "bound_ref": refined_bound(p, EPS),
                             "kappa": float(np.sqrt(p.lamB.max() / p.lamB.min())) if cost == "ls" else float(p.lamB.max() / p.lamB.min())})
            R3.append({"c": c, "v": v, "cost": cost, "rows": rows})
dump("R3_energy_vs_ls", R3)

# ---------------- R4: dimension -------------------------------------------
R4 = {}
for d, N1s in ((1, [2 ** k for k in range(3, 15)]), (2, [8, 16, 32, 64, 128, 256]), (3, [4, 8, 16, 24, 32, 40])):
    rows = []
    for N1 in N1s:
        p = DirichletEnergyND(N1, d)
        S, _ = worst_shots(p, EPS, K=20)
        rows.append({"N1": N1, "N": N1 ** d, "S": S, "bound": theorem_bound(p, EPS), "bound_ref": refined_bound(p, EPS)})
        print("  dim", d, N1, f"{S:.3g}", flush=True)
    R4[str(d)] = rows
dump("R4_dimension", R4)

# ---------------- R5: variable coefficients, fused vs split ---------------
R5 = {}
coeffs = {"sin": lambda x: 1 + 0.5 * np.sin(2 * np.pi * x), "exp": lambda x: np.exp(3 * x),
          "const": lambda x: np.ones_like(x)}
for name, a in coeffs.items():
    for scheme in ("fused", "split"):
        rows = []
        for n in range(3, 14):
            N = 2 ** n
            x = np.arange(1, N + 1) / (N + 1)
            p = VariableCoeff(N, np.ones(N), a, scheme=scheme)
            rows.append({"N": N, "S": worst_shots(p, EPS, K=20)[0], "bound": theorem_bound(p, EPS), "bound_ref": refined_bound(p, EPS)})
        R5[f"{name}_{scheme}"] = rows
dump("R5_variable", R5)

# ---------------- R7: spectral measurement ---------------------------------
R7 = {}
for cost in ("energy", "ls"):
    for scheme in ("shift", "spectral"):
        rows = []
        for n in range(3, 17 if cost == "energy" else 13):
            N = 2 ** n
            x = np.arange(N) / N
            f = 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
            p = Periodic(N, f, c=1.0, cost=cost, scheme=scheme)
            ps = p.psi_star
            rel = denominator_var(p, ps) / float(ps @ p.B_mul(ps)) ** 2
            bd, bn = theorem_bound(p, EPS, parts=True)
            nn, vn = p.numerator(ps)
            rows.append({"N": N, "S": worst_shots(p, EPS)[0], "rel_var": rel, "rel_var_num": 4 * vn / nn ** 2,
                         "bound_den": bd, "bound_num": bn})
        R7[f"{cost}_{scheme}"] = rows
dump("R7_spectral", R7)

# ---------------- R8: attenuation noise == spectral shift ------------------
def shifted_infidelity(prob, beta):
    """Infidelity between the minimisers for B and B + beta I (same w)."""
    if isinstance(prob, Periodic):
        x = np.real(np.fft.ifft(np.fft.fft(prob.w) / (prob.lamB + beta)))
    else:
        import scipy.sparse as sp2
        import scipy.sparse.linalg as spla2
        x = spla2.spsolve(prob.A + beta * sp2.identity(prob.N, format="csc"), prob.b)
    x /= np.linalg.norm(x)
    return 1 - float(x @ prob.psi_star) ** 2


def g_coeff(prob):
    ps = prob.psi_star
    if isinstance(prob, Periodic):
        y = np.real(np.fft.ifft(np.fft.fft(ps) / prob.lamB))
    else:
        import scipy.sparse.linalg as spla2
        y = spla2.spsolve(prob.A, ps)
    y = y - (y @ ps) * ps
    return float(np.linalg.norm(y))


R8 = {"energy": [], "ls": []}
qs = np.logspace(-20, -1, 77)
for n in range(3, 13):
    N = 2 ** n
    pe = DirichletEnergy(N, np.ones(N))
    x = np.arange(N) / N
    f = 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    pl = Periodic(N, f, c=1.0, cost="ls")
    for key, p, c0 in (("energy", pe, 2.0), ("ls", pl, pl.d0)):
        inf = [shifted_infidelity(p, q * c0 / (1 - q)) for q in qs]
        g = g_coeff(p)
        # threshold q at which infidelity reaches EPS (interpolate in log space)
        li = np.log(np.maximum(inf, 1e-300))
        thr = float(np.exp(np.interp(np.log(EPS), li, np.log(qs)))) if max(inf) > EPS else None
        pred = float(np.sqrt(EPS) / (c0 * g))
        R8[key].append({"N": N, "q": qs.tolist(), "infid": inf, "g": g, "q_threshold": thr, "q_pred": pred})
dump("R8_noise", R8)
print("done", time.time() - t0)
