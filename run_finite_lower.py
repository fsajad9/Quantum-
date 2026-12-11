"""Constants K1, K2 of the finite-shot lower bound (Theorem 4 / Corollary 5) for the Dirichlet
Poisson problem with the Sato decomposition, evaluated at the competitor psi_eps of Lemma 2,
and the resulting guaranteed failure probability at S = theta * S_G."""
import json
import numpy as np
from scipy.stats import norm
from vpde import DirichletEnergy, cost_and_var, lemma_direction, gap_ratio, Z95

MD, MN = 6.0, 2.0


def consts(p, eps):
    psis = p.psi_star
    _, psie = gap_ratio(p, lemma_direction(p), eps)
    Cs, Vs, Ds = cost_and_var(p, psis)
    ns, _ = p.numerator(psis)
    out = {}
    Ws = Vs / Cs ** 2
    Ce, Ve, De = cost_and_var(p, psie)
    We = Ve / Cs ** 2
    G = (Ce - Cs) / abs(Cs)
    Wt = Ws + We
    Mxi, mD, mN, Rd, Rn = 0, 0, 0, 0, 0
    for psi in (psis, psie):
        C, V, D = cost_and_var(p, psi)
        n, vn = p.numerator(psi)
        x = n * n * Ds / (ns * ns * D)
        sD = sum(d * d * v for d, mu, v in p.terms(psi))
        s = np.sqrt(Ds / (ns * ns * D))
        Mxi += x * MD / D + 2 * np.sqrt(x) * MN * s
        mD = max(mD, MD / D); mN = max(mN, MN * s)
        Rd = max(Rd, sD / D ** 2); Rn = max(Rn, vn * Ds / (ns * ns * D))
    K1 = max(Mxi, mD, mN) / Wt
    K2 = max(Rd, Rn) / Wt
    return dict(N=p.N, G=G, W=Wt, K1=K1, K2=K2)


def fail_bound(c, theta, delta, eta):
    z = norm.ppf(1 - delta)
    ell = np.log(8 / eta)
    G, K1, K2 = c["G"], c["K1"], c["K2"]
    kap = np.sqrt(ell) / (z * np.sqrt(theta))
    u = G * kap
    bmax = np.sqrt(2 * K2) * u + 2 / 3 * K1 * u * u
    r_over_G = 16 * G * kap ** 2 * (np.sqrt(2 * K2) + 2 / 3 * K1 * u) ** 2
    be = 0.4748 * K1 * G / (z * np.sqrt(theta))
    pf = norm.sf(z * np.sqrt(theta) * (1 + r_over_G)) - be - eta
    return pf, bmax <= 0.5


if __name__ == "__main__":
    rows = []
    for n in range(2, 17, 2):
        N = 2 ** n
        if N < 4:
            continue
        p = DirichletEnergy(N, np.ones(N))
        for eps in (1e-3, 1e-4, 1e-5):
            c = consts(p, eps)
            pf, ok = fail_bound(c, 0.5, 0.05, 0.01)
            c.update(eps=eps, pfail_bound=pf, valid=bool(ok))
            rows.append(c)
            print(f"N={N:6d} eps={eps:.0e} G={c['G']:.2e} K1={c['K1']:.2f} K2={c['K2']:.2f} "
                  f"P(fail at S_G/2) >= {pf:.3f} (target delta=0.05) valid={ok}")
    json.dump(rows, open("results/R14_finite_lower.json", "w"), indent=1)
