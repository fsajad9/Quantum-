"""K1, K2 of Theorem 4 for the periodic problem (P2, v=0), energy and least-squares costs with
shift tests, at the competitor of Lemma 3; certified failure probability at S = S_G/2."""
import json
import numpy as np
from vpde import Periodic, cost_and_var, lemma_direction, gap_ratio
from run_finite_lower import fail_bound


def fper(N):
    x = np.arange(N) / N
    return 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)


def consts(p, eps, MD, MN):
    psis = p.psi_star
    _, psie = gap_ratio(p, lemma_direction(p), eps)
    Cs, Vs, Ds = cost_and_var(p, psis)
    ns, _ = p.numerator(psis)
    Ce, Ve, De = cost_and_var(p, psie)
    G = (Ce - Cs) / abs(Cs)
    Wt = (Vs + Ve) / Cs ** 2
    Mxi = mD = mN = Rd = Rn = 0
    for psi in (psis, psie):
        C, V, D = cost_and_var(p, psi)
        n, vn = p.numerator(psi)
        x = n * n * Ds / (ns * ns * D)
        sD = sum(d * d * v for d, mu, v in p.terms(psi))
        s = np.sqrt(Ds / (ns * ns * D))
        Mxi += x * MD / D + 2 * np.sqrt(x) * MN * s
        mD = max(mD, MD / D); mN = max(mN, MN * s)
        Rd = max(Rd, sD / D ** 2); Rn = max(Rn, vn * Ds / (ns * ns * D))
    return dict(N=p.N, G=G, W=Wt, K1=max(Mxi, mD, mN) / Wt, K2=max(Rd, Rn) / Wt)


if __name__ == "__main__":
    rows = []
    for cost in ("energy", "ls"):
        for n in range(3, 15 if cost == "energy" else 13):
            N = 2 ** n
            p = Periodic(N, fper(N), c=1.0, cost=cost)
            al = p.al
            if cost == "energy":
                MD, MN = 2 * 2.0, 2.0                     # d1 = -2, outcomes +-1; Hadamard numerator
            else:
                MD, MN = 2 * (4 * al + 2), 2 * (al + 2)   # d = (-4 al, 2); numerator weights (al, 1, 1)
            for eps in (1e-3, 1e-4, 1e-5):
                c = consts(p, eps, MD, MN)
                pf, ok = fail_bound(c, 0.5, 0.05, 0.01)
                c.update(cost=cost, eps=eps, pfail_bound=float(pf), valid=bool(ok))
                rows.append(c)
                print(f"{cost:6s} N={N:5d} eps={eps:.0e} G={c['G']:.2e} K1={c['K1']:.3e} K2={c['K2']:.3f} "
                      f"N^2*K1={c['K1']*N*N:.2f} P(fail at S_G/2)>={pf:.3f} valid={ok}")
    json.dump(rows, open("results/R15_finite_lower_periodic.json", "w"), indent=1)
