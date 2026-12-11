"""(i) Threshold eps_0(delta) of Theorem 6 (finite shots) by bisection on the certified failure bound,
(ii) Monte Carlo failure probability at S = S_G/2 with exact Bernoulli shot sampling, compared with the
Gaussian prediction and the certified bound. Writes results/R17_eps0_mc.json."""
import json, numpy as np
from scipy.stats import norm
from vpde import Periodic, cost_and_var, lemma_direction, gap_ratio
from run_finite_lower_periodic import fper, consts
from run_finite_lower import fail_bound

DELTA, ETA, THETA = 0.05, 0.01, 0.5
z = norm.ppf(1 - DELTA)

def mk(N, cost):
    p = Periodic(N, fper(N), c=1.0, cost=cost)
    al = p.al
    MD, MN = (4.0, 2.0) if cost == "energy" else (2 * (4 * al + 2), 2 * (al + 2))
    return p, MD, MN

def eps0(cost, Ns):
    lo, hi = 1e-10, 1e-2
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        ok = True
        for N in Ns:
            p, MD, MN = mk(N, cost)
            c = consts(p, mid, MD, MN)
            pf, val = fail_bound(c, THETA, DELTA, ETA)
            if not (val and pf > DELTA):
                ok = False; break
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo

def tests(p, psi):
    """list of (weight, mean) for the +-1 tests: denominator terms then numerator tests."""
    den = [(d, mu) for d, mu, v in p.terms(psi)]
    f = p.f
    if p.cost == "energy":
        num = [(1.0, float(psi @ f))]
    else:
        num = [(p.al, float(psi @ f)), (p.be, float(np.roll(psi, 1) @ f)), (p.ga, float(np.roll(psi, -1) @ f))]
    return den, num

def sample_cost(p, psi, S, R, rng):
    den, num = tests(p, psi)
    D = np.full(R, p.d0, dtype=float)
    for d, mu in den:
        k = rng.binomial(S, (1 + mu) / 2, size=R)
        D += d * (2 * k / S - 1)
    n = np.zeros(R)
    for a, mu in num:
        k = rng.binomial(S, (1 + mu) / 2, size=R)
        n += a * (2 * k / S - 1)
    return -p.omega * n * n / D, D

def mc(cost, N, eps, R=20000, seed=1):
    p, MD, MN = mk(N, cost)
    c = consts(p, eps, MD, MN)
    SG = z * z * c["W"] / c["G"] ** 2
    S = int(np.ceil(THETA * SG))
    if S > 9e18:
        return None
    rng = np.random.default_rng(seed)
    _, psie = gap_ratio(p, lemma_direction(p), eps)
    Cs, Ds = sample_cost(p, p.psi_star, S, R, rng)
    Ce, De = sample_cost(p, psie, S, R, rng)
    fail = np.mean((Ce <= Cs) | (Ds <= 0) | (De <= 0))
    pf, val = fail_bound(c, THETA, DELTA, ETA)
    return dict(cost=cost, N=N, eps=eps, S=S, SG=SG, mc_fail=float(fail), mc_se=float(np.sqrt(fail * (1 - fail) / R)),
                gauss=float(norm.sf(z * np.sqrt(THETA))), certified=float(pf) if val else None)

if __name__ == "__main__":
    out = {}
    for cost, Ns in (("energy", [2 ** j for j in range(3, 15)]), ("ls", [2 ** j for j in range(3, 13)])):
        e0 = eps0(cost, Ns)
        C = lambda N, e: (lambda p, MD, MN: consts(p, e, MD, MN))(*mk(N, cost))
        gbar = max(C(N, 1e-8)["G"] / 1e-8 for N in Ns)
        cs = [C(N, e0) for N in Ns]
        out[cost] = dict(eps0=e0, gbar=gbar, K1max=max(c["K1"] for c in cs), K2max=max(c["K2"] for c in cs))
        print(cost, out[cost])
    rows = []
    for cost, Ns, epss in (("energy", [8, 32, 128, 512, 2048], [1e-2, 1e-3, 1e-5]), ("ls", [8, 16, 32, 64], [1e-2, 1e-3, 1e-6])):
        for N in Ns:
            for eps in epss:
                r = mc(cost, N, eps)
                if r is None: continue
                rows.append(r); print(r)
    out["mc"] = rows
    json.dump(out, open("results/R17_eps0_mc.json", "w"), indent=1)
