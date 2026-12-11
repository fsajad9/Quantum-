"""Dynamic / sampling experiments: R1-MC (Monte Carlo ranking), R6 (time stepping),
R9 (full noisy SPSA optimisation)."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from vpde import *

os.makedirs("results", exist_ok=True)
t0 = time.time()


def dump(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"), indent=1)
    print(f"[{time.time() - t0:6.1f}s] wrote {name}", flush=True)


# --------------------------------------------------------------------------
# Sato sampling (exact outcome distributions)
# --------------------------------------------------------------------------
def sato_sample_cost(psi, b, S, rng, trials=None):
    """Sample the Sato energy-cost estimator with S shots per term.
    Returns an array of `trials` independent cost estimates (or a scalar)."""
    size = trials
    r = float(psi @ b)
    e, o = psi[0::2], psi[1::2]
    mu1 = 2 * float(e @ o)
    mu2 = 2 * float(o @ np.roll(e, -1))
    pp = (psi[0] + psi[-1]) ** 2 / 2
    pm = (psi[0] - psi[-1]) ** 2 / 2
    cl = lambda p: min(max(p, 0.0), 1.0)
    rh = 2 * rng.binomial(S, cl((1 + r) / 2), size) / S - 1
    m1 = 2 * rng.binomial(S, cl((1 + mu1) / 2), size) / S - 1
    m2 = 2 * rng.binomial(S, cl((1 + mu2) / 2), size) / S - 1
    probs = np.clip([pm, pp, 1 - pp - pm], 0, 1)
    probs = probs / probs.sum()
    cnt = rng.multinomial(S, probs, size=size)
    m3 = (cnt[..., 1] - cnt[..., 0]) / S
    D = 2 - m1 - m2 + m3
    return -0.5 * rh ** 2 / D, D


def mc_ranking(n, eps=1e-3, trials=20000, seed=0):
    rng = np.random.default_rng(seed + n)
    N = 2 ** n
    p = DirichletEnergy(N, np.ones(N))
    S_pred, k = worst_shots(p, eps)
    v = lemma_direction(p) if k < 0 else p.low_modes(k + 1)[k]
    _, psi_e = gap_ratio(p, v, eps)
    out = []
    for f in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
        S = int(round(f * S_pred))
        Cs, _ = sato_sample_cost(p.psi_star, p.b, S, rng, trials)
        Ce, _ = sato_sample_cost(psi_e, p.b, S, rng, trials)
        out.append({"factor": f, "S": S, "success": float(np.mean(Cs < Ce))})
    return {"n": n, "N": N, "S_pred": S_pred, "points": out}


# --------------------------------------------------------------------------
# R6: implicit time stepping, heat equation, total shots
# --------------------------------------------------------------------------
def time_stepping(args):
    n, cost = args
    N = 2 ** n
    h = 1.0 / N
    T = 0.1
    x = np.arange(N) * h
    u = 1.5 + np.sin(2 * np.pi * x) + 0.5 * np.cos(6 * np.pi * x)
    rows = []
    for delta in np.logspace(-3, 3, 37):
        steps = int(np.ceil(T / (delta * h * h)))
        p = HeatStep(N, u, delta, cost=cost)
        # S(eps) is computed at a reference eps and rescaled as eps^-2 (exact to O(eps)):
        S_ref, _ = worst_shots(p, 1e-3)
        S_ref_small, _ = worst_shots(p, 1e-5)
        rows.append({"delta": float(delta), "steps": steps, "S_1e-3": S_ref, "S_1e-5": S_ref_small})
    return {"n": n, "N": N, "cost": cost, "rows": rows}


# --------------------------------------------------------------------------
# R9: SPSA optimisation with full outcome sampling
# --------------------------------------------------------------------------
K_MODES = 8


def spsa_run(args):
    n, S, seed, iters = args
    rng = np.random.default_rng(1000 * n + seed + int(np.log10(S)) * 7919)
    N = 2 ** n
    p = DirichletEnergy(N, np.ones(N))
    j = np.arange(1, N + 1)
    K = min(K_MODES, N // 2)        # only N/2 odd sine modes are independent on N points
    Bm = np.stack([np.sin((2 * k + 1) * np.pi * j / (N + 1)) for k in range(K)], 1)
    Bm /= np.linalg.norm(Bm, axis=0)
    state = lambda th: (lambda v: v / np.linalg.norm(v))(Bm @ th)
    th = np.zeros(K); th[0] = 1.0
    extra = 0
    capped = 0
    evals = 0                      # cost evaluations repeated because the estimated denominator was <= 0
    nonpos = 0

    def measure(psi):
        """Shot-based cost estimate; an estimate with non-positive denominator is discarded and the
        cost is measured again with fresh shots (the repetition is counted)."""
        nonlocal extra, nonpos, capped, evals
        evals += 1
        for _ in range(50):
            C, D = sato_sample_cost(psi, p.b, S, rng)
            if D > 0:
                return C
            nonpos += 1; extra += 1
        capped += 1
        return 0.0                 # C <= 0 always, so 0 is the worst possible value: never attractive

    # step-size scale from measurements only (no knowledge of C*): median |C| of 20 estimates at th0
    scale = float(np.median([abs(measure(state(th))) for _ in range(20)])) + 1e-300
    a0, c0, A0 = 0.05, 0.02, 100
    avg = np.zeros(K); cnt = 0
    for k in range(iters):
        ak = a0 / (k + 1 + A0) ** 0.602
        ck = c0 / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], K)
        Cp = measure(state(th + ck * d))
        Cm = measure(state(th - ck * d))
        g = np.clip((Cp - Cm) / (2 * ck) / scale, -1e3, 1e3) * d
        th = th - ak * g
        nt = np.linalg.norm(th)
        th = th / nt if np.isfinite(nt) and nt > 0 else np.eye(K)[0]
        if k >= iters // 2:
            avg += th; cnt += 1
    psi = state(avg / cnt)
    return {"n": n, "S": S, "seed": seed, "infid": float(1 - (psi @ p.psi_star) ** 2),
            "nonpos_frac": nonpos / (2 * iters + 20), "extra_evals": extra, "capped": capped,
            "shots_per_eval_rel": (evals + extra) / evals, "K": K}


if __name__ == "__main__":
    what = sys.argv[1:] or ["mc", "time", "spsa"]
    if "mc" in what:
        res = [mc_ranking(n) for n in range(3, 11)]
        for r in res:
            print(r["n"], [(q["factor"], round(q["success"], 3)) for q in r["points"]], flush=True)
        dump("R1_montecarlo", res)
    if "time" in what:
        with Pool(2) as pool:
            res = pool.map(time_stepping, [(n, c) for c in ("energy", "ls") for n in range(3, 12)])
        dump("R6_timestepping", res)
    if "spsa" in what:
        jobs = [(n, S, s, 3000) for n in range(3, 11) for S in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8)
                for s in range(32)]
        with Pool(2) as pool:
            res = pool.map(spsa_run, jobs, chunksize=4)
        floor = {}
        for n in range(3, 11):
            N = 2 ** n
            p = DirichletEnergy(N, np.ones(N))
            j = np.arange(1, N + 1)
            Bm = np.stack([np.sin((2 * k + 1) * np.pi * j / (N + 1)) for k in range(min(K_MODES, N // 2))], 1)
            P = Bm @ np.linalg.lstsq(Bm, p.psi_star, rcond=None)[0]
            floor[str(N)] = float(1 - (P @ p.psi_star) ** 2 / (P @ P))
        dump("R9_spsa", {"runs": res, "ansatz_floor": floor})
