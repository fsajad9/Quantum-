import json, time, numpy as np
from multiprocessing import Pool
from vpde import *
from run_dynamic import spsa_run, dump

def ts(args):
    n, cost = args
    N = 2 ** n; h = 1.0 / N; T = 0.1
    x = np.arange(N) * h
    u = 1.5 + np.sin(2 * np.pi * x) + 0.5 * np.cos(6 * np.pi * x)
    out = {"n": n, "N": N, "cost": cost, "rows": []}
    for delta in np.logspace(-3, 0, 25):          # accuracy constraint dt <= dx^2
        dt = delta * h * h
        if dt > T:
            continue
        steps = int(np.ceil(T / dt))
        p = HeatStep(N, u, delta, cost=cost)
        row = {"delta": float(delta), "steps": steps}
        for rule, eps in (("fixed", 1e-3), ("rw", 1e-2 / steps), ("lin", 1e-2 / steps ** 2)):
            S, _ = worst_shots(p, eps)
            row[rule] = {"eps": eps, "S_step": S, "total": steps * S}
        out["rows"].append(row)
    return out

if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["ts", "spsa"]
    if "ts" in what:                               # R6: implicit time stepping (about 1 min)
        with Pool(2) as pool:
            res = pool.map(ts, [(n, c) for c in ("energy", "ls") for n in range(3, 12)])
        dump("R6_timestepping", res)
    if "spsa" in what:                             # R9b: S = 1000 N^2, 32 seeds per N (long)
        jobs = [(n, int(1000 * 4 ** n), s, 3000) for n in range(3, 11) for s in range(32)]
        with Pool(2) as pool:
            r9b = pool.map(spsa_run, jobs, chunksize=2)
        dump("R9b_spsa_scaled", r9b)
