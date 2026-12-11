"""Variance reduction by optimal shot allocation at the solution (Proposition 1 of the paper).
Prints (m+r) * sum(c_i) / (sum sqrt(c_i))^2 for the Sato, periodic-energy and periodic-LS schemes."""
import numpy as np
from vpde import DirichletEnergy, Periodic, cost_and_var


def gain(p, psi):
    C, V, D = cost_and_var(p, psi)
    n, vn = p.numerator(psi)
    cs = [(C / D) ** 2 * d * d * var for (d, mu, var) in p.terms(psi)]
    if isinstance(p, Periodic) and p.cost == "ls" and p.numerator_scheme == "shift":
        o = [psi @ p.f, np.roll(psi, 1) @ p.f, np.roll(psi, -1) @ p.f]
        cs += [(2 * C / n) ** 2 * c * c * (1 - oo * oo) for c, oo in zip((p.al, p.be, p.ga), o)]
    else:
        cs += [(2 * C / n) ** 2 * vn]
    cs = np.array(cs)
    return len(cs) * cs.sum() / np.sqrt(cs).sum() ** 2, len(cs)


def fper(N):
    x = np.arange(N) / N
    return 1 + np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)


if __name__ == "__main__":
    for N in (16, 256, 4096):
        P = DirichletEnergy(N, np.ones(N)); E = Periodic(N, fper(N), cost="energy"); L = Periodic(N, fper(N), cost="ls")
        print(N, "Sato %.2f (%d terms)" % gain(P, P.psi_star), "periodic energy %.2f (%d)" % gain(E, E.psi_star),
              "periodic LS %.2f (%d)" % gain(L, L.psi_star))
