"""Engine for shot-cost analysis of term-wise variational PDE solvers.

Everything is O(N) per state (vectorised), so grids up to N ~ 2^16 are cheap.

A *problem* provides
  B_mul(x)        : x -> B x  (B symmetric positive definite)
  omega           : cost prefactor, C = -omega n^2 / D
  psi_star        : normalised minimiser
  numerator(psi)  -> (n, var_n)   per-shot variance of the numerator estimator
  terms(psi)      -> list of (d_j, mu_j, var_j) per-shot, for D = d0 + sum d_j mu_j
  low_modes(K)    -> array (K, N) of low eigenvectors of B (competitor directions)
  lam12           : (lambda_(1), lambda_(2)) of B
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Z95 = 1.6448536269514722


# --------------------------------------------------------------------------
# generic quantities
# --------------------------------------------------------------------------
def denominator_var(prob, psi):
    return sum(d * d * v for d, mu, v in prob.terms(psi))


def denominator_val(prob, psi):
    return prob.d0 + sum(d * mu for d, mu, v in prob.terms(psi))


def cost_and_var(prob, psi):
    """Cost value and delta-method per-shot variance (numerator included)."""
    n, var_n = prob.numerator(psi)
    D = float(psi @ prob.B_mul(psi))
    C = -prob.omega * n * n / D
    dC_dn = -2 * prob.omega * n / D
    V = dC_dn ** 2 * var_n + (C / D) ** 2 * denominator_var(prob, psi)
    return C, V, D


def gap_ratio(prob, v, eps):
    """(C(psi_eps) - C*) / |C*|, exact and cancellation-free (Lemma 2 identity)."""
    ps = prob.psi_star
    v = v - (v @ ps) * ps
    v = v / np.linalg.norm(v)
    s, c = np.sqrt(eps), np.sqrt(1 - eps)
    Bps, Bv = prob.B_mul(ps), prob.B_mul(v)
    a, b, g = ps @ Bps, ps @ Bv, v @ Bv
    den = a * (c * c * a + 2 * c * s * b + s * s * g)
    return s * s * (a * g - b * b) / den, c * ps + s * v


def shots_for(prob, v, eps, z=Z95, include_competitor_var=True):
    C_s, V_s, _ = cost_and_var(prob, prob.psi_star)
    gr, psi_e = gap_ratio(prob, v, eps)
    if gr <= 0:
        return np.inf
    V = V_s
    if include_competitor_var:
        V = V + cost_and_var(prob, psi_e)[1]
    return z * z * V / (gr * abs(C_s)) ** 2


def lemma_direction(prob):
    """Unit v in span{u1, u2} orthogonal to psi* (Lemma 2)."""
    U = prob.low_modes(2)
    ps = prob.psi_star
    co = U @ ps
    v = co[1] * U[0] - co[0] * U[1]
    if np.linalg.norm(v) < 1e-14:
        v = U[1]
    return v / np.linalg.norm(v)


def worst_shots(prob, eps, K=40, z=Z95):
    """Max over +-(lemma direction) and +-(each of the K lowest eigen-directions of B).
    Both signs are needed: psi_eps = sqrt(1-eps) psi* + sqrt(eps) v depends on the sign of v."""
    best, which = -np.inf, None
    cands = [(-1, lemma_direction(prob))] + list(enumerate(prob.low_modes(K)))
    for k, u in cands:
        if k >= 0 and abs(u @ prob.psi_star) > 1 - 1e-10:
            continue
        for sg in (1.0, -1.0):
            S = shots_for(prob, sg * u, eps, z)
            if np.isfinite(S) and S > best:
                best, which = S, k
    return best, which


def theorem_bound(prob, eps, z=Z95, parts=False):
    """Right-hand side of Theorem 1: z^2 (R_den + R_num) / (eps^2 rho^2),
    R_den = sum d_j^2 sigma_j^2 / D*^2,  R_num = 4 var_n / n*^2 (competitor variance dropped)."""
    ps = prob.psi_star
    D = float(ps @ prob.B_mul(ps))
    n, var_n = prob.numerator(ps)
    l1, l2 = prob.lam12
    rho = l2 / l1
    R_den = denominator_var(prob, ps) / D ** 2
    R_num = 4 * var_n / n ** 2
    if parts:
        return z * z * R_den / (eps * rho) ** 2, z * z * R_num / (eps * rho) ** 2
    return z * z * (R_den + R_num) / (eps ** 2 * rho ** 2)


# --------------------------------------------------------------------------
# 1D Dirichlet Laplacian, energy cost, Sato decomposition
# --------------------------------------------------------------------------
def sato_terms_1d(psi):
    """Sato decomposition A = 2I - O1 - O2 + O3 of tridiag(-1,2,-1) (Dirichlet).
    Returns [(d, mu, var)]."""
    N = psi.size
    e, o = psi[0::2], psi[1::2]
    mu1 = 2 * np.dot(e, o)
    mu2 = 2 * np.dot(o, np.roll(e, -1))        # pairs (2k+1, 2k+2 mod N)
    mu3 = 2 * psi[-1] * psi[0]
    sq3 = psi[-1] ** 2 + psi[0] ** 2            # <O3^2>
    return [(-1.0, mu1, 1 - mu1 ** 2), (-1.0, mu2, 1 - mu2 ** 2), (1.0, mu3, sq3 - mu3 ** 2)]


class DirichletEnergy:
    """-u'' = f on (0,1), Dirichlet, N interior points, scaled A = tridiag(-1,2,-1)."""

    def __init__(self, N, f):
        self.N = N
        self.omega = 0.5
        self.d0 = 2.0
        self.A = sp.diags([-np.ones(N - 1), 2 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1], format="csc")
        self.b = f / np.linalg.norm(f)
        x = spla.spsolve(self.A, self.b)
        self.psi_star = x / np.linalg.norm(x)
        j = np.arange(1, 3)
        lam = 4 * np.sin(j * np.pi / (2 * (N + 1))) ** 2
        self.lam12 = (lam[0], lam[1])

    def B_mul(self, x):
        return self.A @ x

    def numerator(self, psi):
        n = float(psi @ self.b)
        return n, 1 - n * n

    def terms(self, psi):
        return sato_terms_1d(psi)

    def low_modes(self, K):
        N = self.N
        i = np.arange(1, N + 1)
        K = min(K, N)
        U = np.array([np.sin(j * np.pi * i / (N + 1)) for j in range(1, K + 1)])
        return U / np.linalg.norm(U, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# d-dimensional Dirichlet Laplacian, energy cost, Sato per coordinate
# --------------------------------------------------------------------------
class DirichletEnergyND:
    def __init__(self, N1, d, f=None):
        self.N1, self.d, self.N = N1, d, N1 ** d
        self.omega, self.d0 = 0.5, 2.0 * d
        A1 = sp.diags([-np.ones(N1 - 1), 2 * np.ones(N1), -np.ones(N1 - 1)], [-1, 0, 1], format="csr")
        I1 = sp.identity(N1, format="csr")
        A = None
        for ax in range(d):
            mats = [I1] * d
            mats[ax] = A1
            T = mats[0]
            for m in mats[1:]:
                T = sp.kron(T, m, format="csr")
            A = T if A is None else A + T
        self.A = A.tocsc()
        f = np.ones(self.N) if f is None else f
        self.b = f / np.linalg.norm(f)
        if self.N <= 70000:
            x = spla.spsolve(self.A, self.b)
        else:
            x, info = spla.cg(self.A, self.b, rtol=1e-13, maxiter=20000)
        self.psi_star = x / np.linalg.norm(x)
        lam = 4 * np.sin(np.arange(1, 3) * np.pi / (2 * (N1 + 1))) ** 2
        self.lam12 = (d * lam[0], (d - 1) * lam[0] + lam[1])

    def B_mul(self, x):
        return self.A @ x

    def numerator(self, psi):
        n = float(psi @ self.b)
        return n, 1 - n * n

    def terms(self, psi):
        T = psi.reshape([self.N1] * self.d)
        out = []
        for ax in range(self.d):
            # move axis to last, flatten others: Sato terms act on that register only.
            M = np.moveaxis(T, ax, -1).reshape(-1, self.N1)
            e, o = M[:, 0::2], M[:, 1::2]
            mu1 = 2 * np.sum(e * o)
            mu2 = 2 * np.sum(o * np.roll(e, -1, axis=1))
            mu3 = 2 * np.sum(M[:, -1] * M[:, 0])
            sq3 = np.sum(M[:, -1] ** 2 + M[:, 0] ** 2)
            out += [(-1.0, mu1, 1 - mu1 ** 2), (-1.0, mu2, 1 - mu2 ** 2), (1.0, mu3, sq3 - mu3 ** 2)]
        return out

    def low_modes(self, K):
        N1, d = self.N1, self.d
        i = np.arange(1, N1 + 1)
        lam1 = 4 * np.sin(np.arange(1, N1 + 1) * np.pi / (2 * (N1 + 1))) ** 2
        m = min(N1, 8)
        idx = np.array(np.meshgrid(*[np.arange(m)] * d, indexing="ij")).reshape(d, -1).T
        ev = lam1[idx].sum(1)
        order = np.argsort(ev)[:K]
        modes = []
        S = [np.sin((j + 1) * np.pi * i / (N1 + 1)) for j in range(m)]
        S = [s / np.linalg.norm(s) for s in S]
        for o in order:
            v = S[idx[o][0]]
            for ax in range(1, d):
                v = np.kron(v, S[idx[o][ax]])
            modes.append(v)
        return np.array(modes)


# --------------------------------------------------------------------------
# periodic reaction(-advection)-diffusion: energy or least squares,
# Hadamard tests of shifts (shift scheme) or Fourier-basis sampling (spectral)
# --------------------------------------------------------------------------
class Periodic:
    """M = alpha I + beta S + gamma S^T,  alpha = 2 + c h^2, beta = -1 - v h/2, gamma = -1 + v h/2.
    cost = 'energy' (needs v = 0) or 'ls'. scheme = 'shift' or 'spectral'."""

    def __init__(self, N, f, c=1.0, v=0.0, cost="ls", scheme="shift", numerator="shift"):
        h = 1.0 / N
        self.N, self.c, self.v = N, c, v
        self.al, self.be, self.ga = 2 + c * h * h, -1 - v * h / 2, -1 + v * h / 2
        self.cost, self.scheme, self.numerator_scheme = cost, scheme, numerator
        self.f = f / np.linalg.norm(f)
        k = np.arange(N)
        # eigenvalues of M (circulant): al + be e^{-i w} + ga e^{i w}, S|j> = |j+1>
        w = 2 * np.pi * k / N
        self.mu_M = self.al + self.be * np.exp(-1j * w) + self.ga * np.exp(1j * w)
        if cost == "energy":
            assert v == 0.0
            self.omega = 0.5
            self.lamB = self.mu_M.real
            self.w = self.f.copy()
            self.d0 = self.al
        else:
            self.omega = 1.0
            self.lamB = np.abs(self.mu_M) ** 2
            self.w = self.MT_mul(self.f)
            self.d0 = self.al ** 2 + self.be ** 2 + self.ga ** 2
        x = np.real(np.fft.ifft(np.fft.fft(self.w) / self.lamB))
        self.psi_star = x / np.linalg.norm(x)
        ls = np.sort(self.lamB)
        self.lam12 = (ls[0], ls[1])

    def M_mul(self, x):
        return self.al * x + self.be * np.roll(x, 1) + self.ga * np.roll(x, -1)

    def MT_mul(self, x):
        return self.al * x + self.be * np.roll(x, -1) + self.ga * np.roll(x, 1)

    def B_mul(self, x):
        if self.cost == "energy":
            return self.M_mul(x)
        return self.MT_mul(self.M_mul(x))

    def numerator(self, psi):
        f = self.f
        if self.cost == "energy":
            n = float(psi @ f)
            return n, 1 - n * n
        if self.numerator_scheme == "direct":
            # one Hadamard test against the prepared state w/||w||, w = M^T f (Proposition 3)
            wn = np.linalg.norm(self.w)
            o = float(psi @ self.w) / wn
            return wn * o, wn * wn * (1 - o * o)
        # n = f . M psi = al <f,psi> + be <f, S psi> + ga <f, S^T psi>: three Hadamard tests
        o = [psi @ f, np.roll(psi, 1) @ f, np.roll(psi, -1) @ f]
        cf = [self.al, self.be, self.ga]
        n = sum(a * b for a, b in zip(cf, o))
        var = sum(a * a * (1 - b * b) for a, b in zip(cf, o))
        return float(n), float(var)

    def terms(self, psi):
        if self.scheme == "spectral":
            p = np.abs(np.fft.fft(psi)) ** 2 / self.N
            m = p @ self.lamB
            return [(1.0, m, p @ self.lamB ** 2 - m * m)]
        m1 = psi @ np.roll(psi, 1)
        m2 = psi @ np.roll(psi, 2)
        if self.cost == "energy":
            # D = al - 2 m1   (be = ga = -1)
            return [(2 * self.be, m1, 1 - m1 ** 2)]
        c1 = self.al * (self.be + self.ga)
        c2 = self.be * self.ga
        return [(2 * c1, m1, 1 - m1 ** 2), (2 * c2, m2, 1 - m2 ** 2)]

    def low_modes(self, K):
        N = self.N
        order = np.argsort(self.lamB, kind="stable")
        x = np.arange(N)
        modes, seen = [], set()
        for k in order:
            kk = min(k, N - k)
            if kk in seen:
                continue
            seen.add(kk)
            modes.append(np.cos(2 * np.pi * kk * x / N))
            if 0 < kk < N / 2:
                modes.append(np.sin(2 * np.pi * kk * x / N))
            if len(modes) >= K:
                break
        U = np.array(modes[:K])
        return U / np.linalg.norm(U, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# variable-coefficient Dirichlet operator -(a u')' : fused vs split measurement
# --------------------------------------------------------------------------
class VariableCoeff:
    """A = tridiag with edge weights a_{i+1/2}; Dirichlet ghost edges at both ends.
    psi^T A psi = sum_e a_e (psi_i - psi_{i+1})^2 + a_L psi_0^2 + a_R psi_{N-1}^2.
    scheme 'fused': one circuit per edge class, outcome value a_e (1 - x), x = +-1 in X basis.
    scheme 'split': diagonal part (Z basis) and off-diagonal part (value a_e x) measured separately."""

    def __init__(self, N, f, afun, scheme="fused"):
        self.N, self.scheme = N, scheme
        xe = (np.arange(N + 1)) / (N + 1)               # edge positions incl. ghosts
        a = afun(xe)
        self.aL, self.aR, self.ae = a[0], a[-1], a[1:-1]   # ae[i] couples (i, i+1)
        main = a[:-1] + a[1:]
        self.A = sp.diags([-self.ae, main, -self.ae], [-1, 0, 1], format="csc")
        self.omega, self.d0 = 0.5, 0.0
        self.b = f / np.linalg.norm(f)
        x = spla.spsolve(self.A, self.b)
        self.psi_star = x / np.linalg.norm(x)
        self._modes = None
        w = spla.eigsh(self.A, k=2, sigma=0, which="LM", return_eigenvectors=False)
        w = np.sort(w)
        self.lam12 = (w[0], w[1])

    def B_mul(self, x):
        return self.A @ x

    def numerator(self, psi):
        n = float(psi @ self.b)
        return n, 1 - n * n

    def _edge_class(self, psi, parity):
        N = self.N
        i = np.arange(parity, N - 1, 2)
        a = self.ae[i]
        dpsi2 = (psi[i] - psi[i + 1]) ** 2
        prod = 2 * psi[i] * psi[i + 1]
        mass = psi[i] ** 2 + psi[i + 1] ** 2
        return a, dpsi2, prod, mass

    def terms(self, psi):
        out = []
        if self.scheme == "fused":
            for par in (0, 1):
                a, dpsi2, prod, mass = self._edge_class(psi, par)
                mean = np.sum(a * dpsi2)                 # value a(1-x): x=-1 w.p. dpsi2/2
                second = np.sum(4 * a * a * dpsi2 / 2)
                out.append((1.0, mean, second - mean ** 2))
            vals = np.array([self.aL, self.aR])
            probs = np.array([psi[0] ** 2, psi[-1] ** 2])
            mean = vals @ probs
            out.append((1.0, mean, (vals ** 2) @ probs - mean ** 2))
            return out
        # split
        diag = np.concatenate([[self.aL], np.zeros(self.N - 1)]) + np.concatenate([np.zeros(self.N - 1), [self.aR]])
        diag[:-1] += self.ae
        diag[1:] += self.ae
        p = psi ** 2
        mean = diag @ p
        out.append((1.0, mean, (diag ** 2) @ p - mean ** 2))
        for par in (0, 1):
            a, dpsi2, prod, mass = self._edge_class(psi, par)
            mean = np.sum(a * prod)                      # value a x with E[x | pair] = prod/mass
            second = np.sum(a * a * mass)
            out.append((-1.0, mean, second - mean ** 2))
        return out

    def low_modes(self, K):
        if self._modes is None or self._modes.shape[0] < K:
            w, V = spla.eigsh(self.A, k=min(K, self.N - 2), sigma=0, which="LM", v0=np.ones(self.N))  # fixed start: deterministic
            V = V[:, np.argsort(w)].T
            self._modes = V
        return self._modes[:K]


# --------------------------------------------------------------------------
# implicit Euler step for u_t = u_xx (periodic): M = (1 + 2 delta) I - delta (S + S^T)
# --------------------------------------------------------------------------
class HeatStep(Periodic):
    def __init__(self, N, u_prev, delta, cost="ls", scheme="shift", numerator="shift"):
        self.N = N
        self.cost, self.scheme, self.numerator_scheme = cost, scheme, numerator
        self.al, self.be, self.ga = 1 + 2 * delta, -delta, -delta
        self.c, self.v = None, 0.0
        self.f = u_prev / np.linalg.norm(u_prev)
        k = np.arange(N)
        w = 2 * np.pi * k / N
        self.mu_M = self.al + self.be * np.exp(-1j * w) + self.ga * np.exp(1j * w)
        if cost == "energy":
            self.omega, self.lamB, self.w, self.d0 = 0.5, self.mu_M.real, self.f.copy(), self.al
        else:
            self.omega, self.lamB = 1.0, np.abs(self.mu_M) ** 2
            self.w = self.MT_mul(self.f)
            self.d0 = self.al ** 2 + self.be ** 2 + self.ga ** 2
        x = np.real(np.fft.ifft(np.fft.fft(self.w) / self.lamB))
        self.psi_star = x / np.linalg.norm(x)
        ls = np.sort(self.lamB)
        self.lam12 = (ls[0], ls[1])

    def terms(self, psi):
        if self.scheme == "spectral":
            return Periodic.terms(self, psi)
        m1 = psi @ np.roll(psi, 1)
        m2 = psi @ np.roll(psi, 2)
        if self.cost == "energy":
            return [(2 * self.be, m1, 1 - m1 ** 2)]
        c1 = self.al * (self.be + self.ga)
        c2 = self.be * self.ga
        return [(2 * c1, m1, 1 - m1 ** 2), (2 * c2, m2, 1 - m2 ** 2)]


def fit_slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0])


def R_of(prob, psi):
    """Relative per-shot variance contributions: sum d^2 sigma^2 / D^2 + 4 var_n / n^2."""
    D = float(psi @ prob.B_mul(psi))
    n, var_n = prob.numerator(psi)
    return denominator_var(prob, psi) / D ** 2 + 4 * var_n / n ** 2


def refined_bound(prob, eps, z=Z95):
    """Theorem 1, refined form: competitor variance kept,
    S >= z^2 (R(psi*) + (1 - eps rho)_+^2 R(psi_eps)) / (eps rho)^2 with psi_eps from Lemma 2."""
    l1, l2 = prob.lam12
    rho = l2 / l1
    v = lemma_direction(prob)
    _, psi_e = gap_ratio(prob, v, eps)
    fac = max(0.0, 1 - eps * rho) ** 2
    return z * z * (R_of(prob, prob.psi_star) + fac * R_of(prob, psi_e)) / (eps * rho) ** 2
