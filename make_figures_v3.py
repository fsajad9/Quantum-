"""Figures added in v3: fig11 (two-sided theorem), fig12 (direct escape + global noise bounds),
fig13 (circuit-level validation with Qiskit / PennyLane)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from make_figures_style import C, GREY, W2, save, loglog, L

# ---------------------------------------------------------------- Fig. 11
R = L("R11_twosided")
fig, axs = plt.subplots(1, 4, figsize=(W2 * 1.02, 2.15))
for a, (name, d) in zip(axs, R.items()):
    rows = d["rows"]; Ns = [r["N"] for r in rows]
    a.fill_between(Ns, [r["lower"] for r in rows], [r["upper"] for r in rows], color=C[0], alpha=0.12, lw=0)
    a.plot(Ns, [r["upper"] for r in rows], "--", color=C[0], lw=1.0, label="upper (Thm. 2)")
    a.plot(Ns, [r["sim"] for r in rows], "o-", color=C[1], ms=3, lw=1.2, label="simulated")
    a.plot(Ns, [r["lower"] for r in rows], ":", color=C[0], lw=1.2, label="lower (Thm. 1)")
    loglog(a)
    sl = d["slopes"]["sim"]
    a.set_title(f"{name}\nslope {sl:.2f}", fontsize=7.5)
    a.set_xlabel("grid points $N$", fontsize=7.5)
    a.tick_params(labelsize=6.5)
axs[0].set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
axs[0].legend(fontsize=6.2, loc="upper left")
fig.subplots_adjust(wspace=0.42)
save(fig, "fig11_twosided", adjust=False)

# ---------------------------------------------------------------- Fig. 12
R12 = L("R12_direct"); R13 = L("R13_noise_global")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; loglog(a)
for i, (lab, d) in enumerate(R12.items()):
    rows = d["rows"]
    a.plot([r["N"] for r in rows], [r["S"] for r in rows], "o-", color=C[i], ms=3, lw=1.2,
           label=f"{lab} (slope {d['slope']:.1f})")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.set_title("(a) Removing both barriers (periodic, $c=1$)")
a.legend(fontsize=6.0, loc="upper left")
a = ax[1]
for i, (N, d) in enumerate(R13.items()):
    rows = d["rows"]; t = [r["eta_over_lam1"] for r in rows]
    a.plot(t, [r["ratio"] for r in rows], "-", color=C[i], lw=1.3, label=f"$N={N}$")
t = np.array([r["eta_over_lam1"] for r in R13["16"]["rows"]])
a.plot(t, (1 + t) ** 2, "--", color=GREY, lw=1.0, label=r"bounds $(1+t)^{2}$, $(1+t)^{-4}$")
a.plot(t, (1 + t) ** -4, "--", color=GREY, lw=1.0)
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel(r"$t=\eta/\lambda_1(B)$"); a.set_ylabel(r"$\mathcal{I}(\eta)\,/\,(\eta g_B)^2$")
a.set_title("(b) Global sensitivity bounds, Poisson")
a.legend(fontsize=6.3, loc="lower left")
save(fig, "fig12_escape_noise")

# ---------------------------------------------------------------- Fig. 13
Q = L("Q_qiskit_verify"); V = L("Q_qiskit_vqa"); P = L("Q_pennylane_verify")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]
from scipy.stats import norm
f = np.logspace(np.log10(0.2), np.log10(5), 100)
a.plot(f, norm.cdf(1.6448536 * np.sqrt(f)), "-", color=GREY, lw=1.0, label=r"$\Phi(z_{0.95}\sqrt{S/S_{\rm pred}})$")
for i, n in enumerate((3, 4, 5)):
    rr = [r for r in Q["C_ranking"]["rows"] if r["n"] == n]
    a.errorbar([r["factor"] for r in rr], [r["success"] for r in rr], yerr=[r["success_se"] for r in rr],
               fmt="o", color=C[i], ms=3.5, capsize=2, label=f"Qiskit Aer, $N={2**n}$")
for i, n in enumerate((3, 4)):
    rr = [r for r in P["C_ranking"] if r["n"] == n]
    a.plot([r["factor"] * 1.08 for r in rr], [r["success"] for r in rr], "s", mfc="none", color=C[i], ms=3.5,
           label=f"PennyLane, $N={2**n}$")
a.set_xscale("log", base=2); a.set_xlabel(r"$S/S_{\rm pred}$"); a.set_ylabel("P(correct ranking)")
a.set_title(r"(a) Circuit-level ranking test, $\varepsilon=0.05$")
a.legend(fontsize=5.8, loc="lower right")
a = ax[1]
cols = {"exact": "#000000", "1000": C[0], "10000": C[1], "scaled": C[6]}
labs = {"exact": "exact cost", "1000": r"$S=10^3$", "10000": r"$S=10^4$", "scaled": r"$S=40N^2$"}
for b, col in cols.items():
    rows = [r for r in V["runs"] if r["budget"] == b]
    q = np.array([np.percentile(r["final_infidelity"], [25, 50, 75]) for r in rows])
    Nn = [r["N"] for r in rows]
    a.fill_between(Nn, q[:, 0], q[:, 2], color=col, alpha=0.12, lw=0)
    a.plot(Nn, q[:, 1], "o" + (":" if b == "exact" else ("--" if b == "scaled" else "-")),
           color=col, ms=3.5, lw=1.2, label=labs[b])
loglog(a)
a.set_xlabel("grid points $N$"); a.set_ylabel("final infidelity (median, IQR)")
a.set_title("(b) Qiskit Aer: SPSA on the Sato circuits")
a.legend(fontsize=6.3, loc="lower right")
save(fig, "fig13_circuits")
