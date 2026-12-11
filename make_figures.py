"""All paper figures from results/*.json -> figs/*.pdf (+ png previews)."""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from vpde import fit_slope, Z95

os.makedirs("figs", exist_ok=True)
L = lambda n: json.load(open(f"results/{n}.json"))
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8a8a8a"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.2, "legend.frameon": False, "savefig.bbox": "tight",
    "font.family": "serif", "mathtext.fontset": "cm",
})
W1, W2 = 3.4, 7.0


def save(fig, name):
    if len(fig.axes) >= 2:
        fig.subplots_adjust(wspace=0.36)
    fig.savefig(f"figs/{name}.pdf")
    fig.savefig(f"figs/{name}.png", dpi=150)
    plt.close(fig)


def loglog(ax, base=2):
    ax.set_xscale("log", base=base)
    ax.set_yscale("log")


def guide(ax, x, y0, p, text, dy=1.0, color=GREY):
    x = np.asarray(x, float)
    ax.plot(x, y0 * (x / x[0]) ** p, ls=":", color=color, lw=1.0)
    ax.text(x[-1] * 1.08, y0 * (x[-1] / x[0]) ** p * dy, text, color=color, fontsize=7, va="center")


# ---------------------------------------------------------------- Fig. 1 anatomy
R10 = L("R10_anatomy")
N = [r["N"] for r in R10]
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5))
a = ax[0]; loglog(a)
a.plot(N, [r["one_minus_mu1"] for r in R10], "-o", color=C[0], label=r"$1-\mu_1$")
a.plot(N, [r["one_minus_mu2"] for r in R10], "--s", color=C[2], label=r"$1-\mu_2$")
a.plot(N, [r["D_energy"] for r in R10], "-^", color=C[1], label=r"$D_\star=\psi^{\star\top}A\psi^\star$")
a.plot(N, [r["var_energy"] for r in R10], "-.", color=C[6], label=r"$\sum_j d_j^2\sigma_j^2$")
a.set_title("(a) Energy cost, Dirichlet Poisson")
a.set_xlabel("grid points $N$"); a.legend(loc="lower left")
a = ax[1]; loglog(a)
a.plot(N, [r["ls_one_minus_m1"] for r in R10], "-o", color=C[0], label=r"$1-m_1$")
a.plot(N, [r["ls_one_minus_m2"] for r in R10], "--s", color=C[2], label=r"$1-m_2$")
a.plot(N, [r["D_ls"] for r in R10], "-^", color=C[1], label=r"$D_\star=\psi^{\star\top}M^{2}\psi^\star$")
a.plot(N, [r["var_ls"] for r in R10], "-.", color=C[6], label=r"$\sum_j d_j^2\sigma_j^2$")
a.set_title("(b) Least-squares cost, periodic, $c=1$")
a.set_xlabel("grid points $N$"); a.legend(loc="lower left")
save(fig, "fig1_anatomy")

# ---------------------------------------------------------------- Fig. 2 Poisson + Monte Carlo
R1 = L("R1_poisson"); MC = L("R1_montecarlo")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7))
a = ax[0]; loglog(a)
N = [r["N"] for r in R1]
for i, e in enumerate(("0.01", "0.001", "0.0001")):
    a.plot(N, [r[f"S_{e}"] for r in R1], "-o", color=C[i], label=fr"simulated, $\varepsilon=10^{{{int(np.log10(float(e)))}}}$")
    a.plot(N, [r[f"closed_{e}"] for r in R1], "--", color=C[i], lw=1.0)
a.plot([], [], "--", color=GREY, lw=1.0, label="closed-form lower bound")
a.set_xlabel("grid points $N$"); a.set_ylabel("shots per term, 95% ranking")
a.set_title(r"(a) Poisson, energy cost: $S\propto N^2/\varepsilon^2$")
a.legend(loc="lower right")
a = ax[1]
f = np.logspace(np.log10(0.1), np.log10(5), 100)
a.plot(f, norm.cdf(Z95 * np.sqrt(f)), color=GREY, lw=1.2, label=r"$\Phi(z_{0.95}\sqrt{S/S_{\rm pred}})$")
for i, r in enumerate(MC):
    pts = r["points"]
    a.plot([q["factor"] for q in pts], [q["success"] for q in pts], "o", color=plt.cm.viridis(i / (len(MC) - 1)),
           ms=3.8, label=f"$N={r['N']}$" if i in (0, len(MC) - 1) else None)
a.set_xscale("log", base=2)
a.set_xlabel(r"$S/S_{\rm pred}$"); a.set_ylabel("P(correct ranking)")
a.set_title("(b) Monte Carlo of all outcomes, $N=8\\ldots1024$")
a.legend(loc="lower right")
save(fig, "fig2_poisson")

# ---------------------------------------------------------------- Fig. 3 robustness
R2 = L("R2_robustness")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; loglog(a)
labels = {"constant": "$f=1$", "sine": r"$f=\sin\pi x$", "bump": "Gaussian bump", "random": "random smooth",
          "kink": "discontinuous"}
for i, (k, rows) in enumerate(R2["dirichlet"].items()):
    a.plot([r["N"] for r in rows], [r["S"] for r in rows], "-o", color=C[i], label=labels[k])
a.set_title("(a) Dirichlet, energy: five right-hand sides")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.legend(loc="upper left")
a = ax[1]; loglog(a)
pl = {"sine": "$1+\\sin 2\\pi x$", "random": "random smooth", "bump": "$1+$bump"}
for i, (k, rows) in enumerate(R2["periodic_energy"].items()):
    a.plot([r["N"] for r in rows], [r["S"] for r in rows], "-o", color=C[i], label=f"energy, {pl[k]}")
for i, (k, rows) in enumerate(R2["periodic_ls"].items()):
    a.plot([r["N"] for r in rows], [r["S"] for r in rows], "--s", color=C[i], label=f"LS, {pl[k]}")
a.set_title("(b) Periodic, $c=1$: energy and LS")
a.set_xlabel("grid points $N$")
a.legend(loc="lower right", ncol=2, fontsize=6.3)
save(fig, "fig3_robustness")

# ---------------------------------------------------------------- Fig. 4 energy vs LS, advection
R3 = L("R3_energy_vs_ls")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; loglog(a)
sel = [r for r in R3 if r["c"] == 1.0]
cols = {("energy", 0.0): C[0], ("ls", 0.0): C[1], ("ls", 5.0): C[2], ("ls", 20.0): C[3], ("ls", 50.0): C[6]}
for r in sel:
    lab = "energy" if r["cost"] == "energy" else f"least squares, $v={r['v']:g}$"
    a.plot([x["N"] for x in r["rows"]], [x["S"] for x in r["rows"]], "-o", color=cols[(r["cost"], r["v"])], label=lab)
xs = [x["N"] for x in sel[0]["rows"]]
guide(a, xs, sel[0]["rows"][0]["S"] * 0.2, 2, "$N^2$")
guide(a, xs, sel[1]["rows"][0]["S"] * 8, 6, "$N^6$", dy=0.4)
a.set_title("(a) $c=1$: energy versus least squares")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.legend(loc="upper left", fontsize=6.8)
a = ax[1]; loglog(a, base=10)
for i, c in enumerate((0.1, 1.0, 10.0)):
    rr = [r for r in R3 if r["c"] == c and r["cost"] == "ls"]
    vs = [r["v"] for r in rr]
    Sv = [[x["S"] for x in r["rows"] if x["N"] == 1024][0] for r in rr]
    a.plot([max(v, 1) for v in vs], Sv, "-o", color=C[i], label=f"$c={c:g}$")
a.set_xlabel(r"advection speed $v$ ($v=0$ drawn at 1)"); a.set_ylabel("shots per term, $N=1024$")
a.set_title("(b) Least squares at $N=1024$: effect of $c$ and $v$")
a.legend()
save(fig, "fig4_energy_vs_ls")

# ---------------------------------------------------------------- Fig. 5 dimension
R4 = L("R4_dimension")
fig, ax = plt.subplots(1, 1, figsize=(W1, 2.6))
a = ax; loglog(a, base=10)
for i, d in enumerate(("1", "2", "3")):
    rows = R4[d]
    Ns = [r["N"] for r in rows]
    a.plot(Ns, [r["S"] for r in rows], "-o", color=C[i], label=f"$d={d}$, slope {fit_slope(Ns[-3:], [r['S'] for r in rows][-3:]):.2f}")
    a.plot(Ns, [r["bound_ref"] for r in rows], "--", color=C[i], lw=0.9)
a.plot([], [], "--", color=GREY, lw=0.9, label="refined lower bound")
a.set_xlabel("total grid points $N=N_1^d$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.set_title(r"Dirichlet Poisson, $f=1$: $S\propto N^{2/d}$")
a.legend(loc="upper left", fontsize=6.8)
save(fig, "fig5_dimension")

# ---------------------------------------------------------------- Fig. 6 variable coefficients
R5 = L("R5_variable")
fig, ax = plt.subplots(1, 1, figsize=(W1, 2.6))
a = ax; loglog(a)
nm = {"sin": r"$a=1+\frac{1}{2}\sin 2\pi x$", "exp": r"$a=e^{3x}$", "const": "$a=1$"}
for i, k in enumerate(("sin", "exp", "const")):
    for scheme, ls in (("fused", "-o"), ("split", "--s")):
        rows = R5[f"{k}_{scheme}"]
        if k == "const" and scheme == "split":
            continue
        a.plot([r["N"] for r in rows], [r["S"] for r in rows], ls, color=C[i], label=f"{nm[k]}, {scheme}")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.set_title(r"$-(a u')'=1$: fused $\propto N^2$, split $\propto N^4$")
a.legend(loc="upper left", fontsize=6.5)
save(fig, "fig6_variable")

# ---------------------------------------------------------------- Fig. 7 time stepping
R6 = L("R6_timestepping")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; a.set_xscale("log"); a.set_yscale("log")
for i, n in enumerate((6, 8, 10)):
    r = [x for x in R6 if x["cost"] == "ls" and x["n"] == n][0]
    for rule, ls in (("fixed", "-"), ("rw", "--")):
        a.plot([x["delta"] for x in r["rows"]], [x[rule]["total"] for x in r["rows"]], ls, color=C[i],
               label=f"$N={2 ** n}$" if rule == "fixed" else None)
a.plot([], [], "-", color=GREY, label=r"fixed $\varepsilon_s=10^{-3}$")
a.plot([], [], "--", color=GREY, label=r"$\varepsilon_s=\varepsilon_f/n_t$")
a.set_xlabel(r"$\xi=\Delta t/\Delta x^2$"); a.set_ylabel("total shots to $T=0.1$")
a.set_title("(a) Least squares: total shots versus step size")
a.legend(fontsize=6.5, ncol=2, loc="upper left")
a = ax[1]; loglog(a)
for j, cost in enumerate(("energy", "ls")):
    for i, (rule, lab) in enumerate((("fixed", r"$\varepsilon_s=10^{-3}$"), ("rw", r"$\varepsilon_f/n_t$"), ("lin", r"$\varepsilon_f/n_t^2$"))):
        rr = [x for x in R6 if x["cost"] == cost]
        Ns = [x["N"] for x in rr]
        tot = [min(y[rule]["total"] for y in x["rows"]) for x in rr]
        a.plot(Ns, tot, ("-o" if cost == "energy" else "--s"), color=C[i],
               label=f"{'energy' if cost == 'energy' else 'LS'}, {lab}")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"minimal total shots ($\xi\leq 1$)")
a.set_title("(b) Minimum over $\\xi$: three accumulation rules")
a.legend(fontsize=6.3, ncol=2, loc="upper left")
save(fig, "fig7_timestepping")

# ---------------------------------------------------------------- Fig. 8 spectral escape
R7 = L("R7_spectral")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; loglog(a)
for k, col, ls, lab in (("energy_shift", C[0], "-o", "energy, shift tests"), ("energy_spectral", C[0], "--s", "energy, Fourier basis"),
                        ("ls_shift", C[1], "-o", "LS, shift tests"), ("ls_spectral", C[1], "--s", "LS, Fourier basis")):
    rows = R7[k]
    a.plot([r["N"] for r in rows], [r["S"] for r in rows], ls, color=col, label=lab)
a.set_xlabel("grid points $N$"); a.set_ylabel(r"shots per term ($\varepsilon=10^{-3}$)")
a.set_title("(a) Measuring in the eigenbasis of $M$")
a.legend(loc="upper left", fontsize=6.8)
a = ax[1]; loglog(a)
for k, col, ls, lab in (("ls_spectral", C[1], "-o", None),):
    rows = R7[k]
    a.plot([r["N"] for r in rows], [r["rel_var"] for r in rows], "-o", color=C[3], label=r"denominator, $R_{\rm den}$")
    a.plot([r["N"] for r in rows], [r["rel_var_num"] for r in rows], "-s", color=C[6], label=r"numerator, $R_{\rm num}$")
a.set_xlabel("grid points $N$"); a.set_ylabel("relative single-shot variance")
a.set_title("(b) LS, Fourier basis: the numerator remains")
a.legend(loc="upper left")
save(fig, "fig8_spectral")

# ---------------------------------------------------------------- Fig. 9 noise threshold
R8 = L("R8_noise")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
a = ax[0]; a.set_xscale("log"); a.set_yscale("log")
rows = R8["energy"]
for i, r in enumerate(rows[::2]):
    q = np.array(r["q"]); inf = np.array(r["infid"])
    m = inf > 1e-14
    a.plot(q[m], inf[m], "-", color=plt.cm.viridis(i / (len(rows[::2]) - 1)), label=f"$N={r['N']}$")
a.axhline(1e-3, color=GREY, ls=":", lw=1)
a.text(2e-12, 1.6e-3, r"$\varepsilon=10^{-3}$", color=GREY, fontsize=7)
a.set_ylim(1e-12, 1.5)
a.set_xlim(1e-12, 1e-1)
a.set_xlabel("attenuation $q$ of every measured term"); a.set_ylabel("infidelity of the minimiser")
a.set_title("(a) Energy cost, Dirichlet Poisson")
a.legend(fontsize=6.3, loc="lower right")
a = ax[1]; loglog(a)
for i, key in enumerate(("energy", "ls")):
    rr = R8[key]
    Ns = [r["N"] for r in rr]
    a.plot(Ns, [r["q_threshold"] for r in rr], "o", color=C[i], label=f"{'energy' if key == 'energy' else 'least squares'}: exact")
    a.plot(Ns, [r["q_pred"] for r in rr], "-", color=C[i], lw=1, label=r"$\sqrt{\varepsilon}/(d_0 g)$")
a.set_xlabel("grid points $N$"); a.set_ylabel(r"tolerable $q$ for $\varepsilon=10^{-3}$")
a.set_title(r"(b) Noise threshold: $q^\ast\propto N^{-2}$ and $N^{-4}$")
a.legend(fontsize=6.5, loc="lower left")
save(fig, "fig9_noise")

# ---------------------------------------------------------------- Fig. 10 SPSA
R9 = L("R9_spsa"); R9b = L("R9b_spsa_scaled")
d = collections.defaultdict(list)
for r in R9["runs"]:
    d[(r["S"], r["n"])].append(r["infid"])
Ss = (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8); ns = list(range(3, 11))
Mx = np.array([[np.median(d[(S, n)]) for n in ns] for S in Ss])
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
a = ax[0]
im = a.imshow(np.log10(Mx), origin="lower", aspect="auto", cmap="magma_r", vmin=-7, vmax=0)
a.set_xticks(range(len(ns))); a.set_xticklabels([2 ** n for n in ns])
a.set_yticks(range(len(Ss))); a.set_yticklabels([f"$10^{int(np.log10(S))}$" for S in Ss])
a.grid(False)
for i in range(len(Ss)):
    for j in range(len(ns)):
        a.text(j, i, f"{int(np.round(np.log10(Mx[i, j]))) + 0}", ha="center", va="center", fontsize=6.5,
               color="white" if np.log10(Mx[i, j]) > -2.5 else "black")
a.set_xlabel("grid points $N$"); a.set_ylabel("shots per term per evaluation")
a.set_title(r"(a) $\log_{10}$ median final infidelity (32 runs)")
cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02); cb.ax.tick_params(labelsize=6.5); cb.set_label("")
a = ax[1]; loglog(a)
Nn = [2 ** n for n in ns]
for i, S in enumerate((10 ** 4, 10 ** 6, 10 ** 8)):
    q = np.array([np.percentile(d[(S, n)], [25, 50, 75]) for n in ns])
    a.fill_between(Nn, q[:, 0], q[:, 2], color=C[i], alpha=0.15, lw=0)
    a.plot(Nn, q[:, 1], "-o", color=C[i], ms=3.5, label=f"$S=10^{int(np.log10(S))}$")
db = collections.defaultdict(list)
for r in R9b:
    db[r["n"]].append(r["infid"])
q = np.array([np.percentile(db[n], [25, 50, 75]) for n in ns])
a.fill_between(Nn, q[:, 0], q[:, 2], color=C[6], alpha=0.15, lw=0)
a.plot(Nn, q[:, 1], "-s", color=C[6], ms=3.5, label=r"$S=1000\,N^2$")
fl = R9["ansatz_floor"]
a.plot([int(k) for k in fl if float(fl[k]) > 1e-12], [float(v) for v in fl.values() if float(v) > 1e-12], "k:", lw=1.0,
       label="ansatz floor")
a.set_xlabel("grid points $N$"); a.set_ylabel("final infidelity (median, IQR)")
a.set_title("(b) Fixed budgets versus $S\\propto N^2$")
a.legend(fontsize=6.3, loc="upper left")
save(fig, "fig10_spsa")
print("figures done")
