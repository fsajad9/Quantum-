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


def save(fig, name, adjust=True):
    if adjust and len(fig.axes) >= 2:
        fig.subplots_adjust(wspace=0.36)
    fig.savefig(f"figs/{name}.pdf")
    fig.savefig(f"figs/{name}.png", dpi=150)
    plt.close(fig)


def loglog(ax, base=2):
    ax.set_xscale("log", base=base)
    ax.set_yscale("log")


