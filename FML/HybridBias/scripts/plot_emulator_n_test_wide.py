#!/usr/bin/env python3
"""Figure for emulator_n_test_wide.py (halofit stand-in, wide prior): figures/emulator_n_test_wide.pdf
Page 1: 95th percentile over the 300 test points of the largest error at k = 0.01-1 against N, all variants
        (which parameters are fixed at Planck), z = 0 and 1, emulating the nonlinear part only (residual).
Page 2: the same for the median.
Page 3: the extended hypercube (64 doubled to 256) against a fresh hypercube of 256, per variant.

    python3 scripts/plot_emulator_n_test_wide.py
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from runs import ROOT  # noqa: E402

OUT = os.path.join(ROOT, "results", "emulator_n_test_wide")
NS = [64, 128, 256, 512]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
# colour = number of varied parameters, marker = which parameters are fixed
VARIANTS = {  # name: (label, colour, marker)
    "9d": ("9D: all varied", INK, "o"),
    "8d_h": ("8D: h fixed", "#2a78d6", "o"),
    "8d_Ob": ("8D: Ω_b fixed", "#2a78d6", "s"),
    "8d_ns": ("8D: n_s fixed", "#2a78d6", "^"),
    "7d": ("7D: Ω_b, n_s fixed", "#eb6834", "o"),
    "7d_hOb": ("7D: h, Ω_b fixed", "#eb6834", "s"),
    "7d_hns": ("7D: h, n_s fixed", "#eb6834", "^"),
    "6d": ("6D: h, Ω_b, n_s fixed", "#1f8a4c", "o"),
}

pred = {}
for f in glob.glob(os.path.join(OUT, "predictions_*.npz")):
    d = np.load(f)
    K, ZS = d["K"], d["ZS"]
    pred.update({k: d[k] for k in d.files if k not in ("K", "ZS")})
truth = {v: np.load(os.path.join(OUT, v, "test.npz"))["D"] for v in VARIANTS}


def err(v, key):
    """Largest error over k (0.01-1) per test point and z, in % of P_GR: [300, nz]."""
    e = 100 * np.abs(pred[f"{v}_{key}_residual"] - truth[v]).reshape(len(truth[v]), len(ZS), len(K))
    return e.max(axis=2)


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def page_vs_N(pdf, stat, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, iz in zip(axes, range(len(ZS))):
        for v, (lab, col, mk) in VARIANTS.items():
            y = [stat(err(v, f"train_512_{N}")[:, iz]) for N in NS]
            ax.plot(NS, y, "-" + mk, color=col, lw=2 if v in ("9d", "6d") else 1.3, ms=6,
                    mfc=col if v in ("9d", "6d", "8d_h", "7d") else "white", label=lab)
        ax.axvline(150, color=MUTED, lw=1, ls=":")
        ax.text(150, ax.get_ylim()[1], " 150", color=MUTED, fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.minorticks_off()
        ax.set_xlabel("N cosmologies (one μ model each)")
        ax.set_title(f"z = {ZS[iz]:g}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(f"{name}, largest error at k 0.01-1  [% of $P_{{GR}}$]")
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle(f"Emulator error against N, wide prior, {name} over 300 test points "
                 "(halofit stand-in with μ growth, matter only, no noise; nonlinear part emulated)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


with PdfPages(os.path.join(ROOT, "figures", "emulator_n_test_wide.pdf")) as pdf:
    page_vs_N(pdf, lambda e: np.percentile(e, 95), "95th percentile")
    page_vs_N(pdf, np.median, "median")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    names = list(VARIANTS)
    y = np.arange(len(names))[::-1]
    for ax, iz in zip(axes, range(len(ZS))):
        for yy, v in zip(y, names):
            a = np.percentile(err(v, "train_512_256")[:, iz], 95)
            b = np.percentile(err(v, "fresh_256_256")[:, iz], 95)
            ax.plot([a, b], [yy, yy], color=GRID, lw=2, zorder=1)
            ax.scatter(a, yy, s=50, color=INK, zorder=2, label="extended (64 doubled twice)" if yy == y[0] else None)
            ax.scatter(b, yy, s=50, facecolor="white", edgecolor=INK, lw=1.5, zorder=2,
                       label="fresh hypercube of 256" if yy == y[0] else None)
        ax.set_yticks(y)
        ax.set_yticklabels([VARIANTS[v][0] for v in names])
        ax.set_xlabel(r"95th percentile of the largest error, $k = 0.01$-$1$  [% of $P_{GR}$]")
        ax.set_title(f"N = 256, z = {ZS[iz]:g}", loc="left", fontsize=11)
        ax.set_xlim(left=0)
        style(ax)
    axes[0].legend(fontsize=8, frameon=True, loc="center right")
    fig.suptitle("Extending the hypercube: the extended design (64 doubled twice) and a fresh design of 256 give about the same error",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
print("Saved figures/emulator_n_test_wide.pdf")
