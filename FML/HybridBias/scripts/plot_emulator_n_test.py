#!/usr/bin/env python3
"""Figure for emulator_n_test.py: figures/emulator_n_test.pdf
Page 1: emulator error against the number of cosmologies N (median and 95th percentile over 300 test points of the
largest error at k = 0.01-1), z = 0 and 1, emulating D or only its nonlinear part (D - (G^2 - 1)).
Page 2: the error against k for N = 150 (median and 95th percentile)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from runs import ROOT  # noqa: E402

R = np.load(os.path.join(ROOT, "results", "emulator_n_test", "predictions.npz"))
K, ZS, NS, T = R["K"], R["ZS"], R["NS"], R["truth"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
COL = {"direct": "#2a78d6", "residual": "#eb6834"}
LAB = {"direct": "emulate D", "residual": "emulate D - (G² - 1) (nonlinear part only)"}


def err(v, N):
    return 100 * np.abs(R[f"{v}_{N}"] - T).reshape(len(T), len(ZS), len(K))  # % of P_GR


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


with PdfPages(os.path.join(ROOT, "figures", "emulator_n_test.pdf")) as pdf:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, iz in zip(axes, range(len(ZS))):
        for v in ("direct", "residual"):
            e = np.array([err(v, N)[:, iz].max(1) for N in NS])
            ax.plot(NS, np.median(e, 1), "-o", color=COL[v], lw=2, ms=6, label=f"{LAB[v]}: median")
            ax.plot(NS, np.percentile(e, 95, 1), "--o", color=COL[v], lw=1.5, ms=5, mfc="white",
                    label=f"{LAB[v]}: 95% of test points")
        ax.axvline(150, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel("N cosmologies (3N μ models)")
        ax.set_title(f"z = {ZS[iz]:g}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"largest emulator error at $k = 0.01$-$1\,h$/Mpc  [% of $P_{GR}$]")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("How fast the emulator error falls with N (stand-in: halofit with μ growth, matter only, no noise)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, iz in zip(axes, range(len(ZS))):
        for v in ("direct", "residual"):
            e = err(v, 150)[:, iz]
            ax.plot(K, np.median(e, 0), color=COL[v], lw=2, label=f"{LAB[v]}: median")
            ax.plot(K, np.percentile(e, 95, 0), color=COL[v], lw=1.5, ls="--", label=f"{LAB[v]}: 95%")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$k$  [$h$/Mpc]")
        ax.set_title(f"N = 150, z = {ZS[iz]:g}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"emulator error  [% of $P_{GR}$]")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
print("Saved figures/emulator_n_test.pdf")
