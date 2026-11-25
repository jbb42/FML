#!/usr/bin/env python3
"""Figure for the low-resolution emulator test with the wide prior (run_lowres_wide.py, emulator_lowres_wide.py):
figures/emulator_lowres_wide.pdf
Page 1: error against N (median and 95th percentile over the 100 test cosmologies of the largest error of the main four
        spectra in the k range), versions 9D / 7D / 6D, and the earlier test with the old 5D prior for comparison.
Page 2: 9D, the error against k per main spectrum for N = 128, 256, 512 (median and 95th percentile), and |D| itself.
Page 3: 9D, the median error against k for all 15 spectra.
Page 4: 9D, N = 512: the error of each test cosmology against its position in the prior (unit-cube coordinates), to
        see whether the worst cases sit at the edges of the prior.

    python3 scripts/plot_lowres_wide.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import design_lhs as dl  # noqa: E402
from runs import ROOT  # noqa: E402

BASE = os.path.join(ROOT, "results", "lowres_wide")
OLD = np.load(os.path.join(ROOT, "results", "lowres_emu", "emulator.npz"))
PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]
MAIN = [PAIRS.index((i, i)) for i in range(4)]
NAMES = ["1", "δ", "δ²", "s²", "∇²δ"]
RANGES = [(0.02, 0.3), (0.3, 0.6), (0.6, 1.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
VERS = {"9d": ("9D: all varied", INK), "7d": ("7D: Ω_b, n_s fixed", "#eb6834"),
        "6d": ("6D: h, Ω_b, n_s fixed", "#1f8a4c")}
FIXED = {"9d": (), "7d": ("Omega_b", "n_s"), "6d": ("Omega_b", "n_s", "h")}
SEQ = {128: "#9ec5f4", 256: "#2a78d6", 512: "#0b2f5e"}

R = {v: np.load(os.path.join(BASE, f"emulator_{v}.npz")) for v in VERS}


def Ns(d):
    return sorted(int(k[5:]) for k in d.files if k.startswith("pred_") and k[5:].isdigit())


def worst(pred, truth, K, specs, lo, hi):
    """Per test model: the largest error over the spectra and the k range, in % of sqrt(P_ii P_jj)."""
    sel = (K > lo) & (K <= hi)
    return 100 * np.abs(pred - truth)[:, specs][:, :, sel].max(axis=(1, 2))


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


with PdfPages(os.path.join(ROOT, "figures", "emulator_lowres_wide.pdf")) as pdf:
    # ---- page 1: error against N
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    old_N = [int(s[1:]) for s in OLD["sets"]]
    for ax, (lo, hi) in zip(axes, RANGES):
        for v, (lab, col) in VERS.items():
            d = R[v]
            e = np.array([worst(d[f"pred_{N}"], d["truth"], d["K"], MAIN, lo, hi) for N in Ns(d)])
            ax.plot(Ns(d), np.median(e, 1), "-o", color=col, lw=2, ms=6, label=f"{lab}: median")
            ax.plot(Ns(d), np.percentile(e, 95, 1), "--o", color=col, lw=1.4, ms=5, mfc="white",
                    label=f"{lab}: 95%")
        e = np.array([worst(OLD[f"pred_{s}"], OLD["truth"], OLD["K"], [0, 5, 9, 12], lo, hi) for s in OLD["sets"]])
        ax.plot(old_N, np.median(e, 1), "-s", color="#a3a29c", lw=1.5, ms=5, label="old 5D prior (3 μ each): median")
        ax.plot(old_N, np.percentile(e, 95, 1), "--s", color="#a3a29c", lw=1.2, ms=4, mfc="white",
                label="old 5D prior: 95%")
        ax.axvline(150, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [25, 50, 64, 128, 256, 512]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(n) for n in ticks])
        ax.minorticks_off()
        ax.set_xlabel("N cosmologies")
        ax.set_title(f"k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"largest error, main four spectra  [% of $\sqrt{P_{ii}P_{jj}}$]")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=4, loc="lower center")
    fig.suptitle("Low-res emulator test, wide prior (256³ in 512 Mpc/h, z = 0, 100 test cosmologies): the error "
                 "falls slowly with N, and fixing h, Ω_b, n_s gains little. Dotted: N = 150",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)

    # ---- page 2: 9D, error against k, main four
    d = R["9d"]
    K, T = d["K"], d["truth"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
    for ax, p, i in zip(axes, MAIN, range(4)):
        for N in (128, 256, 512):
            e = 100 * np.abs(d[f"pred_{N}"][:, p] - T[:, p])
            ax.plot(K, np.median(e, 0), color=SEQ[N], lw=2, label=f"N = {N}: median")
            ax.plot(K, np.percentile(e, 95, 0), color=SEQ[N], lw=1.3, ls="--", label=f"N = {N}: 95%")
        ax.plot(K, 100 * np.median(np.abs(T[:, p]), 0), color=MUTED, lw=1, ls=":", label="|D| itself (median)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$k$  [$h$/Mpc]")
        ax.set_title(f"P_{NAMES[i]}{NAMES[i]}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"emulator error  [% of $\sqrt{P_{ii}P_{jj}}$]")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("9D: emulator error against k for the main spectra (100 test cosmologies)", x=0.01, ha="left",
                 fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ---- page 3: 9D, all 15 spectra
    fig, axes = plt.subplots(5, 5, figsize=(15, 13), sharex=True)
    for p, (i, j) in enumerate(PAIRS):
        ax = axes[i, j]
        for N in (128, 256, 512):
            ax.plot(K, 100 * np.median(np.abs(d[f"pred_{N}"][:, p] - T[:, p]), 0), color=SEQ[N], lw=1.5,
                    label=f"N = {N}")
        ax.plot(K, 100 * np.median(np.abs(T[:, p]), 0), color=MUTED, lw=1, ls=":", label="|D| itself")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"P_{NAMES[i]},{NAMES[j]}", loc="left", fontsize=10)
        style(ax)
    for i in range(5):
        for j in range(i):
            axes[i, j].axis("off")
    for j in range(5):
        axes[4, j].set_xlabel(r"$k$  [$h$/Mpc]")
    axes[0, 0].set_ylabel("median error [%]")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("9D: median emulator error against k, all 15 spectra", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ---- page 4: 9D, N = 512, where in the prior are the bad test cosmologies?
    X = d["X"]
    labels = dl.dimensions(FIXED["9d"])
    e = worst(d["pred_512"], T, K, MAIN, 0.02, 1.0)
    bad = e > np.percentile(e, 90)
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.4), sharey=True)
    for a, ax in enumerate(axes.flat):
        if a >= X.shape[1]:
            ax.axis("off")
            continue
        ax.scatter(X[~bad, a], e[~bad], s=18, color="#a3a29c", label="test cosmology")
        ax.scatter(X[bad, a], e[bad], s=24, color="#eb6834", label="worst 10%")
        ax.set_xlim(-0.03, 1.03)
        ax.set_yscale("log")
        ax.set_xlabel(f"{labels[a]}  (position in prior, 0-1)")
        style(ax)
    axes[0, 0].set_ylabel("largest error, k 0.02-1 [%]")
    axes[1, 0].set_ylabel("largest error, k 0.02-1 [%]")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("9D, N = 512: error of each test cosmology (main four, k = 0.02-1) against its position in the prior",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
print("Saved figures/emulator_lowres_wide.pdf")
