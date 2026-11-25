#!/usr/bin/env python3
"""Emulator error against N on the real low-resolution simulations of run_lowres_emulator.py.

Target: D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) of all 15 spectra (with the control variate), z = 0,
k = 0.02-1 h/Mpc. Emulator (as emulator_n_test.py): per spectrum, PCA of D(k) + one Gaussian process per component
(squared exponential, one length per parameter, a fitted noise term) in (Omega_cdm, w0, wa, n, mu0_equiv) scaled to
[0, 1]. Trained on each training set N = 25 ... 300 (only complete cosmologies), checked on the test set.

Also: the noise floor. The error of an emulator cannot fall below the simulation noise of the test points. Estimated
from the fitted GP noise term (the part of D the emulator cannot explain by smooth parameter dependence).

    python3 scripts/emulator_lowres.py        -> results/lowres_emu/emulator.npz, emulator_summary.txt, figures/emulator_lowres.pdf
"""
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import emulator_n_test as em  # noqa: E402
import run_production as rp  # noqa: E402
from runs import ROOT  # noqa: E402

BASE = os.path.join(ROOT, "results", "lowres_emu")
SETS = ["N25", "N50", "N100", "N200", "N300"]
PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]
NAMES = [r"\delta_m", r"\delta_L", r"\delta_L^2", r"s^2", r"\nabla^2\delta_L"]
KMIN, KMAX = 0.02, 1.0
RANGES = [(0.02, 0.3), (0.3, 0.6), (0.6, 1.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def load(s, c, m):
    f = os.path.join(BASE, s, f"c{c:03d}", m, "snapshot_TestSim_z0.000", "hybridbias_cv_z0.000.txt")
    if not os.path.exists(f):
        return None, None
    d = np.loadtxt(f)
    return d[:, 0], d[:, 2:17].T


def dataset(s):
    """Features [n, 5] and D [n, 15, nk] of the mu models whose cosmology has GR + all mu finished."""
    rows = rp.read_design(os.path.join(BASE, s, "design.txt"))
    X, Y, keep = [], [], []
    for c in sorted({r[0] for r in rows}):
        k, g = load(s, c, "GR")
        mus = [r for r in rows if r[0] == c and r[1] != "GR"]
        spectra = [load(s, c, r[1])[1] for r in mus]
        if g is None or any(p is None for p in spectra):
            continue
        sel = (k > KMIN) & (k <= KMAX)
        diag = [np.abs(g[PAIRS.index((i, i))]) for i in range(5)]
        norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in PAIRS])
        for r, p in zip(mus, spectra):
            X.append(r)
            Y.append(((p - g) / norm)[:, sel])
        K = k[sel]
    if not X:
        return None, None, None, 0
    return em.features(X), np.array(Y), K, len(X) // rp.M


def fit(args):
    s, p = args
    Xtr, Ytr, _, _ = dataset(s)
    Xte, Yte, _, _ = dataset("test")
    pred, nc = em.emulate(Xtr, Ytr[:, p], Xte, tol=2e-4)
    return s, p, pred, nc


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    Xte, Yte, K, ntest = dataset("test")
    avail = [(s, dataset(s)[3]) for s in SETS]
    avail = [(s, n) for s, n in avail if n >= 10]
    print("test cosmologies:", ntest, "| training sets (complete cosmologies):", avail, flush=True)
    with Pool(40) as pool:
        res = pool.map(fit, [(s, p) for s, _ in avail for p in range(15)])
    pred = {s: np.zeros_like(Yte) for s, _ in avail}
    ncs = {}
    for s, p, pr, nc in res:
        pred[s][:, p] = pr
        ncs[(s, p)] = nc
    np.savez(os.path.join(BASE, "emulator.npz"), K=K, truth=Yte, X=Xte,
             **{f"pred_{s}": pred[s] for s, _ in avail}, Ns=[n for _, n in avail], sets=[s for s, _ in avail])

    # ---- summary: largest error over k in each range, median and 95th percentile over the test points
    lines = [f"Low-res emulator test: {ntest} test cosmologies ({len(Yte)} mu models), training sets {avail}",
             "Error = |D_emu - D_sim| in % of sqrt(P_ii P_jj) (GR); per test model the largest over k in the range; "
             "median / 95th percentile over test models", ""]
    for name, specs in (("main four (P_ii, i = delta_m, delta_L, delta_L^2, s^2)", [PAIRS.index((i, i)) for i in range(4)]),
                        ("all 15", list(range(15)))):
        lines.append(name)
        lines.append("   N   " + "  ".join(f"k {lo:g}-{hi:g}: med / 95%  " for lo, hi in RANGES))
        for s, n in avail:
            e = 100 * np.abs(pred[s] - Yte)[:, specs]
            cells = []
            for lo, hi in RANGES:
                sel = (K > lo) & (K <= hi)
                m = e[:, :, sel].max(axis=(1, 2))
                cells.append(f"{np.median(m):6.3f} / {np.percentile(m, 95):6.3f}      ")
            lines.append(f"  {n:3d}   " + "  ".join(cells))
        lines.append("")
    lines.append("Size of the signal, max |D| at k < 1 (main four): median "
                 f"{100 * np.median(np.abs(Yte[:, [0, 5, 9, 12]]).max(axis=(1, 2))):.2f}%")
    lines.append("PCs per spectrum: " + ", ".join(f"{s}: {[ncs[(s, p)] for p in range(15)]}" for s, _ in avail))
    open(os.path.join(BASE, "emulator_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure
    COL = ["#9ec5f4", "#5f9ee8", "#2a78d6", "#1a539c", "#0b2f5e"]
    with PdfPages(os.path.join(ROOT, "figures", "emulator_lowres.pdf")) as pdf:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
        Ns = [n for _, n in avail]
        for ax, (lo, hi) in zip(axes, RANGES):
            sel = (K > lo) & (K <= hi)
            for name, specs, mk in (("main four", [0, 5, 9, 12], "o"), ("all 15", list(range(15)), "s")):
                e = np.array([100 * np.abs(pred[s] - Yte)[:, specs][:, :, sel].max(axis=(1, 2)) for s, _ in avail])
                ax.plot(Ns, np.median(e, 1), "-" + mk, color=INK if name == "main four" else "#eb6834", lw=2,
                        label=f"{name}: median")
                ax.plot(Ns, np.percentile(e, 95, 1), "--" + mk, color=INK if name == "main four" else "#eb6834",
                        lw=1.4, mfc="white", label=f"{name}: 95% of test models")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(Ns)
            ax.set_xticklabels([str(n) for n in Ns])
            ax.set_xlabel("N cosmologies (3N μ models)")
            ax.set_title(f"k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=11)
            ax.grid(True, color=GRID, lw=0.6)
        axes[0].set_ylabel(r"largest emulator error  [% of $\sqrt{P_{ii}P_{jj}}$]")
        axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle("Emulator error against N, real low-resolution simulations (256³ in 512 Mpc/h), z = 0",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(5, 5, figsize=(15, 13), sharex=True)
        for ax in axes.flat:
            ax.axis("off")
        for p, (i, j) in enumerate(PAIRS):
            ax = axes[j, i]
            ax.axis("on")
            for (s, n), col in zip(avail, COL[-len(avail):]):
                ax.plot(K, 100 * np.median(np.abs(pred[s][:, p] - Yte[:, p]), 0), color=col, lw=1.5, label=f"N = {n}")
            ax.plot(K, 100 * np.median(np.abs(Yte[:, p]), 0), color=MUTED, lw=1, ls=":", label="|D| itself")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_title(rf"$D_{{{NAMES[i]}\,{NAMES[j]}}}$", fontsize=9)
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle("Median emulator error against k, all 15 spectra [% of sqrt(P_ii P_jj)]; dotted: the size of D",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 3: the halofit stand-in of emulator_n_test.py against the simulations (matter, test models)
        em.ZS = [0.0]
        rows = [r for r in rp.read_design(os.path.join(BASE, "test", "design.txt")) if r[1] != "GR"]
        rows = [r for r in rows if load("test", r[0], r[1])[0] is not None and load("test", r[0], "GR")[0] is not None]
        sel_rows = rows[:: max(1, len(rows) // 12)][:12]
        fig, axes = plt.subplots(3, 4, figsize=(14, 8.5), squeeze=False)
        dev = []
        for ax, r in zip(axes.flat, sel_rows):
            k, g = load("test", r[0], "GR")
            _, p = load("test", r[0], r[1])
            hf = em.truth(r)[0]
            sel = (k > KMIN) & (k <= KMAX)
            ax.plot(k[sel], 100 * (p[0] / g[0] - 1)[sel], color=INK, lw=1.6, label="simulation (low res)")
            ax.plot(em.K, 100 * hf, color="#eb6834", lw=1.6, label="halofit stand-in")
            ax.set_xscale("log")
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_title(f"c{r[0]} {r[1]}: A={r[5]:+.2f}, n={r[6]:.2f}", fontsize=8, loc="left")
        for r in rows:
            k, g = load("test", r[0], "GR")
            _, p = load("test", r[0], r[1])
            sim = np.interp(em.K, k, p[0] / g[0] - 1)
            hf = em.truth(r)[0]
            dev.append(np.max(np.abs(sim - hf) / max(np.max(np.abs(sim)), 1e-6)))
        axes[0, 0].legend(fontsize=7, frameon=False)
        axes[0, 0].set_ylabel(r"$D_{mm}$ [%]")
        fig.suptitle(r"Halofit stand-in (used for the N estimate in emulator_n_test.py) against the low-res simulations,"
                     f" matter, z = 0; median largest deviation {100 * np.median(dev):.0f}% of max|D|",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("Saved figures/emulator_lowres.pdf")
    if dev:
        with open(os.path.join(BASE, "emulator_summary.txt"), "a") as f:
            f.write(f"Halofit stand-in vs low-res simulations (matter, test models): largest deviation in % of max|D|: "
                    f"median {100 * np.median(dev):.1f}, 95% {100 * np.percentile(dev, 95):.1f}\n")
