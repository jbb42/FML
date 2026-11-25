#!/usr/bin/env python3
"""Analysis of scripts/test_ten_redshifts.py: cost of 10 outputs (with and without the control variate), whether the
step split changes z = 0 and 1 against the 2-output runs (results/production_regress), and what the Zel'dovich control
variate does to D = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) at each redshift.

    python3 scripts/plot_ten_redshifts.py     -> results/ten_redshifts/summary.txt, figures/ten_redshifts.pdf
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from emulator_lowres import NAMES, PAIRS  # noqa: E402
from runs import ROOT  # noqa: E402
from test_ten_redshifts import REDSHIFTS  # noqa: E402

BASE = os.path.join(ROOT, "results", "ten_redshifts")
REF = os.path.join(ROOT, "results", "production_regress", "c000")
MAIN = [0, 5, 9, 12]
RANGES = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def timings(folder):
    text = open(os.path.join(folder, "log.txt")).read()
    return {m.group(1).strip(): float(m.group(2))
            for m in re.finditer(r"Total elapsed time for \[\s*(.+?)\]:\s+([\d.]+) sec", text)}


def spectra(folder, z, kind="cv"):
    """k and the 15 spectra [15, nk]; kind 'cv' (control variate) or 'raw'."""
    tag = f"z{z:.3f}"
    name = f"hybridbias_cv_{tag}.txt" if kind == "cv" else f"hybridbias_{tag}.txt"
    d = np.loadtxt(os.path.join(folder, f"snapshot_TestSim_{tag}", name))
    return d[:, 0], d[:, 2:17].T


def D(gr, mu):
    diag = [np.abs(gr[PAIRS.index((i, i))]) for i in range(5)]
    norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in PAIRS])
    return (mu - gr) / norm


def worst(x, k, specs, lo, hi):
    """Largest |x| in % over the spectra and the k range."""
    sel = (k > lo) & (k <= hi)
    return 100 * np.abs(x[specs][:, sel]).max()


if __name__ == "__main__":
    out = []

    # ---- cost
    runs_ = {"2 outputs, GR (production_regress)": os.path.join(REF, "GR"),
             "2 outputs, mu (production_regress)": os.path.join(REF, "mu2"),
             "10 outputs, GR": os.path.join(BASE, "GR"), "10 outputs, mu": os.path.join(BASE, "mu2"),
             "10 outputs, GR, no control variate": os.path.join(BASE, "GR_nocv")}
    out.append("Cost (64 tasks on one euclid node; seconds)")
    out.append(f"  {'run':40s} {'total':>7s} {'bias spectra':>13s} {'per output':>11s} {'rest':>7s}")
    cost = {}
    for label, folder in runs_.items():
        if not os.path.exists(os.path.join(folder, "log.txt")):
            continue
        t = timings(folder)
        if "The whole simulation" not in t:
            continue
        nout = 2 if label.startswith("2") else len(REDSHIFTS)
        hb = t.get("Hybrid bias spectra", 0.0)
        cost[label] = t["The whole simulation"]
        out.append(f"  {label:40s} {t['The whole simulation']:7.0f} {hb:13.0f} {hb / nout:11.0f} "
                   f"{t['The whole simulation'] - hb:7.0f}")
    out.append("")

    # ---- 10 vs 2 outputs at z = 1 and 0 (different step placement, same 14 + 16 steps)
    have = all(os.path.exists(os.path.join(BASE, m, f"snapshot_TestSim_z{REDSHIFTS[-1]:.3f}")) for m in ("GR", "mu2"))
    if have:
        out.append("10 against 2 outputs (same cosmology, mu model, initial conditions; only the step placement "
                   "differs). Largest difference in % over the k range:")
        out.append("   z   what" + "".join(f"    k {lo:g}-{hi:g}" for lo, hi in RANGES))
        for z in (1.0, 0.0):
            k, g10 = spectra(os.path.join(BASE, "GR"), z)
            _, m10 = spectra(os.path.join(BASE, "mu2"), z)
            _, g2 = spectra(os.path.join(REF, "GR"), z)
            _, m2 = spectra(os.path.join(REF, "mu2"), z)
            dD = D(g10, m10) - D(g2, m2)
            dP = (g10 - g2) / np.sqrt(np.abs([g2[PAIRS.index((i, i))] * g2[PAIRS.index((j, j))] for i, j in PAIRS]))
            out.append(f"  {z:3.1f}  P_GR, main four  " + "".join(f"{worst(dP, k, MAIN, lo, hi):11.3f}"
                                                                for lo, hi in RANGES))
            out.append(f"  {z:3.1f}  D, main four     " + "".join(f"{worst(dD, k, MAIN, lo, hi):11.3f}"
                                                                for lo, hi in RANGES))
            out.append(f"  {z:3.1f}  D, all 15        " + "".join(f"{worst(dD, k, range(15), lo, hi):11.3f}"
                                                                for lo, hi in RANGES))
        out.append("")

        # ---- control variate: D with and without it, every redshift
        out.append("Control variate: D(raw) - D(with control variate), largest in % of sqrt(P_ii P_jj) over the k range; "
                   "max|D| for scale")
        out.append("    z    spectra   " + "".join(f"    k {lo:g}-{hi:g}" for lo, hi in RANGES) + "     max|D| k<1")
        cv_effect, Dz = {}, {}
        for z in REDSHIFTS:
            k, gc = spectra(os.path.join(BASE, "GR"), z)
            _, mc = spectra(os.path.join(BASE, "mu2"), z)
            _, gr = spectra(os.path.join(BASE, "GR"), z, "raw")
            _, mr = spectra(os.path.join(BASE, "mu2"), z, "raw")
            Dz[z] = D(gc, mc)
            cv_effect[z] = D(gr, mr) - Dz[z]
            for label, specs in (("main four", MAIN), ("all 15   ", range(15))):
                out.append(f"  {z:5.3f}  {label} " + "".join(f"{worst(cv_effect[z], k, specs, lo, hi):11.3f}"
                                                             for lo, hi in RANGES)
                           + f"{worst(Dz[z], k, specs, 0, 1):14.2f}")
        out.append("")
        if os.path.exists(os.path.join(BASE, "GR_nocv", f"snapshot_TestSim_z{REDSHIFTS[-1]:.3f}")):
            # Consistency: the run without the control variate must give the same raw spectra
            diff = max(np.max(np.abs(spectra(os.path.join(BASE, "GR_nocv"), z, "raw")[1]
                                     / spectra(os.path.join(BASE, "GR"), z, "raw")[1] - 1)) for z in REDSHIFTS)
            out.append(f"Raw spectra, GR with and without the control variate: largest relative difference {diff:.1e}")

    text = "\n".join(out) + "\n"
    open(os.path.join(BASE, "summary.txt"), "w").write(text)
    print(text)
    if not have:
        raise SystemExit

    # ---- figure
    cmap = plt.get_cmap("viridis")
    colour = {z: cmap(0.9 * i / (len(REDSHIFTS) - 1)) for i, z in enumerate(REDSHIFTS)}
    with PdfPages(os.path.join(ROOT, "figures", "ten_redshifts.pdf")) as pdf:
        for title, data, ylabel in (
                ("D at the 10 redshifts (with control variate)", Dz, r"$D_{ij}$  [%]"),
                ("Effect of the control variate: D(raw) - D(with control variate)", cv_effect,
                 r"$\Delta D_{ij}$  [% of $\sqrt{P_{ii}P_{jj}}$]")):
            fig, axes = plt.subplots(3, 5, figsize=(17, 9.5), sharex=True)
            for p, ax in enumerate(axes.flat):
                for z in REDSHIFTS:
                    sel = k <= 1
                    ax.plot(k[sel], 100 * data[z][p][sel], color=colour[z], lw=1.2, label=f"z = {z:g}")
                ax.set_xscale("log")
                ax.axhline(0, color=MUTED, lw=0.6)
                ax.grid(True, color=GRID, lw=0.5)
                i, j = PAIRS[p]
                ax.set_title(rf"${NAMES[i]}\times{NAMES[j]}$", fontsize=10, loc="left")
            for ax in axes[-1]:
                ax.set_xlabel(r"$k$  [$h$/Mpc]")
            for ax in axes[:, 0]:
                ax.set_ylabel(ylabel)
            axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
            fig.suptitle(f"{title}; production settings, c000 of production_regress, mu2", x=0.01, ha="left")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("Saved figures/ten_redshifts.pdf")
