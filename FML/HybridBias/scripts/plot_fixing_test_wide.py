#!/usr/bin/env python3
"""Figure for the wide fixing test (run_fixing_test_wide.py, analyze_fixing_test_wide.py):
figures/fixing_test_wide.pdf
Page 1: per fixing choice, the change of D (mean over the k range of |dD|, worst of the main four spectra, in % of
        max|D|, as plot_mu_cosmology.py) divided by the noise of one run, one dot per cosmology; z = 0 and 1, three k
        ranges. Rows: fixing h, n_s, Omega_b and sigma8 (part 1); fixing h, n_s, Omega_b with sigma8 varied (part 2);
        one parameter at a corner of the BACCO box (part 3); Omega_b at random values inside its range (part 5).
Page 2: D(k) of the worst cosmology of part 3 at z = 0 for the main four spectra: the reference (h, n_s, Omega_b at
        Planck) and each parameter moved to its corner, with the noise of one run as a band.

    python3 scripts/plot_fixing_test_wide.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import analyze_fixing_test_wide as an  # noqa: E402
from run_fixing_test_wide import BASE, DESIGN, DESIGN_S8, DESIGN_SINGLE  # noqa: E402
from runs import ROOT  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
NOISE = an.noise()
ZS = (0.0, 1.0)


def cosmologies(path):
    return [int(l.split()[0]) for l in open(path) if not l.startswith("#") and l.split()[1] == "GR"]


def ratios(pairs):
    """pairs = [(c, version_a, version_b)] -> {z: array [n, 3]} of mean measure / noise (missing runs skipped)."""
    out = {z: [] for z in ZS}
    for c, a, b in pairs:
        for z in ZS:
            try:
                k, Db = an.D(c, b, z)
                _, Da = an.D(c, a, z)
            except OSError:
                continue
            out[z].append([x / n for x, n in zip(an.mean_measure(k, Da, Db), NOISE[z])])
    return {z: np.array(v) for z, v in out.items()}


single = cosmologies(DESIGN_SINGLE)
interior = os.path.join(BASE, "design_interior_Ob.txt")
ROWS = [  # label, colour, pairs (changed, reference)
    ("h, n_s, Ω_b, σ8:\nPlanck → corner", "#a3a29c", [(c, "shifted", "planck") for c in cosmologies(DESIGN)]),
    ("h, n_s, Ω_b: Planck → corner\n(σ8 same in both)", INK, [(c, "shifted", "s8only") for c in cosmologies(DESIGN_S8)]),
    ("h: 0.674 → 0.60 or 0.80", "#2a78d6", [(c, "only_h", "s8only") for c in single]),
    ("n_s: 0.965 → 0.92 or 1.01", "#2a78d6", [(c, "only_ns", "s8only") for c in single]),
    ("Ω_b: 0.049 → 0.04 or 0.06", "#2a78d6", [(c, "only_Ob", "s8only") for c in single]),
    ("Ω_b: 0.049 → random\nin 0.04-0.06 (typical case)", "#eb6834",
     [(c, "only_Ob", "s8only") for c in cosmologies(interior)] if os.path.exists(interior) else []),
]
R = [ratios(p) for _, _, p in ROWS]


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


with PdfPages(os.path.join(ROOT, "figures", "fixing_test_wide.pdf")) as pdf:
    # ---- page 1: dot plot against the noise
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True, sharex=True)
    y = np.arange(len(ROWS))[::-1]
    rng = np.random.default_rng(1)
    for iz, z in enumerate(ZS):
        for ik, (lo, hi) in enumerate(an.KRANGES):
            ax = axes[iz, ik]
            ax.axvspan(1e-2, 1, color="#f1f0ec", zorder=0)
            ax.axvline(1, color=MUTED, lw=1)
            ax.axvline(3, color=MUTED, lw=1, ls="--")
            for yy, (_, col, _), r in zip(y, ROWS, R):
                if len(r[z]) == 0:
                    continue
                v = np.clip(r[z][:, ik], 0.02, None)
                ax.scatter(v, yy + rng.uniform(-0.15, 0.15, len(v)), s=30, color=col, edgecolor="white", lw=0.6,
                           zorder=3)
                ax.plot([v.max()], [yy], marker="|", ms=16, mew=2, color=col, zorder=4)
            ax.set_xscale("log")
            ax.set_xlim(0.05, 60)
            ax.set_title(f"z = {z:g},  k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=10.5)
            style(ax)
            if iz == 1:
                ax.set_xlabel("|D(moved) - D(Planck)| / noise of one run")
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([lab for lab, _, _ in ROWS], fontsize=9)
    axes[1, 0].set_yticklabels([lab for lab, _, _ in ROWS], fontsize=9)
    for ax in axes[1]:
        ax.text(0.06, y[-1] - 0.45, "below the noise", color=MUTED, fontsize=8, va="center")
        ax.text(3.3, y[-1] - 0.45, "3× noise", color=MUTED, fontsize=8, va="center")
    axes[0, 0].set_ylim(y[-1] - 0.7, y[0] + 0.5)
    fig.suptitle("Which parameters can be fixed at Planck? Change of D (mean |ΔD| over the k range, worst of the main "
                 "four spectra, % of max|D|)\nagainst the noise of one run (measured from seeds 1002, 1003). One dot per "
                 "cosmology, bar = worst. Same Ω_cdm, w0, wa, μ model in both runs.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # ---- page 2: D(k) of the worst part-3 cosmology at z = 0
    rows = {int(l.split()[0]): l.split() for l in open(DESIGN_SINGLE) if not l.startswith("#") and l.split()[1] == "GR"}
    cw = max(single, key=lambda c: ratios([(c, "only_h", "s8only")])[0.0].max())
    r = rows[cw]
    k, Dref = an.D(cw, "s8only", 0.0)
    curves = [("only_h", f"h = {float(r[8]):.2f}", "#2a78d6", "-"), ("only_ns", f"n_s = {float(r[9]):.3f}", "#eb6834", "-"),
              ("only_Ob", f"Ω_b = {float(r[10]):.3f}", "#1f8a4c", "-"), ("shifted", "all three", MUTED, "--")]
    sel = (k > 0.01) & (k < 1.0)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, p, i in zip(axes, an.MAIN, range(4)):
        scale = np.abs(Dref[p][sel]).max()
        band = []
        for lo, hi in an.KRANGES:
            band += [NOISE[0.0][an.KRANGES.index((lo, hi))] / 100 * scale] * int(((k >= lo) & (k < hi) & sel).sum())
        ax.fill_between(k[sel], 100 * (Dref[p][sel] - band), 100 * (Dref[p][sel] + band), color="#e6e5e0",
                        label="noise of one run")
        ax.plot(k[sel], 100 * Dref[p][sel], color=INK, lw=2, label="h, n_s, Ω_b at Planck")
        for v, lab, col, ls in curves:
            ax.plot(k[sel], 100 * an.D(cw, v, 0.0)[1][p][sel], color=col, lw=1.4, ls=ls, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel(r"$k$  [$h$/Mpc]")
        ax.set_title(f"D for P_{['1', 'δ', 'δ²', 's²'][i]}{['1', 'δ', 'δ²', 's²'][i]}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"$D$  [% of $\sqrt{P_{ii}P_{jj}}$]")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Cosmology c{cw} (the worst for h), z = 0, σ8 = {float(r[13]):.2f} in all runs: one parameter "
                 "moved from Planck to its corner", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
print("Saved figures/fixing_test_wide.pdf")
