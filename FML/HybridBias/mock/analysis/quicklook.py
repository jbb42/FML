#!/usr/bin/env python3
"""Quick look at a GADGET-4 run: matter P(k) against linear theory, halo mass functions and number densities, and
slices with halos, at every output.

    python3 quicklook.py RUN_FOLDER FIGURE_FOLDER

Reads the compact catalogues of halo_catalogue.py (RUN_FOLDER/halos/) and GADGET's own P(k) (powerspecs/).
Writes pk_vs_linear.png, massfunction.png, slices.png and halo_numbers.txt (n(>M200m) per redshift) to FIGURE_FOLDER.
Linear theory: the run's input table (PowerSpectrumFile, normalised to Sigma8 at z = 0 as NGenIC does) times the
squared growth factor of the run's background (w0wa if set, no radiation).
"""
import glob
import os
import sys

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.integrate import simpson  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gadget_io  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical slots, one per redshift
THRESHOLDS = [1e12, 2e12, 5e12, 1e13, 2e13, 5e13, 1e14, 3e14]  # Msun/h, for n(>M200m)
SLAB, REGION = 10.0, 250.0  # Mpc/h: slab thickness and side of the region in the slices
M_SHOW = 3e13  # Msun/h: halos circled in the slices


def catalogues(run):
    """The compact catalogues, sorted by decreasing redshift: [(z, file path)]."""
    files = glob.glob(os.path.join(run, "halos", "halos_z*.hdf5"))
    return sorted(((h5py.File(f).attrs["redshift"], f) for f in files), reverse=True)


def linear_power(run):
    """Function P_lin(k, a) of the run (Mpc/h)^3."""
    p = gadget_io.parameters(run)
    logk, logD2 = np.loadtxt(p["PowerSpectrumFile"], unpack=True)
    k = 10**logk
    P = 2 * np.pi**2 * 10**logD2 / k**3
    x = k * 8.0
    window = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    sigma8 = np.sqrt(simpson(k**3 * P * window**2 / (2 * np.pi**2), x=np.log(k)))
    P = P * (float(p["Sigma8"]) / sigma8)**2
    om, w0, wa = float(p["Omega0"]), float(p.get("DarkEnergyW0", -1)), float(p.get("DarkEnergyWa", 0))
    D1 = gadget_io.growth_factor(1.0, om, w0, wa)[0]
    return lambda kk, a: np.interp(np.log(kk), np.log(k), P) * (gadget_io.growth_factor(a, om, w0, wa)[0] / D1)**2


def gadget_power(run, i, bins_per_decade=25):
    """GADGET's P(k) of output i (unfolded block, which reaches the PM grid's Nyquist frequency), averaged over the
    modes in logarithmic k bins: k, P, scale factor."""
    lines = open(os.path.join(run, "powerspecs", f"powerspec_{i:03d}.txt")).readlines()
    a = float(lines[0])
    n = int(float(lines[1]))
    rows = np.array([l.split() for l in lines[5:5 + n]], dtype=float)
    rows = rows[rows[:, 3] > 0]
    k, P, modes = rows[:, 0], 2 * np.pi**2 * rows[:, 1] / rows[:, 0]**3, rows[:, 3]
    edges = 10**np.arange(np.log10(k.min()), np.log10(k.max()) + 1 / bins_per_decade, 1 / bins_per_decade)
    which = np.digitize(k, edges)
    k_bin, P_bin = [], []
    for b in np.unique(which):
        sel = which == b
        k_bin.append(np.sum(modes[sel] * k[sel]) / np.sum(modes[sel]))
        P_bin.append(np.sum(modes[sel] * P[sel]) / np.sum(modes[sel]))
    return np.array(k_bin), np.array(P_bin), a


def plot_power(run, outputs, folder):
    P_lin = linear_power(run)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, constrained_layout=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    for color, (z, i) in zip(COLORS, outputs):
        k, P, a = gadget_power(run, i)
        top.loglog(k, P, color=color, lw=1.5, label=f"z = {z:.2f}")
        top.loglog(k, P_lin(k, a), color=color, lw=1, ls="--")
        bottom.semilogx(k, P / P_lin(k, a), color=color, lw=1.5)
    top.set_ylabel("P(k)  ((Mpc/h)^3)")
    top.set_title("Matter P(k) from GADGET-4 (solid) and linear theory (dashed)")
    top.legend()
    bottom.axhline(1, color="#888", lw=1)
    bottom.set_ylim(0.5, 3)
    bottom.set_xlim(None, 3)
    top.set_ylim(10, None)
    bottom.set_xlabel("k  (h/Mpc)")
    bottom.set_ylabel("P / P_lin")
    for ax in (top, bottom):
        ax.grid(alpha=0.25)
    fig.savefig(os.path.join(folder, "pk_vs_linear.png"), dpi=110)


def plot_massfunction(cats, folder):
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    lines = ["# Number density of halos with M200m above the threshold, (h/Mpc)^3; columns: z, then the thresholds (Msun/h)",
             "# z     " + "  ".join(f"{m:9.1e}" for m in THRESHOLDS)]
    for color, (z, f) in zip(COLORS, cats):
        with h5py.File(f) as h:
            m200m, box, mp = h["halos/m200m"][:], h.attrs["box"], h.attrs["particle_mass"]
        edges = 20 * mp * 10**np.arange(0, 4.6, 0.125)
        counts, _ = np.histogram(m200m, edges)
        centres = np.sqrt(edges[1:] * edges[:-1])
        ok = counts > 0
        dlnM = np.log(edges[1] / edges[0])
        ax.errorbar(centres[ok], counts[ok] / box**3 / dlnM, yerr=np.sqrt(counts[ok]) / box**3 / dlnM, color=color,
                    lw=1.5, marker="o", ms=3, capsize=0, label=f"z = {z:.2f}")
        lines.append(f"{z:6.3f}  " + "  ".join(f"{(m200m > m).sum() / box**3:9.3e}" for m in THRESHOLDS))
    ax.axvline(100 * mp, color="#888", lw=1, ls="--")
    ax.text(100 * mp * 1.1, ax.get_ylim()[0] * 3, "100 particles", color="#555")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("M200m  (Msun/h)")
    ax.set_ylabel("dn / dln M  ((h/Mpc)^3)")
    ax.set_title("Halo mass function (M200m of FoF groups); errors: Poisson")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(folder, "massfunction.png"), dpi=110)
    open(os.path.join(folder, "halo_numbers.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_slices(run, cats, outputs, folder):
    fig, axes = plt.subplots(1, len(outputs), figsize=(4.2 * len(outputs), 4.6), constrained_layout=True, squeeze=False)
    for ax, (z, i), (_, f) in zip(axes[0], outputs, cats):
        image = np.zeros((500, 500))
        for pos in gadget_io.particle_positions(run, i):
            sel = (pos[:, 2] < SLAB) & (pos[:, 0] < REGION) & (pos[:, 1] < REGION)
            h, _, _ = np.histogram2d(pos[sel, 0], pos[sel, 1], bins=500, range=[[0, REGION], [0, REGION]])
            image += h
        ax.imshow(image.T + 1, origin="lower", extent=[0, REGION, 0, REGION], cmap="Greys", norm=LogNorm(1, 300))
        with h5py.File(f) as h:
            pos, m, r = h["halos/pos"][:], h["halos/m200m"][:], h["halos/r200m"][:]
        show = (pos[:, 2] < SLAB) & (pos[:, 0] < REGION) & (pos[:, 1] < REGION) & (m > M_SHOW)
        patches = [Circle((x, y), 2 * rr) for x, y, rr in zip(pos[show, 0], pos[show, 1], r[show])]
        ax.add_collection(PatchCollection(patches, facecolor="none", edgecolor=COLORS[1], linewidth=0.7))
        ax.set_title(f"z = {z:.2f}: {show.sum()} halos > {M_SHOW:.0e}")
        ax.set_xlabel("x (Mpc/h)")
    axes[0][0].set_ylabel("y (Mpc/h)")
    fig.suptitle(f"Dark matter in a {SLAB:g} Mpc/h slab; circles: halos with M200m > {M_SHOW:.0e} Msun/h, radius 2 R200m")
    fig.savefig(os.path.join(folder, "slices.png"), dpi=100)


def main():
    run, folder = sys.argv[1], sys.argv[2]
    os.makedirs(folder, exist_ok=True)
    cats = catalogues(run)
    outputs = [(z, h5py.File(f).attrs["snapshot"]) for z, f in cats]
    plot_power(run, outputs, folder)
    plot_massfunction(cats, folder)
    plot_slices(run, cats, outputs, folder)
    print("wrote", folder)


if __name__ == "__main__":
    main()
