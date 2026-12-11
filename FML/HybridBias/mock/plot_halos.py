#!/usr/bin/env python3
"""Look at a GADGET-4 run: dark matter and halos in a slab, a zoom on the most massive halo, and the halo mass function.

    python3 plot_halos.py [RUN_FOLDER]      default: the 256^3 timing test

Writes halos_slices.png, halos_zoom.png and halos_massfunction.png next to this script.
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

RUN = sys.argv[1] if len(sys.argv) > 1 else "/mn/stornext/d8/data/jonasbbe/gadget_mock/L256_N256"
HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = {0: "z = 1", 1: "z = 0.5", 2: "z = 0"}
SLAB = 15.0                 # Mpc/h, thickness of the slab in the slices
M_SHOW = 1e13               # Msun/h, halos drawn in the slices (M200m)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (one per redshift)


def read_particles(i):
    """Positions (Mpc/h) of all particles of output i, and the box size."""
    files = sorted(glob.glob(f"{RUN}/snapdir_{i:03d}/snapshot_{i:03d}.*.hdf5"))
    box = h5py.File(files[0])["Header"].attrs["BoxSize"]
    return np.concatenate([h5py.File(f)["PartType1/Coordinates"][:] for f in files]), box


def read_groups(i):
    """FoF groups and SUBFIND subhalos of output i (masses in Msun/h)."""
    files = sorted(glob.glob(f"{RUN}/groups_{i:03d}/fof_subhalo_tab_{i:03d}.*.hdf5"))
    out = {}
    for f in files:
        with h5py.File(f) as h:
            for name in ["Group/GroupPos", "Group/Group_M_Mean200", "Group/Group_R_Mean200", "Group/GroupMass",
                         "Subhalo/SubhaloPos", "Subhalo/SubhaloMass"]:
                if name in h:
                    out.setdefault(name.split("/")[1], []).append(h[name][:])
    groups = {key: np.concatenate(value) for key, value in out.items()}
    for key in ["Group_M_Mean200", "GroupMass", "SubhaloMass"]:
        groups[key] = groups[key] * 1e10
    return groups


def circles(ax, x, y, r, color):
    """Outlined circles of radius r (data units)."""
    patches = [Circle((a, b), c) for a, b, c in zip(x, y, r)]
    ax.add_collection(PatchCollection(patches, facecolor="none", edgecolor=color, linewidth=0.8))


def slices():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    for ax, (i, label) in zip(axes, OUTPUTS.items()):
        pos, box = read_particles(i)
        g = read_groups(i)
        in_slab = pos[:, 2] < SLAB
        image, _, _ = np.histogram2d(pos[in_slab, 0], pos[in_slab, 1], bins=512, range=[[0, box], [0, box]])
        ax.imshow(image.T + 1, origin="lower", extent=[0, box, 0, box], cmap="Greys", norm=LogNorm(1, 300))
        show = (g["GroupPos"][:, 2] < SLAB) & (g["Group_M_Mean200"] > M_SHOW)
        # Circles at 3 x R200m so they are visible at this scale
        circles(ax, g["GroupPos"][show, 0], g["GroupPos"][show, 1], 3 * g["Group_R_Mean200"][show], COLORS[1])
        ax.set_title(f"{label}: {show.sum()} halos with M200m > 1e13 Msun/h")
        ax.set_xlabel("x (Mpc/h)")
        ax.set_ylabel("y (Mpc/h)")
    fig.suptitle(f"Dark matter in a {SLAB:g} Mpc/h slab (256^3 particles, 256 Mpc/h box); orange circles: halos, radius 3 x R200m")
    fig.savefig(os.path.join(HERE, "halos_slices.png"), dpi=110)


def zoom():
    i = 2
    pos, box = read_particles(i)
    g = read_groups(i)
    big = np.argmax(g["Group_M_Mean200"])
    centre = g["GroupPos"][big]
    half = 15.0
    d = (pos - centre + box / 2) % box - box / 2          # periodic offsets from the centre
    sel = (np.abs(d[:, 0]) < half) & (np.abs(d[:, 1]) < half) & (np.abs(d[:, 2]) < 5)
    fig, ax = plt.subplots(figsize=(8.5, 8), constrained_layout=True)
    image, _, _ = np.histogram2d(d[sel, 0], d[sel, 1], bins=600, range=[[-half, half], [-half, half]])
    ax.imshow(image.T + 1, origin="lower", extent=[-half, half, -half, half], cmap="Greys", norm=LogNorm(1, 1000))
    dg = (g["GroupPos"] - centre + box / 2) % box - box / 2
    show = (np.abs(dg[:, 0]) < half) & (np.abs(dg[:, 1]) < half) & (np.abs(dg[:, 2]) < 5) & (g["Group_R_Mean200"] > 0)
    circles(ax, dg[show, 0], dg[show, 1], g["Group_R_Mean200"][show], COLORS[1])
    ds = (g["SubhaloPos"] - centre + box / 2) % box - box / 2
    sub = (np.abs(ds[:, 0]) < half) & (np.abs(ds[:, 1]) < half) & (np.abs(ds[:, 2]) < 5)
    ax.scatter(ds[sub, 0], ds[sub, 1], s=10, color=COLORS[0], edgecolor="white", linewidth=0.5,
               label="SUBFIND subhalos")
    ax.plot([], [], "o", mfc="none", mec=COLORS[1], label="FoF halos, circle = R200m")
    ax.legend(loc="upper right")
    ax.set_xlabel("x - x_halo (Mpc/h)")
    ax.set_ylabel("y - y_halo (Mpc/h)")
    ax.set_title(f"z = 0: most massive halo, M200m = {g['Group_M_Mean200'][big]:.2e} Msun/h (slab 10 Mpc/h)")
    fig.savefig(os.path.join(HERE, "halos_zoom.png"), dpi=110)


def massfunction():
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    edges = 20 * 8.74879e10 * 10 ** np.arange(0, 3.1, 0.125)  # from the 20-particle limit
    for color, (i, label) in zip(COLORS, OUTPUTS.items()):
        g = read_groups(i)
        box = h5py.File(sorted(glob.glob(f"{RUN}/groups_{i:03d}/*.hdf5"))[0])["Header"].attrs["BoxSize"]
        counts, _ = np.histogram(g["GroupMass"], edges)
        centres = np.sqrt(edges[1:] * edges[:-1])
        ok = counts > 0
        dndlnM = counts / box**3 / np.log(edges[1] / edges[0])
        ax.errorbar(centres[ok], dndlnM[ok], yerr=np.sqrt(counts[ok]) / box**3 / np.log(edges[1] / edges[0]),
                    color=color, lw=2, marker="o", ms=4, capsize=0, label=label)
    m_min = 20 * 8.74879e10
    ax.axvline(m_min, color="#888", lw=1, ls="--")
    ax.text(m_min * 1.1, 3e-6, "20 particles", color="#555")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("FoF mass (Msun/h)")
    ax.set_ylabel("dn / dln M  ((h/Mpc)^3)")
    ax.set_title("Halo mass function (FoF, b = 0.2), 256^3 in 256 Mpc/h; errors: Poisson")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(HERE, "halos_massfunction.png"), dpi=110)


if __name__ == "__main__":
    slices()
    zoom()
    massfunction()
    print("wrote", ", ".join(os.path.join(HERE, f"halos_{n}.png") for n in ["slices", "zoom", "massfunction"]))
