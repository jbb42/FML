#!/usr/bin/env python3
"""Emulator error against N on the low-resolution simulations of run_lowres_wide.py (wide prior, versions 9d, 7d, 6d).

As emulator_lowres.py: target D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) of all 15 spectra with the control variate,
z = 0, k = 0.02-1 h/Mpc; per spectrum PCA + one Gaussian process per component, here in the unit-cube coordinates of the
design. Training sets: the first N = 64, 128, 256, 512 points of the extended training design (only cosmologies with GR
and mu finished; a size is used if at least 90% of its cosmologies are finished). Test set: 100 points.

    OMP_NUM_THREADS=1 python3 scripts/emulator_lowres_wide.py [versions]   -> results/lowres_wide/emulator_summary.txt
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import emulator_n_test as em
import run_production as rp
from run_lowres_wide import BASE, NTRAIN, VERSIONS

NS = [64, 128, 256, 512]
PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]
KMIN, KMAX = 0.02, 1.0
RANGES = [(0.02, 0.3), (0.3, 0.6), (0.6, 1.0)]
MAIN = [PAIRS.index((i, i)) for i in range(4)]


def load(v, s, c, m):
    f = os.path.join(BASE, v, s, f"c{c:03d}", m, "snapshot_TestSim_z0.000", "hybridbias_cv_z0.000.txt")
    if not os.path.exists(f):
        return None, None
    d = np.loadtxt(f)
    return d[:, 0], d[:, 2:17].T


def dataset(v, s, nmax=None):
    """Unit-cube features [n, dim], D [n, 15, nk], k, and the number of cosmologies asked for (the first nmax)."""
    rows = rp.read_design_wide(os.path.join(BASE, v, s, "design.txt"))
    cs = sorted({r[0] for r in rows})[:nmax]
    X, Y, K = [], [], None
    for c in cs:
        k, g = load(v, s, c, "GR")
        _, p = load(v, s, c, "mu0")
        if g is None or p is None:
            continue
        sel = (k > KMIN) & (k <= KMAX)
        diag = [np.abs(g[PAIRS.index((i, i))]) for i in range(5)]
        norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in PAIRS])
        X.append(next(u for cc, m, _, u in rows if cc == c and m == "GR"))
        Y.append(((p - g) / norm)[:, sel])
        K = k[sel]
    return np.array(X), np.array(Y), K, len(cs)


def fit(args):
    v, N, p = args
    Xtr, Ytr, _, _ = dataset(v, "train", N)
    Xte, _, _, _ = dataset(v, "test")
    pred, nc = em.emulate(Xtr, Ytr[:, p], Xte, tol=2e-4)
    return v, N, p, pred, nc


def main(versions):
    lines = ["Low-res emulator test with the wide prior (run_lowres_wide.py): error = |D_emu - D_sim| in % of "
             "sqrt(P_ii P_jj) (GR), per test model the largest over k in the range; median / 95th percentile over the "
             "test models. Earlier low-res test (old 5D prior, 3 mu per cosmology): results/lowres_emu/"
             "emulator_summary.txt", ""]
    for v in versions:
        Xte, Yte, K, _ = dataset(v, "test")
        if len(Xte) < 20:
            lines.append(f"{v}: test set not finished ({len(Xte)} cosmologies)")
            continue
        avail = []
        for N in NS:
            X, _, _, asked = dataset(v, "train", N)
            if len(X) >= 0.9 * asked:
                avail.append((N, len(X)))
        if not avail:
            lines.append(f"{v}: no training set finished")
            continue
        with Pool(40) as pool:
            res = pool.map(fit, [(v, N, p) for N, _ in avail for p in range(15)])
        pred = {N: np.zeros_like(Yte) for N, _ in avail}
        for _, N, p, pr, _ in res:
            pred[N][:, p] = pr
        np.savez(os.path.join(BASE, f"emulator_{v}.npz"), K=K, truth=Yte, X=Xte,
                 **{f"pred_{N}": pred[N] for N, _ in avail})
        lines.append(f"{v} (varied: {', '.join(__import__('design_lhs').dimensions(VERSIONS[v]))}): "
                     f"{len(Xte)} test cosmologies; training sets (first N, finished) {avail}")
        for name, specs in (("main four", MAIN), ("all 15", list(range(15)))):
            lines.append(f"  {name}:   N   " + "  ".join(f"k {lo:g}-{hi:g}: med / 95%" for lo, hi in RANGES))
            for N, n in avail:
                e = 100 * np.abs(pred[N] - Yte)[:, specs]
                cells = []
                for lo, hi in RANGES:
                    sel = (K > lo) & (K <= hi)
                    m = e[:, :, sel].max(axis=(1, 2))
                    cells.append(f"{np.median(m):6.3f} / {np.percentile(m, 95):6.3f}")
                lines.append(f"             {N:4d} ({n:3d})  " + "     ".join(cells))
        lines.append(f"  size of D, max |D| at k < 1 (main four): median "
                     f"{100 * np.median(np.abs(Yte[:, MAIN]).max(axis=(1, 2))):.2f}%")
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(BASE, "emulator_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in VERSIONS] or list(VERSIONS))
